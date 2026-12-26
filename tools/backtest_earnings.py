"""
최근 좋은 실적을 낸 눌림목 후보가 다른 눌림목 후보보다 나았는지 확인합니다.

 - 후보와 파는 규칙(-8% / +20%), 계좌 계산은 backtest_pullback_stop.py 와 같음
 - 좋은 실적: 최근 20거래일 안에 발표한 이익이 예상보다 많았고, 발표에 반응한 날 SPY보다 3% 넘게 더 오름
 - 무작위: 실적 기록이 있는 후보에서 같은 달에 같은 수만큼 아무거나 뽑은 계좌 60번
한계: Yahoo의 과거 실적 기록이 2025년 봄까지만 있어 2025-04까지만 봅니다. 상장폐지된 회사가 없어 성적이 실제보다 좋게 나옵니다.

준비:  pip install numba pyarrow lxml
실행:  python tools/backtest_earnings.py 가격.parquet 실적.parquet     (파일이 없으면 받아서 저장. 처음엔 20분쯤)
"""
import io
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import backtest_pullback_stop as B  # noqa: E402

CFG, END = B.CFG, pd.Timestamp("2025-05-01")


def download_earnings(path: Path, tickers: list[str]) -> None:
    import yfinance as yf

    def one(t):
        for k in range(4):
            try:
                d = yf.Ticker(t)._get_earnings_dates_using_screener(limit=100)
                return None if d is None or d.empty else d.reset_index().assign(t=t)
            except Exception as e:
                err = e
                time.sleep(5 * (k + 1))
        print(f"[warn] 실적 {t}:", err)

    with ThreadPoolExecutor(4) as p:
        d = pd.concat([x for x in p.map(one, tickers) if x is not None])
    d["Earnings Date"] = pd.to_datetime(d["Earnings Date"], utc=True)
    d.to_parquet(path)


def latest_report(ev, earn, days, close, spy):
    """후보가 나온 날 기준 가장 최근 발표의 [예상보다 많은 이익 %, SPY보다 더 오른 폭, 지난 거래일 수]."""
    out = np.full((len(ev), 3), np.nan)
    e = earn[(earn["Event Type"] == "Earnings") & earn["Surprise(%)"].notna()]
    at = e["Earnings Date"].dt.tz_convert("America/New_York")
    day = at.dt.normalize().dt.tz_localize(None).values
    k = np.where(at.dt.hour >= 16, days.searchsorted(day, side="right"), days.searchsorted(day))
    e = pd.DataFrame({"t": e["t"].values, "k": k, "s": e["Surprise(%)"].values})
    by = {t: x.sort_values("k") for t, x in e[(e.k > 0) & (e.k < len(days))].groupby("t")}
    for t, x in ev.groupby("t"):
        if t not in by:
            continue
        k, s, j, sig = by[t].k.values, by[t].s.values, x.j.iloc[0], x.i.values - 1
        p = np.searchsorted(k, sig, side="right") - 1
        kk = k[np.maximum(p, 0)]
        react = close[kk, j] / close[kk - 1, j] - spy[kk] / spy[kk - 1]
        ok = (p >= 0) & (sig - kk <= 63)
        out[x.index] = np.where(ok[:, None], np.c_[s[np.maximum(p, 0)], react, sig - kk], np.nan)
    return out.T


def main():
    price, earn = Path(sys.argv[1]), Path(sys.argv[2])
    cur = pd.read_html(io.StringIO(B.S._get(B.WIKI + "List_of_S%26P_500_companies")))[0]
    if not price.exists():
        B.download(price, list(dict.fromkeys(B.ETF + cur["Symbol"].map(B.fix).tolist() + B.S._all_us_common()["ticker"].tolist())))
    G = B.G
    G.update({t: g.drop(columns="t").set_index("Date").astype(float)
              for t, g in pd.read_parquet(price).groupby("t", observed=True)})
    days = G["SPY"].index
    B.AT.update({d: i for i, d in enumerate(days)})
    for t in G:
        G[t] = G[t][G[t].index.isin(days) & ~G[t].index.duplicated()]
    T = [t for t in G if t not in B.ETF and len(G[t]) > 300]
    B.RS = pd.DataFrame({t: B.rs(G[t].Close) for t in T}).reindex(days).rank(axis=1, pct=True) * 99
    with Pool() as p:                       # 리눅스·맥(fork) 기준
        res = p.map(B.find, T, chunksize=20)
    mem = B.membership(cur, days, T)
    O, H, L, C = (pd.DataFrame({t: G[t][k] for t in T + B.ETF}).reindex(days).values for k in ("Open", "High", "Low", "Close"))
    FC, col = pd.DataFrame(C).ffill().values, {t: j for j, t in enumerate(T + B.ETF)}
    last = np.array([np.where(~np.isnan(C[:, j]))[0][-1] for j in range(C.shape[1])])
    start, split, end = (int(days.searchsorted(x)) for x in (pd.Timestamp("2006-01-31"), pd.Timestamp("2016-01-01"), END))
    spy = FC[:, col["SPY"]]
    idle = np.r_[0, np.nan_to_num(FC[1:, col["SHY"]] / FC[:-1, col["SHY"]] - 1)]

    ev = pd.DataFrame([x for r in res for x in r[0]], columns="t i f st tg".split())
    ev["j"] = ev.t.map(col)
    ev = ev[(ev.i >= start) & (ev.i < end)].sort_values(["i", "j"]).reset_index(drop=True)
    ev["st"], ev["tg"] = ev.f * (1 - CFG["max_risk"]), ev.f * (1 + CFG["max_risk"] * CFG["min_r"])
    xi, xp = B.exits(ev.i.values, ev.j.values, ev.f.values, ev.st.values, ev.tg.values, O, H, L, C, C, last, B.MAX_HOLD, 0, False)
    ev["xi"], ev["xp"] = xi, xp
    gain, mkt = xp / ev.f.values - 1, spy[xi] / spy[ev.i.values - 1] - 1
    if not earn.exists():
        download_earnings(earn, sorted(ev.t.unique()))
    s, react, ago = latest_report(ev, pd.read_parquet(earn), days, FC, spy)
    known = ~np.isnan(s)
    good = known & (s > 0) & (react > CFG["ge_react"]) & (ago <= CFG["ge_days"])
    month = days[ev.i.values].to_period("M").asi8
    inside = mem[ev.i.values - 1, ev.j.values]

    def stats(w):
        out = []
        for a, b in ((start, split), (split, end)):
            x = w[a:b]
            out += [((x[-1] / x[0]) ** (252 / (len(x) - 1)) - 1) * 100, (x / np.maximum.accumulate(x) - 1).min() * 100]
        return np.array(out)

    def account(k):
        e = ev.iloc[np.sort(k)]
        W = B.accounts(e.j.values, e.f.values, e.xi.values, e.xp.values, np.searchsorted(e.i.values, np.arange(len(days) + 1)),
                       FC, idle, .0005, start)
        return np.median([stats(w) for w in W], axis=0)

    fmt = lambda x: f"{x[0]:.1f} / {x[1]:.0f}   {x[2]:.1f} / {x[3]:.0f}"
    print("연 수익률 / 최대 하락폭 (%)   2006~2015   2016~2025-04\n  SPY:", fmt(stats(spy)))
    rng = np.random.default_rng(1)
    for name, m in (("미국 상장 전체", known), ("S&P500 종목만", known & inside), ("S&P500 밖만", known & ~inside)):
        pool, k = np.where(m)[0], np.where(m & good)[0]
        a = account(k)
        need, by = pd.Series(month[k]).value_counts(), pd.Series(pool).groupby(month[pool]).apply(np.array)
        z = np.array([account(np.concatenate([rng.choice(by[q], n, replace=False) for q, n in need.items()])) for _ in range(60)])
        print(f"\n[{name}] 후보 {len(pool):,}건, 좋은 실적 {len(k):,}건")
        print(f"  전부: {fmt(account(pool))}\n  좋은 실적만: {fmt(a)}\n  같은 수 무작위: {fmt(np.median(z, axis=0))}")
        print("  무작위 60번보다 나은 비율:", " ".join(f"{x:.0%}" for x in (a > z).mean(axis=0)))
        for label, q in (("좋은 실적", k), ("나머지", np.where(m & ~good)[0])):
            print(f"  {label}: 한 번 살 때 {gain[q].mean():+.2%}, 이익 난 비율 {(gain[q] > 0).mean():.0%}, SPY 대비 {(gain - mkt)[q].mean():+.2%}")


if __name__ == "__main__":
    main()
