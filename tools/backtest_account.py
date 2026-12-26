"""
앱의 눌림목·돌파 후보로 계좌를 굴렸다면 S&P500(SPY)과 비교해 어땠는지, 같은 업종을 몇 개까지 담는지가 중요한지 확인합니다.

- 후보: backtest_market.py 와 같은 규칙. 단, 그 종목이 S&P500에 들어간 날 이후의 후보만 셉니다.
  (나중에 크게 올라 편입된 종목의 편입 전 상승을 미리 알고 산 셈이 되는 문제를 없앰)
- 계좌: 한 종목 10%, 최대 10종목. 손절가나 목표가에 닿을 때까지 보유(최대 250거래일). 빈 돈은 단기 국채 ETF(SHY).
  후보가 자리보다 많은 날은 무작위로 고르고, 여러 번 돌려 가운데 값을 봅니다. 살 때와 팔 때 비용 0.05%씩.
한계: S&P500에서 빠지거나 사라진 회사가 없어 성적이 실제보다 좋게 나오고, 실적 발표 임박 제외와 세금은 반영하지 않습니다.

실행:  python tools/backtest_account.py  [받아 둔 가격.parquet]     (처음엔 다운로드에 5분쯤)
"""
import io
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import backtest_market as M  # noqa: E402

SLOTS, MAX_HOLD, COST, SEEDS = 10, 250, .0005, 30
PERIODS = (("2006", "2015"), ("2016", "2026"))
BY, DAYS, CASH = {}, None, None


def members() -> pd.DataFrame:
    import requests
    d = pd.read_csv(io.StringIO(requests.get(M.SP500, timeout=30).text))
    d.index = d["Symbol"].str.replace(".", "-", regex=False)
    return pd.DataFrame({"sector": d["GICS Sector"], "added": pd.to_datetime(d["Date added"], errors="coerce")})


def trade(ev, px, i):
    """매수일부터 매도일까지의 하루 수익률. px: 시가·고가·저가·종가, i: 매수일."""
    pullback = ev.kind == "pb"
    entry = max(px[i, 0], ev.entry) if pullback else px[i, 0]
    target = ev.entry + ev.r * (ev.entry - ev.stop) if pullback else entry * 1.2
    out, last = [], entry
    for k in range(i, min(i + MAX_HOLD, len(px))):
        o, h, l, c = px[k]
        if np.isnan(c):
            out.append(0.)
            continue
        o, sold = entry if k == i else o, None
        if l <= ev.stop:
            sold = min(o, ev.stop)
        elif h >= target and not (pullback and k == i):
            sold = max(o, target)
        out.append((sold or c) / last - 1)
        last = sold or c
        if sold:
            break
    return np.array(out)


def account(job):
    """계좌 하나의 날짜별 자산. job: (난수 씨앗, 같은 업종 최대 개수)"""
    seed, cap = job
    rng = np.random.default_rng(seed)
    cash, pos, worth = 1., [], [1.]
    for i in range(len(DAYS)):
        cash *= 1 + CASH[i]
        today = BY.get(i, [])
        for j in rng.permutation(len(today)):
            t, sector, path = today[j]
            if len(pos) >= SLOTS or any(p[1] == t for p in pos) or sum(p[2] == sector for p in pos) >= cap:
                continue
            w = min(worth[-1] / SLOTS, cash)
            if w < .01 * worth[-1]:
                continue
            cash -= w
            pos.append([w * (1 - COST), t, sector, path, 0])
        for p in pos:
            p[0] *= 1 + p[3][p[4]]
            p[4] += 1
        cash += sum(p[0] * (1 - COST) for p in pos if p[4] >= len(p[3]))
        pos = [p for p in pos if p[4] < len(p[3])]
        worth.append(cash + sum(p[0] for p in pos))
    return worth[1:]


def stats(worth: pd.Series) -> list[float]:
    """기간마다 연 수익률(%)과 가장 크게 줄었던 폭(%)."""
    out = []
    for a, b in PERIODS:
        w = worth[a:b]
        out += [((w.iloc[-1] / w.iloc[0]) ** (252 / (len(w) - 1)) - 1) * 100, (w / w.cummax() - 1).min() * 100]
    return out


def main():
    global DAYS, CASH
    px = pd.read_parquet(sys.argv[1]) if len(sys.argv) > 1 else M.download()
    M.G.update({t: g.set_index("Date")[["Open", "High", "Low", "Close", "Volume"]].dropna()
                for t, g in px.groupby("t")})
    if "SHY" not in M.G:
        import yfinance as yf
        M.G["SHY"] = yf.Ticker("SHY").history(start="2005-01-01").tz_localize(None)
    info = members()
    T = [t for t in M.G if t in info.index and len(M.G[t]) > 300]
    M.RS = pd.DataFrame({t: M.rs(M.G[t].Close) for t in T}).rank(axis=1, pct=True) * 99
    with Pool() as p:
        ev = pd.DataFrame([x for r in p.imap_unordered(M.work, T, chunksize=8) for x in r],
                          columns="t date kind score r entry stop ret R risk filled".split())
    added = ev.t.map(info.added)
    ev = ev[ev.filled & (ev.risk > .005) & (added.isna() | (ev.date >= added))]

    spy = M.G["SPY"].Close
    DAYS = spy.index[spy.index >= "2006-01-31"]
    CASH = M.G["SHY"].Close.pct_change().reindex(DAYS).fillna(0).values
    at = {d: i for i, d in enumerate(DAYS)}
    bars = {t: M.G[t].reindex(DAYS)[["Open", "High", "Low", "Close"]].values for t in ev.t.unique()}
    for e in ev.sort_values(["date", "t", "kind"]).itertuples():
        i = at.get(e.date, -2) + 1
        if 0 <= i < len(DAYS) and not np.isnan(bars[e.t][i, 0]):
            BY.setdefault(i, []).append((e.t, info.sector[e.t], trade(e, bars[e.t], i)))

    print(f"후보 {sum(map(len, BY.values())):,}건, 계좌마다 {SEEDS}번")
    print("연 수익률 / 최대 하락폭 (%)   " + "   ".join(f"{a}~{b}" for a, b in PERIODS))
    show = lambda name, s: print(f"  {name}: " + "   ".join(f"{s[k]:.1f} / {s[k + 1]:.1f}" for k in (0, 2)))
    show("S&P500(SPY)", stats(spy[DAYS]))
    base = None
    for cap in (SLOTS, 3, 2, 1):
        with Pool() as p:
            runs = [pd.Series(w, index=DAYS) for w in p.map(account, [(s, cap) for s in range(SEEDS)])]
        s = np.array([stats(w) for w in runs])
        show("후보만, 업종 제한 없음" if cap == SLOTS else f"후보만, 같은 업종 최대 {cap}개", np.median(s, axis=0))
        if base is None:
            base = s
            for share in (.2, .5):
                mix = [stats((1 + share * w.pct_change().fillna(0)
                              + (1 - share) * spy[DAYS].pct_change().fillna(0)).cumprod()) for w in runs]
                show(f"S&P500 {1 - share:.0%} + 후보 {share:.0%}", np.median(mix, axis=0))
        else:
            print("     제한 없음보다 최대 하락폭이 작았던 비율: "
                  + ", ".join(f"{(s[:, k] > base[:, k]).mean():.0%}" for k in (1, 3)))


if __name__ == "__main__":
    main()
