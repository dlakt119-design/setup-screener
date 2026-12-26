"""
눌림목 후보만 산 계좌가 S&P500(SPY)에 뒤지는 이유를 나눠 보고, 손절선을 넓히면 나아지는지 확인합니다.

 - 종목: 지금 미국에 상장된 보통주 전체(약 5,000개)의 Yahoo 일봉(2005년~). 거래대금·최소 주가·상대강도도 앱과 같이 계산
   S&P500 안팎은 위키백과의 편입·제외 기록으로 그날 기준으로 나눔(나중에 편입될 종목을 미리 알고 사지 않게)
 - 후보: screener.py 눌림목과 같은 규칙. 다음 날 진입가(전날 고가 +0.1%)를 넘으면 매수
 - 지금 규칙: 손절 = 눌림 저점 바로 아래, 목표 = 고점 + (고점 - 눌림저점)
   새 규칙:   손절 = 매수가 -8%, 목표 = 매수가 +20% (손익비 2.5). 후보 고르기는 똑같음
 - 아무 종목: 같은 날 같은 방식(전날 고가 돌파)으로, 후보 대신 유동성만 채운 종목을 무작위로 산 경우
 - 계좌: 한 종목 10%, 최대 10종목, 최대 250거래일, 비용 0.05%씩. 자리가 모자라면 무작위. 여러 번 돌려 가운데 값
 - 산 날에는 진입가와 손절가 중 무엇이 먼저였는지 일봉으로 알 수 없어, 종가가 손절가 이하일 때만 손절로 봄(--strict: 저가 기준)
한계: 상장폐지된 회사가 없어 성적이 실제보다 좋게 나옵니다. 실적 발표 임박 제외, 진입일 거래량, 세금은 반영하지 않습니다.

준비:  pip install numba pyarrow lxml
실행:  python tools/backtest_pullback_stop.py 가격.parquet [--strict]     (파일이 없으면 받아서 저장. 약 10분)
"""
import io
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit, prange

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import screener as S  # noqa: E402

CFG, clamp = S.CFG, S.clamp
WIKI = "https://en.wikipedia.org/wiki/"
ETF = ["SPY", "RSP", "SHY"]
SLOTS, SEEDS, MAX_HOLD = 10, 30, 250
G, RS, AT = {}, None, {}


def fix(s) -> str:
    return str(s).replace(".", "-")


def download(path: Path, tickers: list[str]) -> None:
    import yfinance as yf
    out = []
    for i in range(0, len(tickers), 100):
        part = tickers[i:i + 100]
        d = yf.download(part, start="2005-01-01", auto_adjust=False, group_by="ticker", progress=False)
        for t in part:
            if t in d.columns.get_level_values(0) and d[t]["Close"].notna().any():
                e = d[t].dropna(subset=["Open", "High", "Low", "Close"])
                k = e["Adj Close"] / e["Close"]
                f = pd.DataFrame({"Open": e.Open * k, "High": e.High * k, "Low": e.Low * k,
                                  "Close": e["Adj Close"], "Volume": e.Volume / k, "Raw": e.Close})
                f.index.name = "Date"
                out.append(f.astype("float32").reset_index().assign(t=t))
        time.sleep(1.5)
    pd.concat(out).to_parquet(path)


def membership(cur: pd.DataFrame, days, T) -> np.ndarray:
    """[날짜, 종목] 그날 S&P500 종목이었는지. 빠졌지만 아직 상장된 종목도 포함."""
    w = pd.read_html(io.StringIO(S._get(WIKI + "Historical_components_of_the_S%26P_500")))[0]
    w = pd.DataFrame({"date": pd.to_datetime(w.iloc[:, 0], errors="coerce"),
                      "add": w.iloc[:, 1].map(fix), "rem": w.iloc[:, 3].map(fix)}).dropna(subset=["date"])
    col, m = {t: j for j, t in enumerate(T)}, np.zeros((len(days), len(T)), bool)
    for t, a in zip(cur["Symbol"].map(fix), pd.to_datetime(cur["Date added"], errors="coerce")):
        if t in col:
            m[(days >= a) if pd.notna(a) else slice(None), col[t]] = True
    for r in w.itertuples():
        if r.rem in col:
            came = w[(w["add"] == r.rem) & (w.date < r.date)].date
            m[(days < r.date) & (days >= (came.max() if len(came) else days[0])), col[r.rem]] = True
    return m


def rs(c):
    return .4 * (c / c.shift(63) - 1) + .2 * sum(c / c.shift(n) - 1 for n in (126, 189, 252))


def find(t):
    """한 종목의 과거 눌림목 후보 중 다음 날 진입가를 넘은 것과, 날짜별 유동성 조건."""
    d = G[t]
    o, h, l, c, v = (d[k] for k in ("Open", "High", "Low", "Close", "Volume"))
    r = RS[t].reindex(d.index)
    s50, s150, s200 = (c.rolling(n).mean() for n in (50, 150, 200))
    e10, e21, a, v50 = c.ewm(span=10).mean(), c.ewm(span=21).mean(), S.atr(d), v.rolling(50).mean()
    liq = (c * v50 >= CFG["min_dollar_vol"]) & (d.Raw >= CFG["min_price"])
    tt = [(c > s150) & (c > s200), s150 > s200, s200 > s200.shift(21), (s50 > s150) & (s150 > s200),
          c > s50 * .97, c >= l.rolling(252).min() * 1.3, c >= h.rolling(252).max() * .75, r >= CFG["min_rs_rank"]]
    pre = (liq & tt[0] & tt[1] & tt[3] & tt[6] & (c >= e21 - a) & r.notna()).values
    cnt = sum(x.astype(int) for x in tt).values
    O, H, L, C, V, A, V50, E10, E21, R = (x.values for x in (o, h, l, c, v, a, v50, e10, e21, r))
    rows = []
    for i in np.where(pre)[0]:
        if i < 252 or i + 1 >= len(d):
            continue
        w = H[i - 10:i + 1]
        hp, top = i - 10 + int(np.argmax(w)), w.max()
        depth = (top - C[i]) / top
        if not (CFG["pullback_days_min"] <= i - hp and .02 <= depth <= CFG["pullback_max_depth"]):
            continue
        if top / L[max(0, hp - 30):hp + 1].min() - 1 < CFG["prior_runup_min"]:
            continue
        low = L[hp + 1:i + 1].min()
        entry, stop, target = H[i] * 1.001, low - .1 * A[i], 2 * top - low
        risk = (entry - stop) / entry
        if not .005 < risk <= CFG["max_risk"] or (target - entry) / (entry - stop) < CFG["min_r"]:
            continue
        dist = min(abs(low - E10[i]), abs(low - E21[i])) / A[i]
        tight = (H[i - 2:i + 1].max() - L[i - 2:i + 1].min()) / C[i]
        score = (25 * cnt[i] / 8 + 25 * clamp(R[i] / 100)
                 + 20 * (.6 * (1 - clamp(abs(depth - .075) / .075)) + .4 * (1 - clamp(dist / 1.5)))
                 + 15 * clamp((1 - V[hp + 1:i + 1].mean() / V50[i]) / .6)
                 + 7.5 * clamp((1.2 - A[i] / A[i - 29]) / .5) + 7.5 * clamp((.08 - tight) / .06))
        if score >= CFG["min_score"] and H[i + 1] >= entry:
            rows.append((t, AT[d.index[i + 1]], max(O[i + 1], entry), stop, target))
    return rows, liq.reindex(list(AT)).fillna(False).values


@njit(parallel=True)
def exits(I, J, F, ST, TG, O, H, L, C, E21, last, max_hold, rule, strict):
    """파는 날과 가격. rule: 0 손절·목표, 1 팔지 않고 보유, 2 +산 날 안 오르면 정리, 3 +21일선 아래 마감이면 정리"""
    n = len(I)
    xi, xp = np.empty(n, np.int64), np.empty(n)
    for e in prange(n):
        i, j = I[e], J[e]
        end, px, k = min(i + max_hold - 1, last[j]), F[e], i
        while k <= end:
            if not np.isnan(C[k, j]):
                op = F[e] if k == i else O[k, j]
                low = C[k, j] if (k == i and not strict) else L[k, j]
                if rule != 1:
                    if low <= ST[e]:
                        px = min(op, ST[e])
                        break
                    if k > i and H[k, j] >= TG[e]:
                        px = max(op, TG[e])
                        break
                px = C[k, j]
                if (rule == 2 and k == i and px <= F[e]) or (rule == 3 and px < E21[k, j]):
                    break
            k += 1
        xi[e], xp[e] = min(k, end), px
    return xi, xp


@njit(parallel=True)
def accounts(J, F, XI, XP, ptr, FC, idle, cost, start):
    nd = len(idle)
    W = np.ones((SEEDS, nd))
    for s in prange(SEEDS):
        np.random.seed(s)
        cash, total, pe, pw = 1., 1., np.full(SLOTS, -1), np.zeros(SLOTS)
        for k in range(start, nd):
            cash *= 1 + idle[k]
            for q in np.random.permutation(ptr[k + 1] - ptr[k]):
                e, free, dup = ptr[k] + q, -1, False
                for z in range(SLOTS):
                    if pe[z] < 0:
                        free = z
                    elif J[pe[z]] == J[e]:
                        dup = True
                if free < 0:
                    break
                w = min(total / SLOTS, cash)
                if dup or w < .01 * total:
                    continue
                cash -= w
                pe[free], pw[free] = e, w * (1 - cost)
            held = 0.
            for z in range(SLOTS):
                e = pe[z]
                if e < 0:
                    continue
                if XI[e] <= k:
                    cash += pw[z] * XP[e] / F[e] * (1 - cost)
                    pe[z] = -1
                else:
                    held += pw[z] * FC[k, J[e]] / F[e]
            total = W[s, k] = cash + held
    return W


def main():
    global RS
    path, strict = Path(sys.argv[1]), "--strict" in sys.argv
    cur = pd.read_html(io.StringIO(S._get(WIKI + "List_of_S%26P_500_companies")))[0]
    if not path.exists():
        download(path, list(dict.fromkeys(ETF + cur["Symbol"].map(fix).tolist() + S._all_us_common()["ticker"].tolist())))
    G.update({t: g.drop(columns="t").set_index("Date").astype(float)
              for t, g in pd.read_parquet(path).groupby("t", observed=True)})
    days = G["SPY"].index
    AT.update({d: i for i, d in enumerate(days)})
    for t in G:
        G[t] = G[t][G[t].index.isin(days) & ~G[t].index.duplicated()]
    T = [t for t in G if t not in ETF and len(G[t]) > 300]
    RS = pd.DataFrame({t: rs(G[t].Close) for t in T}).reindex(days).rank(axis=1, pct=True) * 99
    with Pool() as p:                       # 리눅스·맥(fork) 기준
        res = p.map(find, T, chunksize=20)
    mem, liq = membership(cur, days, T), np.array([x[1] for x in res]).T
    frame = lambda k: pd.DataFrame({t: G[t][k] for t in T + ETF}).reindex(days)
    O, H, L, C = (frame(k).values for k in ("Open", "High", "Low", "Close"))
    E21, FC = frame("Close").ewm(span=21).mean().values, frame("Close").ffill().values
    last = np.array([np.where(~np.isnan(C[:, j]))[0][-1] for j in range(C.shape[1])])
    col = {t: j for j, t in enumerate(T + ETF)}
    start, split, nd = (*(int(np.searchsorted(days, pd.Timestamp(x))) for x in ("2006-01-31", "2016-01-01")), len(days))
    idle = np.nan_to_num(FC[:, col["SHY"]] / np.roll(FC[:, col["SHY"]], 1) - 1)
    idle[0] = 0
    ev = pd.DataFrame([x for r in res for x in r[0]], columns="t i f st tg".split())
    ev["j"] = ev.t.map(col)
    ev = ev[ev.i >= start].sort_values(["i", "j"]).reset_index(drop=True)
    inside = mem[ev.i - 1, ev.j]

    def stats(w):
        out = []
        for a, b in ((start, split), (split, nd)):
            x = w[a:b]
            out += [((x[-1] / x[0]) ** (252 / (len(x) - 1)) - 1) * 100, (x / np.maximum.accumulate(x) - 1).min() * 100]
        return np.array(out)

    def run(name, e, rule=0, cost=.0005, show=True):
        xi, xp = exits(e.i.values, e.j.values, e.f.values, e.st.values, e.tg.values, O, H, L, C, E21, last,
                       MAX_HOLD, rule, strict)
        ptr = np.searchsorted(e.i.values, np.arange(nd + 1))
        W = accounts(e.j.values, e.f.values, xi, xp, ptr, FC, idle, cost, start)
        s, g = np.median([stats(w) for w in W], axis=0), xp / e.f.values - 1
        if show:
            print(f"  {name}: {s[0]:.1f} / {s[1]:.0f}   {s[2]:.1f} / {s[3]:.0f}   | 이익 난 비율 {(g > 0).mean():.0%},"
                  f" 이익 {g[g > 0].mean():+.1%}, 손실 {g[g <= 0].mean():+.1%}, 보유 {np.mean(xi - e.i.values + 1):.0f}일", flush=True)
        return np.log(W[:, start:]).mean(axis=0), s

    def wide(e):
        return e.assign(st=e.f * (1 - CFG["max_risk"]), tg=e.f * (1 + CFG["max_risk"] * CFG["min_r"]))

    def anyone(e, pool, seed):
        """같은 날 전날 고가를 넘은 아무 종목. 손절폭과 목표폭은 원래 후보와 같게."""
        rng, j, able = np.random.default_rng(seed), np.empty(len(e), int), pool & liq
        for i, g in e.groupby("i").indices.items():
            ok = np.where(able[i - 1] & (H[i, :len(T)] >= H[i - 1, :len(T)] * 1.001) & ~np.isnan(O[i, :len(T)]))[0]
            j[g] = rng.choice(ok, len(g), replace=len(g) > len(ok))
        i = e.i.values
        f = np.maximum(O[i, j], H[i - 1, j] * 1.001)
        return e.assign(j=j, f=f, st=f * e.st / e.f, tg=f * e.tg / e.f)

    def gap(a, b, lo, hi):
        """연 수익률 차이(%p)와 6개월 묶음으로 다시 뽑은 95% 구간."""
        m = pd.Series(np.diff(a) - np.diff(b), index=days[start + 1:])[days[lo]:days[hi - 1]]
        m = m.groupby(m.index.to_period("M")).sum().values
        n, rng = len(m), np.random.default_rng(0)
        pick = (rng.integers(0, n, (2000, n // 6 + 1))[:, :, None] + np.arange(6)) % n
        low, high = np.percentile(m[pick.reshape(2000, -1)[:, :n]].mean(axis=1) * 1200, [2.5, 97.5])
        return f"{m.mean() * 1200:+.1f}%p [{low:.1f}, {high:.1f}]"

    print("연 수익률 / 최대 하락폭 (%)   2006~2015   2016~")
    for t in ETF:
        s = stats(FC[:, col[t]])
        print(f"  {t}: {s[0]:.1f} / {s[1]:.0f}   {s[2]:.1f} / {s[3]:.0f}")
    for name, e, pool in (("미국 상장 전체 (지금 앱의 스캔 범위)", ev, np.ones_like(mem)),
                          ("S&P500 종목만", ev[inside], mem), ("S&P500 밖만", ev[~inside], ~mem)):
        e = e.reset_index(drop=True)
        print(f"\n[{name}] 후보 {len(e):,}건")
        now, _ = run("후보, 지금 규칙", e)
        new, _ = run("후보, 새 규칙(-8% / +20%)", wide(e))
        print(f"     새 규칙 - 지금 규칙: 앞 {gap(new, now, start, split)}, 뒤 {gap(new, now, split, nd)}")
        yearly = pd.Series(np.diff(new) - np.diff(now), index=days[start + 1:])
        yearly = yearly.groupby(yearly.index.year).sum()
        print(f"     새 규칙이 나았던 해: {(yearly > 0).sum()}/{len(yearly)}")
        run("후보, 지금 규칙, 비용 0", e, cost=0)
        run("후보, 새 규칙 + 산 날 안 오르면 정리", wide(e), rule=2)
        run("후보, 새 규칙 + 21일선 아래 마감이면 정리", wide(e), rule=3)
        run("후보, 손절·목표 없이 1년 보유", e, rule=1)
        rand = [anyone(e, pool, s) for s in range(3)]
        for label, fn, rule in (("지금 규칙", lambda x: x, 0), ("새 규칙", wide, 0), ("1년 보유", lambda x: x, 1)):
            s = np.mean([run("", fn(x), rule, show=False)[1] for x in rand], axis=0)
            print(f"  아무 종목, {label}: {s[0]:.1f} / {s[1]:.0f}   {s[2]:.1f} / {s[3]:.0f}", flush=True)


if __name__ == "__main__":
    main()
