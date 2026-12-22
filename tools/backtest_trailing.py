"""
산 뒤 "손절선을 따라 올리는" 방식이 지금 방식(처음 손절가·목표가 고정)보다 나은지 확인합니다.

Yahoo 일봉(2005년~)에서 screener.py 와 같은 규칙의 눌림목·돌파 후보를 과거에서 다시 찾고,
똑같은 매수에 파는 방법만 바꿔 비교합니다.
 - 따라 올린 손절선은 그날 종가까지의 정보로 정하고 다음 날부터 적용. 절대 내리지 않음
 - 하루 안에 손절가와 목표가에 모두 닿으면 손절로 처리. 시가가 이미 넘어섰으면 시가로 체결
 - 시장이 오른 덕을 빼려고, 같은 기간 전체 종목 평균 수익률을 뺀 "초과" 성적도 계산
 - 계좌 비교: 최대 10종목, 종목당 계좌의 1/10, 사고팔 때 각각 0.05% 비용
한계: 지금의 S&P500 종목만 사용(사라진 회사 빠짐), 실적 발표일 제외·최소 주가 $10 미반영.

실행:  python tools/backtest_trailing.py  [가격.parquet]   (파일이 없으면 받아서 그 이름으로 저장)
"""
from __future__ import annotations

import io
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import screener as S  # noqa: E402

CFG = S.CFG
SP500 = "https://raw.githubusercontent.com/datasets/s-and-p-500-companies/main/data/constituents.csv"
COLS = ["Open", "High", "Low", "Close", "Volume"]
MAX_HOLD = 250          # 따라 올리기에도 두는 최대 보유일
SLOTS, COST, SEEDS = 10, 0.0005, 20

# 이름: (목표가 사용, 최대 보유일, 따라 올리는 방법, 시작 조건 R)
METHODS = {
    "지금: 손절·목표, 20일": (True, 20, None, 0),
    "지금: 손절·목표, 기한 없음": (True, MAX_HOLD, None, 0),
    "목표 유지 + 1R 오르면 본전": (True, MAX_HOLD, "be", 1),
    "10일 저점": (False, MAX_HOLD, "low10", 1),
    "20일 저점": (False, MAX_HOLD, "low20", 1),
    "21일선 이탈 마감": (False, MAX_HOLD, "ema21", 1),
    "50일선 이탈 마감": (False, MAX_HOLD, "sma50", 1),
    "고점 - 3ATR": (False, MAX_HOLD, "atr3", 1),
    "직전 눌림 저점(그림)": (False, MAX_HOLD, "swing", 0),
    # 점검용: 시작 조건 없이 첫날부터, 목표가만 없앤 경우
    "[점검] 20일 저점, 첫날부터": (False, MAX_HOLD, "low20", 0),
    "[점검] 고점 - 3ATR, 첫날부터": (False, MAX_HOLD, "atr3", 0),
    "[점검] 목표만 없앰, 20일": (False, 20, None, 0),
}
BASE, APP = list(METHODS)[:2]      # BASE: 이전 검증들의 가정, APP: 앱 화면 그대로(기한 없음)
G, RS = {}, None


def download() -> pd.DataFrame:
    import requests
    import yfinance as yf
    t = pd.read_csv(io.StringIO(requests.get(SP500, timeout=30).text))["Symbol"]
    t = t.str.replace(".", "-", regex=False).tolist() + ["SPY"]
    out = []
    for i in range(0, len(t), 100):
        d = yf.download(t[i:i + 100], start="2005-01-01", auto_adjust=True,
                        group_by="ticker", progress=False)
        for x in t[i:i + 100]:
            if x in d.columns.get_level_values(0) and d[x]["Close"].notna().any():
                out.append(d[x].dropna(how="all")[COLS].rename_axis("Date").reset_index().assign(t=x))
        time.sleep(2)
    return pd.concat(out)


def rs(c):
    r = lambda n: c / c.shift(n) - 1
    return .4 * r(63) + .2 * r(126) + .2 * r(189) + .2 * r(252)


def sim(a, i0, entry, stop, target, intraday, method):
    """한 매수의 (판 가격, 판 날의 위치). a 는 배열 사전, i0 는 산 날."""
    use_target, hold, how, start_r = method
    o, h, l, c = a["o"], a["h"], a["l"], a["c"]
    last = min(i0 + hold, len(c)) - 1
    risk, on, peak = entry - stop, start_r == 0, h[i0]
    swing_low = l[i0]                       # 마지막 신고가 이후의 저점
    for k in range(i0, last + 1):
        op = entry if k == i0 else o[k]
        if l[k] <= stop:
            return min(op, stop), k
        if use_target and h[k] >= target and not (k == i0 and intraday):
            return max(op, target), k
        # ── 여기부터 장 마감 뒤: 다음 날 쓸 손절선 ──
        on = on or c[k] >= entry + start_r * risk
        if how == "swing":
            if k > i0 and h[k] > peak:      # 새 고점 → 직전 눌림 저점 아래로 올림
                if swing_low < l[k]:
                    stop = max(stop, swing_low - .1 * a["atr"][k])
                swing_low = l[k]
            else:
                swing_low = min(swing_low, l[k])
        peak = max(peak, h[k])
        if not on or how in (None, "swing"):
            continue
        if how == "be":
            stop = max(stop, entry)
        elif how == "atr3":
            stop = max(stop, peak - 3 * a["atr"][k])
        elif how in ("low10", "low20"):
            stop = max(stop, a[how][k])
        elif c[k] < a[how][k] and k < last:  # 이동평균 이탈 마감 → 다음 날 시가
            return o[k + 1], k + 1
        # 새 손절선이 이미 종가 위면 다음 날 시가에 체결됨(min(op, stop) 처리)
    return c[last], last


def signals(t):
    """한 종목의 과거 매수: (신호 위치, 종류, 매수가, 손절, 목표, 장중매수 여부)."""
    d = G[t]
    o, h, l, c, v = (d[k] for k in COLS)
    r = RS[t].reindex(d.index)
    s50, s150, s200 = (c.rolling(n).mean() for n in (50, 150, 200))
    e10, e21 = c.ewm(span=10).mean(), c.ewm(span=21).mean()
    at, vol50 = S.atr(d), v.rolling(50).mean()
    hi, lo = h.rolling(252).max(), l.rolling(252).min()
    tt = [(c > s150) & (c > s200), s150 > s200, s200 > s200.shift(21), (s50 > s150) & (s150 > s200),
          c > s50 * .97, c >= lo * 1.3, c >= hi * .75, r >= CFG["min_rs_rank"]]
    pre = (c * vol50 >= CFG["min_dollar_vol"]) & tt[0] & tt[1] & tt[3] & tt[6] & (c >= e21 - at) & r.notna()
    cnt = sum(x.astype(int) for x in tt).values
    a = {"o": o.values, "h": h.values, "l": l.values, "c": c.values, "atr": at.values,
         "ema21": e21.values, "sma50": s50.values,
         "low10": l.rolling(10).min().values, "low20": l.rolling(20).min().values}
    O, H, L, C, V, A = a["o"], a["h"], a["l"], a["c"], v.values, a["atr"]
    E10, V5, R, clamp, out = e10.values, vol50.values, r.values, S.clamp, []
    for i in np.where(pre.values)[0]:
        if i < 252 or i + 21 >= len(d):
            continue
        w = H[i - 10:i + 1]
        hp, sh = i - 10 + int(np.argmax(w)), w.max()
        dep = (sh - C[i]) / sh
        if not CFG["pullback_days_min"] <= i - hp <= CFG["pullback_days_max"] \
                or not .02 <= dep <= CFG["pullback_max_depth"] \
                or sh / L[max(0, hp - 30):hp + 1].min() - 1 < CFG["prior_runup_min"]:
            continue
        pl = L[hp + 1:i + 1].min()
        ent, st, tg = H[i] * 1.001, pl - .1 * A[i], 2 * sh - pl
        risk = (ent - st) / ent
        if not .005 < risk <= CFG["max_risk"] or (tg - ent) / (ent - st) < CFG["min_r"]:
            continue
        dist = min(abs(pl - E10[i]), abs(pl - a["ema21"][i])) / A[i]
        dry = V[hp + 1:i + 1].mean() / V5[i]
        tight = (H[i - 2:i + 1].max() - L[i - 2:i + 1].min()) / C[i]
        score = (25 * cnt[i] / 8 + 25 * clamp(R[i] / 100)
                 + 20 * (.6 * (1 - clamp(abs(dep - .075) / .075)) + .4 * (1 - clamp(dist / 1.5)))
                 + 15 * clamp((1 - dry) / .6)
                 + 15 * (.5 * clamp((1.2 - A[i] / A[i - 29]) / .5) + .5 * clamp((.08 - tight) / .06)))
        if score >= CFG["min_score"] and H[i + 1] >= ent:
            f = max(O[i + 1], ent)
            out.append((i, "pb", f, st, tg, O[i + 1] < ent))
    piv, vp = h.shift(1).rolling(60).max(), v.shift(1).rolling(50).mean()
    ok = ((c > piv) & (c.shift(1) <= piv) & (c > s50) & (c > s200) & (r >= CFG["min_rs_rank"])
          & (c * vp >= CFG["min_dollar_vol"]) & (v / vp >= 1.4)).values
    for i in np.where(ok)[0]:
        if i < 252 or i + 21 >= len(d) or 60 - int(np.argmax(H[i - 60:i])) < CFG["zg_pivot_min_age"]:
            continue
        f = O[i + 1]
        st = max(L[i] * .995, f * (1 - CFG["max_risk"]))
        if (f - st) / f > .005:
            out.append((i, "bo", f, st, f * (1 + CFG["zg_target"]), False))
    return a, out


def work(t):
    a, sig = signals(t)
    dates, rows, busy = G[t].index, [], {"pb": -1, "bo": -1}
    for n, (i, kind, f, st, tg, intraday) in enumerate(sig):
        main = kind == "bo" or i > busy[kind]       # 보유 중 나온 같은 눌림목 신호는 건별 통계에서 뺌
        for m, method in METHODS.items():
            x, k = sim(a, i + 1, f, st, tg, intraday, method)
            if m == BASE and main:
                busy[kind] = k
            rows.append((t, n, kind, main, m, dates[i + 1], dates[k], f, x, (f - st) / f, k - i,
                         k == len(dates) - 1))
    return rows


def boot(e, B=4000):
    """분기 단위로 다시 뽑은 평균의 95% 범위. e: 매수일 색인의 값."""
    g = e.groupby(e.index.to_period("Q")).agg(["sum", "size"]).values
    s = g[np.random.default_rng(0).integers(len(g), size=(B, len(g)))].sum(1)
    return np.percentile(s[:, 0] / s[:, 1], [2.5, 97.5])


def portfolio(ev, close, seed):
    """최대 10종목 계좌의 날짜별 자산. 자리가 모자라면 무작위로 고름."""
    rng = np.random.default_rng(seed)
    ev = ev.iloc[rng.permutation(len(ev))]
    by_day = {d: list(zip(g.ti, g.xi, g.f, g.x)) for d, g in ev.groupby("ei")}
    cash, held, curve, n = 1.0, {}, [], 0
    eq = 1.0
    for d in range(len(close)):
        for ti, xi, f, x in by_day.get(d, ()):
            if len(held) >= SLOTS:
                break
            if ti in held:
                continue
            amt = min(eq / SLOTS, cash)
            if amt <= 0:
                break
            cash -= amt
            held[ti] = (amt * (1 - COST) / f, xi, x)
            n += 1
        for ti in [q for q, p in held.items() if p[1] <= d]:
            sh, _, x = held.pop(ti)
            cash += sh * x * (1 - COST)
        eq = cash + sum(p[0] * close[d, q] for q, p in held.items())
        curve.append(eq)
    return np.array(curve), n


def stats(curve):
    yrs = len(curve) / 252
    return ((curve[-1] / curve[0]) ** (1 / yrs) - 1) * 100, (curve / np.maximum.accumulate(curve) - 1).min() * 100


_P = {}


def _port_job(job):
    kind, m, seed, lo, hi = job
    e, close = _P["ev"][kind, m], _P["close"]
    e = e[(e.ei >= lo) & (e.ei < hi)].copy()
    e["ei"] -= lo
    e["xi"] = np.minimum(e.xi - lo, hi - lo - 1 + 10 ** 6 * (e.xi >= hi))   # 기간 뒤 청산분은 계속 보유 평가
    c, n = portfolio(e, close[lo:hi], seed)
    return (kind, m, lo, *stats(c), n)


def main():
    global RS
    f = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    if f and f.exists():
        px = pd.read_parquet(f)
    else:
        px = download()
        if f:
            px.to_parquet(f)
    G.update({t: g.set_index("Date")[COLS].dropna() for t, g in px.groupby("t")})
    spy = G.pop("SPY").Close
    T = [t for t in G if len(G[t]) > 300]
    RS = pd.DataFrame({t: rs(G[t].Close) for t in T}).rank(axis=1, pct=True) * 99
    with Pool() as p:
        ev = pd.DataFrame([x for r in p.imap_unordered(work, T, chunksize=8) for x in r],
                          columns="t n kind main m ed xd f x risk days open_end".split())
    ev = ev.sort_values(["t", "n", "m"]).reset_index(drop=True)
    C = pd.DataFrame({t: G[t].Close for t in T}).reindex(spy.index)
    ew = (1 + C.pct_change(fill_method=None).mean(axis=1).fillna(0)).cumprod()   # 전체 종목 평균
    ev["ret"] = (ev.x / ev.f - 1) * 100
    ev["R"] = ev.ret / 100 / ev.risk
    # 산 날 종가 ~ 판 날 종가의 시장 평균
    ev["exc"] = ev.ret - (ew.reindex(ev.xd).values / ew.reindex(ev.ed).values - 1) * 100

    if f:
        ev.to_parquet(f.with_suffix(".trades.parquet"))

    for kind, nm in (("pb", "눌림목"), ("bo", "돌파")):
        e = ev[(ev.kind == kind) & ev.main]
        y = e.ed.dt.year
        for pn, mask in (("전체", y > 0), ("2006~15", y <= 2015), ("2016~", y > 2015), ("2008 제외", y != 2008)):
            q = e[mask].set_index(["t", "n"])
            b, app = q[q.m == BASE], q[q.m == APP]
            print(f"\n[{nm} · {pn}] {len(b)}건 {b.ed.min():%Y-%m-%d}~{b.ed.max():%Y-%m-%d}")
            for m in METHODS:
                g = q[q.m == m]
                line = (f"  {m:<22} 평균 {g.ret.mean():5.2f}% 중앙 {g.ret.median():5.2f}% 승률 {(g.ret > 0).mean():.0%}"
                        f" R {g.R.mean():.2f} 보유 {g.days.mean():.0f}일 초과 {g.exc.mean():5.2f}%"
                        f" 상위5%제외 {g.ret[g.ret <= g.ret.quantile(.95)].mean():5.2f}% 미청산 {g.open_end.sum()}")
                for rn, ref in (("20일", b), ("앱", app)):
                    for c in ("ret", "exc"):
                        diff = pd.Series((g[c] - ref[c]).values, index=pd.DatetimeIndex(b.ed))
                        if diff.any():
                            a1, a2 = boot(diff)
                            line += f" | {rn}대비 {c} {diff.mean():.2f} [{a1:.2f},{a2:.2f}]"
                print(line)

    pos, ti = {d: i for i, d in enumerate(spy.index)}, {t: i for i, t in enumerate(T)}
    ev["ei"], ev["xi"], ev["ti"] = ev.ed.map(pos), ev.xd.map(pos), ev.t.map(ti)
    start, mid, end = ev.ei.min(), int(spy.index.searchsorted("2016-01-01")), len(spy)
    _P.update(ev=dict(list(ev.groupby(["kind", "m"]))), close=C.ffill().values)
    spans = {(start, end): "전체", (start, mid): "2006~15", (mid, end): "2016~"}
    jobs = [(k, m, s, lo, hi) for k in ("pb", "bo") for m in METHODS for lo, hi in spans for s in range(SEEDS)]
    with Pool() as p:
        res = p.map(_port_job, jobs, chunksize=4)
    P = pd.DataFrame([(j[0], j[1], spans[j[3:]], *r[3:]) for j, r in zip(jobs, res)],
                     columns="kind m span cagr mdd n".split())
    for (lo, hi), nm in spans.items():
        print(f"\n[계좌 · {nm}] SPY 보유 {np.round(stats(spy.values[lo:hi]), 1)} · 전체 종목 평균 {np.round(stats(ew.values[lo:hi]), 1)}")
        q = P[P.span == nm].groupby(["kind", "m"], sort=False)
        print(pd.concat([q[["cagr", "mdd", "n"]].median(), q.cagr.min().rename("최저"),
                         q.cagr.max().rename("최고")], axis=1).round(1).to_string())


if __name__ == "__main__":
    main()
