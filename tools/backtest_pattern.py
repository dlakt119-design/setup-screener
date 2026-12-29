"""
풀백 탭(컵앤핸들·둥근 바닥) 확인. 모양 판정은 screener.py 의 cup_shape 를 그대로 씁니다.

 1) 가짜가 아니었던 비율: 산 가격에서 8% 내려가기 전에 5% 이상 오른 비율. 카드에 보여 주는 숫자(CFG cp_real)
 2) 성적: 손절 -8%, 목표 +20%, 비용 0.1%, 최대 250거래일. SPY 와 비교
 3) 우연히 생기는 모양인지: 각 종목의 하루 움직임을 504거래일 안에서 뒤섞은 가짜 차트에서도 같은 모양을 세어 비교

 - 사는 때: 돌파 전이면 고점을 0.1% 넘는 순간, 돌파했으면 다음 거래일 시가
 - 비교용으로 같은 종목들을 아무 날에나 샀을 때도 계산
 - 범위(95%)는 같은 달에 산 매매를 묶어 다시 뽑아 계산
한계: 상장폐지된 회사가 없어 실제보다 좋게 나오고, 실적 발표와 세금은 반영하지 않습니다.

준비:  pip install numba pyarrow
실행:  python tools/backtest_pattern.py 가격.parquet     (열: t, Date, Open, High, Low, Close, Volume, Raw. SPY 포함)
"""
import sys
import zlib
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import screener as S  # noqa: E402

CFG, SHUFFLES = S.CFG, 3


@njit
def outcome(b, e, O, H, L, C):
    """(판 가격, 판 날, 1=목표 0=손절·기간 끝 2=아직 진행 중, 손절 전 최고가)"""
    n, st, tg, hi = len(C), e * .92, e * 1.2, e
    for k in range(b, min(b + 250, n)):
        if k == b and C[k] <= st:
            return st, k, 0, hi
        if k > b and L[k] <= st:
            return min(st, O[k]), k, 0, hi
        hi = max(hi, H[k])
        if k > b and H[k] >= tg:
            return max(tg, O[k]), k, 1, hi
    return C[k], k, (2 if k == n - 1 and k < b + 249 else 0), hi


def events(job):
    t, d, s = job
    O, H, L, C, V = (d[k].to_numpy(float) for k in ("Open", "High", "Low", "Close", "Volume"))
    n = len(C)
    if n < 300:
        return []
    liq = (C * pd.Series(V).rolling(50).mean().to_numpy() >= CFG["min_dollar_vol"]) & (d["Raw"].to_numpy(float) >= CFG["min_price"])
    rng = np.random.default_rng(zlib.crc32(t.encode()) + s)
    if s:                                                   # 하루 움직임의 순서만 뒤섞음(거래 가능 여부는 원래 날짜 그대로)
        M = np.c_[O[1:], H[1:], L[1:], C[1:]] / C[:-1, None]
        for b in range(0, n - 1, 504):
            M[b:b + 504] = rng.permutation(M[b:b + 504])
        c = np.r_[C[0], C[0] * np.cumprod(M[:, 3])]
        O, H, L = (np.r_[x[0], c[:-1] * M[:, i]] for i, x in enumerate((O, H, L)))
        C = c
    k, (wmin, wmax) = CFG["cp_swing"], CFG["cp_width"]
    top = pd.Series(H).rolling(2 * k + 1, center=True, min_periods=k + 1).max().to_numpy()
    got = {}
    for a in np.where(H >= top)[0]:
        if a < k or a + wmin + 1 >= n:
            continue
        rim, over = H[a], np.where(C[a + 1:a + wmax + 42] > H[a])[0]
        x = a + 1 + int(over[0]) if len(over) else None
        T = np.arange(a + wmin + 1, (min(n - 1, a + wmax + 41) if x is None else x) + 1)
        T = T[(H[T] >= rim * 1.001) & (C[T - 1] >= rim * (1 - CFG["cp_rim"])) & (C[T - 1] <= rim)]
        if len(T) and liq[T[0] - 1]:                        # 돌파 전에 보이던 모양이 처음 고점을 넘은 날
            i = int(T[0])
            p = S.cup_shape(H, L, C, a, i - 1, False)
            if p:
                got.setdefault(("돌파 전", i), []).append((p, max(O[i], rim * 1.001)))
        if x and x + 1 < n and x - a >= wmin and liq[x] and C[x] <= rim * (1 + CFG["cp_rim"]):
            p = S.cup_shape(H, L, C, a, x, True)
            if p:
                got.setdefault(("돌파 뒤", x + 1), []).append((p, O[x + 1]))
    rows = []
    for (st, i), v in got.items():
        p, e = max(v, key=lambda z: (z[0]["kind"] == "cup", z[0]["weeks"]))
        rows.append((s, d.index[i], st, p["kind"], p["depth"], p["fit"], p["weeks"], e, i))
    if not s:
        ok = np.where(liq[260:n - 1])[0] + 261
        rows += [(s, d.index[i], "아무 날", "", 0, 0, 0, O[i], i) for i in rng.choice(ok, len(ok) // 25, replace=False)] if len(ok) else []
    out = []
    for r in rows:
        sell, j, res, hi = outcome(r[8], r[7], O, H, L, C)
        out.append((t, *r[:8], d.index[j], sell, res, hi / r[7] - 1))
    return out


def ci(x, col):
    g = x.groupby(x["buy"].dt.to_period("M"))[col].agg(["sum", "size"]).to_numpy(float)
    z = np.random.default_rng(0).integers(0, len(g), (2000, len(g)))
    return np.percentile(g[z, 0].sum(1) / g[z, 1].sum(1), [2.5, 97.5]) * 100


def report(name, x):
    print(name)
    for lo, hi in ((2006, 2015), (2016, 2099), (2006, 2099)):
        y = x[x["buy"].dt.year.between(lo, hi)]
        if len(y) < 30:
            print(f"   {lo}~ {len(y)}건(너무 적음)")
            continue
        a, b = ci(y, "real"), ci(y, "over")
        print(f"   {lo}~ {len(y):6d}건  가짜 아님 {y['real'].mean():.1%} [{a[0]:.0f}, {a[1]:.0f}]  +20% 도달 {(y['res'] == 1).mean():.1%}"
              f"  평균 {y['ret'].mean():+.2%}  SPY 대비 {y['over'].mean() * 100:+.2f}%p [{b[0]:+.2f}, {b[1]:+.2f}]")


def main():
    a = pd.read_parquet(sys.argv[1])
    spy = a[a["t"] == "SPY"].set_index("Date").astype({"Open": float, "Close": float})
    G = {t: g.drop(columns="t").set_index("Date").astype(float).replace([np.inf, -np.inf], np.nan).dropna()
         for t, g in a.groupby("t", observed=True) if t not in ("SPY", "RSP", "SHY", "QQQ")}
    with Pool() as pool:
        rows = sum(pool.imap_unordered(events, ((t, g, s) for t, g in G.items() for s in range(SHUFFLES + 1)), chunksize=20), [])
    e = pd.DataFrame(rows, columns="t s buy state kind depth fit weeks entry end sell res hi".split())
    e = e[e["buy"] >= "2006"]
    n = e[e["state"] != "아무 날"].groupby(["state", "s"]).size().unstack()
    print("모양 수(0=실제 차트, 나머지=뒤섞은 가짜 차트)\n", n, "\n")
    e = e[(e["s"] == 0) & (e["res"] != 2)]
    e["ret"], e["real"] = e["sell"] / e["entry"] - 1 - .001, (e["hi"] >= .05) * 1.
    e["over"] = e["ret"] - (e["end"].map(spy["Close"]) / e["buy"].map(spy["Open"]) - 1)
    report("아무 종목이나 아무 날", e[e["state"] == "아무 날"])
    p = e[e["state"] != "아무 날"]
    for st in ("돌파 전", "돌파 뒤"):
        for kind in ("cup", "round"):
            report(f"{st} {kind}", p[(p["state"] == st) & (p["kind"] == kind)])
    lo = 0
    for hi, _ in CFG["cp_real"]:
        report(f"깊이 {lo:.0%}~{hi:.0%}", p[(p["depth"] > lo) & (p["depth"] <= hi)])
        lo = hi
    for lo, hi in ((.6, .75), (.75, .85), (.85, 1)):
        report(f"U자 일치도 {lo:.0%}~{hi:.0%}", p[(p["fit"] > lo) & (p["fit"] <= hi)])


if __name__ == "__main__":
    main()
