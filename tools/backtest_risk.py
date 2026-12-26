"""
시장 위험 경고 신호(일목 구름 아래 / 12개월 수익률 마이너스 / 50일선<200일선)가
급락을 "미리" 알려 줬는지, 앱에 이미 있는 200일선 기준보다 나은지 확인합니다.

 - 급락일: SPY가 하루 3.2% 이상 내린 날. 당일 신호와 전날 신호를 따로 셈
 - 앞으로 21거래일: 급락일이 있었는지, 저가가 오늘 종가보다 5% 이상 내려갔는지
 - 범위: 분기 단위로 다시 뽑은 95% 구간

실행:  python tools/backtest_risk.py     (1분 이내)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

CRASH, DROP, N = -.032, -.05, 21


def signals(d: pd.DataFrame) -> pd.DataFrame:
    """그날 종가까지의 정보만 사용. True = 위험."""
    c, h, l = d.Close, d.High, d.Low
    mid = lambda n: (h.rolling(n).max() + l.rolling(n).min()) / 2
    cloud = np.minimum(((mid(9) + mid(26)) / 2).shift(26), mid(52).shift(26))
    s50, s200 = c.rolling(50).mean(), c.rolling(200).mean()
    D = pd.DataFrame({"구름 아래": c < cloud, "12개월 마이너스": c <= c.shift(252),
                      "50일선<200일선": s50 < s200})
    n = D.sum(axis=1)
    D["3개 중 1개 이상"], D["3개 중 2개 이상"], D["3개 모두"] = n >= 1, n >= 2, n == 3
    D["200일선 아래(지금 앱)"] = c < s200
    return D[c.shift(252).notna()]


def boot(a, x, B=2000):
    g = pd.DataFrame({"q": x.index.to_period("Q"), "a": a * x, "n": a * 1., "b": ~a * x, "k": ~a * 1.})
    g = g.groupby("q").sum().values
    s = g[np.random.default_rng(0).integers(len(g), size=(B, len(g)))].sum(1)
    return np.nanpercentile(s[:, 0] / s[:, 1] - s[:, 2] / s[:, 3], [2.5, 97.5]) * 100


def main():
    import yfinance as yf
    d = yf.download("SPY", start="1993-01-01", auto_adjust=False, multi_level_index=False, progress=False)
    d = d.dropna(subset=["Close"])
    D, c = signals(d), d.Close
    crash = c.pct_change() <= CRASH
    calm = crash.shift(1, fill_value=False).rolling(63, min_periods=1).max() == 0
    prev = D.shift(1).dropna().astype(bool)
    cr = crash[prev.index]
    first = cr & calm[prev.index]           # 63거래일 동안 급락이 없다가 나온 첫 급락
    print(f"{D.index[0]:%Y-%m-%d} ~ {D.index[-1]:%Y-%m-%d} | 급락일 {cr.sum()} | 첫 급락 {first.sum()}")
    for k in D:
        print(f"{k}: 전체 {D[k].mean():.0%} | 급락 당일 {D[k][crash].mean():.0%}"
              f" | 급락 전날 {prev[k][cr].mean():.0%} | 첫 급락 전날 {prev[k][first].sum()}번")
    ahead = lambda s, f: getattr(s[::-1].rolling(N), f)()[::-1].shift(-1)
    F = pd.DataFrame({"급락": ahead(crash.astype(float), "max"),
                      "5% 하락": (ahead(d.Low, "min") / c - 1 <= DROP).astype(float),
                      "상승": (c.shift(-N) > c).astype(float)})[c.shift(-N).notna()]
    F = F.loc[F.index.isin(D.index)]
    X, y = D.loc[F.index], F.index.year
    for nm, m in (("전체", y > 0), ("2009년까지", y < 2010), ("2010년부터", y >= 2010)):
        print(f"\n[앞으로 {N}거래일 · {nm}] 켜짐 / 꺼짐")
        for k in X:
            a, out = X[k][m], []
            for q in F:
                x = F[q][m]
                lo, hi = boot(a, x)
                out.append(f"{q} {x[a].mean():.1%}/{x[~a].mean():.1%} 차이[{lo:.0f}, {hi:.0f}]%p")
            print(f"  {k}: " + " | ".join(out))


if __name__ == "__main__":
    main()
