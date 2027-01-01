"""
'Claude 채택'에서 하루에 하나 고를 눌림목 후보를 어떤 순서로 정하는 것이 나은지 확인합니다.

- 후보: backtest_account.py 와 같음(S&P500에 들어간 날 이후의 눌림목, 손절가나 목표가까지 최대 250거래일 보유)
- 하루에 1개, 이미 갖고 있는 종목과 이미 2개를 가진 업종은 건너뜀. scorecard.py 의 claude_picks 와 같은 방식
- 같은 기간 SPY와의 차이(%p)를 앞 기간(2006~2015)과 뒤 기간(2016~)으로 나눠 봅니다.
- 손절가·목표가는 앱 카드(screener.py 의 pb_exit)와 같게 둡니다.
한계: 사라진 회사가 빠져 있어 성적이 실제보다 좋게 나오고, 실적 발표 임박 제외와 포켓 피벗은 반영하지 않습니다.

실행:  python tools/backtest_claude.py  [받아 둔 가격.parquet]     (처음엔 다운로드에 5분쯤)
"""
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import backtest_account as A  # noqa: E402
import backtest_market as M  # noqa: E402

SEC_MAX, SEEDS = 2, 30


def choose(ev: pd.DataFrame, key: np.ndarray) -> pd.DataFrame:
    """날마다 key 가 가장 큰 후보 하나. 보유 중인 종목과 꽉 찬 업종은 건너뜀."""
    held, out = [], []                                       # held: (파는 날, 종목, 업종)
    for i, g in ev.assign(key=key).sort_values(["i", "key"], ascending=[True, False]).groupby("i"):
        held = [x for x in held if x[0] >= i]
        for e in g.itertuples():
            if all(x[1] != e.t for x in held) and sum(x[2] == e.sector for x in held) < SEC_MAX:
                held.append((e.end, e.t, e.sector))
                out.append(e.Index)
                break
    return ev.loc[out]


def line(name: str, x: pd.DataFrame) -> None:
    txt = []
    for a, b in A.PERIODS:
        y = x[(x.date >= a) & (x.date <= f"{b}-12-31")]
        d = (y.ret - y.spy) * 100
        g = d.groupby(y.date.dt.to_period("M")).agg(["sum", "size"]).to_numpy(float)     # 달 단위로 다시 뽑음
        s = g[np.random.default_rng(0).integers(len(g), size=(3000, len(g)))].sum(axis=1)
        lo, hi = np.percentile(s[:, 0] / s[:, 1], [2.5, 97.5])
        txt.append(f"{len(y):5}건 {y.ret.mean() * 100:5.2f}% 차이 {d.mean():5.2f}%p [{lo:.2f}, {hi:.2f}]")
    print(f"  {name}: " + " | ".join(txt))


def main():
    px = pd.read_parquet(sys.argv[1]) if len(sys.argv) > 1 else M.download()
    M.G.update({t: g.set_index("Date")[["Open", "High", "Low", "Close", "Volume"]].dropna()
                for t, g in px.groupby("t")})
    info = A.members()
    T = [t for t in M.G if t in info.index and len(M.G[t]) > 300]
    M.RS = pd.DataFrame({t: M.rs(M.G[t].Close) for t in T}).rank(axis=1, pct=True) * 99
    with Pool() as p:
        ev = pd.DataFrame([x for r in p.imap_unordered(M.work, T, chunksize=8) for x in r],
                          columns="t date kind score r entry stop ret R risk filled".split())
    added = ev.t.map(info.added)
    ev = ev[(ev.kind == "pb") & ev.filled & (ev.risk > .005) & (added.isna() | (ev.date >= added))].copy()

    if M.CFG["pb_exit"] == "wide":                           # 앱 카드의 손절가·목표가와 같게
        ev["low_risk"], ev["r"] = ev.risk, M.CFG["min_r"]
        ev["stop"] = ev.entry * (1 - M.CFG["max_risk"])
    else:
        ev["low_risk"] = ev.risk
    spy = M.G["SPY"]
    at = {d: i for i, d in enumerate(spy.index)}
    bars = {t: M.G[t].reindex(spy.index)[["Open", "High", "Low", "Close"]].to_numpy() for t in ev.t.unique()}
    o, c = spy.Open.to_numpy(), spy.Close.to_numpy()
    rows = []
    for e in ev.itertuples():
        i = at.get(e.date, len(spy)) + 1
        if i < len(spy) and not np.isnan(bars[e.t][i, 0]):
            path = A.trade(e, bars[e.t], i)
            end = i + len(path) - 1
            rows.append((e.Index, i, end, np.prod(1 + path) - 1, c[end] / o[i] - 1))
    r = pd.DataFrame(rows, columns="k i end ret spy".split()).set_index("k")
    ev = ev.drop(columns="ret").join(r, how="inner").sort_values(["i", "t"]).reset_index(drop=True)
    ev["sector"] = ev.t.map(info.sector)
    rs = np.array([M.RS.at[e.date, e.t] for e in ev.itertuples()])

    print("고르는 순서: 건수, 한 번 평균 수익, SPY와의 차이 [95% 범위]   " + " | ".join(f"{a}~{b}" for a, b in A.PERIODS))
    line("후보 전부", ev)
    line("무작위", pd.concat([choose(ev, np.random.default_rng(s).random(len(ev))) for s in range(SEEDS)]))
    for name, key in {"점수 높은 순": ev.score, "점수 낮은 순": -ev.score, "RS 높은 순": rs,
                      "눌림 저점에서 먼 순": ev.low_risk, "눌림 저점에 가까운 순": -ev.low_risk}.items():
        line(name, choose(ev, np.asarray(key)))


if __name__ == "__main__":
    main()
