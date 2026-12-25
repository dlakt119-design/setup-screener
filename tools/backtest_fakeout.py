"""
돌파 당일 장 마감 때 알 수 있는 단서로 '가짜 돌파'를 가려낼 수 있는지 확인합니다.

돌파: 앱과 같은 규칙(60일 고점을 종가로 처음 넘음, 50·200일선 위, RS 70 이상, 거래대금 조건)
가짜: 돌파 뒤 5거래일 안에 종가가 한 번이라도 돌파가 아래로 내려온 경우
수익: 다음 날 시가 매수, 손절 / +20% / 20거래일 중 먼저 오는 때 매도

한계: 지금의 S&P500 종목만 쓰고, 최소 주가 $10 조건과 실적 발표일 제외, 거래 비용은 반영하지 않습니다.
앱 돌파 카드의 '참고' 줄에 나오는 비율은 '돌파폭 x 거래량, 전체' 표의 값입니다.

실행:  python tools/backtest_fakeout.py  [받아 둔 가격.parquet]     (scikit-learn 필요, 처음엔 다운로드에 몇 분)
"""
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import backtest_market as M  # noqa: E402

CFG, HOLD, SPLIT = M.CFG, M.HOLD, "2017-01-01"
G, RS = {}, None


def work(t):
    d = G[t]
    o, h, l, c, v = (d[k] for k in ("Open", "High", "Low", "Close", "Volume"))
    s50, s200 = c.rolling(50).mean(), c.rolling(200).mean()
    prior = h.shift(1)
    piv, vp = prior.rolling(60).max(), v.shift(1).rolling(50).mean()
    atr = M.S.atr(d).shift(1)                       # 돌파 전날까지의 하루 평균 변동폭
    r = RS[t].reindex(d.index)
    f = pd.DataFrame({
        "vol_x": v / vp,
        "ext": c / piv - 1,
        "ext_atr": (c - piv) / atr,
        "close_pos": (c - l) / (h - l).where(h > l),  # 1 = 고점 마감, 0 = 저점 마감
        "green": (c > o).astype(float),
        "gap": (o > piv).astype(float),             # 시가부터 돌파가 위
        "tight": (prior.rolling(10).max() - l.shift(1).rolling(10).min()) / atr,
        "dry": v.shift(1).rolling(10).mean() / vp,  # 돌파 전 10일 거래량 / 50일 평균
        "above200": c / s200 - 1,
        "rs": r,
    })
    ok = ((c > piv) & (c.shift(1) <= piv) & (c > s50) & (c > s200) & (r >= CFG["min_rs_rank"])
          & (c * vp >= CFG["min_dollar_vol"])).values
    O, H, L, C, P = (x.values for x in (o, h, l, c, piv))
    out = []
    for i in np.where(ok)[0]:
        if i < 252 or i + 1 + HOLD >= len(d):
            continue
        age = 60 - int(np.argmax(H[i - 60:i]))
        if age < CFG["zg_pivot_min_age"]:
            continue
        e = O[i + 1]
        st = max(L[i] * .995, e * (1 - CFG["max_risk"]))
        ret = np.nan if e <= st else M.sim(O, H, L, C, i + 1, e, st, e * 1.2, False)[0] / e - 1
        out.append({"t": t, "date": d.index[i], **f.iloc[i].to_dict(), "age": age,
                    "fail": float((C[i + 1:i + 6] < P[i]).any()),
                    "ret20": C[i + HOLD] / e - 1, "trade": ret})
    return out


def load(path=None):
    global RS
    px = pd.read_parquet(path) if path else M.download()
    G.update({t: g.set_index("Date")[["Open", "High", "Low", "Close", "Volume"]].dropna()
              for t, g in px.groupby("t")})
    T = [t for t in G if t not in M.IDX and len(G[t]) > 300]
    RS = pd.DataFrame({t: M.rs(G[t].Close) for t in T}).rank(axis=1, pct=True) * 99
    with Pool() as p:
        ev = pd.DataFrame([x for r in p.imap_unordered(work, T, chunksize=8) for x in r])
    spy = G["SPY"].Close
    mk = pd.DataFrame({"spy200": (spy > spy.rolling(200).mean()).astype(float),
                       "spy_day": spy.pct_change()})[spy.rolling(200).mean().notna()]
    return ev.join(mk, on="date").dropna(subset=["spy200"]).sort_values(["date", "t"], ignore_index=True)


CLUES = {   # 이름: (좋은 쪽, 나쁜 쪽)
    "고점 근처 마감 (위 25% / 아래 50%)": (lambda x: x.close_pos >= .75, lambda x: x.close_pos < .5),
    "시장 200일선 위 / 아래": (lambda x: x.spy200 == 1, lambda x: x.spy200 == 0),
    "그날 시장 상승 / 하락": (lambda x: x.spy_day > 0, lambda x: x.spy_day <= 0),
    "양봉 / 음봉": (lambda x: x.green == 1, lambda x: x.green == 0),
    "시가부터 돌파가 위 / 아래": (lambda x: x.gap == 1, lambda x: x.gap == 0),
    "거래량 3배 이상 / 1.4~3배": (lambda x: x.vol_x >= 3, lambda x: x.vol_x.between(1.4, 3, inclusive="left")),
    "거래량 1.4배 이상 / 미만": (lambda x: x.vol_x >= 1.4, lambda x: x.vol_x < 1.4),
    "돌파가를 1ATR 이상 / 0.5ATR 미만 넘음": (lambda x: x.ext_atr >= 1, lambda x: x.ext_atr < .5),
    "돌파 전 10일 좁음(3ATR 이하) / 넓음(4.5 초과)": (lambda x: x.tight <= 3, lambda x: x.tight > 4.5),
    "돌파 전 거래량 줄어듦(0.8 미만) / 늘어남(1 이상)": (lambda x: x.dry < .8, lambda x: x.dry >= 1),
    "고점이 30일 이상 됨 / 10일 미만": (lambda x: x.age >= 30, lambda x: x.age < 10),
    "RS 90 이상 / 70~80": (lambda x: x.rs >= 90, lambda x: x.rs < 80),
}


def boot(x, g, b, col, B=1000, strata=None):
    """(좋은 쪽 - 나쁜 쪽) 평균 차이와 95% 범위(%p). 같은 달 돌파는 묶어서 다시 뽑음.
    strata 를 주면 같은 구간끼리 비교한 차이를 좋은 쪽+나쁜 쪽 건수로 가중 평균."""
    y = x[(g | b) & x[col].notna()]
    k = g[y.index].astype(int).values
    s = np.zeros(len(y), int) if strata is None else strata[y.index].values
    mon, _ = pd.factorize(y.date.dt.to_period("M"))
    n, S = mon.max() + 1, s.max() + 1
    A = np.zeros((2, n, S * 2))
    np.add.at(A, (0, mon, s * 2 + k), y[col].values)
    np.add.at(A, (1, mon, s * 2 + k), 1)

    def stat(a):
        num, cnt = (a[j].reshape(-1, S, 2) for j in (0, 1))
        use = (cnt >= 5).all(-1) if S > 1 else (cnt > 0).all(-1)
        m = num / np.maximum(cnt, 1)
        w = cnt.sum(-1) * use
        with np.errstate(invalid="ignore"):         # 겹치는 구간이 없으면 NaN
            return ((m[..., 1] - m[..., 0]) * w).sum(-1) / w.sum(-1) * 100
    w = np.random.default_rng(0).multinomial(n, np.ones(n) / n, B).astype(float)
    s = stat(np.stack([w @ A[0], w @ A[1]]))
    lo, hi = np.nanpercentile(s, [2.5, 97.5]) if np.isfinite(s).any() else (np.nan, np.nan)
    return stat(A.sum(1)[:, None])[0], lo, hi


def table(x, title):
    print(f"\n### {title}: {len(x)}건, 가짜 {x.fail.mean():.1%}, 매매 평균 {x.trade.mean():.2%}")
    st = pd.Series(pd.qcut(x.ext_atr, 10, labels=False), index=x.index)
    f3 = lambda r: f"{r[0]:+.1f} [{r[1]:+.1f},{r[2]:+.1f}]"
    f4 = lambda r: f"{r[0]:+.2f} [{r[1]:+.2f},{r[2]:+.2f}]"
    rows = []
    for nm, (gf, bf) in CLUES.items():
        g, b = gf(x), bf(x)
        if min(g.sum(), b.sum()) < 30:
            continue
        rows.append({"단서": nm, "건수": f"{g.sum()}/{b.sum()}",
                     "가짜%": f"{x.fail[g].mean()*100:.1f}/{x.fail[b].mean()*100:.1f}",
                     "가짜차이": f3(boot(x, g, b, "fail")),
                     "같은 ext끼리": f3(boot(x, g, b, "fail", strata=st)),
                     "매매%": f"{x.trade[g].mean()*100:.2f}/{x.trade[b].mean()*100:.2f}",
                     "매매차이": f4(boot(x, g, b, "trade")),
                     "20일차이": f4(boot(x, g, b, "ret20"))})
    print(pd.DataFrame(rows).to_string(index=False))


def cross(ev):
    """돌파폭(하루 평균 변동폭의 몇 배) x 거래량."""
    e = pd.cut(ev.ext_atr, [0, .5, 1, 99], labels=["0.5 미만", "0.5~1", "1 이상"], right=False)
    q = pd.cut(ev.vol_x, [0, 1.4, 3, 999], labels=["1.4배 미만", "1.4~3배", "3배 이상"], right=False)
    for nm, x in (("전체", ev), ("2016년까지", ev[ev.date < SPLIT]), ("2017년부터", ev[ev.date >= SPLIT])):
        print(f"\n### 돌파폭 x 거래량, {nm}")
        print(x.groupby([q, e], observed=True).agg(
            건수=("fail", "size"), 가짜=("fail", "mean"), 매매=("trade", "mean"), 매매중앙=("trade", "median"),
            승률=("trade", lambda s: (s > 0).mean()), d20=("ret20", "mean"), 돌파폭=("ext", "median")).round(4).to_string())
    v = ev[ev.vol_x >= 1.4]
    d = v.groupby([v.date.dt.year, v.ext_atr >= 1]).trade.mean().unstack()
    print(f"\n연도별 매매 평균: 1ATR 이상이 미만보다 나은 해 {(d[True] > d[False]).sum()}/{len(d)}")
    g = v.ext_atr >= 1
    print("1ATR 이상 - 미만, 매매차이", boot(v, g, ~g, "trade"), "가짜차이", boot(v, g, ~g, "fail"))
    for nm, m in (("1ATR 이상 & 5% 이내", g & (v.ext <= .05)), ("1ATR 이상 & 5% 초과", g & (v.ext > .05))):
        print(nm, int(m.sum()), "가짜", round(v.fail[m].mean(), 3), "매매", round(v.trade[m].mean(), 4))


def model(ev):
    """2016년까지로 배운 점수를 2017년 이후에 적용 (배운 기간과 시험 기간을 분리)."""
    from sklearn.ensemble import HistGradientBoostingClassifier as GB
    from sklearn.linear_model import LogisticRegression as LR
    from sklearn.metrics import roc_auc_score as auc
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import QuantileTransformer as QT
    F = ["vol_x", "ext_atr", "ext", "close_pos", "green", "gap", "tight", "dry", "above200",
         "rs", "age", "spy200", "spy_day"]
    z = ev.dropna(subset=F)
    a, b = z[z.date < "2016-12-01"], z[z.date >= SPLIT].copy()
    print(f"\n### 단서 모두 합친 점수: 학습 {len(a)}건, 시험 {len(b)}건 (AUC 0.5=동전 던지기, 1=완벽)")
    for nm, cols, mk in [("돌파폭만", ["ext_atr"], 0), ("거래량만", ["vol_x"], 0), ("고점마감만", ["close_pos"], 0),
                         ("전체(단순)", F, 0), ("전체(복잡)", F, 1)]:
        m = GB(max_iter=150, learning_rate=.05, max_leaf_nodes=8, min_samples_leaf=100, random_state=0) if mk \
            else make_pipeline(QT(n_quantiles=200), LR(max_iter=1000))
        b["p"] = m.fit(a[cols], a.fail).predict_proba(b[cols])[:, 1]
        print(f"\n{nm}: AUC {auc(b.fail, b.p):.3f}")
        if len(cols) > 1 or cols == ["ext_atr"]:
            q = pd.qcut(b.p, 5, labels=["1 가장 안전", "2", "3", "4", "5 가장 위험"])
            print(b.groupby(q, observed=True).agg(건수=("fail", "size"), 가짜=("fail", "mean"),
                  매매=("trade", "mean"), d20=("ret20", "mean"), d20중앙=("ret20", "median"),
                  거래량=("vol_x", "median"), 돌파폭=("ext", "median")).round(4).to_string())
            print("위험20% - 안전20% 매매차이 역방향(안전-위험):",
                  [round(float(v), 2) for v in boot(b, b.p <= b.p.quantile(.2), b.p > b.p.quantile(.8), "trade")])


if __name__ == "__main__":
    ev = load(*sys.argv[1:2])
    print(f"{ev.date.min():%Y-%m-%d} ~ {ev.date.max():%Y-%m-%d}, 종목 {ev.t.nunique()}")
    v = ev[ev.vol_x >= 1.4]
    table(ev, "전체 돌파")
    table(v, "거래량 1.4배 이상(앱 기준)")
    table(v[v.date < SPLIT], "1.4배 이상, 2016년까지")
    table(v[v.date >= SPLIT], "1.4배 이상, 2017년부터")
    table(ev[ev.vol_x >= 3], "거래량 3배 이상")
    cross(ev)
    print("\n### 앱 기준(1.4배 이상), 가짜였던 돌파와 아니었던 돌파")
    print(v.groupby("fail")[["ret20", "trade"]].agg(["size", "mean", "median"]).round(4).to_string())
    print("\n연도별: 고점 근처 마감 vs 아래 50% 마감 가짜 비율")
    y = v.assign(y=v.date.dt.year, k=np.select([v.close_pos >= .75, v.close_pos < .5], ["좋음", "나쁨"], ""))
    print(y[y.k != ""].pivot_table(index="y", columns="k", values="fail", aggfunc=["mean", "size"]).round(2).to_string())
    model(ev)
