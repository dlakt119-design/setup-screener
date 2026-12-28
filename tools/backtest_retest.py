"""
돌파 다음 날 바로 사는 것보다, 돌파가로 돌아와 버티는 것(리테스트)을 보고 사는 것이 나은지 확인합니다.

돌파: 앱과 같은 규칙(60일 고점을 종가로 처음 넘음, 거래량 1.4배 이상, 50·200일선 위, RS 70 이상, 거래대금 조건)
리테스트: 돌파 뒤 N거래일 안에 저가가 돌파가의 1% 이내로 내려오고 종가는 돌파가 위. 다음 날 시가에 매수
  - 그 전에 종가가 돌파가 아래로 내려오면 실패로 보고 사지 않음
  - N거래일 안에 돌아오지 않으면 놓친 돌파로 보고 사지 않음(수익 0)
파는 법: 손절(신호일 저가 바로 아래, 최대 8%) / +20% / 20거래일 중 먼저 오는 때. 비용은 살 때와 팔 때 0.05%씩
대조군: 돌파 뒤 같은 날수가 지났고 실패도 리테스트도 없던 다른 돌파를 그날 산 경우(버틴 것 자체의 효과를 분리)

한계: 지금 상장된 종목만 쓰고, 최소 주가 $10 조건과 실적 발표일 제외는 반영하지 않습니다.

실행:  python tools/backtest_retest.py  [받아 둔 가격.parquet ...]     (여러 파일은 합쳐서 한 묶음으로 계산. SPY 필요)
"""
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import backtest_market as M  # noqa: E402

CFG, HOLD = M.CFG, M.HOLD
NEAR, WAITS, MAXW, COST, SPLIT = .01, (5, 10, 20), 20, .001, "2017-01-01"
G, RS = {}, None


def trade(O, H, L, C, P, SP, s, low, mode="app"):
    """s일 종가에 신호, 다음 날 시가 매수. (수익, 같은 기간 SPY 대비, 5일 안 돌파가 이탈, 손절폭)"""
    e = O[s + 1]
    st = e * (1 - CFG["max_risk"]) if mode == "fixed" else max(low * .995, e * (1 - CFG["max_risk"]))
    if e <= st:
        return (np.nan,) * 4
    if mode == "card":                              # 카드의 규칙: 돌파가 아래 마감이면 다음 날 시가, 아니면 10일째 종가
        k = next((j for j in range(s + 1, s + 10) if C[j] < P), None)
        x, k = (C[s + 10], s + 10) if k is None else (O[k + 1], k + 1)
    else:
        x, k = M.sim(O, H, L, C, s + 1, e, st, e * 1.2, False)
    r = x / e - 1 - COST
    return r, r - (SP[k] / SP[s] - 1), float((C[s + 1:s + 6] < P).any()), 1 - st / e


def work(t):
    d = G[t]
    o, h, l, c, v = (d[k] for k in ("Open", "High", "Low", "Close", "Volume"))
    piv, vp = h.shift(1).rolling(60).max(), v.shift(1).rolling(50).mean()
    atr, r = M.S.atr(d).shift(1), RS[t].reindex(d.index)
    ok = ((c > piv) & (c.shift(1) <= piv) & (c > c.rolling(50).mean()) & (c > c.rolling(200).mean())
          & (r >= CFG["min_rs_rank"]) & (c * vp >= CFG["min_dollar_vol"]) & (v / vp >= 1.4)).values
    O, H, L, C = (x.values for x in (o, h, l, c))
    SP = G["SPY"].Close.reindex(d.index).ffill().values
    out = []
    for i in np.where(ok)[0]:
        if i < 252 or i + MAXW + 1 + HOLD >= len(d) or 60 - int(np.argmax(H[i - 60:i])) < CFG["zg_pivot_min_age"]:
            continue
        P = piv.values[i]
        args = (O, H, L, C, P, SP)
        kind, w = "안 돌아옴", 0
        for w in range(1, MAXW + 1):
            if C[i + w] < P:
                kind = "실패"
                break
            if L[i + w] <= P * (1 + NEAR):
                kind = "버팀"
                break
        x = {"t": t, "date": d.index[i], "ext_atr": (C[i] - P) / atr.values[i], "kind": kind, "w": w}
        for m in ("app", "fixed", "card"):
            x[f"A_{m}"], x[f"Ax_{m}"], fa, ra = trade(*args, i, L[i], m)
            if m == "app":
                x["A_fail"], x["A_risk"] = fa, ra
            if kind == "버팀":
                x[f"B_{m}"], x[f"Bx_{m}"], fb, rb = trade(*args, i + w, L[i + w], m)
                if m == "app":
                    x["B_fail"], x["B_risk"] = fb, rb
                    x["B_dist"] = O[i + w + 1] / P - 1
                    x["better"] = O[i + w + 1] / O[i + 1] - 1
        # 대조군: 아직 실패도 리테스트도 없는 돌파를 1~10일 뒤에 산 경우
        for j in range(1, min(w if kind != "안 돌아옴" else MAXW + 1, 11)):
            x[f"C{j}"], x[f"Cx{j}"] = trade(*args, i + j, L[i + j])[:2]
        out.append(x)
    return out


def load(paths):
    global RS
    px = pd.concat([pd.read_parquet(p) for p in paths]) if paths else M.download()
    G.update({t: g.set_index("Date")[["Open", "High", "Low", "Close", "Volume"]].dropna()
              for t, g in px.groupby("t")})
    T = [t for t in G if t not in M.IDX and len(G[t]) > 300]
    RS = pd.DataFrame({t: M.rs(G[t].Close) for t in T}).rank(axis=1, pct=True) * 99
    with Pool() as p:
        return pd.DataFrame([x for r in p.imap_unordered(work, T, chunksize=8) for x in r]).sort_values(
            ["date", "t"], ignore_index=True)


def ci(date, a, b=None, B=2000):
    """평균(b를 주면 a 평균 - b 평균)과 95% 범위(%). 같은 달 돌파는 묶어서 다시 뽑음."""
    mon, u = pd.factorize(date.dt.to_period("M"))
    W = np.random.default_rng(0).multinomial(len(u), np.ones(len(u)) / len(u), B)

    def f(y):
        y, ok = np.asarray(y, float), np.isfinite(y)
        s = np.bincount(mon[ok], y[ok], len(u))
        n = np.bincount(mon[ok], minlength=len(u))
        return y[ok].mean(), (W @ s) / np.maximum(W @ n, 1)
    m, s = f(a)
    if b is not None:
        m2, s2 = f(b)
        m, s = m - m2, s - s2
    lo, hi = np.percentile(s, [2.5, 97.5]) * 100
    return f"{m * 100:+.2f} [{lo:+.2f}, {hi:+.2f}]"


def line(nm, x, r, fail=None):
    y = x[r].dropna()
    f = "" if fail is None else f" | 5일 안 돌파가 이탈 {x[fail].mean():.1%}"
    print(f"  {nm}: {len(y)}건 | 평균 {ci(x.date, x[r])} | 중앙 {y.median():+.2%} | 승률 {(y > 0).mean():.1%}{f}")


def report(ev, title):
    print(f"\n######## {title}: 돌파 {len(ev)}건, {ev.date.min():%Y-%m} ~ {ev.date.max():%Y-%m}")
    for n in WAITS:
        k = ev.kind.where(ev.w <= n, "안 돌아옴")
        print(f"  {n}일 안: " + ", ".join(f"{a} {b:.1%}" for a, b in k.value_counts(normalize=True).items()))
    n = 10
    k = ev.kind.where(ev.w <= n, "안 돌아옴")
    hit = k == "버팀"
    x = ev[hit]
    print(f"\n [기본: {n}일 안 리테스트, 앱 손절 규칙]")
    line("바로 매수(전체)", ev, "A_app", "A_fail")
    line("리테스트 매수", x, "B_app", "B_fail")
    print(f"  차이(리테스트 - 바로): 매매 {ci(ev.date, ev.B_app.where(hit), ev.A_app)}, SPY 대비 {ci(ev.date, ev.Bx_app.where(hit), ev.Ax_app)}"
          f", 이탈 {ci(ev.date, ev.B_fail.where(hit), ev.A_fail)}")
    print(f"  손절폭 중앙: 바로 {ev.A_risk.median():.1%}, 리테스트 {x.B_risk.median():.1%} | 리테스트 매수가 - 돌파가 {x.B_dist.median():+.1%}"
          f" | 바로 산 값보다 {x.better.median():+.1%} (더 싸게 산 비율 {(x.better < 0).mean():.0%}) | 기다린 날 중앙 {x.w.median():.0f}")
    print("\n [바로 샀다면, 그 뒤 모습별 성적]")
    for g in ("버팀", "실패", "안 돌아옴"):
        line(g, ev[k == g], "A_app")
    print(f"  같은 '버팀' 돌파에서 리테스트 매수 - 바로 매수: {ci(x.date, x.B_app - x.A_app)}")
    per = ev.B_app.where(hit).fillna(0)
    print(f"\n [돌파 1건당(안 산 돌파는 0)] 바로 {ci(ev.date, ev.A_app.fillna(0))} | 리테스트 {ci(ev.date, per)}"
          f" | 차이 {ci(ev.date, per - ev.A_app.fillna(0))}")
    # 같은 날수가 지난, 돌아오지 않은 돌파와 비교. 리테스트 건수로 가중
    w = x.w.value_counts(normalize=True)
    print(" [대조군: 같은 날수 기다렸지만 돌아오지 않은 돌파를 산 경우] 평균 "
          f"{sum(p * ev[f'C{j}'].mean() for j, p in w.items()):+.2%}, SPY 대비 "
          f"{sum(p * ev[f'Cx{j}'].mean() for j, p in w.items()):+.2%} (리테스트 {x.B_app.mean():+.2%}, SPY 대비 {x.Bx_app.mean():+.2%})")
    print("\n [규칙을 바꿔도 같은가: 바로 / 리테스트 / 차이]")
    for n in WAITS:
        h = (ev.kind == "버팀") & (ev.w <= n)
        for m, nm in (("app", "앱 손절"), ("fixed", "-8% 고정 손절"), ("card", "카드 규칙(돌파가 이탈·10일)")):
            a, b = ev[f"A_{m}"], ev[f"B_{m}"].where(h)
            print(f"  {n}일, {nm}: {a.mean():+.2%} / {b.mean():+.2%} / {ci(ev.date, b, a)} | SPY 대비 차이 {ci(ev.date, ev[f'Bx_{m}'].where(h), ev[f'Ax_{m}'])}")
    print("\n [기간·돌파폭별, 앱 손절 10일: 바로 / 리테스트 / 차이]")
    for nm, g in (("2016년까지", ev.date < SPLIT), ("2017년부터", ev.date >= SPLIT), ("0.5ATR 미만", ev.ext_atr < .5),
                  ("0.5~1ATR", ev.ext_atr.between(.5, 1, inclusive="left")), ("1ATR 이상", ev.ext_atr >= 1)):
        z = ev[g]
        b = z.B_app.where(hit[g])
        print(f"  {nm}: 돌파 {len(z)}, 리테스트 {b.notna().sum()} | {z.A_app.mean():+.2%} / {b.mean():+.2%} / {ci(z.date, b, z.A_app)}"
              f" | 이탈 {z.A_fail.mean():.0%} / {z.B_fail.where(hit[g]).mean():.0%}")
    y = pd.DataFrame({"y": ev.date.dt.year, "a": ev.A_app, "b": ev.B_app.where(hit)}).groupby("y").mean()
    print(f"  리테스트가 나았던 해 {(y.b > y.a).sum()}/{len(y)}")


if __name__ == "__main__":
    ev = load(sys.argv[1:])
    report(ev, "거래량 1.4배 이상 돌파")
