"""
마틴 록 풀백 규칙 성과 확인.

 - 종목: 지금 미국에 상장된 보통주 전체의 Yahoo 일봉(2005년~). 유동성·상대강도(RS 70 이상)도 앱과 같이 계산
 - 기술주: 지금의 Yahoo 업종 분류로 나눔(과거 분류와 매출 성장률은 자료가 없어 확인하지 못함)
 - 신호: screener.py 의 luk_signals. 신호 다음 날 시가에 매수. 시가가 이미 손절가 아래면 사지 않음
 - 파는 방법 세 가지를 비교
     저가/+20% : 손절 = 신호일 저가 바로 아래, 목표 +20% (앱 카드)
     저가/록   : 같은 손절, 3R·5R 에서 15%씩 팔고 나머지는 종가가 9 EMA 아래로 내려간 날 매도 (마틴 록 방식)
     -8%/+20%  : 손절을 매수가 -8%로 넓힘
 - 비용은 한 번 사고팔 때 0.1%. 'SPY 대비'는 같은 날 시가에 사서 같은 날 종가에 판 S&P500 ETF 와의 차이
 - 범위(95%)는 같은 달에 산 매매를 묶어 다시 뽑아 계산
한계: 마틴 록은 1~15분봉으로 장중에 사므로 일봉으로는 그대로 재현되지 않습니다. 상장폐지된 회사가 없어 성적이
      실제보다 좋게 나오고, 실적 발표 임박 제외와 세금은 반영하지 않습니다.

준비:  pip install numba pyarrow lxml
실행:  python tools/backtest_luk.py 가격.parquet     (backtest_pullback_stop.py 와 같은 파일. 없으면 받아서 저장)
"""
import io
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

sys.path.insert(0, str(Path(__file__).resolve().parent))
import backtest_pullback_stop as B  # noqa: E402

S, CFG = B.S, B.S.CFG
COST, MAX_HOLD = .001, 250
WAYS = ("저가/+20%", "저가/록", "-8%/+20%")
G, RS = {}, None


@njit
def sim(buy, stop, O, H, L, C, E9):
    """매매마다 세 가지 방법의 수익률과 파는 날."""
    n, N = len(C), len(buy)
    ret, end = np.full((3, N), np.nan), np.zeros((3, N), np.int64)
    for q in range(N):
        b, e = buy[q], O[buy[q]]
        for w in range(3):
            st = e * (1 - .08) if w == 2 else stop[q]
            if e <= st:
                continue
            left, got, m = 1., 0., b
            tp = [e + 3 * (e - st), e + 5 * (e - st)]
            done = 0
            for m in range(b, min(b + MAX_HOLD, n)):
                if L[m] <= st:
                    got, left = got + left * min(O[m], st), 0.
                    break
                if w == 1:
                    while done < 2 and H[m] >= tp[done]:
                        got, left, done = got + .15 * max(O[m], tp[done]), left - .15, done + 1
                    if C[m] < E9[m]:
                        got, left = got + left * C[m], 0.
                        break
                elif H[m] >= e * 1.2:
                    got, left = got + left * max(O[m], e * 1.2), 0.
                    break
            ret[w, q], end[w, q] = (got + left * C[m]) / e - 1, m
    return ret, end


def one(t):
    d = G[t]
    s = S.luk_signals(d)
    s["rs"] = RS[t].reindex(d.index)
    O, H, L, C = (d[k].to_numpy(float) for k in ("Open", "High", "Low", "Close"))
    able = s["liquid"] & (d["Raw"] >= CFG["min_price"]) & (s["rs"] >= CFG["min_rs_rank"])
    # 앱은 최근 3거래일 신호까지 보여 주므로, 신호 1~2일 뒤에도 유효한 날을 따로 표시 (stop: 신호일 저가 아래)
    late, stop = pd.Series(False, index=d.index), s["stop"].copy()
    for k in range(CFG["lk_recent"] - 1, 0, -1):
        st = s["stop"].shift(k)
        live = (s["ok"].shift(k, fill_value=False) & ~s["ok"] & (d["Low"].rolling(k).min() > st)
                & (d["Close"] > s[["ema21", "ema50"]].max(axis=1)) & (1 - st / d["Close"] <= CFG["lk_max_risk"]))
        late, stop = late | live, stop.where(~live, st)
    s["late"], s["stop"], s["pattern"] = late, stop, ""
    pick = np.where((able & (s["late"] | (s["trend"] & (s["adr"] >= CFG["lk_min_adr"])
                                          & (s["risk"] <= CFG["lk_max_risk"])))).to_numpy())[0]
    pick = pick[(pick >= 260) & (pick + 1 < len(d))]
    if not len(pick):
        return None
    ret, end = sim(pick + 1, s["stop"].to_numpy(float)[pick], O, H, L, C, s["ema9"].to_numpy(float))
    x = s.iloc[pick][["ok", "late", "main", "clean", "bounce", "spread", "risk", "pattern"]].copy()
    x["t"], x["buy"] = t, d.index[pick + 1]
    for i in pick[x["ok"].to_numpy()]:                   # 앱은 2년치 주가로 패턴을 찾으므로 같은 길이만 봄
        x.loc[d.index[i], "pattern"] = (S.chart_pattern(d.iloc[max(0, i - 502):i + 1]) or {"kind": ""})["kind"]
    for w in range(3):
        x[f"ret{w}"], x[f"end{w}"] = ret[w], d.index[end[w]]
    return x.rename_axis("date").reset_index()


def tech_tickers() -> set:
    """앱과 같은 기준의 기술주 목록(시가총액 2억 달러 이상)."""
    import yfinance as yf
    Q, out = yf.EquityQuery, set(S.LUK_EXTRA)
    for field, val in [("sector", S.LUK_SECTOR), *(("industry", v) for v in S.LUK_INDUSTRIES)]:
        q = Q("and", [Q("eq", ["region", "us"]), Q("eq", [field, val]), Q("gt", ["intradaymarketcap", 200_000_000])])
        for off in range(0, 5000, 250):
            r = yf.screen(q, offset=off, size=250, sortField="intradaymarketcap", sortAsc=False)["quotes"]
            out |= {x["symbol"] for x in r}
            if len(r) < 250:
                break
    return out


def spread(x, w):
    """SPY 대비 평균 차이(%p)와, 달 단위로 묶어 다시 뽑은 95% 범위."""
    y = x.dropna(subset=[f"over{w}"])
    g = y.groupby(y["buy"].dt.to_period("M"))[f"over{w}"].agg(["sum", "size"]).to_numpy(float)
    pick = np.random.default_rng(0).integers(0, len(g), (4000, len(g)))
    low, high = np.percentile(g[pick, 0].sum(1) / g[pick, 1].sum(1), [2.5, 97.5]) * 100
    return f"{y[f'over{w}'].mean() * 100:+.2f} [{low:+.2f}, {high:+.2f}]"


def main():
    global RS
    path = Path(sys.argv[1])
    if not path.exists():
        cur = pd.read_html(io.StringIO(S._get(B.WIKI + "List_of_S%26P_500_companies")))[0]
        B.download(path, list(dict.fromkeys(
            B.ETF + ["QQQ"] + cur["Symbol"].map(B.fix).tolist() + S._all_us_common()["ticker"].tolist())))
    G.update({t: g.drop(columns="t").set_index("Date").astype(float)
              for t, g in pd.read_parquet(path).groupby("t", observed=True)})
    spy = G["SPY"]
    for t in G:
        G[t] = G[t][G[t].index.isin(spy.index) & ~G[t].index.duplicated()].replace([np.inf, -np.inf], np.nan).dropna()
    T = [t for t in G if t not in (*B.ETF, "QQQ") and len(G[t]) > 300]
    RS = pd.DataFrame({t: B.rs(G[t].Close) for t in T}).reindex(spy.index).rank(axis=1, pct=True) * 99
    with Pool() as p:                       # 리눅스·맥(fork) 기준
        ev = pd.concat([x for x in p.map(one, T, chunksize=20) if x is not None], ignore_index=True)
    for w in range(3):
        ev[f"ret{w}"] -= COST
        ev[f"over{w}"] = ev[f"ret{w}"] - (ev[f"end{w}"].map(spy.Close) / ev["buy"].map(spy.Open) - 1)
    ok = ev["ok"]
    print(f"종목 {len(T)}개, 풀백 신호 {ok.sum()}건, {ev.date.min():%Y-%m-%d} ~ {ev.date.max():%Y-%m-%d}")
    tech = ev["t"].isin(tech_tickers())
    q = G["QQQ"]["Close"] if "QQQ" in G else spy["Close"]
    up = q > q.ewm(span=21).mean()
    chop = ev["date"].map((up != up.shift(1)).rolling(20).sum()) >= CFG["lk_chop_cross"]
    app = (ok | ev["late"]) & tech
    groups = {
        "비교: 기술주, 같은 추세·변동폭·손절 5% 이내인 날 전부": tech & ~ev["late"],
        "비교: 기술주, 반등했지만 9·21 EMA를 안 찍음": tech & ev["clean"] & ev["bounce"] & ~ev["main"] & ~ev["late"],
        "풀백 신호 · 기술주 (앱)": ok & tech,
        "풀백 신호 · 기술주 밖": ok & ~tech,
        "기술주 · 세 선 간격 8% 이내": ok & tech & (ev["spread"] <= .08),
        "기술주 · 세 선 간격 8% 초과": ok & tech & (ev["spread"] > .08),
        "기술주 · 나스닥100이 횡보할 때": ok & tech & chop,
        "기술주 · 나스닥100이 횡보하지 않을 때": ok & tech & ~chop,
        "기술주 · 차트 패턴 있음(컵앤핸들·둥근 바닥)": ok & tech & (ev["pattern"] != ""),
        "기술주 · 그중 컵앤핸들": ok & tech & (ev["pattern"] == "cup"),
        "기술주 · 차트 패턴 없음": ok & tech & (ev["pattern"] == ""),
        "기술주, 앱에 나오는 것(신호일 + 1~2일 뒤)": app,
    }
    for a, b in ((2006, 2015), (2016, 2099)):
        print(f"\n[{a}~{min(b, ev.buy.max().year)}]")
        for name, m in groups.items():
            x = ev[m & ev["buy"].dt.year.between(a, b)]
            print(f"  {name}: {len(x):,}건, 손절 폭 중간값 {x['risk'].median():.1%}")
            for w, way in enumerate(WAYS):
                r = x[f"ret{w}"].dropna()
                print(f"     {way}: 이익 난 비율 {(r > 0).mean():.0%}, 이익 {r[r > 0].mean():+.1%}, 손실 {r[r <= 0].mean():+.1%},"
                      f" 1회 평균 {r.mean():+.2%}, SPY 대비 {spread(x, w)}%p")


if __name__ == "__main__":
    main()
