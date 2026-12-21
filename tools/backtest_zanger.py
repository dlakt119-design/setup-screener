"""
잰거 돌파(거래량 3배) 기준 vs 지금 기준(거래량 +40%) 성과 비교.

history/ 에는 아직 스캔 기록이 며칠뿐이라 '그 뒤 주가'를 볼 수 없어서,
Yahoo 2년치 일봉으로 과거 돌파를 다시 찾아 그 뒤 20거래일 성과를 비교합니다.
screener.py 의 zanger_check 와 같은 규칙(60일 고점, 5일 이상 된 고점,
종가가 50·200일선 위, 처음 넘은 날)을 사용합니다. RS 조건은 생략합니다.

실행:  python tools/backtest_zanger.py  [티커목록.csv]
"""
from __future__ import annotations

import io
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
from screener import CFG, download_prices  # noqa: E402

SP500 = "https://raw.githubusercontent.com/datasets/s-and-p-500-companies/main/data/constituents.csv"
HOLD = 20


def events(d: pd.DataFrame) -> pd.DataFrame:
    o, h, l, c, v = (d[k] for k in ("Open", "High", "Low", "Close", "Volume"))
    n = CFG["zg_pivot_days"]
    prior = h.shift(1)
    pivot = prior.rolling(n).max()
    # 고점 이후 지난 일수(어제=0)
    age = prior.rolling(n).apply(lambda w: len(w) - 1 - int(np.argmax(w)), raw=True)
    vol50 = v.shift(1).rolling(50).mean()
    sma50, sma200 = c.rolling(50).mean(), c.rolling(200).mean()
    ok = ((c > pivot) & (c.shift(1) <= pivot) & (age + 1 >= CFG["zg_pivot_min_age"])
          & (c > sma50) & (c > sma200) & (c >= CFG["min_price"])
          & (c * vol50 >= CFG["min_dollar_vol"]))
    rows = []
    idx = np.where(ok.values)[0]
    for i in idx:
        if i + HOLD + 1 >= len(d):
            continue
        entry = o.iloc[i + 1]                   # 장 마감 뒤 스캔 → 다음 날 시가 매수
        stop = max(l.iloc[i] * 0.995, entry * (1 - CFG["max_risk"]))
        if entry <= stop:
            continue
        fut = d.iloc[i + 1:i + 1 + HOLD]
        # 손절(-최대 8%) / +20% 목표 / 20일 시간 청산 중 먼저 오는 것
        res = None
        for _, b in fut.iterrows():
            if b["Low"] <= stop:
                res = stop / entry - 1; break
            if b["High"] >= entry * 1.20:
                res = 0.20; break
        if res is None:
            res = fut["Close"].iloc[-1] / entry - 1
        rows.append({
            "date": d.index[i], "vol_x": v.iloc[i] / vol50.iloc[i],
            "ext": c.iloc[i] / pivot.iloc[i] - 1,
            "ret20": fut["Close"].iloc[-1] / entry - 1,
            "max20": fut["High"].max() / entry - 1,
            "hit15": fut["High"].max() >= entry * 1.15,
            "fail5": (fut["Close"].iloc[:5] < pivot.iloc[i]).any(),
            "trade": res, "R": res / (1 - stop / entry),
        })
    return pd.DataFrame(rows)


def summary(df: pd.DataFrame) -> pd.DataFrame:
    g = {
        "거래량 3배 이상 (잰거)": df.vol_x >= 3,
        "거래량 1.4~3배 (지금 기준)": (df.vol_x >= 1.4) & (df.vol_x < 3),
        "거래량 1.4배 미만": df.vol_x < 1.4,
        "3배 이상 + 돌파가 +5% 이내": (df.vol_x >= 3) & (df.ext <= 0.05),
        "3배 이상 + 돌파가 +5% 초과(추격)": (df.vol_x >= 3) & (df.ext > 0.05),
        "1.4배 이상 전체": df.vol_x >= 1.4,
    }
    out = []
    for name, m in g.items():
        x = df[m]
        if not len(x):
            continue
        out.append({"그룹": name, "건수": len(x),
                    "20일 수익률 평균%": round(x.ret20.mean() * 100, 2),
                    "20일 수익률 중앙%": round(x.ret20.median() * 100, 2),
                    "+15% 도달%": round(x.hit15.mean() * 100, 1),
                    "5일 내 돌파가 재이탈%": round(x.fail5.mean() * 100, 1),
                    "규칙 매매 승률%": round((x.trade > 0).mean() * 100, 1),
                    "규칙 매매 평균R": round(x.R.mean(), 2)})
    return pd.DataFrame(out)


def main():
    if len(sys.argv) > 1:
        tickers = pd.read_csv(sys.argv[1])["ticker"].tolist()
    else:
        import requests
        tickers = pd.read_csv(io.StringIO(requests.get(SP500, timeout=30).text))["Symbol"].tolist()
    tickers = [t.replace(".", "-") for t in tickers]
    prices = download_prices(tickers)
    ev = pd.concat([events(d).assign(ticker=t) for t, d in prices.items()], ignore_index=True)
    s = summary(ev)
    print(f"종목 {len(prices)}개, 돌파 {len(ev)}건, 기간 {ev.date.min():%Y-%m-%d} ~ {ev.date.max():%Y-%m-%d}")
    print(s.to_string(index=False))
    return ev, s


if __name__ == "__main__":
    main()
