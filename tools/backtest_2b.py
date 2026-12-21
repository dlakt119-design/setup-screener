"""
스퍼랜디 2B(가짜 돌파) 경고가 쓸모 있는지 과거 주가로 확인합니다.

2B 경고: 돌파가(직전 60거래일 고점)를 종가로 넘은 뒤 5거래일 안에
종가가 다시 돌파가 아래로 내려온 경우.

history/ 에는 아직 스캔 기록이 며칠뿐이라, backtest_zanger.py 와 같은 방식으로
Yahoo 2년치 일봉에서 과거 돌파를 다시 찾아 비교합니다.
(60일 고점, 5일 이상 된 고점, 종가가 50·200일선 위, 처음 넘은 날, 거래량 1.4배 이상)

비교하는 것
  1) 2B가 나온 돌파 vs 안 나온 돌파: 그 뒤 20거래일 수익률
  2) 같은 돌파를 사서
       A. 지금 규칙(손절 / +20% / 20일 청산)만 따를 때
       B. 여기에 "2B가 나오면 다음 날 시가에 정리"를 더할 때
     의 평균 수익과 승률

실행:  python tools/backtest_2b.py  [티커목록.csv]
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
WIN = CFG.get("fb_days", 5)


def _trade(d, i0, entry, stop, exit_day=None):
    """i0 = 매수일. exit_day 가 있으면 그 날 시가에 정리."""
    for k in range(i0, min(i0 + HOLD, len(d))):
        if exit_day is not None and k == exit_day:
            return d["Open"].iloc[k] / entry - 1
        if d["Low"].iloc[k] <= stop:
            return stop / entry - 1
        if d["High"].iloc[k] >= entry * 1.20:
            return 0.20
    return d["Close"].iloc[min(i0 + HOLD, len(d)) - 1] / entry - 1


def events(d: pd.DataFrame) -> pd.DataFrame:
    o, h, l, c, v = (d[k] for k in ("Open", "High", "Low", "Close", "Volume"))
    n = CFG["zg_pivot_days"]
    prior = h.shift(1)
    pivot = prior.rolling(n).max()
    age = prior.rolling(n).apply(lambda w: len(w) - 1 - int(np.argmax(w)), raw=True)
    vol50 = v.shift(1).rolling(50).mean()
    sma50, sma200 = c.rolling(50).mean(), c.rolling(200).mean()
    ok = ((c > pivot) & (c.shift(1) <= pivot) & (age + 1 >= CFG["zg_pivot_min_age"])
          & (c > sma50) & (c > sma200) & (c >= CFG["min_price"])
          & (c * vol50 >= CFG["min_dollar_vol"]) & (v / vol50 >= 1.4))
    rows = []
    for i in np.where(ok.values)[0]:
        if i + WIN + HOLD + 2 >= len(d):
            continue
        p = pivot.iloc[i]
        entry = o.iloc[i + 1]
        stop = max(l.iloc[i] * 0.995, entry * (1 - CFG["max_risk"]))
        if entry <= stop:
            continue
        # 2B: 돌파 뒤 5거래일 안에 종가가 돌파가 아래 (A) / 돌파일 저가 아래 (B)
        j_a = next((k for k in range(i + 1, i + 1 + WIN) if c.iloc[k] < p), None)
        j_b = next((k for k in range(i + 1, i + 1 + WIN) if c.iloc[k] < l.iloc[i]), None)
        # 손절이 2B보다 먼저 걸렸으면 2B 정리는 의미 없음 → _trade 가 순서대로 처리
        base = _trade(d, i + 1, entry, stop)
        with_a = _trade(d, i + 1, entry, stop, j_a + 1 if j_a is not None else None)
        with_b = _trade(d, i + 1, entry, stop, j_b + 1 if j_b is not None else None)
        row = {"date": d.index[i], "vol_x": v.iloc[i] / vol50.iloc[i],
               "base": base, "with_a": with_a, "with_b": with_b,
               "is_a": j_a is not None, "is_b": j_b is not None,
               "ret20": c.iloc[i + HOLD] / entry - 1}
        # 2B 신호 뒤 20일 (신호 다음 날 시가 기준)
        if j_a is not None:
            e2 = o.iloc[j_a + 1]
            row["after_a"] = c.iloc[min(j_a + HOLD, len(d) - 1)] / e2 - 1
            # 스퍼랜디 손절: 신호 뒤 돌파 고점을 다시 넘는가(=2B 실패)
            top = h.iloc[i:j_a + 1].max()
            row["a_fail"] = bool((h.iloc[j_a + 1:j_a + 1 + HOLD] > top).any())
        else:
            e2 = o.iloc[i + WIN + 1]
            row["after_a"] = c.iloc[i + WIN + HOLD] / e2 - 1
        rows.append(row)
    return pd.DataFrame(rows)


def pct(x):
    return round(float(x) * 100, 2)


def summary(ev: pd.DataFrame) -> str:
    out = []
    for name, df in (("거래량 1.4배 이상 전체 (앱 🔥 돌파 탭 기준)", ev),
                     ("거래량 3배 이상 (잰거)", ev[ev.vol_x >= 3])):
        a, na = df[df.is_a], df[~df.is_a]
        out.append(f"\n## {name}: 돌파 {len(df)}건")
        out.append(f"- 5일 안에 돌파가 아래로 마감(2B): {len(a)}건 ({pct(len(a) / len(df))}%)")
        out.append(f"- 5일 안에 돌파일 저가 아래로 마감: {int(df.is_b.sum())}건 ({pct(df.is_b.mean())}%)")
        out.append("")
        out.append("| 그룹 | 건수 | 매수 뒤 20일 평균 | 중앙값 | 신호 뒤 20일 평균 | 신호 뒤 중앙값 |")
        out.append("|---|---|---|---|---|---|")
        for g, x in (("2B 나옴", a), ("2B 안 나옴", na)):
            out.append(f"| {g} | {len(x)} | {pct(x.ret20.mean())}% | {pct(x.ret20.median())}% | "
                       f"{pct(x.after_a.mean())}% | {pct(x.after_a.median())}% |")
        out.append("")
        out.append("| 매매 방법 | 평균 수익 | 승률 | 최악 10% 평균 |")
        out.append("|---|---|---|---|")
        for g, col in (("지금 규칙만", "base"), ("+ 2B(돌파가 아래 마감) 정리", "with_a"),
                       ("+ 2B(돌파일 저가 아래 마감) 정리", "with_b")):
            s = df[col]
            worst = s.nsmallest(max(1, len(s) // 10)).mean()
            out.append(f"| {g} | {pct(s.mean())}% | {pct((s > 0).mean())}% | {pct(worst)}% |")
        if len(a):
            out.append(f"\n- 2B 뒤 20일 안에 돌파 고점을 다시 넘음(신호 실패): "
                       f"{pct(a.a_fail.mean())}%")
    return "\n".join(out)


def main():
    if len(sys.argv) > 1:
        tickers = pd.read_csv(sys.argv[1])["ticker"].tolist()
    else:
        import requests
        tickers = pd.read_csv(io.StringIO(requests.get(SP500, timeout=30).text))["Symbol"].tolist()
    tickers = [t.replace(".", "-") for t in tickers]
    prices = download_prices(tickers)
    ev = pd.concat([events(d).assign(ticker=t) for t, d in prices.items()], ignore_index=True)
    ev["is_a"] = ev["is_a"].astype(bool)
    ev["is_b"] = ev["is_b"].astype(bool)
    print(f"종목 {len(prices)}개, 돌파 {len(ev)}건, "
          f"기간 {ev.date.min():%Y-%m-%d} ~ {ev.date.max():%Y-%m-%d}")
    print(summary(ev))
    return ev


if __name__ == "__main__":
    main()
