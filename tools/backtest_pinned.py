"""
'하루 급등 뒤 가격 묶임' 제외가 쓸모 있는지 과거 주가로 확인합니다.

최근 약 1년을 5거래일 간격으로 되돌아가, 그날 앱 규칙(screener.py 의 analyze, zanger_check)으로
눌림목·돌파 대기 후보를 다시 뽑고, 묶임으로 걸린 후보와 나머지의 그 뒤 20거래일을 비교합니다.
같은 종목이 여러 날 잡히므로 건수와 함께 종목 수도 보여 줍니다.
이미 상장폐지된(인수가 끝난) 종목은 Yahoo 목록에 없어 빠져 있습니다.

실행:  python tools/backtest_pinned.py 티커목록.csv     (ticker 컬럼이 있는 CSV)
"""
from __future__ import annotations

import sys
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from screener import CFG, analyze, download_prices, pinned_after_jump, rs_raw, zanger_check  # noqa: E402

HOLD, STEP = 20, 5


def one(job):
    ticker, d, ranks = job
    rows = []
    for day, rank in ranks.items():
        if day not in d.index:
            continue
        i = d.index.get_loc(day)
        past, future = d.iloc[max(0, i - 300):i + 1], d.iloc[i + 1:i + 1 + HOLD]
        if len(past) < 253 or len(future) < HOLD:
            continue
        a, z = analyze(past, rank), zanger_check(past, rank)
        kinds = (["눌림목"] if a and a["score"] >= CFG["min_score"] else []) + \
                (["돌파 대기"] if z and z["kind"] == "watch" else [])
        if not kinds:
            continue
        close, pin = float(past["Close"].iloc[-1]), pinned_after_jump(past)
        for k in kinds:
            rows.append({"ticker": ticker, "date": day, "kind": k, "pinned": pin is not None,
                         "ret": future["Close"].iloc[-1] / close - 1,
                         "up": future["High"].max() / close - 1,
                         "dn": future["Low"].min() / close - 1})
    return rows


def summary(e: pd.DataFrame) -> str:
    out = ["| 그룹 | 건수 (종목 수) | 20일 수익 평균 | 20일 안 최고 상승 (중앙값) | 5% 넘게 오름 | 10% 넘게 오름 |",
           "|---|---|---|---|---|---|"]
    for name, x in (("가격 묶임", e[e.pinned]), ("나머지 후보", e[~e.pinned])):
        out.append(f"| {name} | {len(x)} ({x.ticker.nunique()}) | {x.ret.mean():.1%} | {x.up.median():.1%} | "
                   f"{(x.up >= .05).mean():.0%} | {(x.up >= .10).mean():.0%} |")
    return "\n".join(out)


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    tickers = pd.read_csv(sys.argv[1], keep_default_na=False)["ticker"].tolist()
    prices = download_prices(tickers)
    days = pd.DatetimeIndex(sorted(set().union(*(d.index for d in prices.values()))))
    dates = [days[i] for i in range(len(days) - HOLD - 2, 253, -STEP)]
    raw = pd.DataFrame({t: {day: rs_raw(d["Close"].loc[:day]) for day in dates if day in d.index}
                        for t, d in prices.items()})
    ranks = raw.rank(axis=1, pct=True) * 99
    jobs = [(t, d, ranks[t].dropna().to_dict()) for t, d in prices.items()]
    with Pool() as p:
        e = pd.DataFrame([r for rows in p.imap_unordered(one, jobs, chunksize=20) for r in rows])
    print(f"종목 {len(prices)}개, 기간 {e.date.min():%Y-%m-%d} ~ {e.date.max():%Y-%m-%d}\n")
    print(summary(e))
    print("\n묶임으로 걸린 종목:", ", ".join(sorted(e[e.pinned].ticker.unique())))
    return e


if __name__ == "__main__":
    main()
