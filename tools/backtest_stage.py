"""
돌파 단계(베이스 카운트)별 성과 비교: 뒤쪽 단계일수록 정말 실패가 많은지 확인합니다.

backtest_zanger.py 와 같은 규칙(60일 고점 돌파, 다음 날 시가 매수, 손절 최대 8%, 20거래일)으로
S&P500 의 최근 약 8년 돌파를 다시 찾고, screener.py 의 base_count 로 그날의 단계를 붙입니다.
지금 S&P500 에 남아 있는 종목만 쓰므로 실제보다 성적이 좋게 나옵니다(그룹끼리 비교만 의미 있음).

실행:  python tools/backtest_stage.py  [티커목록.csv]
"""
from __future__ import annotations

import io
import sys
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from backtest_zanger import SP500, events  # noqa: E402
from screener import base_count, download_prices  # noqa: E402

WARMUP = 504            # 앞 2년은 단계를 세는 준비 기간으로만 씀


def one(job) -> pd.DataFrame:
    ticker, d = job
    ev = events(d)
    if ev.empty:
        return ev
    st = pd.DataFrame([{k: s[k] for k in ("state", "stage")} for s in base_count(d)], index=d.index)
    ev = ev[ev["date"] >= d.index[min(WARMUP, len(d) - 1)]].join(st, on="date")
    return ev.assign(ticker=ticker)


def summary(ev: pd.DataFrame) -> pd.DataFrame:
    stage = ev["stage"].clip(upper=4)
    base = ev["state"] == "breakout"
    groups = {f"베이스 돌파 {n}단계{' 이상' if n == 4 else ''}": base & (stage == n) for n in (1, 2, 3, 4)}
    groups |= {"베이스 돌파 1~2단계": base & (stage <= 2), "베이스 돌파 3단계 이상": base & (stage >= 3),
               "짧은 쉼 돌파(새 베이스 아님)": ~base}
    out = []
    for name, m in groups.items():
        x = ev[m]
        if len(x):
            out.append({"그룹": name, "건수": len(x), "종목": x["ticker"].nunique(),
                        "20일 수익률 평균%": round(x["ret20"].mean() * 100, 2),
                        "20일 수익률 중앙%": round(x["ret20"].median() * 100, 2),
                        "+15% 도달%": round(x["hit15"].mean() * 100, 1),
                        "5일 내 돌파가 재이탈%": round(x["fail5"].mean() * 100, 1),
                        "규칙 매매 승률%": round((x["trade"] > 0).mean() * 100, 1),
                        "규칙 매매 평균R": round(x["R"].mean(), 2)})
    return pd.DataFrame(out)


def main():
    if len(sys.argv) > 1:
        tickers = pd.read_csv(sys.argv[1])["ticker"].tolist()
    else:
        import requests
        tickers = pd.read_csv(io.StringIO(requests.get(SP500, timeout=30).text))["Symbol"].tolist()
    prices = download_prices([t.replace(".", "-") for t in tickers], period="10y")
    with Pool() as pool:
        ev = pd.concat(pool.map(one, prices.items(), chunksize=8), ignore_index=True)
    print(f"종목 {len(prices)}개, 돌파 {len(ev)}건, 기간 {ev.date.min():%Y-%m-%d} ~ {ev.date.max():%Y-%m-%d}")
    print("\n[전체 돌파]\n" + summary(ev).to_string(index=False))
    print("\n[거래량 1.4배 이상 = 앱의 돌파 탭 기준]\n" + summary(ev[ev.vol_x >= 1.4]).to_string(index=False))
    return ev


if __name__ == "__main__":
    main()
