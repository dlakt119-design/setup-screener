"""
포켓 피벗 신호가 나온 날 그 종목의 섹터가 오르는 중이었는지에 따라 성적이 달랐는지 확인.

신호와 매매 규칙은 backtest_pocket.py 와 같고, 섹터 흐름은 screener.py 의 sector_trend 를 업종 ETF 종가에 씁니다.
신호일까지의 주가만 보고 다음 날 시가에 삽니다. 지금 S&P500 에 남아 있는 종목과 지금의 업종 구분만 쓰므로
실제보다 성적이 좋게 나옵니다(그룹끼리 비교만 의미 있음). 부동산은 2015년, 통신·미디어는 2018년부터만 있습니다.

실행:  python tools/backtest_sector.py  [주가.pkl]
"""
from __future__ import annotations

import io
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from backtest_pocket import HOLD, SP500, one  # noqa: E402
from screener import SECTOR_ETF, download_prices, sector_trend  # noqa: E402

PERIODS = (("2007", "2015"), ("2016", "2026"))
NAMES = {"up": "섹터 상승 중", "mixed": "엇갈림", "down": "섹터 하락 중"}


def signals(job) -> pd.DataFrame:
    x = one(job)
    return x[x["ok"]] if len(x) else x


def main():
    import requests
    info = pd.read_csv(io.StringIO(requests.get(SP500, timeout=30).text))
    info.index = info["Symbol"].str.replace(".", "-", regex=False)
    etfs = sorted(set(SECTOR_ETF.values()))
    prices = (pd.read_pickle(sys.argv[1]) if len(sys.argv) > 1
              else download_prices([*info.index, "SPY", *etfs], period="20y"))
    spy = prices.pop("SPY")
    trend = pd.DataFrame({e: sector_trend(prices.pop(e)["Close"]) for e in etfs})
    with Pool() as pool:
        ev = pd.concat(pool.map(signals, prices.items(), chunksize=8), ignore_index=True)
    ev["over"] = ev["ret20"] - ev["date"].map(spy["Close"].shift(-HOLD) / spy["Open"].shift(-1) - 1)
    ev["etf"] = ev["ticker"].map(info["GICS Sector"]).map(SECTOR_ETF)
    ev = ev.merge(trend.rename_axis("date").reset_index().melt("date", var_name="etf", value_name="state"),
                  on=["date", "etf"], how="left").dropna(subset=["state", "over", "trade"])

    rows = []
    for a, b in PERIODS:
        p = ev[ev["date"].between(a, f"{b}-12-31")]
        for k, name in {"all": "전부", **NAMES}.items():
            x = p if k == "all" else p[p["state"] == k]
            rows.append({"기간": f"{a}~{b}", "그룹": name, "건수": len(x),
                         "승률%": round((x["trade"] > 0).mean() * 100, 1),
                         "매매 평균%": round(x["trade"].mean() * 100, 2),
                         "20일 SPY 대비%p": round(x["over"].mean() * 100, 2)})
    print(pd.DataFrame(rows).to_string(index=False))

    # 상승 중 - 나머지. 같은 달 신호는 함께 움직이므로 달을 통째로 뽑아 우연의 범위를 봄
    rng = np.random.default_rng(0)
    for a, b in (*PERIODS, (PERIODS[0][0], PERIODS[-1][1])):
        p = ev[ev["date"].between(a, f"{b}-12-31")]
        g = p.assign(up=p["state"] == "up", m=p["date"].dt.to_period("M"))
        for col, name in (("trade", "매매 평균"), ("over", "SPY 대비")):
            t = g.groupby(["m", "up"])[col].agg(["sum", "count"]).unstack(fill_value=0).to_numpy(float)
            gap = lambda s: s[..., 1] / s[..., 3] - s[..., 0] / s[..., 2]
            boot = gap(t[rng.integers(len(t), size=(4000, len(t)))].sum(axis=1)) * 100
            lo, hi = np.percentile(boot, [2.5, 97.5])
            print(f"{a}~{b} 상승 중 - 나머지, {name}: {gap(t.sum(axis=0)) * 100:+.2f}%p (95% 범위 {lo:+.2f} ~ {hi:+.2f})")
    y = ev.assign(up=ev["state"] == "up").groupby([ev["date"].dt.year, "up"])["trade"].mean().unstack().dropna()
    print(f"상승 중이 나머지보다 나은 해: {(y[True] > y[False]).sum()}/{len(y)}")


if __name__ == "__main__":
    main()
