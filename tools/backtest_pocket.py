"""
포켓 피벗 규칙 성과 확인.

S&P500 의 최근 약 10년 일봉에서 screener.py 의 pocket_signals 와 같은 규칙으로 신호를 다시 찾고,
다음 날 시가 매수 / 손절(매수가 -8%) / +20% / 20거래일 청산으로 비교합니다.
손절선을 신호일 저가나 10일 저가 아래(최대 8%)에 뒀을 때의 승률도 마지막 표에서 비교합니다.
같은 날 S&P500(SPY)을 샀을 때보다 얼마나 나았는지(초과 수익)도 함께 봅니다.
지금 S&P500 에 남아 있는 종목만 쓰므로 실제보다 성적이 좋게 나옵니다(그룹끼리 비교만 의미 있음).
회사 실적 조건은 과거 시점 자료가 없어 확인하지 못합니다.

실행:  python tools/backtest_pocket.py  [주가.pkl]
"""
from __future__ import annotations

import io
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from screener import CFG, download_prices, pocket_signals  # noqa: E402

SP500 = "https://raw.githubusercontent.com/datasets/s-and-p-500-companies/main/data/constituents.csv"
HOLD = 20


def trade(o, hi, lo, cl, pick, entry, stop) -> np.ndarray:
    """손절 / +20% / 20거래일 중 먼저 오는 것으로 판 수익률. 시가가 이미 손절선 아래면 사지 않음(NaN)."""
    live = entry > stop
    res, bought = np.full(len(pick), np.nan), live.copy()
    for k in range(1, HOLD + 1):
        i = pick + k
        hit = live & (lo[i] <= stop)
        fill = np.minimum(stop, np.where(k > 1, o[i], stop))   # 손절 아래로 갭이 나면 시가에 팔림
        res[hit] = (fill / entry - 1)[hit]
        live &= ~hit
        win = live & (hi[i] >= entry * 1.20)
        res[win] = 0.20
        live &= ~win
    res[live] = (cl[pick + HOLD] / entry - 1)[live]
    return np.where(bought, res, np.nan)


def one(job) -> pd.DataFrame:
    ticker, d = job
    d = d.dropna()
    if len(d) < 260:
        return pd.DataFrame()
    s = pocket_signals(d)
    c, h = d["Close"], d["High"]
    s["up"] = c > c.shift(1)
    # 비교용: 지금 앱의 60일 고점 돌파(거래량 1.4배 이상)
    pivot = h.shift(1).rolling(CFG["zg_pivot_days"]).max()
    s["breakout"] = ((c > pivot) & (c.shift(1) <= pivot) & ~s["skip_below"]
                     & (d["Volume"] >= 1.4 * s["vol50"]))
    s["ext10"] = c / s["sma10"] - 1
    s["vol_x"] = d["Volume"] / s["down_max"].replace(0, np.nan)
    s["rs"] = 0.4 * c.pct_change(63) + 0.2 * (c.pct_change(126) + c.pct_change(189) + c.pct_change(252))
    # 앱은 최근 5거래일 신호까지 보여 주므로, 신호 1~4일 뒤에도 유효한 날을 따로 표시
    low = d["Low"]
    near = np.minimum(*[(c / s[k] - 1).where(c > s[k], np.inf) for k in ("sma10", "sma50")])
    s["late"] = False
    for k in range(CFG["pp_recent"] - 1, 0, -1):          # 가까운 신호가 마지막에 덮어씀
        live = (s["ok"].shift(k, fill_value=False) & ~s["ok"] & ~s["skip_below"]
                & (low.rolling(k).min() >= d["Low"].shift(k) * 0.995) & (near <= CFG["pp_max_extend"]))
        s["late"] |= live
    s["ticker"] = ticker
    o, hi, lo, cl = (d[k].to_numpy(float) for k in ("Open", "High", "Low", "Close"))
    pick = np.where((s["liquid"] & (s["up"] | s["late"])).to_numpy())[0]
    pick = pick[(pick >= 252) & (pick + HOLD + 1 < len(d))]
    entry, cap = o[pick + 1], o[pick + 1] * (1 - CFG["max_risk"])
    x = s.iloc[pick].copy()
    x["ret20"] = cl[pick + HOLD] / entry - 1
    x["trade"] = trade(o, hi, lo, cl, pick, entry, cap)
    x["R"] = x["trade"] / CFG["max_risk"]
    low10 = low.rolling(10).min().to_numpy(float)
    x["stop_day"] = trade(o, hi, lo, cl, pick, entry, np.maximum(lo[pick] * 0.995, cap))
    x["stop_10d"] = trade(o, hi, lo, cl, pick, entry, np.maximum(low10[pick] * 0.995, cap))
    return x.rename_axis("date").reset_index()


def line(name: str, x: pd.DataFrame) -> dict:
    by_year = x.groupby(x["date"].dt.year)["over"].mean()
    return {"그룹": name, "건수": len(x), "20일 평균%": round(x["ret20"].mean() * 100, 2),
            "SPY 대비%p": round(x["over"].mean() * 100, 2),
            "SPY보다 나은 해": f"{(by_year > 0).sum()}/{len(by_year)}",
            "매매 승률%": round((x["trade"] > 0).mean() * 100, 1),
            "매매 평균%": round(x["trade"].mean() * 100, 2), "평균R": round(x["R"].mean(), 2)}


def main():
    if len(sys.argv) > 1:
        prices = pd.read_pickle(sys.argv[1])
    else:
        import requests
        t = pd.read_csv(io.StringIO(requests.get(SP500, timeout=30).text))["Symbol"]
        prices = download_prices([*t.str.replace(".", "-", regex=False), "SPY"], period="10y")
    spy = prices.pop("SPY")
    with Pool() as pool:
        ev = pd.concat(pool.map(one, prices.items(), chunksize=8), ignore_index=True)
    ev["over"] = ev["ret20"] - ev["date"].map(spy["Close"].shift(-HOLD) / spy["Open"].shift(-1) - 1)
    ev = ev.dropna(subset=["over"])
    # 같은 날 신호가 가능했던 종목끼리의 상대강도 순위
    ev["rs_rank"] = ev.groupby("date")["rs"].rank(pct=True) * 99
    good = ~ev[["skip_below", "skip_down", "skip_v", "skip_wedge"]].any(axis=1)
    vol, near = ev["volume"], ev["line"] > 0
    ok = ev["ok"]
    print(f"종목 {len(prices)}개, 포켓 피벗 {ok.sum()}건, {ev.date.min():%Y-%m-%d} ~ {ev.date.max():%Y-%m-%d}")
    groups = {
        "비교: 오른 날 전부": ev["up"],
        "비교: 60일 고점 돌파 1.4배": ev["breakout"],
        "거래량 조건만": vol,
        "거래량+위치(10·50일선)": vol & near,
        "포켓 피벗(제외 조건까지 전부)": ok,
        "같은 자리, 거래량 조건만 실패": ev["up"] & near & good & ~vol,
        "이미 10일선 위 5% 초과(추격)": vol & good & (ev["ext10"] > CFG["pp_max_extend"]),
        "제외: 50·200일선 아래": vol & near & ev["skip_below"],
        "제외: 5개월 전보다 낮음": vol & near & ev["skip_down"],
        "제외: V자": vol & ev["skip_v"],
        "제외: 거래량 없는 상승": vol & near & ev["skip_wedge"],
        "포켓 피벗 · 옵션 만기일 신호": ok & ev["expiry"],
        "포켓 피벗 · 만기일 아닌 신호": ok & ~ev["expiry"],
        "포켓 피벗 1~4일 뒤에도 유효": ev["late"],
        "포켓 피벗 · 10일선": ok & (ev["line"] == 10),
        "포켓 피벗 · 50일선": ok & (ev["line"] == 50),
        "포켓 피벗 · RS 70 이상": ok & (ev["rs_rank"] >= 70),
        "포켓 피벗 · RS 70 미만": ok & (ev["rs_rank"] < 70),
        "포켓 피벗 · 거래량 1.5배 이상": ok & (ev["vol_x"] >= 1.5),
        "포켓 피벗 · 거래량 1.2배 미만": ok & (ev["vol_x"] < 1.2),
    }
    print(pd.DataFrame([line(k, ev[m]) for k, m in groups.items() if m.any()]).to_string(index=False))
    stops = {"신호일 저가 아래, 최대 8%": "stop_day", "10일 저가 아래, 최대 8%": "stop_10d", "매수가 -8% (앱)": "trade"}
    rows = []
    for name, col in stops.items():
        r = ev.loc[ok, col].dropna()
        rows.append({"손절선": name, "건수": len(r), "승률%": round((r > 0).mean() * 100, 1),
                     "1회 평균%": round(r.mean() * 100, 2), "손실 평균%": round(r[r <= 0].mean() * 100, 1)})
    print("\n[포켓 피벗 손절선 비교]\n" + pd.DataFrame(rows).to_string(index=False))
    return ev


if __name__ == "__main__":
    main()
