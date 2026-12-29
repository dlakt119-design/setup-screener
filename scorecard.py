"""
history/ 에 쌓인 후보를 규칙대로 샀다면 어떻게 됐는지 S&P500 ETF(SPY)와 비교해
docs/score-data.json 으로 저장합니다. 매일 스캔이 끝난 뒤 자동으로 실행됩니다.

가정 (tools/backtest_*.py 와 같음)
  - 눌림목     : 다음 거래일에 진입가를 넘으면 매수, 못 넘으면 안 산 것으로 봄. 손절가·목표가는 기록 그대로
  - 돌파       : 다음 거래일 시가에 매수. 손절가는 기록 그대로, 목표 +20%. '추격 금지'·'실적 임박'은 뺌
  - 포켓 피벗  : 다음 거래일 시가에 매수. 손절 -8%, 카드에 적힌 매도 기준선(10일선·50일선)을 이탈하면 매도
  - 풀백       : 돌파 전이면 다음 거래일에 고점을 넘을 때, 막 돌파했으면 다음 거래일 시가에 매수. 손절 -8%, 목표 +20%
  - 예전 풀백  : 2026-12-28 까지 쓴 규칙(luks). 다음 거래일 시가에 매수. 손절가는 기록 그대로, 목표 +20%
  - 하루 안에 손절가와 목표가에 모두 닿으면 손절로 처리. 시가가 이미 넘어섰으면 시가로 체결
  - 이미 갖고 있는 종목이 같은 목록에 또 나오면 새로 사지 않음
  - SPY 는 산 날 시가부터 판 날 종가까지. 둘 다 배당 포함, 수수료·세금 제외
'돌파 대기'는 관찰 목록이라 넣지 않습니다. history/ 는 읽기만 합니다.
같은 주가로 '내 채택'과 'Claude 채택'의 성적 자료도 만듭니다(picks.py).

실행:  python scorecard.py
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

import picks
import screener as S

OUT = S.OUT_DIR / "score-data.json"
LISTS = {"items": "pullback", "breakouts": "breakout", "pockets": "pocket", "luks": "luk", "patterns": "pat"}
# 둘 다 채우기 전에는 좋다·나쁘다를 말하지 않음. 채운 뒤에도 차이가 우연의 범위 안이면 판단을 미룸
MIN_CLOSED, MIN_WEEKS = 100, 12
STALE_DAYS = 10                 # 주가가 이 거래일 수 넘게 끊기면(상장폐지·인수) 마지막 종가에 정리한 것으로 봄


def load_history() -> list[dict]:
    out = []
    for f in sorted(S.HIST_DIR.glob("*.json")):
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
            pd.Timestamp(d["as_of"]), pd.Timestamp(d["generated_at"])
            out.append(d)
        except (OSError, ValueError, KeyError) as e:
            print(f"[warn] {f.name} 건너뜀:", e)
    return out


def get_prices(tickers: list[str], first_day: pd.Timestamp) -> dict[str, pd.DataFrame]:
    """첫 기록보다 넉넉히 앞선 날부터(50일선 계산용). 한 번에 못 받은 종목은 한 번 더 시도."""
    period = "2y" if (pd.Timestamp.now() - first_day).days < 600 else "5y"
    px = S.download_prices(tickers, period=period, min_len=2)
    missing = [t for t in tickers if t not in px]
    if missing:                                              # 2개 이상이어야 표 모양이 같음
        px.update(S.download_prices([*missing, "SPY"], period=period, min_len=2))
    return px


def simulate(kind: str, r: dict, d: pd.DataFrame, as_of: pd.Timestamp) -> dict | None:
    """후보 하나를 규칙대로 사고판 결과. 기준일 주가가 없으면 None."""
    if as_of not in d.index:
        return None
    i = d.index.get_loc(as_of) + 1                           # 사는 날
    if i >= len(d):
        return {"status": "wait"}
    o, h, l, c = (d[k].to_numpy(float) for k in ("Open", "High", "Low", "Close"))
    # 기록한 뒤 분할·배당이 있으면 Yahoo의 옛 주가가 바뀌므로 기록한 가격도 같은 비율로 맞춤
    k = c[i - 1] / r["price"]
    if abs(k - 1) < 0.001:                                   # 소수점 반올림 차이
        k = 1.0

    if kind == "pullback":
        entry, stop, target = r["entry"] * k, r["stop"] * k, r["target"] * k
        if h[i] < entry:
            return {"status": "skip", "buy_i": i}
        buy = max(o[i], entry)
    elif kind == "pat" and not r["broken"]:
        if h[i] < r["entry"] * k:
            return {"status": "skip", "buy_i": i}
        buy = max(o[i], r["entry"] * k)
        stop, target = buy * (1 - S.CFG["max_risk"]), buy * (1 + S.CFG["zg_target"])
    else:
        buy = o[i]
        if kind in ("breakout", "luk", "pat"):
            stop = max(r["stop"] * k, buy * (1 - S.CFG["max_risk"]))
            target = buy * (1 + S.CFG["zg_target"])
        else:
            stop, target = buy * (1 - S.CFG["max_risk"]), np.inf
        if buy <= stop:                                      # 시가가 이미 손절가 아래면 사지 않음
            return {"status": "skip", "buy_i": i}
    line = d["Close"].rolling(r["sell_line"]).mean().to_numpy() if kind == "pocket" else None

    status, sell, j = "open", c[-1], len(c) - 1
    for n in range(i, len(c)):
        op = buy if n == i else o[n]
        if l[n] <= stop:
            status, sell, j = "stop", min(op, stop), n
            break
        if h[n] >= target:
            status, sell, j = "target", max(op, target), n
            break
        # 매도선 이탈: 전날 종가가 선 아래이고, 오늘 전날 저가보다 더 내려감
        if line is not None and n > i and c[n - 1] < line[n - 1] and l[n] < l[n - 1]:
            status, sell, j = "line", min(op, l[n - 1]), n
            break
    return {"status": status, "buy_i": i, "end_i": j, "buy": buy, "sell": sell, "stop": stop,
            "ret": (sell / buy - 1) * 100}


def outcome(kind: str, r: dict, d: pd.DataFrame | None, as_of: str, spy: pd.DataFrame) -> dict | None:
    """후보 하나의 결과를 날짜·가격·수익률과 같은 기간 SPY까지 정리. 주가가 없으면 None."""
    res = simulate(kind, r, d, pd.Timestamp(as_of)) if d is not None else None
    if res is None or "buy_i" not in res:
        return res
    b = d.index[res["buy_i"]]
    if "end_i" not in res:                                   # 사지 않음
        return {"status": res["status"], "in": f"{b:%Y-%m-%d}"}
    e = d.index[res["end_i"]]
    s = spy.loc[b:e]
    return {"status": "gone" if res["status"] == "open" and (spy.index > e).sum() > STALE_DAYS else res["status"],
            "in": f"{b:%Y-%m-%d}", "out": f"{e:%Y-%m-%d}",
            "buy": round(res["buy"], 2), "sell": round(res["sell"], 2),
            "stop": round(res["stop"], 2), "ret": round(res["ret"], 2),
            "spy": round((s["Close"].iloc[-1] / s["Open"].iloc[0] - 1) * 100, 2)}


def make_trades(hist: list[dict], px: dict, old: dict) -> tuple[list[dict], dict]:
    """모든 후보의 매매 목록과, 사지 않은 후보 수."""
    spy = px["SPY"]
    last = spy.index[-1]
    trades, counts = [], {"skip": 0, "wait": 0, "missing": 0}
    held: dict[tuple, str] = {}                              # (목록, 종목) → 파는 날. 갖고 있으면 "9999"
    for h in hist:
        as_of = pd.Timestamp(h["as_of"])
        later = spy.index[spy.index > as_of]
        # 다음 장이 열린 뒤에 만든 기록이면 실제로는 그 가격에 살 수 없었으므로 뺌
        if len(later) and pd.Timestamp(h["generated_at"]) >= (
                later[0].tz_localize("America/New_York") + pd.Timedelta(hours=9, minutes=30)):
            print(f"[warn] {h['as_of']} 기록은 다음 장이 열린 뒤에 만들어져 뺍니다.")
            continue
        for key, kind in LISTS.items():
            for r in h.get(key) or []:
                t = r["ticker"]
                if r.get("chase") or r.get("earnings_soon"):
                    continue
                if held.get((kind, t), "") > h["as_of"]:     # 그날 장 마감 때 아직 갖고 있었음
                    continue
                res = outcome(kind, r, px.get(t), h["as_of"], spy)
                if res is None:                              # 상장폐지 등으로 주가가 사라지면 저장해 둔 결과를 유지
                    tr = old.get((kind, t, h["as_of"]))
                    if tr is None:
                        counts["missing"] += 1
                        continue
                elif res["status"] in counts:
                    counts[res["status"]] += 1
                    continue
                else:
                    tr = {"kind": kind, "t": t, "name": r.get("name", ""), "as_of": h["as_of"], **res}
                if tr["status"] == "open" and (spy.index > pd.Timestamp(tr["out"])).sum() > STALE_DAYS:
                    tr = {**tr, "status": "gone"}
                trades.append(tr)
                held[(kind, t)] = "9999" if tr["status"] == "open" else tr["out"]
    print(f"성적 계산: 산 후보 {len(trades)}개, {counts}, 마지막 주가 {last:%Y-%m-%d}")
    return trades, counts


def summarize(tr: list[dict]) -> dict:
    """평균은 아직 갖고 있는 것도 마지막 종가로 넣어 계산. 끝난 것만 보면 빨리 끝나는 손절이 먼저 쌓여 실제보다 나빠 보임."""
    if not tr:
        return {"n": 0, "closed": 0}
    x = pd.DataFrame(tr)
    n = {k: int((x["status"] == k).sum()) for k in ("target", "stop", "line", "gone", "open")}
    return {"n": len(x), "closed": len(x) - n["open"], **n,
            "win_pct": round(float((x["ret"] > 0).mean()) * 100),
            "ret": round(float(x["ret"].mean()), 2), "spy": round(float(x["spy"].mean()), 2),
            "diff": round(float((x["ret"] - x["spy"]).mean()), 2)}


def judge(tr: list[dict]) -> dict:
    """S&P500과의 차이가 우연의 범위를 벗어났는지. 같은 주에 산 종목은 함께 움직이므로 주 단위로 묶어 다시 뽑음."""
    closed = sum(t["status"] != "open" for t in tr)
    weeks: dict[str, list[float]] = {}
    for t in tr:
        weeks.setdefault(f"{pd.Timestamp(t['in']).to_period('W')}", []).append(t["ret"] - t["spy"])
    out = {"closed": closed, "need_closed": MIN_CLOSED, "weeks": len(weeks), "need_weeks": MIN_WEEKS,
           "verdict": "early", "low": None, "high": None}
    if closed < MIN_CLOSED or len(weeks) < MIN_WEEKS:
        return out
    tot = np.array([sum(v) for v in weeks.values()])
    num = np.array([len(v) for v in weeks.values()])
    pick = np.random.default_rng(0).integers(0, len(tot), (5000, len(tot)))
    low, high = np.percentile(tot[pick].sum(axis=1) / num[pick].sum(axis=1), [2.5, 97.5])
    out.update(low=round(float(low), 2), high=round(float(high), 2),
               verdict="better" if low > 0 else "worse" if high < 0 else "unclear")
    return out


def run():
    hist = load_history()
    if not hist:
        print("history/ 에 기록이 없어 성적을 계산하지 않습니다.")
        return
    try:
        old = {(t["kind"], t["t"], t["as_of"]): t
               for t in json.loads(OUT.read_text(encoding="utf-8"))["trades"]}
    except (OSError, ValueError, KeyError):
        old = {}
    scan = json.loads((S.OUT_DIR / "data.json").read_text(encoding="utf-8"))     # 지금 앱에 나오는 목록
    old_rows = picks.load_rows()
    specs = picks.candidates([*hist, scan], old_rows)
    tickers = sorted({r["ticker"] for h in hist for k in LISTS for r in h.get(k) or []} | {t for _, t, _ in specs})
    px = get_prices([*tickers, "SPY"], pd.Timestamp(hist[0]["as_of"]))
    got = sum(t in px for t in tickers)
    if "SPY" not in px or got < len(tickers) * S.CFG["min_coverage"]:
        raise SystemExit(f"주가를 {len(tickers)}종목 중 {got}개만 받아 성적표를 갱신하지 않습니다.")

    trades, counts = make_trades(hist, px, old)
    trades.sort(key=lambda t: (t["out"], t["in"], t["t"]), reverse=True)
    payload = {
        "as_of": f"{px['SPY'].index[-1]:%Y-%m-%d}",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "since": hist[0]["as_of"], "scans": len(hist),
        "judge": judge(trades), "all": summarize(trades),
        "lists": {k: summarize([t for t in trades if t["kind"] == k]) for k in LISTS.values()},
        **counts,
    }
    head = json.dumps(S.json_safe(payload), ensure_ascii=False, allow_nan=False)[:-1]
    rows = ",\n".join(json.dumps(S.json_safe(t), ensure_ascii=False, allow_nan=False) for t in trades)
    OUT.write_text(f'{head},\n"trades": [\n{rows}\n]}}\n', encoding="utf-8")   # 한 줄에 매매 하나
    picks.update(specs, old_rows, scan, lambda kind, r, day: outcome(kind, r, px.get(r["t"]), day, px["SPY"]),
                 payload["as_of"])
    a = payload["all"]
    print(f"완료: 끝난 매매 {a['closed']}건, 판단 {payload['judge']['verdict']}")


if __name__ == "__main__":
    run()
