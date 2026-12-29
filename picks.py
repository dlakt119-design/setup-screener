"""
'내 채택'과 'Claude 채택'의 모의 성적에 쓸 자료를 만듭니다. scorecard.py 가 스캔 뒤에 함께 실행합니다.

  docs/claude-data.json  Claude가 날마다 고른 종목. 한 번 적은 날은 고치지도 지우지도 않습니다.
  docs/pick-data.json    앱에 나온 눌림목·포켓 피벗·풀백 후보 하나하나를 규칙대로 샀을 때의 결과.
                         내 채택은 폰에만 저장되므로, 앱이 이 표에서 내가 고른 줄을 찾아 성적을 냅니다.

Claude가 고르는 규칙 (RULE 1) - 사람이 고르거나 결과를 보고 고치지 않고 아래 순서로만 정함
  1. S&P500 종목만. 실적 발표일을 모르거나, 2B 경고가 있거나, 옵션 만기일 신호면 뺌
  2. 하루에 눌림목 1개, 포켓 피벗 1개까지. 상대강도(RS)가 가장 높은 것
  3. 이미 갖고 있는 종목과, 이미 2개를 가진 업종은 건너뜀. 남는 후보가 없으면 그날은 쉼
다음 미국 장이 열리기 전에만 적습니다. 늦었으면 그날은 고르지 않습니다.
성과 확인: tools/backtest_claude.py. 어떤 순서로 골라도 뚜렷한 차이가 없어 포켓 피벗 목록과 같은 RS 순으로 고정했고, S&P500보다 낫다는 근거는 없음
규칙을 바꾸면 RULE 숫자를 올리고, 이전 기록은 그대로 둡니다.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

import pandas as pd

import screener as S

ROWS = S.OUT_DIR / "pick-data.json"
CLAUDE = S.OUT_DIR / "claude-data.json"
RULE, SEC_MAX = 1, 2
LISTS = {"items": "pullback", "pockets": "pocket", "luks": "luk", "patterns": "pat"}      # 앱에 채택 버튼이 있는 목록
PICK_FROM = {"items": "pullback", "pockets": "pocket"}                 # 그중 Claude가 고르는 목록
SPEC = ["kind", "t", "as_of", "price", "entry", "stop", "target", "sell_line", "broken"]
RESULT = ["status", "in", "out", "buy", "sell", "ret", "spy"]
HOLDING = ("wait", "open")


def candidates(scans: list[dict], old: list[dict]) -> dict[tuple, dict]:
    """채택할 수 있었던 후보. 화면에만 나오고 history/ 에 없는 후보도 있어 이전 파일의 줄을 이어서 씀."""
    out = {(r["kind"], r["t"], r["as_of"]): {k: r.get(k) for k in SPEC} for r in old}
    for s in scans:
        for key, kind in LISTS.items():
            for r in s.get(key) or []:
                out.setdefault((kind, r["ticker"], s["as_of"]), {
                    "kind": kind, "t": r["ticker"], "as_of": s["as_of"],
                    **{k: r.get(k) for k in SPEC[3:]}})
    return out


def load_rows() -> list[dict]:
    if not ROWS.exists():
        return []
    d = json.loads(ROWS.read_text(encoding="utf-8"))
    return [dict(zip(d["cols"], r)) for r in d["rows"]]


def load_days() -> list[dict]:
    """못 읽으면 멈춤. 빈 기록으로 보고 새로 쓰면 지난 선택이 지워짐."""
    return json.loads(CLAUDE.read_text(encoding="utf-8"))["days"] if CLAUDE.exists() else []


def next_open(as_of: str) -> pd.Timestamp:
    """as_of 다음 거래일의 뉴욕 장 시작 시각."""
    d = pd.Timestamp(as_of)
    off = S.NYSEHolidays().holidays(d, d + pd.Timedelta(days=15))
    day = next(x for x in pd.bdate_range(d + pd.Timedelta(days=1), periods=10) if x not in off)
    return day.tz_localize("America/New_York") + pd.Timedelta(hours=9, minutes=30)


def choose(scan: dict, days: list[dict], rows: dict[tuple, dict]) -> list[dict]:
    """오늘 목록에서 규칙대로 고른 종목."""
    held = [p for d in days for p in d["picks"]
            if rows.get((p["kind"], p["t"], d["as_of"]), {}).get("status") in HOLDING]
    failed = {f["ticker"] for f in scan.get("fails") or []}
    out = []
    for key, kind in PICK_FROM.items():
        pool = [r for r in scan.get(key) or []
                if "S&P500" in str(r.get("index")) and r.get("earnings")
                and r["ticker"] not in failed and not r.get("expiry")]
        for r in sorted(pool, key=lambda r: (-r["rs_rank"], r["ticker"])):
            now = held + out                                 # S&P500 종목의 업종 이름은 한 목록에서 와서 그대로 비교
            if any(p["t"] == r["ticker"] for p in now) or sum(p["sector"] == r["sector"] for p in now) >= SEC_MAX:
                continue
            out.append({"kind": kind, "t": r["ticker"], "name": r["name"], "sector": r["sector"],
                        "rs": r["rs_rank"], "pool": len(pool),
                        **{k: r.get(k) for k in ("price", "entry", "stop", "target", "sell_line")}})
            break
    return out


def update_days(scan: dict, days: list[dict], rows: dict[tuple, dict], now: pd.Timestamp) -> list[dict]:
    if any(d["as_of"] >= scan["as_of"] for d in days):
        print(f"Claude 채택: {scan['as_of']} 은 이미 적었습니다.")
        return days
    if now >= next_open(scan["as_of"]):
        print(f"Claude 채택: {scan['as_of']} 다음 장이 이미 열려 고르지 않습니다.")
        return days
    picks = choose(scan, days, rows)
    print(f"Claude 채택 {scan['as_of']}: {', '.join(p['t'] for p in picks) or '없음'}")
    return [*days, {"as_of": scan["as_of"], "at": now.isoformat(timespec="seconds"), "rule": RULE, "picks": picks}]


def _dump(path, head: dict, key: str, items: list) -> None:
    line = lambda x: json.dumps(S.json_safe(x), ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    body = ",\n".join(line(x) for x in items)                # 한 줄에 하나씩이라 바뀐 곳을 GitHub에서 보기 쉬움
    path.write_text(f'{line(head)[:-1]},"{key}":[\n{body}\n]}}\n', encoding="utf-8")


def update(specs: dict[tuple, dict], old: list[dict], scan: dict, outcome, as_of: str) -> None:
    """outcome(kind, 후보, 기준일) → 결과 dict, 주가가 없으면 None."""
    before = {(r["kind"], r["t"], r["as_of"]): r for r in old}
    rows = {}
    for key, c in specs.items():
        res = outcome(c["kind"], c, c["as_of"])
        if res is None:                                      # 주가가 사라진 종목은 마지막으로 계산한 결과를 유지
            res = before.get(key) or {"status": "missing"}
        rows[key] = {**c, **{k: res.get(k) for k in RESULT}}
    now = pd.Timestamp(datetime.now(timezone.utc))
    days = update_days(scan, load_days(), rows, now)
    _dump(CLAUDE, {"rule": RULE}, "days", days)
    cols = SPEC + RESULT
    _dump(ROWS, {"as_of": as_of, "generated_at": now.isoformat(timespec="seconds"), "cols": cols}, "rows",
          [[r[k] for k in cols] for r in sorted(rows.values(), key=lambda r: (r["as_of"], r["kind"], r["t"]))])
    print(f"채택 성적 자료 {len(rows)}줄")
