"""
매일 장 마감 후 S&P500 / 나스닥100 / 러셀2000 종목을 스캔해
'추세 눌림목' 셋업 후보를 docs/data.json 으로 저장하는 스크리너.

규칙 출처(공개 방법론을 규칙화):
  - 추세 템플릿 / 거래량·변동성 수축: Mark Minervini (Trend Template, VCP)
  - 돌파 거래량, 7~8% 손절 상한, 실적 직전 회피: William O'Neil (CAN SLIM)
  - 10/21 EMA 눌림목, 전일 고가 돌파 진입: Qullamaggie, Linda Raschke
  - 거래량 3배 돌파, 돌파가 +5% 추격 금지, 15~20% 일부 매도: Dan Zanger
  - 돌파 단계(베이스 카운트, 표시만): William O'Neil / IBD
  - 포켓 피벗(돌파 전 매수세 포착): Chris Kacher & Gil Morales
  - 풀백(지지선을 찍고 바로 반등한 날): Martin Luk, 앵커드 VWAP 는 Brian Shannon
  - 2B 가짜 돌파 경고(돌파 뒤 며칠 안에 다시 아래로 마감): Victor Sperandeo
투자 권유가 아니라 '규칙에 맞는 후보'를 뽑는 도구입니다.
"""
from __future__ import annotations

import io
import json
import math
import re
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.tseries.holiday import (AbstractHolidayCalendar, GoodFriday, Holiday, USLaborDay,
                                    USMartinLutherKingJr, USMemorialDay, USPresidentsDay,
                                    USThanksgivingDay, nearest_workday, sunday_to_monday)

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "docs"
HIST_DIR = ROOT / "history"
TICKER_DIR = ROOT / "tickers"

# ───────────────────────── 설정값 (여기만 바꿔도 됩니다) ─────────────────────────
CFG = {
    # 유동성
    "min_price": 10.0,
    "min_dollar_vol": 20_000_000,     # 50일 평균 거래대금
    # 눌림목
    "pullback_days_min": 3,
    "pullback_days_max": 10,
    "pullback_max_depth": 0.15,       # 고점 대비 최대 15%
    "prior_runup_min": 0.15,          # 고점 직전 30일 상승폭 15% 이상
    # 거래량 수축
    "dryup_ratio": 0.60,              # 눌림 구간 거래량 / 50일 평균
    # 가격 규칙
    "max_risk": 0.08,                 # 진입~손절 최대 8%
    "min_r": 2.5,                     # 최소 손익비
    "target_mode": "measured",        # "measured"(구조적 목표) 또는 "fixed"
    "fixed_r": 3.0,
    # 눌림목 카드의 손절가·목표가. 후보 고르기(위 네 줄)는 눌림 저점 기준 그대로. 근거: tools/backtest_pullback_stop.py
    "pb_exit": "wide",                # "wide": 진입가 -max_risk / +max_risk×min_r (-8% / +20%), "low": 눌림 저점 아래 / 측정 이동
    # 실적
    "earnings_block_days": 10,        # 실적 발표까지 이 거래일 수 이내면 제외 (휴장일은 빼고 셈)
    # 데이터 점검
    "min_coverage": 0.70,             # 주가를 받은 종목이 이 비율보다 적으면 저장하지 않고 중단
    # 기타
    "min_rs_rank": 70,
    "min_score": 50,
    "max_results": 30,
    # 잰거 돌파 (기존 규칙과 별도로 '잰거 돌파'·'돌파 대기' 목록을 만듦)
    "zg_pivot_days": 60,              # 돌파 기준 고점: 직전 60거래일(약 3개월) 최고가
    "zg_pivot_min_age": 5,            # 그 고점이 최소 5거래일 전에 만들어졌을 것
    "zg_vol_mult": 3.0,               # 돌파일 거래량 ≥ 50일 평균 × 3
    "zg_max_extend": 0.05,            # 돌파가보다 5% 넘게 오르면 추격 금지
    "zg_watch_within": 0.05,          # 돌파가 아래 5% 이내면 '돌파 대기'
    "zg_take_profit": [0.15, 0.20],   # 일부 매도 구간
    "zg_target": 0.20,                # 손익비 계산용 목표(+20%)
    "zg_max_watch": 30,
    # 스퍼랜디 2B (가짜 돌파 경고): 돌파 뒤 며칠 안에 종가가 돌파가 아래로 돌아오면 경고
    "fb_days": 5,                     # 돌파 뒤 5거래일 안
    # 하루 급등 뒤 가격이 묶인 종목(인수 발표가 흔한 이유) 제외. 근거: tools/backtest_pinned.py
    "pin_lookback": 126,              # 최근 126거래일(약 6개월)에서
    "pin_jump": 0.12,                 # 하루 12% 이상 오른 날을 찾고
    "pin_min_days": 10,               # 그 뒤 10거래일 이상 동안
    "pin_range": 0.04,                # 종가 최고~최저 차이가 4% 이하면 '묶임'
    # 돌파 단계(베이스 카운트). 표시만 하고 선정·점수에는 쓰지 않음. 근거: tools/backtest_stage.py
    "bc_min_days": 25,                # 25거래일(5주) 이상 고점을 못 넘고 쉬어야 '베이스'
    "bc_step": 0.20,                  # 직전 돌파가보다 20% 이상 올라서 만든 베이스만 다음 단계
    "bc_max_days": 252,               # 1년 넘게 쉬면 처음부터 다시 셈
    "bc_max_depth": 0.50,             # 고점에서 50% 넘게 빠지면 그 고점은 베이스로 보지 않음
    "bc_history": "5y",               # 단계를 셀 때 보는 기간
    # 포켓 피벗 (기존 규칙과 별도로 '포켓 피벗' 목록을 만듦). 근거: tools/backtest_pocket.py
    "pp_vol_days": 10,                # 최근 10거래일 중 하락한 날들의 거래량을 모두 넘어야 함
    "pp_near": 0.02,                  # 그날 저가가 10일선·50일선의 2% 안까지 내려왔거나 그 아래였고
    "pp_max_extend": 0.05,            # 종가는 그 이동평균선 위 5% 이내 (더 높으면 추격 금지)
    "pp_down_days": 105,              # 105거래일(약 5개월) 전보다 낮으면 '오래 하락' 제외
    "pp_v_drop": 0.12,                # 최근 급락 12% 이상 뒤
    "pp_v_bounce": 0.08,              # 5거래일 안에 저점에서 8% 이상 튀면 'V자' 제외
    "pp_wedge_up": 7,                 # 직전 10일 중 7일 이상 올랐는데
    "pp_wedge_vol": 0.85,             # 거래량은 50일 평균의 85% 미만이면 '거래량 없는 상승' 제외
    "pp_recent": 5,                   # 최근 5거래일 안에 나온 신호까지 보여 줌
    "pp_hold_days": 35,               # 10일선을 7주(35거래일) 이상 지켰으면 10일선, 아니면 50일선이 매도 기준
    "pp_max_results": 10,
    "pp_check": 60,                   # 회사 실적을 확인할 최대 종목 수
    "pp_min_roe": 0.17,               # 높은 자기자본이익률 기준(오닐 17%)
    "pp_min_margin": 0.05,            # 건전한 이익률 기준(순이익률 5%)
    # 마틴 록 풀백 (기존 눌림목과 별도로 '풀백' 목록을 만듦). 근거: tools/backtest_luk.py
    "lk_min_adr": 0.05,               # 하루 평균 변동폭(ADR, 20일) 5% 이상인 빠른 종목
    "lk_swing": 10,                   # 앞뒤 10거래일보다 높은(낮은) 날을 스윙 고점(저점)으로 봄
    "lk_touch": 0.005,                # 저가가 지지선 위 0.5% 안까지 내려오면 '찍은' 것
    "lk_undercut": 0.04,              # 지지선을 장중에 깨도 4%까지는 인정 (2026-03-10 델은 9일선을 3.2% 깼다가 회복)
    "lk_chop_cross": 4,               # 나스닥100이 최근 20거래일 동안 21 EMA를 4번 이상 오갔으면 횡보장 안내(거르지는 않음)
    "lk_close_pos": 0.5,              # 종가가 그날 고가~저가의 위쪽 절반(바로 반등)
    "lk_clean_days": 10,              # 최근 10거래일 동안 종가가 21 EMA 아래로 내려간 적 없음
    "lk_max_risk": 0.05,              # 종가에서 그날 저가 아래까지 최대 5%
    "lk_recent": 3,                   # 최근 3거래일 안에 나온 신호까지 보여 줌
    "lk_max_results": 10,
    # 풀백 카드의 차트 패턴(컵앤핸들·둥근 바닥). 표시만 하고 선정·순서에는 쓰지 않음. 근거: tools/backtest_luk.py
    "cp_width": [35, 325],            # 왼쪽 고점에서 오른쪽 끝까지 35~325거래일(7~65주)
    "cp_depth": [0.12, 0.50],         # 바닥의 깊이 12~50%
    "cp_rim": 0.05,                   # 오른쪽 끝이 왼쪽 고점의 5% 안까지 올라와야 함
    "cp_round": 0.50,                 # 아래쪽 40% 높이에 머문 날이 절반 이상(V자는 약 40%, U자는 약 63%)
    "cp_fit": 0.60,                   # 종가가 U자 곡선과 맞는 정도(R²)
    "cp_handle": [5, 0.15],           # 손잡이는 5거래일 이상, 깊이 15% 이하
    "cp_prior": 0.30,                 # 컵앤핸들은 컵 전에 30% 이상 오른 적이 있어야 함
    "cp_recent": 40,                  # 고점을 넘은 지 40거래일이 지나면 표시하지 않음
    "lk_min_growth": 10,              # 성장주 기준: 최근 분기 매출이 1년 전보다 10% 이상 증가
}
# ─────────────────────────────────────────────────────────────────────────────

UA = {
    "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                   "(KHTML, like Gecko) Chrome/126.0 Safari/537.36"),
    "Accept": "text/html,text/csv,application/xhtml+xml,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}
SOURCES: dict[str, str] = {}      # 목록별 결과 기록 (data.json 에 저장)


# ============================== 0. 미국 장 달력 ==============================
class NYSEHolidays(AbstractHolidayCalendar):
    """뉴욕증권거래소 정기 휴장일. 국가 애도일 같은 임시 휴장은 들어 있지 않습니다."""
    rules = [
        Holiday("새해", month=1, day=1, observance=sunday_to_monday),   # 토요일이면 대체 휴장 없음
        USMartinLutherKingJr, USPresidentsDay, GoodFriday, USMemorialDay,
        Holiday("준틴스", month=6, day=19, start_date="2022-01-01", observance=nearest_workday),
        Holiday("독립기념일", month=7, day=4, observance=nearest_workday),
        USLaborDay, USThanksgivingDay,
        Holiday("성탄절", month=12, day=25, observance=nearest_workday),
    ]


def trading_days_until(day, today) -> int:
    """today 다음 날부터 day 까지의 거래일 수. 오늘이면 0."""
    hol = NYSEHolidays().holidays(pd.Timestamp(today), pd.Timestamp(day))
    return int(np.busday_count(np.datetime64(today, "D") + 1, np.datetime64(day, "D") + 1,
                               holidays=hol.values.astype("datetime64[D]")))


def is_half_day(day) -> bool:
    """오후 1시에 일찍 끝나는 날: 추수감사절 다음 날, 독립기념일 전날(7/3), 성탄절 전날(12/24)."""
    d = pd.Timestamp(day)
    if d.month == 11:
        return d.weekday() == 4 and 23 <= d.day <= 29         # 넷째 목요일의 다음 날
    return (d.month, d.day) in ((7, 3), (12, 24)) and d.weekday() <= 3


def last_closed_day() -> pd.Timestamp:
    """이미 마감한 날짜 중 가장 늦은 날(뉴욕 시간). 장중에 실행하면 어제가 됩니다."""
    now = pd.Timestamp.now(tz="America/New_York").tz_localize(None)
    close = pd.Timedelta(hours=13 if is_half_day(now) else 16, minutes=15)
    today = now.normalize()
    return today if now >= today + close else today - pd.Timedelta(days=1)


# ============================== 1. 종목 리스트 ==============================
def _get(url: str) -> str:
    import requests
    r = requests.get(url, headers=UA, timeout=40)
    r.raise_for_status()
    return r.text


def _read_html(url: str) -> list[pd.DataFrame]:
    return pd.read_html(io.StringIO(_get(url)))


def _pick(cols: dict, *names):
    """소문자 컬럼명 사전에서 후보 이름 중 처음 맞는 원래 컬럼명."""
    for n in names:
        for low, orig in cols.items():
            if low == n or low.startswith(n):
                return orig
    return None


def _wiki_table(url: str, min_rows: int, max_rows: int = 10_000) -> pd.DataFrame | None:
    """티커 컬럼(Ticker/Symbol)이 있고 행이 충분한 첫 표."""
    for t in _read_html(url):
        if isinstance(t.columns, pd.MultiIndex):
            t.columns = [c[-1] for c in t.columns]
        cols = {str(c).strip().lower(): c for c in t.columns}
        tk = _pick(cols, "ticker", "symbol")
        nm = _pick(cols, "company", "security", "name")
        if tk is not None and nm is not None and min_rows <= len(t) <= max_rows:
            sec = _pick(cols, "gics sector", "icb industry", "sector", "industry")
            return pd.DataFrame({"ticker": t[tk], "name": t[nm],
                                 "sector": t[sec] if sec is not None else ""})
    return None


def _ishares_r2000() -> pd.DataFrame | None:
    urls = [
        "https://www.ishares.com/us/products/239710/ishares-russell-2000-etf/"
        "1467271812596.ajax?fileType=csv&fileName=IWM_holdings&dataType=fund",
        "https://www.ishares.com/us/products/239710/fund/"
        "1467271812596.ajax?fileType=csv&fileName=IWM_holdings&dataType=fund",
    ]
    last = None
    for url in urls:
        try:
            txt = _get(url).lstrip("\ufeff")
            start = txt.find("Ticker,")
            if start < 0:
                last = f"CSV 형식 아님(앞부분: {txt[:80]!r})"
                continue
            t = pd.read_csv(io.StringIO(txt[start:]), on_bad_lines="skip")
            if "Asset Class" in t.columns:
                t = t[t["Asset Class"].astype(str).str.strip() == "Equity"]
            t = t.dropna(subset=["Ticker"])
            if len(t) > 1000:
                return pd.DataFrame({
                    "ticker": t["Ticker"],
                    "name": t["Name"].astype(str).str.title(),
                    "sector": t.get("Sector", "")})
            last = f"행 수 부족 {len(t)}"
        except Exception as e:
            last = repr(e)[:200]
    raise RuntimeError(last)


NASDAQ_HDR = {
    "User-Agent": UA["User-Agent"],
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.9",
    "Origin": "https://www.nasdaq.com",
    "Referer": "https://www.nasdaq.com/",
}


def _nasdaq_json(url: str) -> dict:
    import requests
    r = requests.get(url, headers=NASDAQ_HDR, timeout=20)
    r.raise_for_status()
    return r.json()


def _ndx() -> pd.DataFrame | None:
    errs = []
    # 구성 종목 표는 2026년에 별도 문서로 옮겨짐. 다시 합쳐질 때를 대비해 원래 문서도 확인
    for page in ("List_of_NASDAQ-100_companies", "Nasdaq-100"):
        try:
            df = _wiki_table("https://en.wikipedia.org/wiki/" + page, 90, 110)
            if df is not None:
                return df
            errs.append(f"위키 {page} 표 없음")
        except Exception as e:
            errs.append(f"위키 {page} " + repr(e)[:150])
    # 예비: Nasdaq 공식 구성종목 목록
    try:
        rows = _nasdaq_json(
            "https://api.nasdaq.com/api/quote/list-type/nasdaq100")["data"]["data"]["rows"]
        df = pd.DataFrame(rows)
        if len(df) >= 90:
            return pd.DataFrame({"ticker": df["symbol"], "name": df["companyName"],
                                 "sector": df.get("sector", "")})
        errs.append(f"nasdaq 행 수 {len(df)}")
    except Exception as e:
        errs.append("nasdaq " + repr(e)[:150])
    raise RuntimeError(" / ".join(errs))


BAD_NAME = r"(?i)\b(?:warrants?|rights?|units?|preferred|depositary|notes?|debentures?|trust|fund|etf|etn)\b"


def _all_us_common() -> pd.DataFrame:
    """Nasdaq Trader 공식 상장 목록: 나스닥·NYSE·NYSE American 보통주 전체."""
    base = "https://www.nasdaqtrader.com/dynamic/SymDir/"
    a = pd.read_csv(io.StringIO(_get(base + "nasdaqlisted.txt")), sep="|", dtype=str)
    a = a[(a["ETF"] == "N") & (a["Test Issue"] == "N")]
    a = a.rename(columns={"Symbol": "sym", "Security Name": "nm"})
    b = pd.read_csv(io.StringIO(_get(base + "otherlisted.txt")), sep="|", dtype=str)
    b = b[(b["ETF"] == "N") & (b["Test Issue"] == "N") & b["Exchange"].isin(["N", "A"])]
    b = b.rename(columns={"ACT Symbol": "sym", "Security Name": "nm"})
    df = pd.concat([a[["sym", "nm"]], b[["sym", "nm"]]]).dropna()
    df = df[df["sym"].str.match(r"^[A-Z]{1,5}$")]
    df = df[~df["nm"].str.contains(BAD_NAME, regex=True)]
    df["nm"] = df["nm"].str.replace(r"\s*-?\s*(Class [A-Z] )?Common Stock.*$", "", regex=True)
    if len(df) < 2000:
        raise RuntimeError(f"상장 목록 행 수 부족 {len(df)}")
    return pd.DataFrame({"ticker": df["sym"], "name": df["nm"], "sector": ""})


def _r2000() -> pd.DataFrame:
    try:
        return _ishares_r2000()
    except Exception as e:
        first = str(e)[:80]
    df = _all_us_common()
    df.attrs["label"] = "US상장"
    SOURCES["R2000_note"] = (f"iShares 실패({first}) → 미국 상장 보통주 전체로 대체"
                             "(가격·거래대금 필터로 소형~중형주까지 스캔)")
    return df


def get_universe() -> pd.DataFrame:
    """ticker, name, sector, index 컬럼의 DataFrame. 실패 시 tickers/*.csv 로 대체."""
    frames = []
    jobs = [
        ("S&P500", lambda: _wiki_table(
            "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies", 400)),
        ("NDX100", _ndx),
        ("R2000", _r2000),
    ]
    for name, fn in jobs:
        try:
            df = fn()
            if df is None or df.empty:
                raise RuntimeError("표를 찾지 못함")
            df["index"] = df.attrs.get("label", name)
            frames.append(df)
            SOURCES[name] = f"ok {len(df)}"
        except Exception as e:
            SOURCES[name] = f"실패: {str(e)[:400]}"
        print(f"[목록] {name}: {SOURCES[name]}")

    # 수동 목록(선택): tickers/*.csv  (ticker,name,sector,index)
    for f in TICKER_DIR.glob("*.csv"):
        try:
            frames.append(pd.read_csv(f))
        except Exception as e:
            print(f"[warn] {f.name} 읽기 실패:", e)

    if not frames:
        sys.exit("종목 목록을 하나도 가져오지 못했습니다.")

    u = pd.concat(frames, ignore_index=True).dropna(subset=["ticker"])
    u["ticker"] = (u["ticker"].astype(str).str.strip().str.upper()
                   .str.replace(".", "-", regex=False))
    u = u[u["ticker"].str.match(r"^[A-Z][A-Z\-]{0,6}$")]
    # 여러 지수에 속한 종목은 하나로 합치고 지수명은 이어붙임
    u = (u.groupby("ticker", as_index=False)
           .agg({"name": "first", "sector": "first",
                 "index": lambda s: "·".join(sorted(set(s)))}))
    return u


# ============================== 2. 가격 데이터 ==============================
def download_prices(tickers: list[str], chunk: int = 150, period: str = "2y",
                    min_len: int = 260) -> dict[str, pd.DataFrame]:
    import yfinance as yf
    out: dict[str, pd.DataFrame] = {}
    closed = last_closed_day()
    for i in range(0, len(tickers), chunk):
        part = tickers[i:i + chunk]
        for attempt in range(3):
            try:
                df = yf.download(part, period=period, interval="1d", auto_adjust=True,
                                 group_by="ticker", threads=True, progress=False)
                break
            except Exception as e:
                print(f"[warn] 다운로드 재시도 {attempt + 1}:", e)
                time.sleep(10)
        else:
            continue
        for t in part:
            try:
                d = df[t] if len(part) > 1 else df
                d = d.dropna(subset=["Open", "High", "Low", "Close"])
                d = d[d.index <= closed]               # 아직 안 끝난 오늘 장은 쓰지 않음
                if len(d) >= min_len:
                    out[t] = d[["Open", "High", "Low", "Close", "Volume"]].copy()
            except KeyError:
                pass
        print(f"  {min(i + chunk, len(tickers))}/{len(tickers)} 다운로드")
        time.sleep(2)
    return out


# ============================== 3. 지표 계산 ==============================
def rs_raw(close: pd.Series) -> float:
    """IBD식 가중 수익률: 최근 3개월에 가중치 2배."""
    c = close.values
    if len(c) < 253:
        return np.nan
    r = lambda n: c[-1] / c[-1 - n] - 1
    return 0.4 * r(63) + 0.2 * r(126) + 0.2 * r(189) + 0.2 * r(252)


def atr(d: pd.DataFrame, n: int = 14) -> pd.Series:
    pc = d["Close"].shift()
    tr = pd.concat([d["High"] - d["Low"], (d["High"] - pc).abs(),
                    (d["Low"] - pc).abs()], axis=1).max(axis=1)
    return tr.rolling(n).mean()


def clamp(x, lo=0.0, hi=1.0):
    return max(lo, min(hi, x))


def analyze(d: pd.DataFrame, rs_rank: float) -> dict | None:
    """한 종목 분석. 셋업이 아니면 None."""
    c, h, l, v = d["Close"], d["High"], d["Low"], d["Volume"]
    close = float(c.iloc[-1])

    sma50, sma150, sma200 = (c.rolling(n).mean() for n in (50, 150, 200))
    ema10, ema21 = c.ewm(span=10).mean(), c.ewm(span=21).mean()
    a = atr(d)
    vol50 = v.rolling(50).mean()
    hi52, lo52 = h.iloc[-252:].max(), l.iloc[-252:].min()
    A = float(a.iloc[-1])
    if not A or math.isnan(A):
        return None

    # ── 유동성 ──
    if close < CFG["min_price"] or close * vol50.iloc[-1] < CFG["min_dollar_vol"]:
        return None

    # ── 1) 미너비니 추세 템플릿 8개 조건 ──
    s50, s150, s200 = sma50.iloc[-1], sma150.iloc[-1], sma200.iloc[-1]
    tt = [
        close > s150 and close > s200,
        s150 > s200,
        s200 > sma200.iloc[-22],                 # 200일선 1개월 이상 상승
        s50 > s150 > s200,
        close > s50 * 0.97,                      # 눌림 중이므로 50일선 3% 여유
        close >= lo52 * 1.30,
        close >= hi52 * 0.75,
        rs_rank >= CFG["min_rs_rank"],
    ]
    # 핵심 조건(장기 추세·정배열·고점 근처)은 반드시 충족
    if not (tt[0] and tt[1] and tt[3] and tt[6]):
        return None
    trend_cnt = sum(tt)

    # ── 2) 눌림목 ──
    win = h.iloc[-(CFG["pullback_days_max"] + 1):]
    swing_hi = float(win.max())
    hi_pos = len(h) - len(win) + int(np.argmax(win.values))
    days = len(h) - 1 - hi_pos
    if not (CFG["pullback_days_min"] <= days <= CFG["pullback_days_max"]):
        return None
    depth = (swing_hi - close) / swing_hi
    if depth > CFG["pullback_max_depth"] or depth < 0.02:
        return None
    base_lo = float(l.iloc[max(0, hi_pos - 30):hi_pos + 1].min())
    runup = swing_hi / base_lo - 1
    if runup < CFG["prior_runup_min"]:
        return None
    pb_low = float(l.iloc[hi_pos + 1:].min())
    # 10/21 EMA 근처까지 내려왔는지 (ATR 단위 거리)
    dist = min(abs(pb_low - ema10.iloc[-1]), abs(pb_low - ema21.iloc[-1])) / A
    if close < ema21.iloc[-1] - 1.0 * A:      # 21EMA를 크게 이탈하면 탈락
        return None

    # ── 3) 거래량 수축 ──
    # 일찍 끝나는 날은 거래 시간이 짧아 거래량이 적을 뿐이라 평균에서 뺌
    pb = v.iloc[hi_pos + 1:]
    full = pb[[not is_half_day(x) for x in pb.index]]
    pb_vol = float((full if len(full) else pb).mean())
    dry = pb_vol / float(vol50.iloc[-1])

    # ── 4) 변동성 수축 ──
    atr_contract = A / float(a.iloc[-30]) if a.iloc[-30] else 1
    tight = float((h.iloc[-3:].max() - l.iloc[-3:].min()) / close)

    # ── 가격 계산 ──
    entry = float(h.iloc[-1]) * 1.001                 # 오늘 고가 돌파 시 매수
    stop = pb_low - 0.1 * A                           # 눌림 저점 바로 아래
    risk = (entry - stop) / entry
    if risk <= 0 or risk > CFG["max_risk"]:
        return None
    if CFG["target_mode"] == "fixed":
        target = entry + CFG["fixed_r"] * (entry - stop)
    else:                                             # 측정 이동: 고점 + (고점-눌림저점)
        target = swing_hi + (swing_hi - pb_low)
    r_mult = (target - entry) / (entry - stop)
    if r_mult < CFG["min_r"]:
        return None
    low_risk = risk                                   # 진입가에서 눌림 저점 아래까지의 거리 (정렬·표시용)
    if CFG["pb_exit"] == "wide":                      # 저점 바로 아래에 두면 잔파도에 손절되는 일이 많았음
        risk, r_mult = CFG["max_risk"], CFG["min_r"]
        stop, target = entry * (1 - risk), entry * (1 + risk * r_mult)

    # ── 점수 (100점) ──
    sc_trend = 25 * trend_cnt / 8
    sc_rs = 25 * clamp(rs_rank / 100)
    # 깊이 5~10%가 최적, EMA에 가까울수록 가산
    depth_q = 1 - clamp(abs(depth - 0.075) / 0.075)
    sc_pb = 20 * (0.6 * depth_q + 0.4 * (1 - clamp(dist / 1.5)))
    sc_vol = 15 * clamp((1.0 - dry) / (1.0 - 0.4))    # 0.4 이하 만점, 1.0 이상 0점
    sc_volat = 15 * (0.5 * clamp((1.2 - atr_contract) / 0.5)
                     + 0.5 * clamp((0.08 - tight) / 0.06))
    score = sc_trend + sc_rs + sc_pb + sc_vol + sc_volat

    tags = ["추세 눌림목"]
    if dry <= CFG["dryup_ratio"]:
        tags.append("거래량 수축")
    if tight <= 0.03:
        tags.append("타이트")
    if trend_cnt == 8:
        tags.append("추세 템플릿")

    return {
        "price": round(close, 2),
        "entry": round(entry, 2), "target": round(target, 2), "stop": round(stop, 2),
        "r": round(r_mult, 2), "risk_pct": round(risk * 100, 1),
        "score": round(score, 1),
        "breakdown": {"추세": round(sc_trend, 1), "상대강도": round(sc_rs, 1),
                      "눌림": round(sc_pb, 1), "거래량": round(sc_vol, 1),
                      "변동성": round(sc_volat, 1)},
        "rs_rank": int(round(rs_rank)),
        "pullback_days": int(days), "depth_pct": round(depth * 100, 1),
        "dryup": round(dry, 2),
        "breakout_vol": int(vol50.iloc[-1] * 1.4),     # 진입일 필요 거래량(50일 평균 +40%)
        "zanger_vol": int(vol50.iloc[-1] * CFG["zg_vol_mult"]),  # 잰거 기준 필요 거래량(3배)
        "ema21": round(float(ema21.iloc[-1]), 2),
        "swing_hi": round(swing_hi, 2),
        "pb_low": round(pb_low, 2), "low_pct": round(low_risk * 100, 1), "exit": CFG["pb_exit"],
        "tags": tags,
    }


# ============================== 3-2. 잰거 돌파 ==============================
def zanger_check(d: pd.DataFrame, rs_rank: float) -> dict | None:
    """마지막 거래일 기준 잰거 돌파/돌파 대기 판정.

    돌파가(pivot) = 직전 60거래일 최고가(오늘 제외, 5거래일 이상 전에 만든 고점).
    - 'breakout': 오늘 종가가 돌파가를 처음 넘음(어제 종가는 아래).
                  거래량 배수(오늘 거래량 / 직전 50일 평균)를 함께 기록.
    - 'watch'   : 종가가 돌파가 아래 5% 이내.
    종가가 50일선·200일선 아래인 종목과 RS 70 미만은 제외.
    """
    c, h, l, v = d["Close"], d["High"], d["Low"], d["Volume"]
    n = CFG["zg_pivot_days"]
    if len(d) < max(n + 2, 210):
        return None
    close, prev = float(c.iloc[-1]), float(c.iloc[-2])
    vol50 = float(v.iloc[-51:-1].mean())          # 오늘 제외 50일 평균
    if close < CFG["min_price"] or close * vol50 < CFG["min_dollar_vol"] or vol50 <= 0:
        return None
    sma50 = float(c.iloc[-50:].mean())
    sma200 = float(c.iloc[-200:].mean())
    if not (close > sma50 and close > sma200) or rs_rank < CFG["min_rs_rank"]:
        return None

    win = h.iloc[-(n + 1):-1]
    pivot = float(win.max())
    age = len(win) - 1 - int(np.argmax(win.values))   # 고점 이후 지난 거래일(어제=0)
    if age + 1 < CFG["zg_pivot_min_age"]:
        return None

    vol_x = float(v.iloc[-1]) / vol50
    ext = close / pivot - 1
    ema21 = float(c.ewm(span=21).mean().iloc[-1])
    need_vol = int(vol50 * CFG["zg_vol_mult"])
    base = {
        "price": round(close, 2), "pivot": round(pivot, 2),
        "pivot_date": pd.Timestamp(win.index[int(np.argmax(win.values))]).strftime("%Y-%m-%d"),
        "vol50": int(vol50), "need_vol": need_vol, "rs_rank": int(round(rs_rank)),
        "ema21": round(ema21, 2),
    }

    if close > pivot and prev <= pivot:
        # 손절: 돌파일 저점 바로 아래, 단 진입가 대비 최대 8%
        entry = close
        stop = max(float(l.iloc[-1]) * 0.995, entry * (1 - CFG["max_risk"]))
        risk = (entry - stop) / entry
        r_mult = CFG["zg_target"] / risk if risk > 0 else 0
        zanger = vol_x >= CFG["zg_vol_mult"]
        chase = ext > CFG["zg_max_extend"]
        # 참고 표시용(선정·순서에는 쓰지 않음): 돌파 전날까지의 14일 평균 변동폭과, 그 몇 배만큼 돌파가를 넘었는지
        atr14 = float(atr(d).iloc[-2])
        ext_atr = round((close - pivot) / atr14, 2) if atr14 > 0 else None
        return {**base, "kind": "breakout",
                "vol_x": round(vol_x, 2), "volume": int(v.iloc[-1]),
                "ext_pct": round(ext * 100, 1),
                "atr": round(atr14, 2), "ext_atr": ext_atr,
                "open_gap_pct": round((float(d["Open"].iloc[-1]) / pivot - 1) * 100, 1),
                "zanger": bool(zanger), "chase": bool(chase),
                "entry": round(entry, 2), "stop": round(stop, 2),
                "risk_pct": round(risk * 100, 1), "r": round(r_mult, 2),
                "tp": [round(entry * (1 + x), 2) for x in CFG["zg_take_profit"]]}
    if close <= pivot and (pivot - close) / pivot <= CFG["zg_watch_within"]:
        return {**base, "kind": "watch",
                "gap_pct": round((pivot / close - 1) * 100, 1),
                "tp": [round(pivot * (1 + x), 2) for x in CFG["zg_take_profit"]]}
    return None


# ============================== 3-2-2. 포켓 피벗 ==============================
def expiry_days(index: pd.DatetimeIndex) -> np.ndarray:
    """분기 옵션 만기일(3·6·9·12월 셋째 금요일, 휴장이면 직전 거래일)인지.
    이날은 만기와 지수 종목 교체 때문에 거의 모든 종목의 거래량이 크게 늘어납니다."""
    days = pd.DatetimeIndex(index).normalize()
    third = [pd.Timestamp(y, m, 1) + pd.offsets.WeekOfMonth(week=2, weekday=4)
             if pd.Timestamp(y, m, 1).weekday() != 4 else pd.Timestamp(y, m, 15)
             for y in range(days[0].year, days[-1].year + 1) for m in (3, 6, 9, 12)]
    pos = [days.searchsorted(t, side="right") - 1 for t in third if days[0] <= t <= days[-1]]
    return np.isin(np.arange(len(days)), pos)


def pocket_signals(d: pd.DataFrame) -> pd.DataFrame:
    """날짜마다 포켓 피벗 조건을 판정(그날까지의 주가만 사용). 성과 확인 도구도 같은 함수를 씁니다.

    volume : 오른 날이고, 거래량이 직전 10거래일 중 하락한 날들의 거래량을 모두 넘음
    line   : 10일선(또는 50일선)까지 내려왔다가 그 위로 마감. 이미 5% 넘게 위면 0
    skip_* : 사지 말아야 할 때 (200일선 아래 / 오래 하락 / V자 / 거래량 없는 상승)
    """
    c, h, l, v = d["Close"], d["High"], d["Low"], d["Volume"]
    n, prev = CFG["pp_vol_days"], c.shift(1)
    s10, s50, s200 = (c.rolling(k).mean() for k in (10, 50, 200))
    vol50 = v.shift(1).rolling(50).mean()                       # 오늘 제외 50일 평균
    down_max = v.where(c < prev, 0).shift(1).rolling(n).max()   # 하락일 중 최대 거래량

    def at(ma):
        return (l <= ma * (1 + CFG["pp_near"])) & (c > ma) & (c <= ma * (1 + CFG["pp_max_extend"]))

    low5 = l.rolling(5).min()
    fell = low5 / h.shift(5).rolling(10).max() - 1 <= -CFG["pp_v_drop"]
    ups = (c > prev).astype(int).shift(1).rolling(10).sum()
    out = pd.DataFrame({
        "volume": (c > prev) & (down_max > 0) & (v > down_max),
        "line": np.where(at(s10), 10, np.where(at(s50), 50, 0)),
        "skip_below": ~((c > s50) & (c > s200)),
        "skip_down": ~(c > c.shift(CFG["pp_down_days"])),
        "skip_v": fell & (c / low5 - 1 >= CFG["pp_v_bounce"]),
        "skip_wedge": ((ups >= CFG["pp_wedge_up"])
                       & (v.shift(1).rolling(10).mean() < vol50 * CFG["pp_wedge_vol"])),
        "liquid": (c >= CFG["min_price"]) & (c * vol50 >= CFG["min_dollar_vol"]),
        "expiry": expiry_days(d.index),
        "down_max": down_max, "vol50": vol50, "sma10": s10, "sma50": s50,
    }, index=d.index)
    skip = out[["skip_below", "skip_down", "skip_v", "skip_wedge"]].any(axis=1)
    out["ok"] = out["volume"] & (out["line"] > 0) & out["liquid"] & ~skip
    return out


def pocket_check(d: pd.DataFrame, rs_rank: float) -> dict | None:
    """최근 5거래일 안에 포켓 피벗이 나왔고, 마지막 거래일에도 아직 유효한 종목.

    유효: 50일선·200일선 위, 10일선이나 50일선의 5% 이내, 신호일 저가를 깬 적 없음.
    손절은 매수가 -8%. 신호일 저가 바로 아래에 두면 오르기 전에 손절되는 일이 많았음(tools/backtest_pocket.py)."""
    d = d.dropna()
    if len(d) < 210 or rs_rank < CFG["min_rs_rank"]:
        return None
    s = pocket_signals(d)
    hits = np.where(s["ok"].iloc[-CFG["pp_recent"]:])[0]
    if not len(hits):
        return None
    hits = hits + len(d) - CFG["pp_recent"]
    normal = [k for k in hits if not s["expiry"].iloc[k]]     # 옵션 만기일이 아닌 신호 우선
    i = int(normal[-1] if normal else hits[-1])               # 가장 최근 신호
    c, l, last = d["Close"], d["Low"], s.iloc[-1]
    close, sig_low = float(c.iloc[-1]), float(l.iloc[i]) * 0.995
    if last["skip_below"] or l.iloc[i + 1:].min() < sig_low:
        return None
    ext = min(close / last[k] - 1 for k in ("sma10", "sma50") if close > last[k])
    if ext > CFG["pp_max_extend"]:
        return None
    risk = CFG["max_risk"]
    stop = close * (1 - risk)

    # 매도 기준선: 10일선을 7주(35거래일) 이상 지켰으면 10일선, 아니면 50일선.
    # 이탈 = 종가가 10일선 아래로 마감한 다음 날, 전날 저가를 깨고 내려감
    broke = (c < s["sma10"]).shift(1, fill_value=False) & (l < l.shift(1))
    at = np.where(broke)[0]
    held = len(d) - 1 - int(at[-1]) if len(at) else len(d) - 1
    vol = float(d["Volume"].iloc[i])
    return {
        "kind": "pocket", "price": round(close, 2),
        "signal_date": pd.Timestamp(d.index[i]).strftime("%Y-%m-%d"), "days": len(d) - 1 - i,
        "expiry": bool(s["expiry"].iloc[i]),
        "volume": int(vol), "down_max": int(s["down_max"].iloc[i]),
        "vol_x": round(vol / float(s["down_max"].iloc[i]), 2),
        "line": int(s["line"].iloc[i]), "ext_pct": round(ext * 100, 1),
        "sma10": round(float(last["sma10"]), 2), "sma50": round(float(last["sma50"]), 2),
        "held10": held, "sell_line": 10 if held >= CFG["pp_hold_days"] else 50,
        "entry": round(close, 2), "stop": round(stop, 2), "risk_pct": round(risk * 100, 1),
        "r": round(CFG["zg_target"] / risk, 2), "rs_rank": int(round(rs_rank)),
    }


def pocket_company(r: dict) -> bool:
    """튼튼한 회사인지: 이익·매출이 1년 전보다 늘고, 순이익률과 자기자본이익률이 기준 이상.
    자료를 못 구한 항목이 있으면 통과시키지 않습니다. (업종 선두 여부는 RS 70 이상으로 대신 봅니다)"""
    import yfinance as yf
    try:
        info = yf.Ticker(r["ticker"]).info
    except Exception as e:
        print(f"[warn] 포켓 피벗 회사 정보 {r['ticker']}:", e)
        return False
    margin, roe = info.get("profitMargins"), info.get("returnOnEquity")
    r["sector"] = r.get("sector") if r.get("sector") not in (None, "", "nan") else info.get("sector") or ""
    if margin is None or roe is None or margin < CFG["pp_min_margin"] or roe < CFG["pp_min_roe"]:
        return False
    r["margin_pct"], r["roe_pct"] = round(margin * 100), round(roe * 100)
    r["fund"] = fundamentals(r["ticker"], r["price"], r["sector"])
    grew = lambda g: bool(g) and (g["kind"] == "to_profit" or (g["kind"] == "pct" and g["pct"] > 0))
    return bool(r["fund"]) and grew(r["fund"]["eps"]) and grew(r["fund"]["rev"])


def pick_pockets(rows: list[dict], today) -> tuple[list[dict], int]:
    """옵션 만기일이 아닌 신호 먼저, 그다음 RS 높은 순으로 회사 실적과 발표일을 확인해 최대 10개. (목록, 회사 실적을 확인한 종목 수)"""
    rows = sorted(rows, key=lambda r: (r["expiry"], -r["rs_rank"], r["ticker"]))[:CFG["pp_check"]]
    out, checked = [], 0
    for r in rows:
        if len(out) >= CFG["pp_max_results"]:
            break
        checked += 1
        if not pocket_company(r):
            continue
        ed = next_earnings(r["ticker"])
        r["earnings"] = ed.isoformat() if ed else None
        if ed and trading_days_until(ed, today) <= CFG["earnings_block_days"]:
            continue
        out.append(r)
    return out, checked


# ============================== 3-2-3. 마틴 록 풀백 ==============================
# 기술주로 보는 범위(Yahoo 분류). 업종이 '기술'이 아닌 구글·메타(인터넷), 아마존(인터넷 쇼핑), 테슬라(자동차)도 포함
LUK_SECTOR = "Technology"
LUK_INDUSTRIES = ("Internet Content & Information", "Internet Retail", "Electronic Gaming & Multimedia")
LUK_EXTRA = ("TSLA",)
LUK_LINES = ("ema9", "ema21", "vwap_hi", "vwap_lo", "prev_hi")


def anchored_vwap(d: pd.DataFrame, anchor: np.ndarray) -> np.ndarray:
    """날짜마다 anchor(시작일 위치, 없으면 -1)부터 그날까지 거래량으로 가중한 평균 가격."""
    v = d["Volume"].to_numpy(float)
    pv = (d["High"] + d["Low"] + d["Close"]).to_numpy(float) / 3 * v
    cv, cp = np.r_[0, np.cumsum(v)], np.r_[0, np.cumsum(pv)]
    i, a = np.arange(len(d)), np.maximum(anchor, 0)
    vol = cv[i + 1] - cv[a]
    return np.where((anchor >= 0) & (vol > 0), (cp[i + 1] - cp[a]) / np.where(vol > 0, vol, 1), np.nan)


def luk_signals(d: pd.DataFrame) -> pd.DataFrame:
    """날짜마다 마틴 록 풀백 조건을 판정(그날까지의 주가만 사용). 성과 확인 도구도 같은 함수를 씁니다.

    지지선 5개: 9·21 EMA, 최근 스윙 고점·저점에서 시작한 앵커드 VWAP, 직전 스윙 고점 가격.
    touch : 저가가 그 선까지 내려왔다가(장중 이탈 4%까지) 종가는 선 위. 선마다 비트 하나
    main  : 9 EMA 나 21 EMA 를 찍음 (앵커드 VWAP 와 직전 고점은 겹쳤는지 표시만)
    spread: 9·21·50 EMA 중 가장 높은 선과 낮은 선의 차이 ÷ 종가
    ok    : 50 EMA 위의 빠른 종목이 9·21 EMA 를 찍고 그날 바로 회복했고, 손절까지 5% 이내
    """
    c, h, l, v = d["Close"], d["High"], d["Low"], d["Volume"]
    e9, e21, e50 = (c.ewm(span=n).mean() for n in (9, 21, 50))
    # 주봉 9 EMA: 지난주까지의 값에 이번 주 지금 종가를 더함
    week = d.index.to_period("W")
    wk = c.groupby(week).last().ewm(span=9, adjust=False).mean().shift(1)
    w9 = pd.Series(week.map(wk), index=d.index, dtype=float) * 0.8 + c * 0.2

    # 스윙 고점·저점은 뒤로 10거래일이 지나야 확인되므로, 확인된 날부터 씀
    n, pos = CFG["lk_swing"], pd.Series(np.arange(len(d), dtype=float), index=d.index)
    top = h.shift(n) >= h.rolling(2 * n + 1).max()
    bot = l.shift(n) <= l.rolling(2 * n + 1).min()
    hi_at = (pos - n).where(top).ffill().fillna(-1).to_numpy(int)
    lo_at = (pos - n).where(bot).ffill().fillna(-1).to_numpy(int)
    lines = {"ema9": e9, "ema21": e21, "vwap_hi": anchored_vwap(d, hi_at), "vwap_lo": anchored_vwap(d, lo_at),
             "prev_hi": np.where(hi_at >= 0, h.to_numpy(float)[np.maximum(hi_at, 0)], np.nan)}

    out = pd.DataFrame({**lines, "hi_at": hi_at, "lo_at": lo_at}, index=d.index)
    touch, count = np.zeros(len(d), int), np.zeros(len(d), int)
    for k, name in enumerate(LUK_LINES):
        x = out[name]
        hit = ((l <= x * (1 + CFG["lk_touch"])) & (l >= x * (1 - CFG["lk_undercut"])) & (c > x)).to_numpy()
        touch, count = touch | (hit << k), count + hit
    vol50 = v.rolling(50).mean()
    out["touch"], out["count"] = touch, count
    out["adr"] = (h / l - 1).rolling(20).mean()
    out["stop"] = l * 0.995
    out["risk"] = 1 - out["stop"] / c
    out["ema50"], out["spread"] = e50, (e9 - e50) / c            # 정배열(9>21>50)일 때만 씀
    out["main"] = (touch & 3) > 0                                # LUK_LINES 의 앞 두 개
    out["trend"] = ((e9 > e21) & (e21 > e50) & (c > e50) & (e21 > e21.shift(5)) & (c > c.rolling(200).mean()) & (c > w9))
    out["clean"] = (c < e21).rolling(CFG["lk_clean_days"]).sum() == 0
    out["bounce"] = (h > l) & (c - l >= (h - l) * CFG["lk_close_pos"])
    out["liquid"] = (c >= CFG["min_price"]) & (c * vol50 >= CFG["min_dollar_vol"])
    out["ok"] = (out["trend"] & out["clean"] & out["bounce"] & out["liquid"]
                 & out["main"] & (out["adr"] >= CFG["lk_min_adr"])
                 & (out["risk"] <= CFG["lk_max_risk"]))
    return out


def luk_check(d: pd.DataFrame, rs_rank: float) -> dict | None:
    """최근 3거래일 안에 풀백 신호가 나왔고 마지막 거래일에도 아직 유효한 종목.

    유효: 신호일 저가를 깬 적 없고, 종가가 21·50 EMA 위이며, 지금 종가에서 손절까지 5% 이내(더 오르면 추격)."""
    d = d.dropna()
    if len(d) < 260 or rs_rank < CFG["min_rs_rank"]:
        return None
    s = luk_signals(d)
    hits = np.where(s["ok"].iloc[-CFG["lk_recent"]:])[0]
    if not len(hits):
        return None
    i = int(hits[-1]) + len(d) - CFG["lk_recent"]             # 가장 최근 신호
    sig, last, close = s.iloc[i], s.iloc[-1], float(d["Close"].iloc[-1])
    stop = float(sig["stop"])
    risk = 1 - stop / close
    if d["Low"].iloc[i + 1:].min() <= stop or close <= max(last["ema21"], last["ema50"]) or not 0 < risk <= CFG["lk_max_risk"]:
        return None
    day = lambda k: pd.Timestamp(d.index[k]).strftime("%Y-%m-%d")
    since = {"vwap_hi": int(sig["hi_at"]), "vwap_lo": int(sig["lo_at"]), "prev_hi": int(sig["hi_at"])}
    lines = [{"key": k, "price": round(float(sig[k]), 2), **({"from": day(since[k])} if k in since else {})}
             for b, k in enumerate(LUK_LINES) if int(sig["touch"]) >> b & 1]
    return {
        "kind": "luk", "price": round(close, 2), "signal_date": day(i), "days": len(d) - 1 - i,
        "lines": lines, "sig_low": round(float(d["Low"].iloc[i]), 2),
        "adr_pct": round(float(last["adr"]) * 100, 1),
        "ema9": round(float(last["ema9"]), 2), "ema21": round(float(last["ema21"]), 2),
        "ema50": round(float(last["ema50"]), 2), "spread_pct": round(float(last["spread"]) * 100, 1),
        "ext50_pct": round((close / float(last["ema50"]) - 1) * 100, 1),
        "entry": round(close, 2), "stop": round(stop, 2), "risk_pct": round(risk * 100, 1),
        "target": round(close * (1 + CFG["zg_target"]), 2), "r": round(CFG["zg_target"] / risk, 2),
        "tp": [round(close + k * (close - stop), 2) for k in (3, 5)], "chart": pattern_info(d),
        "rs_rank": int(round(rs_rank)),
    }


def chart_pattern(d: pd.DataFrame) -> dict | None:
    """마지막 거래일 기준으로 컵앤핸들이나 둥근 바닥이 보이는지(그날까지의 주가만 사용).

    왼쪽 고점(start) → 둥근 바닥(bottom) → 고점의 5% 안까지 회복(right) → [손잡이] → 종가가 고점(rim)을 넘으면 돌파.
    손잡이가 있으면 'cup', 없으면 'round'. 여러 개면 컵앤핸들, 그다음 폭이 넓은 것."""
    h, l, c = (d[k].to_numpy(float) for k in ("High", "Low", "Close"))
    n, k = len(c), CFG["lk_swing"]
    (wmin, wmax), (dmin, dmax), (hmin, hmax) = CFG["cp_width"], CFG["cp_depth"], CFG["cp_handle"]
    best = None
    for a in range(max(k, n - 1 - wmax - CFG["cp_recent"]), n - wmin):
        rim = h[a]
        if rim < h[a - k:a + k + 1].max():
            continue
        over = np.where(c[a + 1:] > rim)[0]
        x = a + 1 + int(over[0]) if len(over) else None          # 종가가 고점을 처음 넘은 날
        end = n - 1 if x is None else x
        if end - a < wmin or n - 1 - end > CFG["cp_recent"]:
            continue
        m = a + int(np.argmin(l[a:end + 1]))
        depth = 1 - l[m] / rim
        back = np.where(h[m:end + 1] >= rim * (1 - CFG["cp_rim"]))[0]
        if not dmin <= depth <= dmax or not len(back):
            continue
        r = m + int(back[0])
        if not wmin <= r - a <= wmax:
            continue
        # U자인지: 2차 곡선과 맞고, 바닥이 가운데쯤이며, 아래쪽에 오래 머묾
        y, t = c[a:r + 1], np.linspace(-1, 1, r - a + 1)
        q = np.polyfit(t, y, 2)
        fit = 1 - ((y - np.polyval(q, t)) ** 2).sum() / ((y - y.mean()) ** 2).sum()
        if (q[0] <= 0 or abs(q[1] / (2 * q[0])) > 0.5 or fit < CFG["cp_fit"]
                or (y <= l[m] + 0.4 * (rim - l[m])).mean() < CFG["cp_round"]):
            continue
        if x is not None and c[-1] < rim * 0.92:                 # 돌파에 실패하고 되돌아감
            continue
        p = r + int(np.argmax(h[r:end + (x is None)])) if end > r else r
        low = l[p:end + 1].min()
        handle = (end - p >= hmin and 0.03 <= 1 - low / h[p] <= hmax and low >= (rim + l[m]) / 2
                  and rim / l[max(0, a - 126):a + 1].min() - 1 >= CFG["cp_prior"])
        key = (handle, r - a)
        if best is None or key > best[0]:
            best = (key, {"kind": "cup" if handle else "round", "rim": rim, "depth": depth, "start": a, "bottom": m,
                          "right": p if handle else r, "breakout": x, "weeks": (r - a) / 5})
    return best[1] if best else None


def pattern_info(d: pd.DataFrame) -> dict:
    """카드에 그릴 작은 차트: 종가(최대 약 90개 점)와 패턴의 위치."""
    pt, n = chart_pattern(d), len(d)
    first = max(0, min(n - 126, pt["start"] - 15 if pt else n))
    step = max(1, math.ceil((n - first) / 90))
    idx = sorted({*range(n - 1, first - 1, -step), *([pt[k] for k in ("start", "bottom", "right", "breakout")
                                                    if pt[k] is not None] if pt else [])})
    day = lambda i: pd.Timestamp(d.index[i]).strftime("%Y-%m-%d")
    out = {"from": day(idx[0]), "x": [i - first for i in idx], "y": [round(float(d["Close"].iloc[i]), 2) for i in idx],
           "pattern": None}
    if pt:
        at = {k: None if pt[k] is None else pt[k] - first for k in ("start", "bottom", "right", "breakout")}
        out["pattern"] = {**at, "kind": pt["kind"], "rim": round(float(pt["rim"]), 2),
                          "low": round(float(d["Low"].iloc[pt["bottom"]]), 2),
                          "depth_pct": round(pt["depth"] * 100), "weeks": round(pt["weeks"]),
                          "start_date": day(pt["start"]), "days": None if pt["breakout"] is None else n - 1 - pt["breakout"]}
    return out


def luk_company(r: dict) -> bool:
    """기술 성장주인지: 기술 업종이고 최근 분기 매출이 1년 전보다 10% 이상 증가. 자료가 없으면 통과시키지 않습니다."""
    import yfinance as yf
    try:
        info = yf.Ticker(r["ticker"]).info
    except Exception as e:
        print(f"[warn] 풀백 회사 정보 {r['ticker']}:", e)
        return False
    if r.get("sector") in (None, "", "nan"):
        r["sector"] = info.get("sector") or ""
    if not (info.get("sector") == LUK_SECTOR or info.get("industry") in LUK_INDUSTRIES or r["ticker"] in LUK_EXTRA):
        return False
    r["fund"] = fundamentals(r["ticker"], r["price"], r["sector"])
    rev = (r["fund"] or {}).get("rev")
    return bool(rev) and rev["pct"] >= CFG["lk_min_growth"]


# ============================== 3-3. 2B 가짜 돌파 ==============================
def failed_breakout(d: pd.DataFrame, rs_rank: float) -> dict | None:
    """스퍼랜디 2B 경고: 최근 5거래일 안에 돌파가(직전 60거래일 고점)를 종가로 넘었는데
    오늘 종가가 다시 그 돌파가 아래로 내려온 경우.
    앱은 🔥 돌파 탭에 떴던 것(listed)만 목록으로 보여 주고, 나머지는 눌림목·채택 카드에
    같은 종목이 있을 때 경고 표시로만 씁니다.

    공매도 신호가 아니라, 돌파 후보·채택 종목이 '가짜 돌파'일 수 있다는 경고입니다.
    돌파 뒤 가장 높았던 가격(돌파 고점)을 다시 넘으면 경고가 풀린 것으로 봅니다.
    """
    c, h = d["Close"], d["High"]
    for k in range(1, CFG["fb_days"] + 1):          # 가장 최근 돌파부터
        z = zanger_check(d.iloc[:-k], rs_rank)
        if not z or z["kind"] != "breakout":
            continue
        close, pivot = float(c.iloc[-1]), z["pivot"]
        if close >= pivot:
            return None
        bo_i = len(d) - 1 - k                        # 돌파일 위치
        top = float(h.iloc[bo_i:].max())             # 돌파 뒤 가장 높았던 가격
        below = next(j for j in range(bo_i + 1, len(d)) if c.iloc[j] < pivot)
        return {
            "kind": "fail", "price": round(close, 2), "pivot": pivot,
            "pivot_date": z["pivot_date"],
            "breakout_date": pd.Timestamp(d.index[bo_i]).strftime("%Y-%m-%d"),
            "fail_date": pd.Timestamp(d.index[below]).strftime("%Y-%m-%d"),
            "days": int(k), "top": round(top, 2),
            "below_pct": round((1 - close / pivot) * 100, 1),
            "vol_x": z["vol_x"], "zanger": z["zanger"], "rs_rank": z["rs_rank"],
            # 그날 🔥 돌파 탭에 떴던 돌파인지 (거래량 1.4배 이상, 손익비 2.5R 이상)
            "listed": bool(z["r"] >= CFG["min_r"] and z["vol_x"] >= 1.4),
        }
    return None


# ============================== 3-3-2. 하루 급등 뒤 가격 묶임 ==============================
def pinned_after_jump(d: pd.DataFrame) -> dict | None:
    """하루에 크게 뛴 뒤 종가가 거의 안 움직이는 종목.
    인수 발표가 나면 주가가 인수 가격 근처에 묶여 더 오를 여지가 적은데,
    차트로는 '타이트한 자리'처럼 보입니다. 뉴스를 읽지 않으므로 인수라고 단정하지 않습니다."""
    c = d["Close"].iloc[-(CFG["pin_lookback"] + 1):]
    chg = (c / c.shift(1) - 1).iloc[1:]
    if chg.empty or chg.isna().all():
        return None
    j = int(np.nanargmax(chg.values))
    after = c.iloc[j + 1:]                       # 급등한 날 종가부터 오늘까지
    days = len(after) - 1
    if chg.iloc[j] < CFG["pin_jump"] or days < CFG["pin_min_days"]:
        return None
    rng = float(after.max() / after.min() - 1)
    if rng > CFG["pin_range"]:
        return None
    return {"jump_date": pd.Timestamp(chg.index[j]).strftime("%Y-%m-%d"),
            "jump_pct": round(float(chg.iloc[j]) * 100, 1), "days": days,
            "range_pct": round(rng * 100, 1), "price": round(float(c.iloc[-1]), 2)}


# ============================== 3-3-3. 돌파 단계(베이스 카운트) ==============================
def base_count(d: pd.DataFrame) -> list[dict]:
    """날짜마다 '지금 몇 단계인지'를 과거부터 순서대로 셉니다(그날까지의 주가만 사용).

    - 베이스: 고점을 만든 뒤 25거래일(5주) 이상 종가가 그 고점을 못 넘고 쉬는 구간.
    - 돌파: 종가가 그 고점을 넘는 날. 첫 베이스의 돌파가 1단계.
    - 다음 단계: 새 베이스의 고점이 직전 베이스 돌파가보다 20% 이상 높을 때. 아니면 같은 단계.
    - 다시 1단계부터: 직전 베이스의 저점을 깨고 내려가거나, 1년 넘게 쉬었을 때.
      깊게 빠졌다가 예전 고점까지 되돌아온 모양(큰 컵)은 그 예전 고점을 넘을 때 1단계.

    state: 'breakout' 베이스를 돌파한 날 / 'base' 베이스를 만드는 중(stage = 돌파하면 될 단계) /
           'advance' 돌파한 뒤 진행 중(stage = 마지막 돌파의 단계, 0이면 아직 베이스 없음)
    """
    h, l, c = (d[k].to_numpy(float) for k in ("High", "Low", "Close"))
    out: list[dict] = []
    stage, last, done = 0, None, []            # last = 직전 베이스, done = 이번 상승의 돌파 기록
    hi_i, left, pivot = 0, h[0], h[0]          # 고점 위치, 그때 고가, 지금 넘어야 할 가격
    bottom = l[0]                              # 첫 베이스가 나오기 전까지의 바닥
    cup = None                                 # 하락하기 전의 고점 (위치, 가격)

    def next_stage() -> int:
        if last is None:
            return 1
        return stage + 1 if left >= last["pivot"] * (1 + CFG["bc_step"]) else stage

    for i in range(len(c)):
        if last is not None and l[i] < last["low"]:            # 직전 베이스 저점 이탈
            cup = (hi_i, pivot)
            stage, last, done, bottom = 0, None, [], l[i]
            hi_i, left, pivot = i, h[i], h[i]
        elif last is None and l[i] < bottom:                   # 아직 바닥을 낮추는 중
            bottom = l[i]
            cup = cup or (hi_i, pivot)
            hi_i, left, pivot = i, h[i], h[i]
        elif i - hi_i > CFG["bc_max_days"]:                    # 1년 넘게 쉼
            lo_i = hi_i + int(np.argmin(l[hi_i:i + 1]))
            stage, last, done, bottom = 0, None, [], l[lo_i]
            hi_i = lo_i + int(np.argmax(h[lo_i:i + 1]))
            left = pivot = h[hi_i]
            cup = None
        if cup and (i - cup[0] > CFG["bc_max_days"] or bottom < cup[1] * (1 - CFG["bc_max_depth"])):
            cup = None
        cup_ok = cup is not None and i - cup[0] >= CFG["bc_min_days"]

        state, shown = "advance", (hi_i, pivot)
        if cup_ok and c[i] > cup[1]:                           # 큰 컵 돌파
            stage, state = 1, "breakout"
            last = {"stage": 1, "pivot": cup[1], "low": bottom, "start": cup[0], "end": i}
            done, cup = [last], None
            hi_i, left, pivot = i, h[i], h[i]
        elif c[i] > pivot:
            if i - hi_i >= CFG["bc_min_days"]:
                stage, state = next_stage(), "breakout"
                last = {"stage": stage, "pivot": pivot, "low": l[hi_i:i].min(),
                        "start": hi_i, "end": i}
                done, cup = [*done, last], None
            hi_i, left, pivot = i, h[i], h[i]
        elif h[i] > pivot:                                     # 장중에만 넘음: 넘을 가격만 올림
            pivot = h[i]
            if i - hi_i < CFG["bc_min_days"]:
                hi_i, left = i, h[i]
        elif i - hi_i >= CFG["bc_min_days"]:
            state = "base"
        elif cup_ok and c[i] >= cup[1] * 0.85:                 # 큰 컵의 오른쪽, 예전 고점 근처
            state, shown = "base", cup
        out.append({"state": state, "stage": next_stage() if state == "base" else stage,
                    "hi": shown[0], "pivot": shown[1], "done": done})
    return out


def stage_info(d: pd.DataFrame) -> dict | None:
    """앱 카드에 붙일 마지막 거래일의 돌파 단계 요약."""
    d = d.dropna(subset=["High", "Low", "Close"])
    if len(d) < 60:
        return None
    s = base_count(d)[-1]
    day = lambda i: pd.Timestamp(d.index[i]).strftime("%Y-%m-%d")
    info = {"state": s["state"], "stage": int(s["stage"]), "from": day(0),
            "history": [{"stage": int(b["stage"]), "date": day(b["end"]),
                         "pivot": round(float(b["pivot"]), 2),
                         "weeks": round((b["end"] - b["start"]) / 5)} for b in s["done"]]}
    if s["state"] == "base":
        info["base"] = {"start": day(s["hi"]), "pivot": round(float(s["pivot"]), 2),
                        "weeks": round((len(d) - 1 - s["hi"]) / 5)}
    return info


def add_stages(rows: list[dict], as_of: pd.Timestamp) -> None:
    """화면에 나올 종목만 5년치 주가를 받아 단계를 붙임. 못 구하면 None → 앱은 '자료 없음'."""
    tickers = sorted({r["ticker"] for r in rows})
    prices = {}
    try:
        if tickers:                            # 2개 이상이어야 표 모양이 같음
            prices = download_prices([*tickers, "SPY"], period=CFG["bc_history"], min_len=60)
    except Exception as e:
        print("[warn] 돌파 단계 주가:", e)
    for r in rows:
        r["base"] = None
        try:
            d = prices.get(r["ticker"])
            if d is not None and d.index[-1] == as_of:         # 스캔 날짜와 같을 때만
                r["base"] = stage_info(d)
        except Exception as e:
            print(f"[warn] 돌파 단계 {r['ticker']}:", e)


# ============================== 3-4. 시장 상태(참고용) ==============================
def market_state(as_of: pd.Timestamp) -> dict | None:
    """S&P500 ETF(SPY) 종가가 200일선 위인지 아래인지. 앱 맨 위 한 줄 표시용이며
    후보를 거르거나 점수를 바꾸지 않습니다(근거: tools/backtest_market.py).
    못 구하거나 스캔 날짜와 다르면 None → 앱은 줄을 숨깁니다."""
    try:
        d = download_prices(["SPY", "QQQ"])["SPY"].loc[:as_of]   # 2개 이상이어야 표 모양이 같음
        c = d["Close"].dropna()
        if len(c) < 200 or c.index[-1] != as_of:
            raise RuntimeError(f"SPY 데이터 부족 또는 날짜 다름({c.index[-1] if len(c) else '없음'})")
        close, sma200 = float(c.iloc[-1]), float(c.iloc[-200:].mean())
        return {"ticker": "SPY", "close": round(close, 2), "sma200": round(sma200, 2),
                "above200": bool(close > sma200), "gap_pct": round((close / sma200 - 1) * 100, 2)}
    except Exception as e:
        print("[warn] 시장 상태:", e)
        return None


def luk_market(as_of: pd.Timestamp) -> dict | None:
    """풀백 탭 안내용: 나스닥100 ETF(QQQ)가 50 EMA 위인지, 21 EMA를 자주 오가는 횡보장인지.
    후보를 거르지 않습니다. 못 구하면 None → 앱은 안내를 숨깁니다."""
    try:
        c = download_prices(["QQQ", "SPY"])["QQQ"]["Close"].loc[:as_of]
        if c.index[-1] != as_of:
            return None
        e21, e50 = c.ewm(span=21).mean(), c.ewm(span=50).mean()
        above = c > e21
        cross = int((above != above.shift(1)).iloc[-20:].sum())
        return {"above50": bool(c.iloc[-1] > e50.iloc[-1]), "cross21": cross, "choppy": cross >= CFG["lk_chop_cross"]}
    except Exception as e:
        print("[warn] 풀백 시장 안내:", e)
        return None


# ============================== 4. 실적 발표일 ==============================
def _reset_yahoo() -> None:
    """Yahoo 접속 정보(쿠키와 인증값)를 버리고 다음 요청에서 새로 받게 함. 저장된 쿠키까지 지워야
    거절당한 접속 정보를 다시 쓰지 않습니다. yfinance 내부 값이라 버전이 바뀌면 실패할 수 있어 무시합니다."""
    try:
        from yfinance import cache
        from yfinance.data import YfData
        y = YfData()
        y._session.cookies.clear()
        y._cookie = y._crumb = None
        y._cookie_strategy = "basic"
        cache.get_cookie_cache().store("curlCffi", None)
    except Exception as e:
        print("[warn] Yahoo 접속 정보 초기화:", e)


def yahoo_details_ok(waits=(0, 5, 30, 60, 120)) -> bool:
    """발표일·회사 정보를 받을 수 있는지 애플(AAPL)로 확인. 안 되면 새로 접속하며 기다렸다 다시 시도.
    주가와 달리 이 자료는 인증이 필요해, 주가는 받아도 이것만 통째로 거절되는 날이 있습니다."""
    import yfinance as yf
    for i, w in enumerate(waits):
        if i:
            _reset_yahoo()
            time.sleep(w)
        try:
            if yf.Ticker("AAPL").calendar and yf.Ticker("AAPL").info.get("sector"):
                return True
        except Exception as e:
            print("[warn] Yahoo 회사 정보 확인:", e)
        print(f"[warn] Yahoo 회사 정보를 받지 못함 ({i + 1}/{len(waits)})")
    return False


def load_known_earnings() -> dict[str, str]:
    """최근 기록(history/)에 적힌 발표일. 오늘 못 받은 종목에만 씁니다."""
    out: dict[str, str] = {}
    for f in sorted(HIST_DIR.glob("*.json"))[-20:]:            # 뒤쪽(최근) 기록이 덮어씀
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        for k in ("items", "breakouts", "watch", "pockets", "luks"):
            out.update({r["ticker"]: r["earnings"] for r in d.get(k) or [] if r.get("earnings")})
    return out


KNOWN_EARNINGS: dict[str, str] = {}      # run() 에서 채움


def next_earnings(ticker: str):
    """다음 실적 발표일. Yahoo에서 못 받으면 최근 기록의 발표일, 그것도 없으면 None."""
    day = _yahoo_earnings(ticker)
    if day is None and ticker in KNOWN_EARNINGS:
        known = pd.Timestamp(KNOWN_EARNINGS[ticker]).date()
        if known >= datetime.now(timezone.utc).date():
            return known
    return day


def _yahoo_earnings(ticker: str):
    import yfinance as yf
    try:
        cal = yf.Ticker(ticker).calendar
        dates = cal.get("Earnings Date") if isinstance(cal, dict) else None
        if dates:
            ds = [pd.Timestamp(x).date() for x in dates]
            today = datetime.now(timezone.utc).date()
            fut = [x for x in ds if x >= today]
            return min(fut) if fut else None
    except Exception:
        pass
    return None


# ============================== 4-2. 회사 실적(참고용) ==============================
def _report_currency(ticker: str) -> str | None:
    """재무제표에 쓰인 통화. 주가(달러)와 다르면 PER을 계산하면 안 됩니다."""
    import requests
    try:
        r = requests.get(
            "https://query2.finance.yahoo.com/ws/fundamentals-timeseries/v1/finance/"
            f"timeseries/{ticker}", headers=UA, timeout=20,
            params={"symbol": ticker, "type": "quarterlyNetIncome",
                    "period1": 1483142400, "period2": int(time.time())})
        r.raise_for_status()
        cur = {v["currencyCode"] for x in r.json()["timeseries"]["result"]
               for v in x.get("quarterlyNetIncome", []) if v}
        return cur.pop() if len(cur) == 1 else None
    except Exception:
        return None


def _growth(now: float, prev: float) -> dict:
    """1년 전 같은 분기와 비교. 어느 한쪽이 적자(0 이하)면 %가 뜻이 없어 말로 표시."""
    if prev > 0 and now > 0:
        return {"kind": "pct", "pct": round((now / prev - 1) * 100), "down": bool(now < prev)}
    if prev > 0:
        return {"kind": "to_loss", "down": True}
    if now > 0:
        return {"kind": "to_profit", "down": False}
    return {"kind": "loss", "down": bool(now < prev)}


def summarize_fundamentals(q: pd.DataFrame, price: float, currency: str | None,
                           splits: pd.Series, today) -> dict | None:
    """분기 손익계산서로 PER과 1년 전 같은 분기 대비 이익·매출 증가를 정리."""
    def row(name):
        x = q.loc[name] if name in q.index else pd.Series(dtype=float)
        return pd.to_numeric(x, errors="coerce").dropna().sort_index()

    eps, rev = row("Diluted EPS"), row("Total Revenue")
    if eps.empty:
        return None
    last = eps.index[-1]
    if (pd.Timestamp(today) - last).days > 200:         # 너무 오래된 실적은 쓰지 않음
        return None

    def year_ago(s):
        """마지막 분기와 1년 전 같은 분기의 값."""
        prev = [v for d, v in s.items() if 350 <= (last - d).days <= 380]
        return (float(s[last]), float(prev[0])) if last in s.index and prev else None

    # Yahoo 값끼리 앞뒤가 맞는지: 1주당 이익 ≈ 순이익 ÷ 주식 수
    ni, sh = row("Net Income Common Stockholders"), row("Diluted Average Shares")

    def odd(d):
        if d not in ni.index or not sh.get(d):
            return False
        calc = float(ni[d] / sh[d])
        return abs(calc - eps[d]) > max(0.1, 0.5 * max(abs(calc), abs(eps[d])))

    out = {"quarter": last.strftime("%Y-%m-%d"), "per": None, "per_note": None,
           "eps": None, "rev": None, "one_off": False}
    e, r = year_ago(eps), year_ago(rev)
    split_dates = [pd.Timestamp(d).tz_localize(None) for d in splits.index]
    yr = [d for d in eps.index if (last - d).days <= 380]
    if e and not any(odd(d) for d in (yr[0], last)) and not any(d > yr[0] for d in split_dates):
        out["eps"] = _growth(*e)
    if r and r[1] > 0:
        out["rev"] = {"kind": "pct", "pct": round((r[0] / r[1] - 1) * 100),
                      "down": bool(r[0] < r[1])}

    q4 = eps.iloc[-4:]
    if len(q4) < 4 or (last - q4.index[0]).days > 290:   # 최근 4개 분기가 이어져야 함
        out["per_note"] = "missing"
    elif (any(odd(d) for d in q4.index) or any(d > q4.index[0] for d in split_dates)
          or (len(ni) and ni.index[-1] > last)):          # 순이익만 새 분기가 나온 경우
        out["per_note"] = "unclear"
    elif q4.sum() <= 0:
        out["per_note"] = "loss"
    elif currency != "USD":
        out["per_note"] = "currency" if currency else "missing"
    else:
        out["per"] = round(price / float(q4.sum()), 1)
        out["one_off"] = bool(q4.max() > 0.6 * q4.sum())  # 한 분기 이익이 대부분을 차지
    return out


def summarize_cash(cf: pd.DataFrame | None, q: pd.DataFrame, sector: str = "") -> dict | None:
    """최근 4개 분기 잉여현금흐름(영업으로 번 현금 − 설비 투자)의 부호와 순이익 비교.
    은행·보험은 현금흐름의 뜻이 달라 계산하지 않습니다."""
    if cf is None or cf.empty or "financial" in str(sector).lower():
        return None

    def ttm(df, name):
        if name not in df.index:
            return None, None
        x = pd.to_numeric(df.loc[name], errors="coerce").dropna().sort_index().iloc[-4:]
        if len(x) < 4 or (x.index[-1] - x.index[0]).days > 290:   # 4개 분기가 이어져야 함
            return None, None
        return float(x.sum()), x.index[-1]

    fcf, end = ttm(cf, "Free Cash Flow")
    if fcf is None or (pd.Timestamp.now() - end).days > 200:
        return None
    ocf, _ = ttm(cf, "Operating Cash Flow")
    # 순이익도 현금흐름과 같은 4개 분기로 맞춰 비교
    ni, ni_end = ttm(q[[c for c in q.columns if c <= end]], "Net Income Common Stockholders")
    return {"quarter": end.strftime("%Y-%m-%d"), "fcf_neg": bool(fcf < 0),
            "ocf_neg": None if ocf is None else bool(ocf < 0),
            "profit": bool(ni > 0) if ni is not None and ni_end == end else None}


def summarize_forward(est: pd.DataFrame | None, price: float, currency: str | None) -> dict | None:
    """다음 회계연도 예상 1주당 이익(애널리스트 평균)으로 계산한 PER."""
    if est is None or est.empty or "+1y" not in est.index:
        return None
    row = est.loc["+1y"]
    eps = pd.to_numeric(row.get("avg"), errors="coerce")
    n = pd.to_numeric(row.get("numberOfAnalysts"), errors="coerce")
    cur = row.get("currency")
    if pd.isna(eps) or pd.isna(n) or n < 1:
        return None
    if (cur if isinstance(cur, str) and cur else currency) != "USD":   # 주가(달러)와 통화가 다름
        return None
    return {"per": round(price / float(eps), 1) if eps > 0 else None,
            "loss": bool(eps <= 0), "analysts": int(n)}


# 재무 점검 기준(참고 표시용). 바꾸면 앱의 안정·보통·주의 표시가 달라지고, 후보 선정에는 영향이 없습니다.
SAFE = {
    "gm_drop": 2.0,        # 매출총이익률이 1년 전 같은 분기보다 이만큼(%p) 이상 낮아지면 주의
    "inv_gap": 20.0,       # 재고 증가율이 매출 증가율보다 이만큼(%p) 이상 높으면 주의
    "inv_min": 0.05,       # 재고가 1년 매출의 5% 미만이면 재고는 따지지 않음
    "dep_rise": 2.0,       # 매출에서 감가상각이 차지하는 비율이 이만큼(%p) 이상 늘면 주의
    "capex_dep": 2.5,      # 1년 설비 투자가 감가상각의 이 배수 이상이고
    "capex_rev": 0.15,     # 1년 매출의 15% 이상이면 앞으로 감가상각이 늘 것으로 보고 주의
    "debt_years": 3.0,     # 순부채가 1년 영업이익+감가상각의 이 배수를 넘으면 주의
}


def summarize_safety(q: pd.DataFrame, bs: pd.DataFrame | None, cf: pd.DataFrame | None,
                     sector: str, today) -> dict | None:
    """재무제표로 매출총이익률·잉여현금흐름·재고·감가상각·빚을 점검.
    금융·부동산 회사는 빚과 현금흐름의 뜻이 달라 판정하지 않습니다.
    재무제표 밖의 약정(오프밸런스 부채)은 Yahoo에 없어 add_commitments()에서 따로 붙입니다."""
    if any(w in str(sector).lower() for w in ("financ", "real estate")):
        return {"level": "skip"}
    today = pd.Timestamp(today)

    def row(df, *names):
        for n in names:
            if df is not None and n in df.index:
                x = pd.to_numeric(df.loc[n], errors="coerce").dropna().sort_index()
                if len(x):
                    return x
        return pd.Series(dtype=float)

    def fresh(x):
        return len(x) > 0 and (today - x.index[-1]).days <= 200

    def year_ago(x, end):
        prev = [float(v) for d, v in x.items() if 350 <= (end - d).days <= 380]
        return prev[0] if prev else None

    def ttm(x, end):
        """end 분기까지 이어진 4개 분기의 합."""
        x = x[[d for d in x.index if d <= end]].iloc[-4:]
        if len(x) < 4 or x.index[-1] != end or (end - x.index[0]).days > 290:
            return None
        return float(x.sum())

    rev, gross = row(q, "Total Revenue"), row(q, "Gross Profit")
    opi = row(q, "Operating Income")
    # 감가상각은 한쪽 표에서 일부 분기가 비는 회사가 있어 두 표로 서로 채움
    dep = row(q, "Reconciled Depreciation").combine_first(row(cf, "Depreciation And Amortization")).sort_index()
    fcf, ocf = row(cf, "Free Cash Flow"), row(cf, "Operating Cash Flow")
    capex = row(cf, "Capital Expenditure").abs()
    inv, debt = row(bs, "Inventory"), row(bs, "Total Debt")
    cash = row(bs, "Cash Cash Equivalents And Short Term Investments", "Cash And Cash Equivalents")
    out = {"margin": None, "fcf": None, "inventory": None, "capex": None, "debt": None}

    # 1) 매출총이익률: 1년 전 같은 분기와 비교
    gm = (gross / rev[rev > 0]).dropna() * 100
    if fresh(gm):
        now, prev = float(gm.iloc[-1]), year_ago(gm, gm.index[-1])
        if prev is not None:
            out["margin"] = {"now": round(now, 1), "prev": round(prev, 1),
                             "warn": bool(now < 0 or prev - now >= SAFE["gm_drop"])}

    # 2) 잉여현금흐름: 최근 4개 분기 합
    if fresh(fcf):
        end = fcf.index[-1]
        f, o = ttm(fcf, end), ttm(ocf, end)
        if f is not None:
            out["fcf"] = {"neg": bool(f < 0), "ocf_neg": None if o is None else bool(o < 0),
                          "warn": bool(f < 0)}

    # 3) 재고: 매출보다 훨씬 빨리 쌓이는지 (수요보다 공급이 앞서는 신호)
    if fresh(inv):
        end = inv.index[-1]
        i0, r0, r1 = year_ago(inv, end), year_ago(rev, end), rev.get(end)
        year = ttm(rev, end)
        if i0 and i0 > 0 and r0 and r0 > 0 and r1 is not None and year and year > 0:
            gi, gr = (float(inv.iloc[-1]) / i0 - 1) * 100, (float(r1) / r0 - 1) * 100
            big = float(inv.iloc[-1]) >= SAFE["inv_min"] * year
            out["inventory"] = {"inv": round(gi), "rev": round(gr), "small": not big,
                                "warn": bool(big and gi - gr >= SAFE["inv_gap"])}

    # 4) 설비 투자와 감가상각: 지금의 투자가 앞으로 비용으로 돌아오는 크기
    if fresh(dep) and dep.index[-1] in rev.index:
        end = dep.index[-1]
        share = (dep / rev[rev > 0]).dropna() * 100
        s0, d4, r4, c4 = year_ago(share, end), ttm(dep, end), ttm(rev, end), ttm(capex, end)
        if end in share.index and s0 is not None and d4 and d4 > 0 and r4 and r4 > 0 and c4 is not None:
            rise = float(share[end]) - s0
            heavy = c4 >= SAFE["capex_dep"] * d4 and c4 >= SAFE["capex_rev"] * r4
            out["capex"] = {"x": round(c4 / d4, 1), "now": round(float(share[end]), 1),
                            "prev": round(s0, 1), "heavy": bool(heavy),
                            "warn": bool(heavy or rise >= SAFE["dep_rise"])}

    # 5) 재무제표에 적힌 빚: 현금을 뺀 빚을 몇 년 벌어 갚을 수 있는지
    if fresh(cash):
        end = cash.index[-1]
        o4, d4 = ttm(opi, end), ttm(dep, end)
        if end in debt.index and o4 is not None and d4 is not None:
            net, earn = float(debt[end] - cash.iloc[-1]), o4 + d4
            years = round(net / earn, 1) if net > 0 and earn > 0 else None
            out["debt"] = {"net_cash": bool(net <= 0), "years": years,
                           "warn": bool(net > 0 and (earn <= 0 or years > SAFE["debt_years"]))}

    got = [v for v in out.values() if v]
    warns = sum(v["warn"] for v in got)
    burning = bool(out["fcf"] and out["fcf"]["ocf_neg"])       # 본업에서 현금이 빠져나감
    if warns >= 2 or burning:
        level = "warn"
    elif len(got) < 3 or not out["fcf"]:
        level = "unknown"
    else:
        level = "mid" if warns else "ok"
    year_rev = ttm(rev, rev.index[-1]) if fresh(rev) else None
    return {"level": level, "warns": warns, "checked": len(got), "year_rev": year_rev, **out}


# 장부 밖 약정: 미국 증권거래위원회(SEC) 공시에서 회사가 숫자로 표시한 구매 약정.
# 갚을 빚까지 섞어 적는 항목(ContractualObligation 등)은 장부 밖 금액이 아니라서 쓰지 않습니다.
SEC_TAGS = ("PurchaseObligation", "UnrecordedUnconditionalPurchaseObligationBalanceSheetAmount",
            "PurchaseCommitmentRemainingMinimumAmountCommitted")
SEC_UA = {"User-Agent": "setup-screener (personal research script)"}


def _company_key(name: str) -> str:
    """회사 이름 비교용: 'Porch Group, Inc.'와 'PORCH GROUP INC'를 같게 봄."""
    drop = {"inc", "corp", "corporation", "ltd", "limited", "co", "company", "plc", "the", "common", "stock",
            "class", "a", "b", "c", "shares", "ordinary", "sa", "nv", "llc", "de", "new", "group", "holdings"}
    return " ".join(w for w in re.sub(r"[^a-z0-9]+", " ", str(name).lower()).split() if w not in drop)


def _sec_json(path: str) -> dict | None:
    """SEC 무료 자료. 없는 분기·항목은 404라 None."""
    import requests
    time.sleep(0.15)                                 # SEC 제한(1초 10번)보다 천천히
    r = requests.get(f"https://data.sec.gov/{path}", headers=SEC_UA, timeout=30)
    if r.status_code == 404:
        return None
    r.raise_for_status()
    return r.json()


def add_commitments(rows: list[dict]) -> int:
    """재무 점검에 장부 밖 구매 약정 금액을 붙임(표시용). 등급은 바꾸지 않습니다.
    공시에 숫자로 표시하지 않는 회사가 많아, 못 찾은 것은 약정이 없다는 뜻이 아닙니다."""
    targets = [r for r in rows if (r.get("fund") or {}).get("safe", None)
               and r["fund"]["safe"]["level"] != "skip"]
    if not targets:
        return 0
    found: dict[str, dict[int, list]] = {}
    last = pd.Timestamp.now().to_period("Q")
    for tag in SEC_TAGS:
        for back in range(6):                         # 연간 보고서에만 적는 회사가 있어 1년 넘게 거슬러 봄
            q = last - back
            d = _sec_json(f"api/xbrl/frames/us-gaap/{tag}/USD/CY{q.year}Q{q.quarter}I.json")
            for x in (d or {}).get("data", []):
                found.setdefault(_company_key(x["entityName"]), {}).setdefault(x["cik"], []).append(
                    (x["end"], float(x["val"])))
    n = 0
    for r in targets:
        for cik, vals in found.get(_company_key(r["name"]), {}).items():
            info = _sec_json(f"submissions/CIK{cik:010d}.json") or {}
            if r["ticker"] not in [t.replace(".", "-") for t in info.get("tickers", [])]:
                continue                               # 이름만 같은 다른 회사
            end = max(e for e, _ in vals)
            amount = max(v for e, v in vals if e == end)
            if amount <= 0 or (pd.Timestamp.now() - pd.Timestamp(end)).days > 460:
                continue
            rev = r["fund"]["safe"].get("year_rev")
            r["fund"]["safe"]["commit"] = {"usd": round(amount), "end": end,
                                           "rev_pct": round(amount / rev * 100) if rev and rev > 0 else None}
            n += 1
            break
    return n


def _try(ticker: str, what: str, fn):
    """추가 정보 하나를 못 구해도 나머지 실적 줄은 그대로 나오게 함."""
    try:
        return fn()
    except Exception as e:
        print(f"[warn] {what} {ticker}:", e)
        return None


def fundamentals(ticker: str, price: float, sector: str = "") -> dict | None:
    """앱의 '회사 실적' 줄에만 쓰는 참고 정보. 후보 선정·점수·순서에는 쓰지 않습니다.
    못 구하면 None → 앱은 '자료 없음'으로 표시합니다."""
    import yfinance as yf
    try:
        t = yf.Ticker(ticker)
        q = t.quarterly_income_stmt
        if q is None or q.empty:
            return None
        h = t.history(period="2y", auto_adjust=False)
        sp = h["Stock Splits"] if "Stock Splits" in h else pd.Series(dtype=float)
        currency = _report_currency(ticker)
        out = summarize_fundamentals(q, price, currency, sp[sp != 0],
                                     datetime.now(timezone.utc).date())
        if out:
            out["cash"] = _try(ticker, "현금흐름",
                               lambda: summarize_cash(t.quarterly_cash_flow, q, sector))
            out["fwd"] = _try(ticker, "예상 이익",
                              lambda: summarize_forward(t.earnings_estimate, price, currency))
            out["safe"] = _try(ticker, "재무 점검",
                               lambda: summarize_safety(q, t.quarterly_balance_sheet, t.quarterly_cash_flow,
                                                        sector, datetime.now(timezone.utc).date()))
            if out["safe"] and currency != "USD":          # 약정(달러)과 매출의 통화가 다르면 비교하지 않음
                out["safe"]["year_rev"] = None
        return out
    except Exception as e:
        print(f"[warn] 실적 {ticker}:", e)
        return None


# ============================== 5. 실행 ==============================
def fill_sector(r: dict) -> None:
    """미국 상장 목록에는 업종이 없어, 화면에 나올 종목만 Yahoo에서 채움."""
    if r.get("sector") not in (None, "", "nan"):
        return
    import yfinance as yf
    try:
        r["sector"] = yf.Ticker(r["ticker"]).info.get("sector") or ""
    except Exception:
        r["sector"] = ""


def json_safe(x):
    """NaN·무한대가 하나라도 있으면 앱이 data.json 전체를 못 읽으므로 빈 값(null)으로 바꿈."""
    if isinstance(x, dict):
        return {k: json_safe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [json_safe(v) for v in x]
    if isinstance(x, (float, np.floating)):
        return float(x) if math.isfinite(x) else None
    return x


def recorded_after_close(path: Path, as_of: str) -> bool:
    """그날 장이 끝난 뒤 만든 기록이 이미 있는지. 있으면 휴장일 재실행 등으로 덮어쓰지 않습니다."""
    try:
        made = pd.Timestamp(json.loads(path.read_text(encoding="utf-8"))["generated_at"])
    except (OSError, ValueError, KeyError):
        return False
    close = pd.Timestamp(as_of, tz="America/New_York") + pd.Timedelta(
        hours=13 if is_half_day(as_of) else 16)
    return made >= close


def run():
    t0 = time.time()
    uni = get_universe()
    print(f"유니버스 {len(uni)}종목")
    prices = download_prices(uni["ticker"].tolist())
    print(f"가격 데이터 {len(prices)}종목")
    if len(prices) < len(uni) * CFG["min_coverage"]:
        sys.exit(f"주가를 {len(uni)}종목 중 {len(prices)}개만 받아 중단합니다. 앱에는 이전 결과가 그대로 남습니다.")

    # 기준일 = 가장 많은 종목의 마지막 거래일. 거래정지 등으로 그날 주가가 없는 종목은 뺌
    last_bar = pd.Series([d.index[-1] for d in prices.values()]).mode().iloc[-1]
    stale = sorted(t for t, d in prices.items() if d.index[-1] != last_bar)
    prices = {t: d for t, d in prices.items() if d.index[-1] == last_bar}
    if stale:
        print(f"{last_bar:%Y-%m-%d} 주가가 없어 뺀 종목 {len(stale)}개:", ", ".join(stale[:30]))

    rs = pd.Series({t: rs_raw(d["Close"]) for t, d in prices.items()}).dropna()
    rs_rank = rs.rank(pct=True) * 99

    meta = uni.set_index("ticker")
    rows, zg_rows, pp_rows, lk_rows, fails, pins = [], [], [], [], [], {}
    for t, d in prices.items():
        if t not in rs_rank:
            continue
        try:
            pin = pinned_after_jump(d)
            if pin:
                m = meta.loc[t]
                pins[t] = {"ticker": t, "name": str(m["name"]), **pin}
        except Exception as e:
            print(f"[warn] 가격 묶임 {t}:", e)
        try:
            z = zanger_check(d, float(rs_rank[t]))
            if z:
                m = meta.loc[t]
                z.update({"ticker": t, "name": str(m["name"]),
                          "sector": str(m["sector"] or ""), "index": m["index"]})
                zg_rows.append(z)
        except Exception as e:
            print(f"[warn] 잰거 {t}:", e)
        try:
            p = pocket_check(d, float(rs_rank[t]))
            if p:
                m = meta.loc[t]
                p.update({"ticker": t, "name": str(m["name"]),
                          "sector": str(m["sector"] or ""), "index": m["index"]})
                pp_rows.append(p)
        except Exception as e:
            print(f"[warn] 포켓 피벗 {t}:", e)
        try:
            k = luk_check(d, float(rs_rank[t]))
            if k:
                m = meta.loc[t]
                k.update({"ticker": t, "name": str(m["name"]),
                          "sector": str(m["sector"] or ""), "index": m["index"]})
                lk_rows.append(k)
        except Exception as e:
            print(f"[warn] 풀백 {t}:", e)
        try:
            f = failed_breakout(d, float(rs_rank[t]))
            if f:
                m = meta.loc[t]
                f.update({"ticker": t, "name": str(m["name"]), "index": m["index"]})
                fails.append(f)
        except Exception as e:
            print(f"[warn] 2B {t}:", e)
        try:
            res = analyze(d, float(rs_rank[t]))
        except Exception as e:
            print(f"[warn] {t}:", e)
            continue
        if res and res["score"] >= CFG["min_score"]:
            m = meta.loc[t]
            res.update({"ticker": t, "name": str(m["name"]),
                        "sector": str(m["sector"] or ""), "index": m["index"]})
            rows.append(res)

    # 하루 급등 뒤 가격이 묶인 종목은 모든 목록에서 빼고, 무엇을 뺐는지 따로 남김
    near = {r["ticker"] for r in rows + pp_rows + lk_rows} | {
        r["ticker"] for r in zg_rows
        if r["kind"] == "watch" or (r["r"] >= CFG["min_r"] and r["vol_x"] >= 1.4)}
    pinned = [pins[t] for t in sorted(near) if t in pins]
    rows = [r for r in rows if r["ticker"] not in pins]
    zg_rows = [r for r in zg_rows if r["ticker"] not in pins]
    pp_rows = [r for r in pp_rows if r["ticker"] not in pins]
    lk_rows = [r for r in lk_rows if r["ticker"] not in pins]

    rows.sort(key=lambda x: x["score"], reverse=True)

    # 실적 발표일 확인 (후보만)
    KNOWN_EARNINGS.update(load_known_earnings())
    details_ok = yahoo_details_ok()
    today = datetime.now(timezone.utc).date()
    final = []
    for r in rows:
        ed = next_earnings(r["ticker"])
        r["earnings"] = ed.isoformat() if ed else None
        fill_sector(r)
        if ed and trading_days_until(ed, today) <= CFG["earnings_block_days"]:
            continue
        final.append(r)
        if len(final) >= CFG["max_results"]:
            break

    # 잰거 돌파 / 돌파 대기: 실적 발표 10거래일 이내면 '실적 임박' 표시 후 뒤로 보냄
    def _earn(r):
        ed = next_earnings(r["ticker"])
        r["earnings"] = ed.isoformat() if ed else None
        fill_sector(r)                         # 금융회사는 현금흐름을 계산하지 않으므로 꼭 필요
        r["earnings_soon"] = bool(ed and trading_days_until(ed, today) <= CFG["earnings_block_days"])
        return r

    breakouts = [r for r in zg_rows if r["kind"] == "breakout" and r["r"] >= CFG["min_r"]
                 and r["vol_x"] >= 1.4]               # 오닐 기준(+40%) 미만 돌파는 생략
    breakouts.sort(key=lambda r: (not r["zanger"], r["chase"], -r["vol_x"]))
    breakouts = [_earn(r) for r in breakouts[:CFG["max_results"]]]
    breakouts.sort(key=lambda r: (not r["zanger"], r["chase"] or r["earnings_soon"], -r["vol_x"]))
    watch = [r for r in zg_rows if r["kind"] == "watch"]
    watch.sort(key=lambda r: (r["gap_pct"], -r["rs_rank"]))
    watch = [_earn(r) for r in watch[:CFG["zg_max_watch"]]]
    watch.sort(key=lambda r: (r["earnings_soon"], r["gap_pct"]))

    # 포켓 피벗: 회사 실적까지 통과한 종목만 최대 10개
    pockets, checked = pick_pockets(pp_rows, today)
    print(f"포켓 피벗 차트 통과 {len(pp_rows)}개, 회사 실적 확인 {checked}개, 최종 {len(pockets)}개")

    # 마틴 록 풀백: 기술 성장주만. 9·21·50 EMA가 가까이 모인 순. 실적 발표가 가까우면 뺌
    lk_rows.sort(key=lambda r: (r["spread_pct"], -r["rs_rank"], r["ticker"]))
    luks = []
    for r in lk_rows:
        if len(luks) >= CFG["lk_max_results"]:
            break
        if luk_company(r) and not _earn(r)["earnings_soon"]:
            luks.append(r)
    print(f"풀백 차트 통과 {len(lk_rows)}개, 최종 {len(luks)}개")

    # 회사 실적(참고용): 목록과 순서가 모두 정해진 뒤에 붙이기만 함
    shown = final + breakouts + watch + pockets + luks
    for r in shown:
        if r.get("kind") in ("pocket", "luk"):     # 고를 때 이미 확인함
            continue
        r["fund"] = fundamentals(r["ticker"], r["price"], r.get("sector") or "")
    details_ok = details_ok and yahoo_details_ok(waits=(0,))      # 도중에 끊긴 경우도 잡음
    unknown = sum(r["earnings"] is None for r in shown)
    print(f"발표일·회사 정보 {'정상' if details_ok else '받지 못함'}, 발표일 모름 {unknown}/{len(shown)}개")
    funds = [r["fund"] for r in shown if r["fund"]]
    print(f"회사 실적 {len(funds)}/{len(shown)}개, 예상 PER {sum(bool(f['fwd']) for f in funds)}개, "
          f"현금 {sum(bool(f['cash']) for f in funds)}개, "
          f"재무 점검 {sum(bool(f['safe']) for f in funds)}개")

    committed = _try("SEC", "장부 밖 약정", lambda: add_commitments(shown))
    print(f"장부 밖 약정 {'받지 못함' if committed is None else f'{committed}개'}")

    # 돌파 단계(표시용): 이것도 목록과 순서를 바꾸지 않음
    add_stages(shown, last_bar)
    print(f"돌파 단계 {sum(bool(r['base']) for r in shown)}/{len(shown)}개")

    # 2B 경고: 최근 돌파부터, 잰거(3배) 돌파 먼저
    fails.sort(key=lambda r: (not r["listed"], r["days"], not r["zanger"], -r["vol_x"]))

    payload = {
        "as_of": pd.Timestamp(last_bar).strftime("%Y-%m-%d"),
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "universe": len(prices),
        "requested": len(uni),
        "sources": SOURCES,
        "count": len(final),
        "rules": CFG,
        "market": market_state(last_bar),
        "items": final,
        "breakouts": breakouts,
        "watch": watch,
        "pockets": pockets,
        "luks": luks,
        "luks_chart": len(lk_rows),            # 차트 조건만 통과한 종목 수
        "luk_market": luk_market(last_bar),
        "details_ok": details_ok,              # False면 앱이 발표일·포켓 피벗을 믿지 말라고 알림
        "pockets_chart": len(pp_rows),         # 차트 조건만 통과한 종목 수
        "fails": fails,
        "pinned": pinned,
    }
    OUT_DIR.mkdir(exist_ok=True)
    HIST_DIR.mkdir(exist_ok=True)
    txt = json.dumps(json_safe(payload), ensure_ascii=False, indent=1, default=str, allow_nan=False)
    (OUT_DIR / "data.json").write_text(txt, encoding="utf-8")
    hist = HIST_DIR / f"{payload['as_of']}.json"
    if recorded_after_close(hist, payload["as_of"]):
        print(f"{hist.name} 기록이 이미 있어 그대로 둡니다(앱 화면만 갱신).")
    else:
        hist.write_text(txt, encoding="utf-8")
    print(f"완료: {len(final)}개 후보, 돌파 {len(breakouts)}개, 대기 {len(watch)}개, 포켓 피벗 {len(pockets)}개, 풀백 {len(luks)}개, 2B 경고 {len(fails)}개, 가격 묶임 제외 {len(pinned)}개, "
          f"{time.time() - t0:.0f}초")


if __name__ == "__main__":
    run()
