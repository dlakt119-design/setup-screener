"""
"시장 상태"(지수와 200일선, 신고가 종목 수 등)가 나쁠 때 앱 후보의 성적도 나빴는지 확인합니다.

Yahoo 일봉(2005년~)에서 screener.py 와 같은 규칙의 눌림목·돌파 후보를 과거에서 다시 찾고,
신호 날의 시장 상태별로 그 뒤 매매 성적(손절 / 목표 / 20거래일 청산)을 비교합니다.
 - 눌림목: 다음 날 진입가를 넘으면 매수. 보유 중에 나온 같은 종목의 신호는 셈하지 않음
 - 돌파: 60일 고점 돌파, 거래량 1.4배 이상, 다음 날 시가 매수, 목표 +20%
한계: 지금의 S&P500 종목만 써서 사라진 회사가 빠져 있고(성적이 실제보다 좋게 나옴),
      실적 발표일 제외와 최소 주가 $10 조건, 거래 비용은 반영하지 않습니다.

실행:  python tools/backtest_market.py  [받아 둔 가격.parquet]     (처음엔 다운로드에 5분쯤)
"""
from __future__ import annotations

import io
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import screener as S  # noqa: E402

CFG = S.CFG
HOLD = 20
IDX = ["SPY", "QQQ", "IWM"]
SP500 = "https://raw.githubusercontent.com/datasets/s-and-p-500-companies/main/data/constituents.csv"
G, RS = {}, None


def download() -> pd.DataFrame:
    import requests
    import yfinance as yf
    t = pd.read_csv(io.StringIO(requests.get(SP500, timeout=30).text))["Symbol"]
    t = t.str.replace(".", "-", regex=False).tolist() + IDX
    out = []
    for i in range(0, len(t), 100):
        d = yf.download(t[i:i + 100], start="2005-01-01", auto_adjust=True,
                        group_by="ticker", progress=False)
        for x in t[i:i + 100]:
            if x in d.columns.get_level_values(0) and d[x]["Close"].notna().any():
                e = d[x].dropna(how="all")[["Open", "High", "Low", "Close", "Volume"]].reset_index()
                out.append(e.assign(t=x))
        time.sleep(2)
    return pd.concat(out)


def rs(c): return .4*(c/c.shift(63)-1)+.2*(c/c.shift(126)-1)+.2*(c/c.shift(189)-1)+.2*(c/c.shift(252)-1)


def sim(o,h,l,c,i0,entry,stop,target,intraday):
    """i0 매수일. 손절 우선(보수적), 갭이면 시가로 체결."""
    n=len(c)
    for k in range(i0,min(i0+HOLD,n)):
        op=entry if k==i0 else o[k]
        if l[k]<=stop: return min(op,stop),k
        if h[k]>=target and not(k==i0 and intraday): return max(op,target),k
    k=min(i0+HOLD,n)-1; return c[k],k

def work(t):
    """한 종목의 과거 눌림목(pb)·돌파(bo) 후보와 매매 결과."""
    d=G[t]; o,h,l,c,v=(d[k] for k in ("Open","High","Low","Close","Volume")); r=RS[t].reindex(d.index)
    s50,s150,s200=(c.rolling(n).mean() for n in(50,150,200)); e10=c.ewm(span=10).mean(); e21=c.ewm(span=21).mean()
    a=S.atr(d); vol50=v.rolling(50).mean(); hi=h.rolling(252).max(); lo=l.rolling(252).min()
    liq=c*vol50>=CFG["min_dollar_vol"]
    tt=[(c>s150)&(c>s200),s150>s200,s200>s200.shift(21),(s50>s150)&(s150>s200),c>s50*.97,c>=lo*1.3,c>=hi*.75,r>=CFG["min_rs_rank"]]
    pre=(liq&tt[0]&tt[1]&tt[3]&tt[6]&(c>=e21-a)&r.notna()).values; cnt=sum(x.astype(int) for x in tt).values
    O,H,L,CL,V,A,V5=(x.values for x in(o,h,l,c,v,a,vol50)); E10,E21=e10.values,e21.values; R=r.values
    rows=[]; busy=-1
    for i in np.where(pre)[0]:
        if i<252 or i<=busy or i+1+HOLD>=len(d): continue
        w=H[i-10:i+1]; hp=i-10+int(np.argmax(w)); sh=w.max(); days=i-hp
        if not 3<=days<=10: continue
        dep=(sh-CL[i])/sh
        if dep>.15 or dep<.02: continue
        if sh/L[max(0,hp-30):hp+1].min()-1<CFG["prior_runup_min"]: continue
        pl=L[hp+1:i+1].min(); at=A[i]; ent=H[i]*1.001; st=pl-.1*at; risk=(ent-st)/ent
        if risk<=0 or risk>CFG["max_risk"]: continue
        tg=sh+(sh-pl); rm=(tg-ent)/(ent-st)
        if rm<CFG["min_r"]: continue
        dist=min(abs(pl-E10[i]),abs(pl-E21[i]))/at; dry=V[hp+1:i+1].mean()/V5[i]; ac=at/A[i-29] ; ti=(H[i-2:i+1].max()-L[i-2:i+1].min())/CL[i]
        cl=S.clamp
        sc=25*cnt[i]/8+25*cl(R[i]/100)+20*(.6*(1-cl(abs(dep-.075)/.075))+.4*(1-cl(dist/1.5)))+15*cl((1-dry)/.6)+15*(.5*cl((1.2-ac)/.5)+.5*cl((.08-ti)/.06))
        if sc<CFG["min_score"]: continue
        trig=H[i+1]>=ent
        if not trig: rows.append((t,d.index[i],"pb",sc,rm,ent,st,np.nan,np.nan,risk,False)); continue
        f=max(O[i+1],ent); x,k=sim(O,H,L,CL,i+1,f,st,tg,True); busy=k
        rows.append((t,d.index[i],"pb",sc,rm,ent,st,x/f-1,(x-f)/(f-st),risk,True))
    # 돌파
    piv=h.shift(1).rolling(60).max(); vp=v.shift(1).rolling(50).mean()
    ok=((c>piv)&(c.shift(1)<=piv)&(c>s50)&(c>s200)&(r>=70)&(c*vp>=CFG["min_dollar_vol"])&(v/vp>=1.4)).values
    for i in np.where(ok)[0]:
        if i<252 or i+1+HOLD>=len(d): continue
        if 60-1-int(np.argmax(H[i-60:i]))+1<5: continue
        f=O[i+1]; st=max(L[i]*.995,f*.92)
        if f<=st: continue
        x,k=sim(O,H,L,CL,i+1,f,st,f*1.2,False)
        rows.append((t,d.index[i],"bo",0,0,f,st,x/f-1,(x-f)/(f-st),(f-st)/f,True))
    return rows


def market_states(px: pd.DataFrame) -> pd.DataFrame:
    """날짜별 시장 상태 후보 정의 (True = 좋음). 그날 종가까지의 정보만 사용."""
    W = lambda k: px.pivot(index="Date", columns="t", values=k)
    C, H, L = W("Close"), W("High"), W("Low")
    I = C[IDX]
    C, H, L = (x.drop(columns=IDX) for x in (C, H, L))
    ma = lambda n: I.rolling(n).mean()
    div = lambda a, b: a.sum(axis=1) / b.sum(axis=1).astype(float).replace(0, np.nan)
    hi, lo, s200 = H.rolling(252).max(), L.rolling(252).min(), C.rolling(200).mean()
    net = div(H >= hi, hi.notna()) - div(L <= lo, lo.notna())
    lead = rs(C).rank(axis=1, pct=True) >= .8
    D = pd.DataFrame({
        "SPY>200일선": I.SPY > ma(200).SPY,
        "SPY>50·200일선": (I.SPY > ma(200).SPY) & (I.SPY > ma(50).SPY),
        "지수 3개 중 2개>200일선": (I > ma(200)).sum(axis=1) >= 2,
        "신고가>신저가(10일평균)": net.rolling(10).mean() > 0,
        "절반 이상 종목>200일선": div(C > s200, s200.notna()) > .5,
        "주도주 절반이 고점 5%이내": div((C >= hi * .95) & lead, lead) >= .5})
    D["SPY>200 & 신고가>신저가"] = D.iloc[:, 0] & D.iloc[:, 3]
    return D[hi.notna().sum(axis=1) > 200]


def boot(x, k, B=2000):
    """달 단위로 다시 뽑은 평균 차이의 95% 구간(%p)."""
    g = x.groupby(["m", k]).ret.agg(["sum", "size"]).unstack(fill_value=0).values.astype(float)
    s = g[np.random.default_rng(0).integers(len(g), size=(B, len(g)))].sum(1)
    return np.nanpercentile(s[:, 1] / s[:, 3] - s[:, 0] / s[:, 2], [2.5, 97.5]) * 100


def main():
    global RS
    px = pd.read_parquet(sys.argv[1]) if len(sys.argv) > 1 else download()
    G.update({t: g.set_index("Date")[["Open", "High", "Low", "Close", "Volume"]].dropna()
              for t, g in px.groupby("t")})
    T = [t for t in G if t not in IDX and len(G[t]) > 300]
    RS = pd.DataFrame({t: rs(G[t].Close) for t in T}).rank(axis=1, pct=True) * 99
    with Pool() as p:                       # 리눅스·맥(fork) 기준
        rows = [x for r in p.imap_unordered(work, T, chunksize=8) for x in r]
    ev = pd.DataFrame(rows, columns="t date kind score r entry stop ret R risk filled".split())
    D = market_states(px)
    ev = ev[ev.filled & (ev.risk > .005) & ev.date.isin(D.index)].join(D, on="date")
    ev["m"], y = ev.date.dt.to_period("M"), ev.date.dt.year
    print(f"기간 {ev.date.min():%Y-%m-%d} ~ {ev.date.max():%Y-%m-%d}")
    for kd, nm in (("pb", "눌림목"), ("bo", "돌파")):
        for pn, m in (("전체", y > 0), ("2006~15", y <= 2015), ("2016~", y > 2015), ("2008 제외", y != 2008)):
            x = ev[(ev.kind == kd) & m]
            print(f"\n[{nm} · {pn}] {len(x)}건")
            for k in D:
                g, q = x[x[k]].ret * 100, x[~x[k]].ret * 100
                a, b = boot(x, k)
                print(f"  {k}: 좋음 {len(g)}건 {g.mean():.2f}% | 나쁨 {len(q)}건 {q.mean():.2f}%"
                      f" | 차이 {g.mean() - q.mean():.2f}%p [{a:.2f}, {b:.2f}]")


if __name__ == "__main__":
    main()
