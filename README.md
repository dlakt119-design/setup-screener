# 오늘의 셋업 — 장 마감 스크리너 + 모바일 앱

매일 미국 장 마감 뒤 S&P500, 나스닥100, 러셀2000 종목(약 2,500개)을 Yahoo 무료 데이터로 스캔합니다.
추세 눌림목 셋업을 골라 진입가, 목표가, 손절가와 점수를 붙여 폰 앱에 띄워 줍니다.
모든 구성 요소가 무료입니다(GitHub Actions + GitHub Pages).

## 구조
```
screener.py               스캔 엔진 (규칙·점수·가격 계산)
.github/workflows/daily.yml  매일 자동 실행 (화~토 한국시간 07:30)
docs/                     모바일 앱 (홈 화면에 설치하는 웹앱, PWA)
  index.html  data.json  manifest.json  sw.js  아이콘
history/                  날짜별 결과 저장 (나중에 성과 검증용)
tickers/                  종목 목록을 못 가져올 때 쓰는 수동 CSV (선택)
```

## 설치 (PC에서 10분 정도)
1. github.com에 가입하고 **새 저장소(New repository)**를 만듭니다. Public으로 만들어야 Pages가 무료입니다.
2. 이 폴더의 파일을 **전부** 업로드합니다(“Add file → Upload files”). 이때 `.github` 폴더도 꼭 포함하세요.
3. 저장소 **Settings → Actions → General → Workflow permissions**에서 “Read and write permissions”를 선택하고 저장합니다.
4. **Settings → Pages**에서 Source를 “Deploy from a branch”, Branch를 `main`, 폴더를 `/docs`로 지정하고 저장합니다.
5. **Actions 탭 → daily-scan → Run workflow**로 첫 스캔을 돌립니다. 10~20분쯤 걸립니다.
6. 폰에서 `https://<아이디>.github.io/<저장소이름>/`에 접속합니다.
   - 아이폰(Safari): 공유 버튼 → **홈 화면에 추가**
   - 안드로이드(Chrome): 메뉴 → **앱 설치** 또는 **홈 화면에 추가**

그다음부터는 매일 아침 자동으로 갱신됩니다.

## 규칙 바꾸기
`screener.py` 맨 위의 `CFG` 값만 고치면 됩니다.

| 항목 | 기본값 | 의미 |
|---|---|---|
| pullback_days_min/max | 3 / 10 | 눌림 기간(일) |
| pullback_max_depth | 0.15 | 고점 대비 최대 하락폭 |
| dryup_ratio | 0.60 | 눌림 구간 거래량 ÷ 50일 평균 (이하일 때 “거래량 수축” 태그) |
| max_risk | 0.08 | 진입~손절 최대 8% (오닐 규칙) |
| min_r | 2.5 | 최소 손익비 |
| target_mode | measured | `measured`: 고점 + (고점 − 눌림저점), `fixed`: 진입 + fixed_r × R |
| earnings_block_days | 14 | 실적 발표까지 이 일수 이내면 제외 |
| zg_pivot_days | 60 | 잰거 돌파가: 직전 60거래일 최고가 |
| zg_vol_mult | 3.0 | 돌파일 거래량 ÷ 50일 평균 (이상이면 “🔥 잰거 돌파”) |
| zg_max_extend | 0.05 | 돌파가보다 5% 넘게 오르면 “추격 금지” |
| zg_watch_within | 0.05 | 돌파가 아래 5% 이내면 “돌파 대기” 목록 |

### 잰거 돌파 탭
- **🔥 돌파**: 마지막 거래일에 돌파가를 처음 넘은 종목. 거래량 배수·돌파가·돌파가 대비 상승률을 크게 보여 줍니다.
  초록 = 조건 충족, 주황 = 추격 금지(+5% 초과)나 실적 임박.
- **돌파 대기**: 돌파가 바로 아래 종목. “4% 남음 · 필요 거래량 6,915만 주”처럼 한 줄로 보여 줍니다.
- 카드의 “매도 기준”을 누르면 잰거식 매도 기준(산 날 안 오르면 정리, +15~20% 일부 매도, 21일 EMA 이탈 시 나머지 매도)이 나옵니다.
- 성과 비교: `python tools/backtest_zanger.py` (S&P500 과거 돌파를 거래량 배수별로 비교)
| min_score | 50 | 이 점수 미만은 숨김 |

### 점수 (100점)
추세 템플릿 25 · 상대강도 25 · 눌림 품질 20 · 거래량 수축 15 · 변동성 수축 15

### 가격
- 진입가: 마지막 거래일 고가 × 1.001 (다음 날 이 가격을 넘으면 매수하는 buy stop)
- 손절가: 눌림 구간 최저가 − 0.1 ATR
- 확인 조건: 진입일 거래량이 50일 평균 +40% 이상 (앱의 “점수 상세”에 필요 거래량 표시)

## 알아둘 점
- Yahoo 데이터(yfinance)는 비공식이라 가끔 막히거나 구조가 바뀝니다. 실패하면 `pip install -U yfinance`로 버전을 올려 보세요.
- 러셀2000 목록은 iShares IWM 보유종목 파일에서 가져옵니다. 실패하면 `tickers/`에 `ticker,name,sector,index` 형식의 CSV를 넣어 두면 됩니다.
- GitHub 예약 실행은 몇 분에서 수십 분 늦게 시작될 수 있습니다.
- “채택” 기록은 각 폰의 브라우저 안에만 저장됩니다.
- Public 저장소라서 주소를 아는 사람은 누구나 목록을 볼 수 있습니다.
- 이 도구는 규칙에 맞는 후보를 고를 뿐이고 투자 권유가 아닙니다. `history/`에 쌓인 결과로 실제 성과를 검증해 보세요.
