# 🔒 락업 체크 (Lock-up Check)

내 계좌 종목의 '숨은 매도 물량'을 미리 알려주는 개인투자자용 AI 리스크 코치

- 접속 비밀번호: `kmis`
- 기능: 내 종목 진단(신호등 등급) · 락업 캘린더 · 유사 사례 비교(k-NN) · 설명 가능한 AI(SHAP) · 물량 소화 시뮬레이션 · 1페이지 PDF 리포트 · 시장 인사이트(이벤트 스터디) · 예탁결제원 보호예수 CSV 연동

## 실행
```bash
pip install -r requirements.txt
streamlit run app.py
```

## 데이터 만들기
- **공공데이터포털 API (권장):** `데이터수집_안내.md` 참고
  (금융위원회_주식시세정보 + 한국예탁결제원 주식정보·기업정보서비스 → 실제 해제일·해제 물량·해제 주체)
- **대체 경로:** KRX 시세 공개 데이터셋
  ```bash
  git clone https://github.com/FinanceData/marcap.git /tmp/marcap
  python scripts/build_dataset.py --marcap /tmp/marcap/data
  python scripts/train_model.py
  ```

## 폴더 구조
```
app.py                  Streamlit 앱 (화면)
lib/core.py             데이터 로딩·등급·유사 사례·SHAP·물량 소화 계산
lib/report.py           PDF 리포트 생성
scripts/fetch_public_data.py  공공데이터포털 API 수집 (이어받기 지원)
scripts/build_dataset.py  시세·보호예수 → 상장·해제 이벤트·이벤트 스터디 데이터
scripts/train_model.py    리스크 등급 모델 학습·검증
data/, models/          앱이 바로 쓰는 스냅샷 (시세 기준일은 data/META.txt)
fonts/                  나눔고딕 (PDF·차트 한글용, SIL OFL)
```

※ 본 서비스는 투자 권유가 아닌 정보 제공을 목적으로 합니다.
