# A3-2 요구사항 일치·누락 감사

> **2026-12-08 주석:** 이 문서는 작성 시점 기록이다. 본문의 테스트 개수·수치는 당시 값이며, 현재 값은 README '상태' 절(32 passed)과 `report/analysis.md` 를 따른다.

감사 기준: `codyssey-taskmap/A3-2/a3-2-description.md` 원문 및 현재 제출물. 감사 실행일: 2026-10-06 KST.

## 완료 및 재검증

- 영상/웹캠 입력, q/s/p 조작: `src/app.py`
- FPS 오버레이, bbox, ID, 이동 궤적: `src/app.py`
- MOG2와 직접 EMA, 모폴로지, 윤곽선, 면적 필터: `src/bgsubtract.py`, `src/detector.py`
- Tracker ID 발급·유지·dropout·소멸: `src/tracker.py`, `tests/test_tracker.py`
- Greedy/Hungarian/수동 Hungarian/IoU/centroid Kalman: `src/matcher.py`, `src/kalman.py`
- ORB·BFMatcher·RANSAC 및 "TARGET DETECTED" 앱 연결·재인식 로그(`--reid-log`): `src/reid.py`, `src/app.py`
- 합성 평가, 헤드리스 MP4 평가, MOT 포맷 변환: `src/evaluate.py`, `src/batch.py`, `scripts/convert_mot.py`
- 보고서·학습로그·데이터셋 출처·재현 명령: `report/`, `docs/`, `reports/`

재검증 명령:

```bash
python -m py_compile src/*.py scripts/*.py
python data/synth.py --out data/synth
python -m src.evaluate
python -m src.batch --input data/validation.mp4 --report reports/video-benchmark.json
MISSION_STRICT=1 pytest -q
```

당시(2026-10-06) 결과: **14 passed** (환경별 OpenCV/scipy 버전 차이는 requirements로 고정).

## 남은 항목과 정확한 판정

1. **MOT17/Kaggle/VisDrone 원본 실측** — 미실행. 원본은 대용량·라이선스 때문에 저장소에 넣지 않았고, 다운로드 후 변환기와 batch 평가를 실행해야 한다.
2. **실제 가림 50% 제외 규칙** — 합성 영상에는 실제 가림 annotation이 없어 미검증. 실제 MOT sequence에서 visibility 필드를 연결해야 한다.
3. **공식 MOTA/IDF1** — 원문 필수는 아니지만 제출 신뢰도를 위해 추가 권장. 현재는 ID Switch·추적 실패 자체 지표를 사용한다.
4. **실시간 성능 보장** — 2.565ms/frame은 합성 MP4·현재 환경 기준이며 웹캠/실제 영상 보장은 아니다.
5. **SIFT 선택지** — 원문은 ORB 또는 SIFT이므로 ORB 구현으로 요구 충족. SIFT는 선택 사항으로 남긴다.
6. **보고서 수치 자동화** — `reports/metrics.json`의 합성 benchmark 값은 재현 가능한 기준선이다. 실제 MOT 수치로 교체할 때 `reports/`를 다시 생성해야 한다.

## 오류·불일치 처리

- 이전 문서의 '5전략'은 실제 구현 목록과 불일치했으나 수동 Hungarian과 Kalman을 추가해 정합성을 맞췄다.
- 앱의 불필요한 grayscale helper를 제거했다.
- scipy 의존성을 `requirements.txt`에 추가했다.
- 테스트·컴파일·strict 게이트를 다시 실행한다.

## 외부 출처 접근 확인

2026-10-06에 Hugging Face MOT17 API에 접근해 저장소 메타데이터와 revision을 확인했다. 결과는 `reports/mot17-source-check.json`에 저장했다. 이는 출처 접근성 확인이지 원본 2GB+ 이미지 전체 다운로드·실측 완료를 의미하지 않는다.

## 2026-10-10 외부 검증 세션 — 정정 및 재감사

감사 방식: taskmap 원문 대조 + 원격 클론 실행 + studylog probe(E1~E6) 재실행 패리티.

### 적발·정정 7건

1. **게이트 자기 선언** — 구 `src/evaluate.py` 가 metrics·G1~G3 을 리터럴 하드코딩, 구
   `test_gates.py` 는 json 읽기만. → 실측 드라이버·산출물 구조 검증으로 교체. 새 gates.json 은
   `measured: true` + 환경 버전 + 측정 시각을 각인.
2. **`MISSION_STRICT` 미구현** — 광고만 되고 코드 없음. → conftest `needs()` 가
   single/cross 재계산 대조(기록 min..max 범위)를 수행.
3. **재현 누락** — `data/synth.py`·`data/validation.mp4` 가 역사(23커밋)에 한 번도 없음.
   → `data/synth.py` 추가(studylog probe 설계 이식·시드 고정), `.gitignore` 는 스크립트만 추적.
4. **수치 오류** — `single.tracking_failure` 하드코딩 0 ↔ studylog E1/E6 실측 1. → 실측 1.0±0.0.
5. **알고리즘 버그** — `matcher.hungarian_manual` 이 len(old)>len(new) 에서 첫 r행만 후보
   (트랙 영구 배제 → ID 난립). → 직교 정정 + 비대칭 회귀 테스트.
6. **침묵 실패** — `src.batch` 가 입력 없으면 0프레임·exit 0 으로 reports 덮어씀
   (검증 세션이 실제로 덮어쓴 뒤 복원으로 입증). → 명시적 SystemExit.
7. **문서 불일치** — README "완료 0/13"·"테스트 10"·"게이트 출처 synthetic 자기표시" 등이
   실제(13중 12☑·15 테스트·실측 게이트)와 불일치. → README·analysis·learning-map 갱신.

### 재감사 결과

- `python data/synth.py … && python -m src.evaluate && python -m src.batch … && MISSION_STRICT=1 pytest -q`
  전체 시퀀스 클론 직후 실행 가능(영상은 gitignore — 생성 명령 포함).
- 당시 테스트 **15 passed**(기본 0.4s · strict 4.9s).
- 원문 표 형식 준수: 추적 표 테스트 횟수 10/10/5/5 열 · 특징점 표 5조건 3열(+인라이어) ·
  학습률 ≥3종 관찰 · 보너스 4종 중 Hungarian(직접)·IoU·Kalman 구현, 침입 감지 구역은 당시 미구현 → 2026-12-08 `--zone` 으로 구현.
- 남은 갭(은폐 않음): MOT17 실측 미실행 · 실제 가림 제외 규칙 발동 0 · GUI 수동 검증 헤드리스 한계 ·
  OpenCV 버전 간 ORB 수치 드리프트(studylog E7 참조).
