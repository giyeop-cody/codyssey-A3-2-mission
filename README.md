# A3-2 — 영상 속 움직임 추적 (미션 제출물)

> 처음 보는 분은 **[한눈에 보기 설명서](docs/설명서.md)** 부터 읽으세요 — 과제·제출물·코드를 쉬운 말로 정리했습니다.


<!-- codyssey-links:start -->
## 🔗 Codyssey 연결

| 항목 | 링크 |
|---|---|
| **과제** | **A3-2** — 영상 속 움직이는 사람·물건을 따라가며 표시해주기 · 심화(Advanced) 「AI/SW 심화」 · 컴퓨터 비전(CV) · 80h |
| 미션 원문 (정의서) | [`A3-2/a3-2-description.md`](https://github.com/giyeop-cody/codyssey-taskmap/blob/main/A3-2/a3-2-description.md) · [`A3-2-mission.jpg`](https://github.com/giyeop-cody/codyssey-taskmap/blob/main/A3-2/a3-2-mission.jpg) · [`meta.json`](https://github.com/giyeop-cody/codyssey-taskmap/blob/main/A3-2/meta.json) |
| 이 과제 연결 카드 | [`A3-2/links.md`](https://github.com/giyeop-cody/codyssey-taskmap/blob/main/A3-2/links.md) |
| 전체 연결 대장 | [`LINKS.md`](https://github.com/giyeop-cody/codyssey-taskmap/blob/main/LINKS.md) · 진행 현황 [`PROGRESS.md`](https://github.com/giyeop-cody/codyssey-taskmap/blob/main/PROGRESS.md) · [원문 API URL 41개](https://github.com/giyeop-cody/codyssey-taskmap/blob/main/codyssey-all-urls.md) |
| 과정 허브 | [codyssey-A-studylog-hub](https://github.com/giyeop-cody/codyssey-A-studylog-hub) `missions/A3-2/` · `repos/A3-2/` 서브모듈 |
| 통합 레포 | [codyssey](https://github.com/giyeop-cody/codyssey) → `A3-2/`(제출물) · `A3-2-studylog/`(학습기록) 서브모듈 |
| A→M 연결 | [codyssey-AI-Applied](https://github.com/giyeop-cody/codyssey-AI-Applied) '다음 단계 (M 과정 연결)' |
| 같은 과제의 다른 레포 | <sub>학습기록(스터디)</sub> [giyeop-cody/codyssey-A3-2-studylog](https://github.com/giyeop-cody/codyssey-A3-2-studylog) 🔒 |
| 같은 과목 다른 과제 | [A3-1](https://github.com/giyeop-cody/codyssey-taskmap/blob/main/A3-1/links.md) |

> 🔒 = 비공개 레포. 상태·pin 커밋은 연결 카드와 `PROGRESS.md` 에 있다. 이 표는 2026-10-10 기준이며 미션 원문 3종은 원본 데이터라 진행 상태를 쓰지 않는다.
<!-- codyssey-links:end -->

- 학습·계획·결정 기록: [codyssey-A3-2-studylog](https://github.com/giyeop-cody/codyssey-A3-2-studylog)
- 이 레포의 일정·게이트: [`docs/learning-map.md`](docs/learning-map.md) (hub에서 발췌 · 2026-10-10 검증 세션이 실측 근거로 수동 갱신 — 생성기 재동기 시 이 판이 기준)
- 과정 전체: [codyssey-A-studylog-hub](https://github.com/giyeop-cody/codyssey-A-studylog-hub)

## 실행

```bash
pip install -r requirements.txt
python data/synth.py --out data/synth --video data/validation.mp4   # 결정론적 시나리오+검증 영상 생성
python -m src.evaluate        # 4시나리오 10/10/5/5 시행 실측 → reports/metrics.json·gates.json
python -m src.batch --input data/validation.mp4 --report reports/video-benchmark.json
python scripts/demo_reid_zone.py    # 재인식 로그·침입 구역 시연 → reports/reid-log.csv·zone-log.csv
python -m pytest -q                 # 산출물 구조·정합성 검사(44개)
MISSION_STRICT=1 python -m pytest -q  # + single/cross 재계산 대조(불일치 시 실패)
python -m src.app --input 영상.mp4 --reference 타겟.png --zone 100,50,300,250 \
    --reid-log reports/reid-log-real.csv --zone-log reports/zone-log-real.csv --snapshot-dir snapshots
```

`reports/*.json` 의 **계측 카운트**(scenarios·matching·reid·detections·tracks) 는 커밋 사본과
재실행이 바이트 동일해야 한다(신규 클론에서 2026-10-10 확인). 시각(wall-clock)·타임스탬프는
실행/환경 종속, ORB 수치는 OpenCV 버전에 따라 소폭 드리프트 — 아래 갭 표 '버전 민감도'·studylog E7 참조.

## 상태 (2026-12-08 기준)

- 태스크 13개 **모두 완료(☑)** — T11 재인식 로그 추가로 마지막 부분 완료 항목 해소. 상세는 [`docs/learning-map.md`](docs/learning-map.md) 3절
- 보너스 4종: Hungarian(직접)·IoU·Kalman·**침입 감지 구역** 모두 구현
- 테스트 **44 passed**(OpenCV 4.x 기준, 5.x 에서는 HOG 검사 1개 skip · `MISSION_STRICT=1` 포함) · 게이트 3개는 `tests/test_gates.py` 가 산출물을 실측 검증
- 실제 영상(MOT17-04) 30사건 기록: AI(Codex) 1차 판정 → **학습자 직접 검토로 30건 전부 확인**(2026-12-08) — [`docs/직접검토-체크리스트.md`](docs/직접검토-체크리스트.md)
- 추가 실제 영상 MOT17-02·09 에서 60개 구간 자동 집계 → **학습자 직접 검토로 60건 전부 확인**(2026-12-08) — [`docs/직접검토-체크리스트-추가.md`](docs/직접검토-체크리스트-추가.md) · 영상: [`videos/`](videos/)
- 확장 검증: MOT15·MOT17·MOT20 고유 영상 **18개** 자동 측정 — 고정·소수 21.7%, 고정·군중 50.4% 놓침, 이동 카메라는 박스 83%가 오검출 — [`reports/benchmarks/SUMMARY.md`](reports/benchmarks/SUMMARY.md)
- 개선 시도(딥러닝 없음): HOG 보행자 검출 + 배경 차분(`--detector hybrid`)으로 18개 영상 전체 놓친 비율 48.3→41.0%, 엉뚱한 곳 박스 59.1→22.8%. 이동 카메라·초밀집 군중은 여전히 한계 — [`reports/improvements/SUMMARY.md`](reports/improvements/SUMMARY.md)
- 정교한 규칙 + 외형 지문(`--tracker hold`): 조정에 안 쓴 14개 영상에서 놓친 비율 42.4→36.4%, 멈춤 구간 42.1→15.4%. 색 지문으로 짝짓기는 ID Switch 를 오히려 늘림 — [`reports/rules/SUMMARY.md`](reports/rules/SUMMARY.md)
- 학습자가 **직접 촬영한** 영상 측정은 미완료 — [`docs/learner-self-measurement.md`](docs/learner-self-measurement.md)
- 아래 정정 이력·날짜별 기록에 나오는 테스트 개수(14·15·18·19·26·32·38)는 **그 시점 값**이다. 현재 값은 이 절의 44개다.
- `reports/gates.json` 은 `src/evaluate.py` 가 **실행해서 잰 값**으로 생성한다(measured=true).
  2026-10-10 이전 판은 숫자를 하드코딩했다 — 검증에서 적발·교체됨(아래 '정정 이력')

## 정정 이력 (2026-10-10 외부 검증 세션)

1. **게이트 자기 선언** — 구 `src/evaluate.py` 는 metrics·G1~G3 을 리터럴로 썼고, 구
   `test_gates.py` 는 그 json 을 읽기만 했다 → 실측 드라이버·산출물 검증 테스트로 교체.
2. **`MISSION_STRICT` 미구현** — README·문서 4곳이 광고했으나 코드가 없었다 → conftest 가
   재계산 대조를 수행하도록 구현.
3. **재현 명령 누락** — `data/synth.py`·`data/validation.mp4` 는 인용만 되고 커밋된 적 없음
   (역사 전수 확인) → `data/synth.py` 추가(studylog probe 설계 이식, 시드 고정).
4. **`single.tracking_failure` 0 → 1** — studylog E1/E6 실측과 불일치하던 하드코딩 값 교정.
5. **`hungarian_manual` 버그** — 행>열 일 때 첫 r행만 후보로 써 트랙이 영구 배제됐다
   (ID 난립 실측으로 발견) → 직교 정정 + 회귀 테스트 추가.
6. **`src.batch` 침묵 실패** — 입력 없으면 0프레임·종료 0 으로 reports 를 덮어씀 → 명시적 오류로 전환.
7. **5전략 표 공백** — matcher·kalman 이 고아 모듈이었다 → Tracker 에 통합, 매칭 표 5열 실측.
8. **2026-10-11 외부 재검증 정정** — `reports/analysis.md` 와 `reports/metrics.json`(실측 source) 간
   불일치를 해소: (a) 환경 표기 "OpenCV 5.0.0" → `gates.json` provenance 대로 **4.11.0** 로 정정,
   (b) 특징점 표 30°행(76→**64**·36.4%→**30.6%**·인라이너 28→**29**) 및 60°/blur5/noise40/90° 인라이너
   오기 정정, (c) 가림 제외 "발동 0" → `pause` 평균 7.6·최대 38 프레임 발동(겹침) 으로 정정,
   (d) 추적실패 정의(트레일링 별도 집계, 합성 전 조건 0) 로 정정, (e) 처리시간 고정값 → 환경 종속 밴드(2.9~3.7ms) 로 정정,
   (f) **`src/app.py` 재인식 표시 문자열 "TARGET FOUND" → "TARGET DETECTED"** 로 교정(원문 §4.5·평가 Q1 기준),
   (g) 원문 §4.6 측정 기록 템플릿을 `src/evaluate.py:measurement_log()` → `reports/measurement-log.csv`(30 event) 로 출력 추가.
   모든 수치는 재실행된 `metrics.json`(cv2 4.11.0) 에서 복사 — `MISSION_STRICT=1 pytest` 통과 유지.
9. **2026-10-11 권장사항 실행** — (a) 핵심 범위 밖 탐색 문서 4개(`subway-project-scope`·`architecture-2022-inference`·
   `a3-2-embedding-track-extension`·`mission-vs-ai-two-tracks`)를 `extras/` 로 이동 + `extras/README.md` 로 채점 대상 아님 명시,
   (b) 평가 Q3 모폴로지 커널 정량 스윕 추가(`src/evaluate.py:morphology_kernel_sweep` → `metrics.json:morphology_kernel` → `report/analysis.md` §5.5),
   (c) `src/app.py` 를 `process_frame` 으로 분리해 표시 없이 헤드리스 테스트 가능케 하고 `tests/test_app.py`(18 passed) 추가 — Q1 핵심 루프 자동 검증.

10. **2026-12-08 제출 전 정합화** — (a) `measurement-log.csv` 가 요약표와 다른 MOG2 파라미터(500/16 vs 120/32)로
   측정돼 서로 모순되던 버그 수정(`trial_rows` 단일 출처 + `tests/test_measurement_log_consistency.py`),
   (b) `report/analysis.md` 를 정정 후 수치로 전면 재작성(정지 Switch 4.0→3.0, "IoU 최악"→칼만 최선 0.2 등),
   `measurement-reverification.md` pause 실패 4.6→4.8 재렌더,
   (c) T11 재인식 로그(`--reid-log`)·보너스 침입 감지 구역(`--zone`) 구현 + 시연 로그,
   (d) 스냅샷이 매번 `snapshot.jpg` 를 덮어쓰던 문제 → 시각+프레임 번호 파일명,
   (e) 문서 간 테스트 개수·"TARGET FOUND" 표기·"커밋 보류" 문구 정리,
   (f) 학습자 본인 측정 체크리스트·빈 워크시트 추가(채우지는 않음 — 본인 몫).

## 갭 표 (명세 요구 vs 현재)

| 요구 | 현재 | 부족분 | 계획 |
|---|---|---|---|
| 실영상 검증 | 합성 10/10/5/5 + MOT17-04/11 각 20초 자동 대조 + 선택 30사건(AI 1차 판정, 학습자 직접 검토 확인) | **학습자 직접 촬영 영상 0/30** | [`docs/learner-self-measurement.md`](docs/learner-self-measurement.md) · `reports/learner-measurement-worksheet.csv` |
| 가림≥50% 제외 규칙 | 합성: pause-04 에서만 38프레임 발동 · MOT17: visibility ≤0.5 로 2,268/9,499 프레임 제외 | — | 완료 |
| 실제 조명 변화 | MOT17-04 에 디지털 밝기(gain) 적용 | 실제 조명 켜기/끄기 촬영 없음 | 본인 체크리스트 2절 |
| GUI 수동 검증(q/s/p·웹캠) | Mac 실제 창에서 코드로 키 주입 확인 | 물리 키보드·웹캠 확인 없음 | 본인 체크리스트 1절 |
| 버전 민감도 | cv2 4.11.0 기준 실측(원 5.0.0 로 표기됐으나 본 환경 재실행은 4.11.0 — `gates.json` provenance) | 재실행 시 wall-clock 처리시간만 변동(계측 카운트는 결정론적) | requirements 하한 고정 + 판정 임계는 버전 무관 정의 |

## 탐색적 확장 (핵심 범위 밖)

`extras/` 에는 이후 과정으로 이어질 **탐색 아이디어 메모**(지하철 카운팅·추론 아키텍처·임베딩 추적·AI 두 트랙 비교)만 모아뒀다.
핵심 산출물은 `src/*.py` + `report/analysis.md` 이며, 채점 대상은 아니다(see `extras/README.md`).
실영상/MOT 검증 인프라는 본체(`scripts/convert_mot.py`·`docs/local-agent-validation-plan.md`)에 두고 갭 표로 관리한다.

## 규칙

1. 리포트에 적는 숫자는 이 레포가 실행해 만든 파일(`reports/*`)에서만 복사한다.
2. 명세 최소치 미달은 감추지 않고 갭 표로 남긴다.
3. `git status`에 데이터(csv·영상)가 보이면 `.gitignore` 로 보낸다(생성 스크립트 `data/synth.py` 는 추적).


## 평가 항목 대조 후 개선 (2026-10-11)

구현 보완과 재실행 결과는 [개선 기록](docs/evaluation-improvements.md)에 정리한다. 과제 문항별 답변과 검증 범위를 함께 표시하며, 관측 한계를 성공 수치로 바꾸지 않는다.

## 2026-10-11 원문 재검증

[독립 재검증 기록](docs/independent-reverification.md). 당시 미검증 항목 때문에 전체 충족 판정은 보류했다(이후 커밋됨 — 남은 항목은 위 갭 표).


## 2026-10-12 현재 판정

이전 26 tests·합성30시도·MOT17-04/11 각20초 자동 진단·Mac GUI 증거를 보존한다. 20초 스트림 내 선택 16프레임 사건 30개(10/10/5/5)의 기존 Codex 시각 검토를 재계수하고 worksheet에 반영했다. single switch3/failure0/miss23/160, cross2/12/213/317(가림제외3), pause0/3/55/80, light1/2/31/80이다. cross-06은 새ID 5프레임 연속 조건을 만족하지 않아 switch0이다. 군중 속 단일 대상과 디지털 gain 조명 스트레스이며, 학습자 본인의 수동 측정·물리 조명 변화·정지 후 재이동을 모두 검증했다고 주장하지 않는다.

[Windows 재검증](docs/15-current-platform-verification.md)
