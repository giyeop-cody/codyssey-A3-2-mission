# A3-2 — 영상 속 움직임 추적 (미션 제출물)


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

> 🔒 = 비공개 레포. 상태·pin 커밋은 연결 카드와 `PROGRESS.md` 에 있다. 이 표는 2026-09-27 기준이며 미션 원문 3종은 원본 데이터라 진행 상태를 쓰지 않는다.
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
python -m pytest -q                 # 산출물 구조·정합성 검사(15개)
MISSION_STRICT=1 python -m pytest -q  # + single/cross 재계산 대조(불일치 시 실패)
```

`reports/*.json` 의 **계측 카운트**(scenarios·matching·reid·detections·tracks) 는 커밋 사본과
재실행이 바이트 동일해야 한다(신규 클론에서 2026-10-10 확인). 시각(wall-clock)·타임스탬프는
실행/환경 종속, ORB 수치는 OpenCV 버전에 따라 소폭 드리프트 — 아래 갭 표 '버전 민감도'·studylog E7 참조.

## 상태 (2026-10-10 검증·정정 후)

- 태스크 13개 중 완료(☑) **12** · 부분(◐) **1**(T11 ReID 로그) · 남은 것 **0** — 상세는 [`docs/learning-map.md`](docs/learning-map.md) 3절
- 테스트 **15 passed**(`MISSION_STRICT=1` 포함) · 게이트 3개는 `tests/test_gates.py` 가 산출물을 실측 검증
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

## 갭 표 (명세 요구 vs 현재)

| 요구 | 현재 | 부족분 | 계획 |
|---|---|---|---|
| 실영상 검증 | 합성 10/10/5/5 + 합성 MP4 150f | MOT17 실측 미실행(대용량·라이선스) | [`docs/local-agent-validation-plan.md`](docs/local-agent-validation-plan.md) · `scripts/convert_mot.py` 준비됨 |
| 가림≥50% 제외 규칙 | 합성에서는 발동 0(겹쳐도 둘 다 검출 — studylog E6 와 동일 관찰) | 실제 가림 annotation 필요 | MOT visibility 필드 연결 |
| GUI 수동 검증(q/s/p·웹캠) | 코드 구현됨 · 헤드리스 환경에서 수동 확인 불가 | 실기기 확인 | 제출물에 환경 한계 명시(이 표) |
| 버전 민감도 | cv2 5.0.0 기준 실측 | 4.x 와 ORB 수치 소폭 차이(studylog E7 참조) | requirements 하한 고정 + 판정 임계는 버전 무관 정의 |

## 규칙

1. 리포트에 적는 숫자는 이 레포가 실행해 만든 파일(`reports/*`)에서만 복사한다.
2. 명세 최소치 미달은 감추지 않고 갭 표로 남긴다.
3. `git status`에 데이터(csv·영상)가 보이면 `.gitignore` 로 보낸다(생성 스크립트 `data/synth.py` 는 추적).
