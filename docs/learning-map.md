# A3-2 미션 학습 맵 — 영상 속 움직임 추적

> 자동 생성(`hub/tools/gen_mission_repos.py`) · 원본: [studylog `docs/04-plan.md`](https://github.com/giyeop-cody/codyssey-A3-2-studylog/blob/main/docs/04-plan.md) ·
> 과정 전체 맵·태스크 보드는 [hub](https://github.com/giyeop-cody/codyssey-A-studylog-hub) `docs/02·03`. **이 파일은 발췌본이며 손으로 갱신하지 않는다.**
> ⚠ 2026-10-10 / 2026-12-08: 허브 생성기를 오프라인에서 돌릴 수 없어, 검증 세션이 아래 2·3절의
> 상태란을 실측 근거(커밋된 reports/*.json · pytest 44 passed)로 수동 갱신한다.
> 생성기 재동기 시 이 판을 기준으로 삼는다(근거 열 참조).

## 1. 단계 (시간·산출물·Done)

| 단계 | 시간 | 산출물 | Done |
|---|---|---|---|
| P0 영상 IO·UI 골격 | 6h | player(재생/정지/n프레임 이동), 프레임 오버레이 | 정지·이동·종료 동작 확인 |
| P1 배경차분 2종 | 9h | MOG2 + 수동 EMA(직접) | 동일 프레임의 마스크 나란히, 오류율 표 |
| P2 전경→객체 | 6h | 이진화+모폴로지+컨투어+bbox | 최소면적 해상도 상대값(0.0002·W·H) |
| P3 Tracker 클래스 | 12h | ID 발급/갱신/dropout/소멸, recent_points | 단위테스트: 겹침 2트랙 시나리오 |
| P4 매칭 5종 | 10h | greedy/hungarian(라이브러리+직접)/iou/kalman | Switch 표, 직접구현 vs scipy 동치 테스트 |
| P5 특징점 재인식 | 12h | ORB/SIFT, BFMatcher, RANSAC, ReID 파이프라인 | 변형 10종 표(매칭/인라이너) |
| P6 정량 평가·그래프 | 10h | 지표 계산기, 시계열 그래프, 조건별 표 | 정의 문단 + 재현 커맨드 |
| P7 분석 보고서 | 10h | report.md 4섹션 | 목표1~4에 대한 '내 답' 문장 |
| P8 리팩터·재현·자가채점 | 5h | README 실행법, 체크 ALL PASS | 클론 후 1커맨드 |
| 보너스(구역/IoU/칼만) | 잔여 | option 플러그인 | ☑ 4종 모두 구현(구역 `--zone`) |

## 2. 통과 게이트 — 이 숫자가 나오면 끝

| 미션 | 게이트 | 통과 조건(측정) | 근거 실측값 (정정 후 정의, reports/metrics.json) |
|---|---|---|---|
| A3-2 | G1 정의 | Switch·추적실패 정의 문단 + 재현 커맨드 + 시행 10/10/5/5 | Switch/실패 사건: 단일 0/1(워밍업) · 겹침 0.6/2.1 · 멈춤 **3.0/4.8** · 조명 0.8/2.4 |
| | G2 매칭 비교 | 5전략 × 동일 시나리오 표 | kalman **0.2** < hungarian 0.4 = 직접 0.4 < greedy 0.6 = iou 0.6 |
| | G3 재인식 | 변형 10종 표(추출·매칭·매칭률·인라이어) | 정면 137/123 → 블러11 **28/23**, 50%가림 38/31 (MOT17-02 외벽) |

## 3. 태스크 보드 (이 미션분)

| ID | 태스크 | 산출물 | 완료 기준 | h | 선행 | 상태 (2026-10-10 실측 갱신) |
|---|---|---|---|---|---|---|
| A3-2-T1 | 프레임 성능 측정 | `src/batch.py` + `reports/video-benchmark.json` | 1프레임 처리시간 실측 각인 | 2 | G1 | ☑ 18.3 ms/frame @960×540 실측(MOT17-11 600f, 환경 종속) |
| A3-2-T2 | 재생 UI 골격 | `src/app.py` | q/s/p 제어·FPS·궤적 오버레이 | 4 | T1 | ☑ 코드 완료 · Mac 실제 창 키 주입 확인 · 물리 키보드는 본인 체크리스트 |
| A3-2-T3 | 배경차분 2종 | MOG2 + 직접 EMA | 오류율 표(학습률 ≥3종 관찰) | 8 | T2 | ☑ §5 sweep: h20 2.027% / h500 0.952% / EMA α0.005 55.845% |
| A3-2-T4 | OpenCV API 확인 | `docs/02` 함정 메모 | `setLearningRate` 없음 → `history` 대체 | 1 | T3 | ☑ studylog E4 + report §5 |
| A3-2-T5 | 전경→객체 | 모폴로지+컨투어+bbox | 최소면적 = 해상도 상대값(0.0002·W·H) | 5 | T3 | ☑ `src/detector.py` |
| A3-2-T6 | Tracker 클래스 | ID 발급/갱신/dropout/소멸 | 단위테스트: 겹침 2트랙 시나리오 | 10 | T5 | ☑ `tests/test_tracker.py` 3건 |
| A3-2-T7 | 매칭 5종 | greedy/hungarian(직접+scipy)/iou/kalman | 5전략 표 + 직접 구현 vs scipy 동치 | 9 | T6 | ☑ Tracker 통합 · 0.2<0.4=0.4<0.6=0.6 · 회귀 테스트 |
| A3-2-T8 | 지표 정의 | 정의 문단 | 단일 정의 + 트레일링 보정 명시 | 2 | T6 | ☑ metrics.definition(사건 기준·트레일링 포함) |
| A3-2-T9 | 시나리오 4종 평가 | 조건별 표(테스트 횟수 10/10/5/5) | 시행 횟수 원문 표 준수 | 6 | T8 | ☑ 0/1 · 0.6/2.1 · 3.0/4.8 · 0.8/2.4 · 사건 로그=요약표 자동 대조 |
| A3-2-T10 | 특징점 재인식 | ORB + RANSAC | 변형 10종 표(추출·매칭·매칭률·인라이어) | 10 | T6 | ☑ report §4 (blur11 23 포함) |
| A3-2-T11 | ReID 파이프라인 | 재인식 로그 | TARGET DETECTED 앱 연결 + ID 재사용 시점 기록 | 5 | T10 | ☑ `--reid-log` found/lost/untracked/ID new·reused 기록 · `reports/reid-log.csv` |
| A3-2-T12 | 보고서·그래프 | `report/analysis.md` | 목표1~4 "내 답" + 재현 커맨드 | 8 | T9,T10 | ☑ 2026-12-08 정정 후 수치판 |
| A3-2-T13 | 리팩·재현·채점 | README | 클론 후 재현 시퀀스 | 4 | T12 | ☑ fetch_mot17→evaluate→batch→strict pytest |

## 4. 위험 · Plan B (studylog 04-plan 의 원본 표를 그대로 옮긴 것)

| 위험 | 대응 |
|---|---|
| (해당 없음) | |

## 5. 진행 규칙 (세 개만)

1. 검증 파일(테스트·표)을 **먼저** 만든다. `tests/` 가 이 레포의 1번 산출물이다.
2. 리포트에 적는 모든 숫자는 이 레포가 실행해서 만든 파일(`reports/*`)에서 복사한다. 예상치는 '예상'으로 적는다.
3. 명세 최소치에 못 미치면 숨기지 않고 갭 표를 README에 둔다.

