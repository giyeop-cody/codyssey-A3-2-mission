# A3-2 평가 항목에 맞춘 산출물 개선

> **2026-12-08 주석:** 이 문서는 작성 시점 기록이다. 본문의 테스트 개수·수치는 당시 값이며, 현재 값은 README '상태' 절(32 passed)과 `report/analysis.md` 를 따른다.

작성일: 2026-10-11

기존 제출물과 evalmap을 대조한 차이를 코드·산출물·재실행 근거로 보완했다. 성능이 낮은 대조군도 보고하고, 과제 조건의 수학적 충돌이나 실기기 미검증을 성공으로 바꾸지 않는다.

## 검증

`python -m pytest -q` — 당시(2026-10-11) 19 passed in 8.69s

실행 수치는 아래 재현 명령과 리포트에서 확인한다.

## Q1-03 — 보완 완료

**문항 Q1-03**: 키보드 입력(q: 종료, s: 스냅샷 저장, p: 일시정지)이 정상적으로 동작하고, 입력 없는 상황에서도 애플리케이션이 안정적으로 유지되는가?

**수정 후 답변**: 중첩 대기 루프를 단일 paused 상태 루프로 바꾸어 일시정지 중에도 q와 s를 처리한다. pause→snapshot→quit 테스트에서 프레임을 1번만 읽고 스냅샷 및 자원 해제를 확인했다. 입력/출력 열기 실패도 방어한다.

**근거**: [src/app.py](../src/app.py) · [tests/test_evaluation_keys.py](../tests/test_evaluation_keys.py)

## Q1-05 — 측정 보강

**문항 Q1-05**: 분석 보고서에 ID Switch 횟수와 조건별(겨침, 정지, 조명 변화) 실패율이 표로 정리되어 있으며, 측정 기준이 명시되어 있는가?

**수정 후 답변**: 추적 실패 사건 수와 별도로 missed_object_frames/eligible_object_frames ×100의 실패율을 추가했다. 가림≥50% 제외와 분모를 보고한다. 조건별 실패율은 실제 영상 사건 구간(MOT17-04·02·09)에서 잰다(README 5.1절). 사건 수와 프레임 비율은 서로 다른 값이다.

**근거**: [src/evaluate.py](../src/evaluate.py) · [reports/metrics.json](../reports/metrics.json) · [reports/evaluation-improvements.json](../reports/evaluation-improvements.json) · [scripts/evaluate_improvements.py](../scripts/evaluate_improvements.py)

## Q1-02, Q4-03 — 대조 실험 보강·조건부 개선

**문항 Q1-02**: 움직이는 객체에 바운딩 박스와 고유 ID가 표시되고, 객체가 이동해도 동일한 ID가 유지되며 궤적이 선으로 그려지는가?

**문항 Q4-03**: ORB 또는 SIFT 특징점 매칭이 회전이나 가림 상황에서 성능이 떨어지는 이유는 무엇이며, 이를 완화하기 위해 어떤 방법을 시도해 보았고 그 결과는 어떠는지 정량적 데이터로 설명하라.

**수정 후 답변**: ORB의 nfeatures/fast_threshold/ratio와 SIFT 대조를 추가했다. 실제 프레임(MOT17-02 건물 외벽) blur11 입력에서 기본 ORB 인라이어 23→민감 ORB(fastThreshold=5) 52를 실측했다. SIFT는 같은 조건 24로 모든 기법의 개선을 주장하지 않는다. 화면 전체 탐색에서는 특징점 500개로 600프레임 중 20프레임만 찾아 앱 기본값을 2,000개로 바꿨다(596프레임). pause의 ID 유지 실패는 별도 조건 한계로 남긴다.

**근거**: [src/reid.py](../src/reid.py) · [scripts/evaluate_improvements.py](../scripts/evaluate_improvements.py) · [reports/evaluation-improvements.json](../reports/evaluation-improvements.json)
