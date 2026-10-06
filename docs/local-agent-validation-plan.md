# 로컬 에이전트 실검증 계획

이 문서는 다른 로컬 에이전트가 A3-2 공개 데이터 검증을 수행할 때 따르는 실행·문제 해결 규칙이다. A3-2의 본체는 단일 CCTV 전통 CV 추적이며, Person Detector·Embedding은 작은 확장으로 제한한다.

## 순서

1. `python -m py_compile src/*.py scripts/*.py`
2. `MISSION_STRICT=1 pytest -q`
3. MOT17 revision·license·directory 확인
4. `scripts/convert_mot.py` 실행
5. 100~300프레임 smoke test
6. 한 sequence 전체 평가
7. ID Switch·추적 실패·visibility·FPS 기록
8. `reports/mot17-<sequence>.json/.md` 생성
9. 합성 결과와 실데이터 결과 분리
10. README·`report/analysis.md`·studylog 업데이트

## 문제 해결 규칙

- GUI 문제는 `batch.py`로 전환한다.
- 영상 codec 문제는 frame image sequence adapter를 사용한다.
- MOG2 실패는 history·threshold·morphology·min-area를 실험하고 실패를 기록한다.
- 정지 인물은 detector 재확인·track state·Kalman·max_age로 처리한다.
- ID Switch는 중심점 좌표, IoU gating, Hungarian, Kalman 순으로 점검한다.
- ORB/SIFT는 good match와 RANSAC inlier를 분리한다.
- 실제 가림이 없으면 가림 성능을 주장하지 않는다.
- 실측하지 않은 숫자는 보고서에 쓰지 않는다.
- 다중 CCTV·수만 명 ANN·상용 Re-ID는 이 과제에 구현하지 않는다.

## 결과 보고 형식

```text
환경 / 데이터 revision / sequence
실행 명령
프레임 수 / 검출 수 / track 수
ID Switch / 추적 실패 / 가림 제외
FPS / latency
문제 / 과제 범위 내 해결
생성 파일 / 다음 작업
```

## 범위 보호선

A3-2 제출 범위:

```text
Frame Difference/MOG2
→ contour/bbox
→ single-camera tracker
→ ORB/SIFT
→ 정량 평가
```

확장 범위:

```text
Person Detector
→ appearance embedding
→ 작은 gallery top-K
```

후속 프로젝트:

```text
다중 CCTV
→ camera graph
→ 대규모 Re-ID/ANN
→ 엣지·중앙 운영 시스템
```
