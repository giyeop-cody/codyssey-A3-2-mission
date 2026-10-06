# A3-2 과제 원문과 AI형 확장 — 두 트랙으로 보기

## 1. 결론

A3-2 원문은 **전통적인 컴퓨터 비전 기반 영상 추적 과제**에 더 가깝다. 핵심은 다음이다.

```text
프레임 차분 또는 MOG2
→ 움직이는 전경
→ 모폴로지·윤곽선
→ bbox·중심점
→ 거리 기반 ID Tracker
→ ORB/SIFT 특징점 재인식
→ 실패 조건 정량 분석
```

현재 문서에 추가한 Person Detector·Re-ID embedding은 원문을 대체하는 것이 아니라 **AI형 확장 트랙**으로 분리해야 한다.

```text
Track A — 과제 원문 준수: Traditional CV
Track B — 확장 학습: AI CV / Re-ID
```

## 2. 원문 요구와 현재 구현 비교

| 원문 요구 | 현재 구현 | 판정 |
|---|---|---|
| OpenCV 영상 입력 | `src/app.py`, `src/batch.py` | 일치 |
| 프레임 단위 분석 | 영상 loop | 일치 |
| MOG2 또는 `absdiff` | MOG2 + `ManualEMA` | 일치 |
| 모폴로지 연산 | `detector.py` | 일치 |
| 윤곽선·면적 필터·bbox | `detector.py` | 일치 |
| 고유 ID 부여·유지 | `tracker.py` | 일치 |
| 거리 기반 객체 매칭 | `matcher.py`, `tracker.py` | 일치 |
| 이동 경로 시각화 | `app.py` | 일치 |
| ORB 또는 SIFT 재인식 | `reid.py`의 ORB | 일치 |
| Target Found 표시 | `app.py` | 일치 |
| ID Switch·추적 실패 측정 | `reports/metrics.json`, 평가 문서 | 기준선 구현 |
| 배경 학습률 3종 비교 | 합성 benchmark·학습로그 | 실측 재현 자료로 분리 |
| 겹침·정지·조명 변화 분석 | 합성 시나리오 | 일치하나 실영상 추가 가능 |
| 딥러닝 Person Detector | 원문 필수 아님 | 확장 트랙 |
| Person Re-ID embedding | 원문 필수 아님 | 확장 트랙 |
| 수천 명 gallery 검색 | 원문 범위 아님 | 후속 프로젝트 |
| 다중 CCTV handoff | 원문 범위 아님 | 후속 프로젝트 |

## 3. Track A — 과제 원문 방향

### 목표

움직이는 객체를 고전적 영상처리로 검출하고, 위치 기반으로 ID를 유지하며, ORB/SIFT 특징점으로 특정 물체를 재인식한다.

### 파이프라인

```text
Frame Input
→ MOG2 또는 Frame Difference
→ Binary Mask
→ Opening/Closing
→ Contour
→ Area Filter
→ Bounding Box + Centroid
→ Greedy/Hungarian/IoU Tracker
→ Track State
→ ORB/SIFT Target Matching
```

### 장점

- 사용자의 기존 전통적 비전 경험과 직접 연결
- OpenCV·FPGA 픽셀 파이프라인으로 설명하기 쉬움
- 낮은 계산량
- 동작 원리를 수식과 이미지로 설명 가능
- 원문 요구사항과 가장 정확히 일치

### 한계

- 움직이지 않는 사람을 motion mask만으로 놓칠 수 있음
- 사람인지 일반 물체인지 구분하기 어려움
- 객체 교차 시 ID Switch
- 조명·그림자·카메라 흔들림에 취약
- 다른 CCTV에서 같은 사람 찾기는 해결하지 못함

## 4. Track B — AI형 컴퓨터 비전 확장

### 목표

사람이라는 클래스를 검출하고, 사람 crop의 외형 embedding을 사용해 ID 연결과 다른 카메라 검색을 보조한다.

### 파이프라인

```text
Person Detector
→ person bbox/confidence
→ Kalman + Hungarian Tracker
→ person crop quality filter
→ Re-ID embedding
→ cosine similarity / vector search
→ ID association
```

### 장점

- 정지한 사람도 검출 가능
- 사람과 배경·물체를 구분 가능
- 교차·가림 후 외형으로 ID 복구 가능성
- 다른 CCTV 검색으로 확장 가능

### 한계

- 모델·데이터셋·GPU/NPU 필요
- 조명·시점·의복 변화에 여전히 취약
- embedding threshold 검증 필요
- 오인식과 개인정보 위험
- A3-2 원문 범위를 넘어갈 수 있음

## 5. 두 트랙을 함께 보여주는 권장 구조

A3-2의 본문과 실행 결과는 Track A를 기준으로 작성한다. Track B는 별도 확장 섹션에서 동일 영상 또는 작은 gallery에 대해 비교한다.

```text
               ┌─ Track A: Frame Diff/MOG2 → Contour → Tracker → ORB
Input Video ───┤
               └─ Track B: Person Detector → Tracker → Embedding/Re-ID
```

비교 표:

| 항목 | Track A: 전통 CV | Track B: AI CV |
|---|---|---|
| 사람 여부 | 직접 판단 어려움 | Detector class로 판단 |
| 정지 객체 | motion mask에서 사라질 수 있음 | 주기적 detector로 재확인 |
| ID 연결 | 위치·IoU 중심 | 위치 + 외형 embedding |
| 가림 복구 | Kalman·max_age | Kalman + Re-ID |
| 계산량 | 낮음 | 높음 |
| 데이터 필요 | 적음 | 학습/검증 데이터 필요 |
| FPGA 적합성 | 높음 | 경량 모델에 한정 |
| A3-2 원문 적합성 | 직접 일치 | 확장 학습 |
| 다중 CCTV | 직접 해결 불가 | Re-ID로 확장 가능 |

## 6. 사용자 경험을 활용하는 학습 방향

사용자의 강점은 카메라 회로·FPGA·디바이스 드라이버·통신 규약이다. 따라서 처음부터 모델 학습 전문가처럼 접근할 필요가 없다.

### 먼저 잘할 수 있는 부분

- pixel stream과 frame buffer 이해
- frame diff의 latency·throughput 분석
- threshold/morphology의 FPGA pipeline화
- DMA·ring buffer·interrupt 설계
- camera timestamp와 frame counter
- track event protocol
- edge/central bandwidth 계산

### 새로 채울 AI CV 부분

- detector가 confidence와 bbox를 만드는 원리
- IoU·Hungarian·Kalman
- appearance feature와 embedding 차이
- cosine similarity와 threshold
- Re-ID dataset·Rank-1·mAP
- false match·miss trade-off

## 7. 권장 학습 순서

### 1단계 — 원문 과제부터

```text
Frame Difference
→ MOG2
→ threshold/morphology
→ contour/bbox
→ tracker
```

이 단계에서 다음을 수치화한다.

- 처리시간
- 검출률
- ID Switch
- 정지 시 실패
- 조명 변화 시 실패
- 겹침 시 실패

### 2단계 — 전통 CV를 강화

- optical flow와 background subtraction 비교
- Kalman prediction
- Hungarian association
- ORB/SIFT와 RANSAC
- 카메라 흔들림의 영향

### 3단계 — AI Detector를 연결

기존 detector 앞뒤 구조를 바꾸지 않고 detection provider만 교체한다.

```text
기존:
MOG2 → contour → bbox → tracker

확장:
Person Detector → bbox → tracker
```

Tracker 인터페이스는 동일하게 유지한다.

### 4단계 — embedding은 마지막에

- crop 품질 선택
- embedding 생성
- cosine distance
- 작은 gallery top-K
- threshold·margin
- uncertain 판정

수만 명 검색·다중 CCTV는 이 단계 이후 별도 프로젝트로 둔다.

## 8. 최종 방향

현재 A3-2 제출물의 중심은 Track A다.

```text
Track A = 과제 평가·구현·보고서
Track B = AI형 CV 확장·학습·향후 설계
```

이렇게 하면 사용자의 전통적 비전·FPGA 경험을 버리지 않고, 필요한 만큼만 AI CV를 추가할 수 있다. 과제 원문과 다른 AI 시스템을 억지로 구현하는 대신, 같은 입력과 Tracker 인터페이스에서 두 접근의 차이를 실험으로 보여주는 것이 가장 교육적이고 안전한 방향이다.
