# 과거 프로젝트 경험에서 A3-2 방향으로 연결한 기록

## 1. 과거 경험

과거 비전 회사에서 지하철 CCTV와 이동 인물 추적에 가까운 의뢰를 접한 경험이 있다. 당시 관심사는 카메라 회로, FPGA 회로, 디바이스 드라이버, DMA, 통신 규약과 같은 시스템·임베디드 영역이었다.

처음 문제를 전통적인 컴퓨터 비전으로 접근한다면 다음과 같은 그림을 생각할 수 있다.

```text
프레임 입력
→ 프레임 간 차분
→ 움직이는 전경 검출
→ 윤곽선·Bounding Box
→ 객체 중심점 추적
→ 카메라 간 이동 방향·시간 연결
```

이 방식은 카메라가 고정되어 있고, 사람이 적으며, 단일 CCTV 안에서 이동하는 객체를 추적하는 기준선으로는 합리적이다. 또한 FPGA에서 `absdiff`, threshold, morphology 같은 픽셀 연산을 병렬 처리하기에도 적합하다.

## 2. 전통적인 방법만으로는 부족했던 이유

하지만 지하철처럼 사람이 많고 실시간 처리가 필요한 환경에서 다음 문제를 동시에 해결해야 한다면 전통적인 방법만으로는 충분하지 않다.

- 사람이 너무 많아 객체가 자주 겹침
- 사람이 멈추면 frame difference에서 사라질 수 있음
- 조명·그림자·반사·카메라 흔들림이 발생함
- 사람들의 의복과 형태가 유사함
- 한 CCTV의 local ID를 다른 CCTV에서 그대로 사용할 수 없음
- 카메라마다 시점·색감·해상도가 다름
- 다른 CCTV에서 동일인을 찾으려면 위치가 아니라 외형 정보가 필요함
- 실시간으로 수천~수만 명 후보를 비교해야 할 수 있음

특히 다음 문제는 단순한 객체 추적의 범위를 넘어선다.

```text
CCTV A의 local_track_12
= CCTV B의 local_track_27인가?
```

위치는 카메라가 바뀌면 초기화되고, frame difference는 외형을 표현하지 못한다. 따라서 사람이 많은 지하철 환경에서 다른 CCTV의 동일인을 구분하려면 전통적인 위치·색상·특징점만으로는 오인식과 미검출을 충분히 낮추기 어렵다.

## 3. 임베딩을 사용하게 된 이유

이런 경험을 바탕으로 실무 시스템에서는 사람 crop을 외형 임베딩으로 변환하고, 임베딩 간 거리를 비교하는 방향이 자연스럽다.

```text
사람 검출
→ 사람 crop
→ Re-ID model
→ embedding vector
→ cosine similarity
→ 후보 검색
→ 시간·방향·카메라 연결 조건 검증
```

임베딩은 사람의 외형을 벡터로 표현한다. 단일 프레임의 색상 하나만 비교하는 것이 아니라 의복·형태·전체적인 appearance 정보를 검색에 활용하려는 것이다.

다만 임베딩 1위 후보를 무조건 같은 사람으로 확정해서는 안 된다.

```text
유사도 높음 + 시간 가능 + 방향 가능
→ MATCHED 후보

유사도 차이가 작거나 crop 품질 낮음
→ UNCERTAIN

조건·유사도 모두 부족
→ NOT_FOUND
```

## 4. 이 경험에서 바라본 A3-2 과제

A3-2의 원문은 지하철 전체 시스템을 구현하는 과제가 아니라, 영상 속 움직이는 객체를 OpenCV로 감지하고 추적하는 전통적인 컴퓨터 비전 과제에 가깝다.

원문에 맞는 기본 파이프라인은 다음이다.

```text
MOG2 또는 Frame Difference
→ foreground mask
→ morphology
→ contour
→ bbox·centroid
→ 거리/IoU 기반 Tracker
→ ID와 이동 경로
→ ORB/SIFT 특징점 재인식
→ ID Switch·가림·조명 변화 분석
```

따라서 이 과제에서는 먼저 전통적인 방법을 충실하게 구현하고, 과거 실무 경험에서 느꼈던 한계를 실험 결과로 설명하는 것이 맞다.

## 5. 실제 사용을 생각했을 때의 전통적 CV 접근

실제 시스템을 전통적인 CV만으로 설계해야 한다면 다음 순서가 합리적이다.

### 5.1 움직임 후보 생성

```text
Frame Difference 또는 MOG2
→ threshold
→ opening/closing
→ connected component/contour
```

### 5.2 사람 후보 필터링

전경이 모두 사람은 아니므로 다음 조건을 조합한다.

- Bounding Box 세로/가로 비율
- 면적
- solidity
- 높이·폭의 최소값
- 이동 속도
- HOG + SVM 사람 검출

### 5.3 단일 CCTV ID 유지

```text
Kalman prediction
+ center distance
+ IoU
+ Hungarian association
```

사람이 잠시 멈추거나 가려질 때는 detector 재확인과 `max_age`를 사용한다.

### 5.4 전통 특징 기반 구분

```text
상·하체 HSV histogram
+ HOG shape feature
+ ORB/SIFT keypoint
+ bbox size/aspect ratio
+ 이동 방향·시간
```

이 결과를 조합해 동일 객체 후보를 만들 수 있지만, 같은 옷을 입은 사람·가림·시점 변화가 있으면 한계가 있다.

### 5.5 다른 CCTV 연결

```text
camera transition graph
+ 예상 이동 시간
+ 이동 방향
+ entry/exit zone
+ 전통 외형 특징 유사도
```

가능하지 않은 카메라 후보를 먼저 제거한 뒤 비교해야 한다. 그래도 사람이 많고 카메라 시점이 다르면 전통 특징만으로 안정적인 동일인 판정은 어렵다.

## 6. 과제에서 임베딩까지 확장하는 이유

A3-2 과제에서 embedding을 추가하는 것은 원문 요구를 무시하는 것이 아니다. 오히려 다음 질문에 답하기 위한 확장이다.

> 위치와 수작업 특징만으로 객체를 구분하는 데 한계가 있다면, 외형을 벡터로 표현했을 때 무엇이 개선되는가?

비교 실험은 다음처럼 구성한다.

```text
Track A — Traditional CV
MOG2/Frame Difference + contour + center/IoU tracker + ORB

Track B — Appearance extension
person detection + tracker + appearance embedding + cosine search
```

비교 지표:

- ID Switch
- 추적 실패
- occlusion recovery
- cross-camera handoff precision/recall
- Rank-1/Rank-5
- false match rate
- 처리시간
- 전송량

## 7. 최종 학습 방향

이 과제에서 가장 자연스러운 학습 순서는 다음이다.

```text
1. 원문 그대로 전통 CV 구현
2. 실패 조건 실측
3. HOG/SVM·색상·ORB/SIFT 기준선 추가
4. 왜 위치 정보만으로 부족한지 분석
5. Person Detector 연결
6. 작은 gallery에서 embedding 검색
7. Re-ID와 다중 CCTV는 후속 설계로 정리
```

사용자의 기존 경험은 출발점으로 충분하다.

- FPGA 경험 → frame pipeline·threshold·morphology·latency
- 드라이버 경험 → DMA·buffer·interrupt·frame ownership
- 통신 경험 → camera_id·timestamp·sequence·CRC·heartbeat
- 전통 CV 경험 → detector 후보·tracker·특징점 한계 분석
- 새로 배울 부분 → detector confidence·embedding·cosine similarity·Re-ID metric

## 8. 범위 결정

A3-2의 제출 구현은 다음 범위로 유지한다.

```text
단일 영상/단일 CCTV
+ 전통적 OpenCV tracking
+ ORB/SIFT 재인식
+ 작은 embedding 실험
+ 정량적 실패 분석
```

지하철 전체 시스템은 다음 문서에서 설계 수준으로 다룬다.

```text
다중 CCTV
+ camera transition graph
+ 대규모 vector search
+ edge/FPGA/central architecture
+ 운영·보안·개인정보 정책
```

이렇게 하면 과제 원문을 벗어나지 않으면서도, 과거 실무 경험에서 왜 임베딩으로 확장했는지 논리적으로 설명할 수 있다.
