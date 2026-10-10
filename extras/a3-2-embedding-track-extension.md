# A3-2 확장 — 사람 검출·외형 임베딩 ID·추적

## 1. 현재 과제에 추가할 내용

현재 A3-2의 기본 파이프라인은 움직임 검출과 위치 기반 Tracker 중심이다.

```text
MOG2/Frame Difference
→ foreground mask
→ contour/bbox
→ center distance tracker
```

여기에 사람 검출과 외형 임베딩을 추가하면 다음 구조가 된다.

```text
영상 프레임
→ Person Detector
→ person bbox/confidence
→ 단일 카메라 Tracker
→ person crop 품질 검사
→ appearance embedding 추출
→ embedding 기반 ID 보조
→ tracklet 저장
→ ID·궤적·유사도 결과 출력
```

중요한 구분:

- **Detector**: 이 영역이 사람인지 판단
- **Tracker**: 이전 프레임의 객체와 현재 객체를 연결
- **Embedding**: 객체의 외형을 벡터로 표현해 ID 연결을 보조
- **Re-ID**: 끊긴 track 또는 다른 카메라에서 같은 사람 후보를 검색

임베딩 ID는 절대적인 주민번호나 영구 신원 ID가 아니다. 시스템 내부의 검색용 익명 식별자이며, threshold 미달 시 `unknown` 또는 `uncertain`으로 둔다.

## 2. A3-2 단일 카메라 구현 단계

### 단계 A — Detector 연결

현재 contour 결과를 그대로 사람이라고 가정하지 않고, 실제 person detector 출력과 결합한다.

```text
candidate bbox
→ detector class == person
→ confidence >= threshold
→ 최소 크기·화면 경계·품질 검사
→ accepted detection
```

개발 순서:

1. 합성·MOT annotation으로 bbox 포맷 통일
2. 경량 person detector 선택
3. detector confidence와 bbox 저장
4. false positive·miss 측정
5. detector 실행 주기와 tracker 실행 주기 분리

### 단계 B — 위치 기반 Tracker

```text
detection bbox
→ center/IoU distance
→ Hungarian 또는 IoU association
→ Kalman prediction
→ ID lifecycle
```

Track 상태:

```text
NEW → CONFIRMED → MOVING
                    ↓
                STATIONARY
                    ↓
                OCCLUDED
                    ↓
             LOST 또는 EXITED
```

사람이 멈추면 motion mask가 없어질 수 있으므로 detector 재확인과 tracker 상태를 사용한다.

### 단계 C — 임베딩 추출

각 accepted person crop에 대해 외형 벡터를 만든다.

```text
person bbox crop
→ resize/normalize
→ Re-ID model
→ embedding vector
→ L2 normalization
```

초기 비교 순서:

1. HSV 상·하체 histogram 기준선
2. ORB/SIFT 특징점 기준선
3. 경량 Person Re-ID model

임베딩은 매 프레임 추출하지 않고 다음 시점에 추출하는 것이 현실적이다.

- track 생성 시
- 일정 프레임 간격
- crop 품질이 좋아졌을 때
- occlusion 후 재등장했을 때
- 다른 카메라로 handoff 후보가 생겼을 때

### 단계 D — 위치와 외형 결합

```text
association_cost =
    w_pos * position_cost
  + w_iou * (1 - IoU)
  + w_app * appearance_distance
```

초기에는 위치 정보를 우선하고, 겹침·가림·재등장 상황에서 appearance 정보를 높인다. 가중치와 threshold는 validation set으로 정한다.

```text
if appearance_distance <= threshold:
    same-track candidate
elif margin is small:
    uncertain
else:
    new-track candidate
```

## 3. 임베딩 ID 저장 구조

Tracklet마다 원본 얼굴 이미지가 아니라 최소 정보와 품질 좋은 대표 embedding을 저장한다.

```json
{
  "camera_id": "station_03_cam_02",
  "local_track_id": 184,
  "start_time": "2026-10-06T09:00:00Z",
  "end_time": "2026-10-06T09:00:18Z",
  "zone": "platform_north",
  "direction": "east",
  "embedding_model": "model-version",
  "embedding_dim": 256,
  "embedding_ref": "encrypted/vector/store/key",
  "quality": 0.86,
  "visibility": 0.91
}
```

보존 원칙:

- embedding model version 기록
- crop 품질·visibility 기록
- 낮은 품질 embedding 제외
- 원본 이미지와 embedding의 접근권한 분리
- 보존 기간·삭제 정책 적용
- 검색용 내부 ID와 실명·교통카드 정보 연결 금지

## 4. A3-2 평가 항목 확장

| 영역 | 지표 |
|---|---|
| 사람 검출 | precision, recall, false positive/frame, miss rate |
| 단일 카메라 추적 | ID Switch, IDF1, MOTA, HOTA, fragmentation |
| 정지 인물 | stationary retention rate, 재검출률 |
| 가림 | occlusion recovery rate, recovery latency |
| 임베딩 품질 | cosine similarity 분포, intra/inter-class distance |
| Re-ID 검색 | Rank-1, Rank-5, mAP, CMC |
| 판정 안전성 | false match rate, missed match rate, uncertain rate |
| 시스템 | FPS, p95 latency, memory, bandwidth |

반드시 다음 결과를 분리한다.

```text
synthetic baseline
single-camera MOT benchmark
cross-camera Re-ID benchmark
edge system benchmark
```

## 5. 과제 범위 보호선

이 문서의 임베딩·Re-ID 내용은 A3-2를 이해하기 위한 **확장 설계와 작은 실험**이다. 지하철 전체 시스템을 A3-2 미션 레포에 구현하지 않는다.

A3-2 미션 레포에서 실제로 구현·제출하는 범위는 다음으로 고정한다.

- 단일 영상 또는 단일 CCTV 입력
- 사람 검출 또는 승인된 detection 입력
- 단일 카메라 Tracker
- 정지·가림·교차 상황의 ID 상태 관리
- ORB 또는 소형 appearance baseline
- 작은 gallery의 top-K embedding 검색 예제
- 합성·공개 단일 시퀀스 기준 정량 평가
- 한계와 다음 프로젝트 제안 문서화

다음 항목은 설계 문서에서만 다루며 A3-2 필수 구현으로 확장하지 않는다.

- 수천~수만 명 규모의 글로벌 검색
- 다중 역사·다중 노선 CCTV 운영
- 중앙 관제 서비스와 운영자 UI
- FPGA에 Re-ID backbone 이식
- 실명·교통카드·얼굴정보 연계
- 상용 수준의 개인정보·감사·보안 시스템

A3-2에서 바로 수만 명 규모의 실시간 글로벌 Re-ID까지 구현하는 것은 과제 범위를 넘어선다. A3-2에서는 다음을 핵심 완료선으로 둔다.

1. 사람 detector와 위치 기반 single-camera tracker 연결
2. 정지·가림·교차 상황에서 ID 상태 관리
3. ORB 또는 경량 appearance baseline으로 재인식 개념 검증
4. embedding 인터페이스와 tracklet schema 정의
5. 작은 gallery에서 top-K 검색을 재현
6. 한계와 다음 단계(Person Re-ID/ANN/CCTV handoff)를 보고서에 기술

## 6. 권장 파일 구조

```text
src/
├── detector.py       # person detection adapter
├── tracker.py        # local ID lifecycle
├── matcher.py        # position/IoU/Hungarian
├── kalman.py         # motion prediction
├── reid.py           # ORB baseline + embedding interface
├── tracklet.py       # crop/embedding/metadata aggregation
├── search.py         # cosine + top-K baseline
└── mot_eval.py       # GT-based evaluation
```

## 7. 성공 기준

- Detector가 person이 아닌 contour를 최종 person으로 확정하지 않는다.
- 사람이 정지해도 detector와 track state로 ID가 유지된다.
- 짧은 가림은 Kalman과 max_age로 복구한다.
- 교차 시 위치만 사용한 결과와 appearance를 결합한 결과를 비교한다.
- 임베딩 threshold 미달 결과를 억지로 동일 인물로 판정하지 않는다.
- 실측하지 않은 Re-ID 성능을 주장하지 않는다.
