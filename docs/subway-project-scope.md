# 지하철 다중 CCTV 사람 추적 — 전체 프로젝트 범위

## 1. 프로젝트 목표

지하철 역사와 승강장에 설치된 여러 CCTV에서 사람을 검출하고, 카메라 내부의 이동을 추적하며, 이동 방향과 시간 제약을 이용해 다른 CCTV의 동일 인물 후보를 검색한다.

최종 결과는 다음 세 가지로 구분한다.

```text
MATCHED    동일 인물로 연결할 근거가 충분함
UNCERTAIN  후보는 있으나 확정 근거가 부족함
NOT_FOUND  조건에 맞는 후보를 찾지 못함
```

사진 한 장만으로 수만 명 중 특정 인물을 검색하는 기능은 최종 확장 목표이며, 초기 버전부터 확정 판정으로 운영하지 않는다.

## 2. 전체 시스템 블록도

```text
┌──────────────────┐
│ Camera / Sensor  │
└────────┬─────────┘
         ▼
┌──────────────────┐
│ Edge Video Node  │
│ decode / resize  │
│ diff or detector │
│ local tracker    │
│ crop quality     │
└────────┬─────────┘
         │ tracklet + metadata + optional embedding
         ▼
┌──────────────────┐
│ Message Gateway  │
│ auth / CRC / seq │
│ retry / buffer   │
└────────┬─────────┘
         ▼
┌─────────────────────────────┐
│ Central Correlation Service │
│ camera graph                │
│ time/direction filter       │
│ ANN vector search           │
│ reranking / decision        │
└───────┬───────────┬─────────┘
        ▼           ▼
┌──────────────┐ ┌──────────────┐
│ Vector Store │ │ Event Store  │
│ embeddings   │ │ track/events │
└──────────────┘ └──────┬───────┘
                         ▼
                 ┌──────────────┐
                 │ Operator UI  │
                 │ audit/report │
                 └──────────────┘
```

## 3. 프로젝트 단계

### Phase 0 — 요구사항·안전성

- 역사·카메라·zone 목록 작성
- 카메라 설치 위치와 시야 확인
- 전환 가능한 카메라 그래프 작성
- 탐지·검색·추적의 사용 목적 정의
- 개인정보·접근권한·보존기간 검토
- 오인식 시 대응 절차 정의

### Phase 1 — 단일 CCTV 기준선

- 영상 입력·프레임 동기화
- 사람 detector
- MOG2/Frame Difference 보조
- bbox 추출
- Kalman + Hungarian/IoU tracker
- 정지·가림·이탈 상태 관리
- FPS·지연·ID Switch 측정

완료 조건:

- 움직이는 사람과 정지한 사람을 구분해 유지
- 짧은 가림 후 ID 복구
- 객체 교차에서 오류를 수치로 기록

### Phase 2 — Tracklet 생성

카메라별 local track을 일정 시간 단위의 tracklet으로 묶는다.

```text
tracklet = {
  camera_id,
  local_track_id,
  start/end timestamp,
  representative crops,
  bbox trajectory,
  direction,
  zone,
  visibility,
  quality,
  embeddings
}
```

대표 crop은 모든 프레임이 아니라 blur·가림·크기 점수가 좋은 프레임을 선택한다.

### Phase 3 — 단일 카메라 외형 검색

작은 gallery에서 동일 인물 검색을 먼저 검증한다.

```text
query crop
→ color/HOG baseline
→ ORB baseline
→ embedding
→ cosine distance
→ top-K
→ threshold/margin
```

이 단계에서는 아직 실제 여러 CCTV를 연결하지 않고, gallery 크기와 유사도 분포를 측정한다.

### Phase 4 — CCTV 전환 그래프

```text
camera A exit zone
→ 5~20초
→ camera B entrance zone
→ direction east
```

각 edge에 다음 정보를 둔다.

- 출발 카메라
- 도착 카메라
- 출구·입구 zone
- 예상 이동시간 범위
- 이동 방향
- 신뢰도

검색 전에 그래프로 불가능한 카메라를 제거하면 오인식을 줄일 수 있다.

### Phase 5 — 다중 CCTV Re-ID

```text
source tracklet
→ transition graph 후보
→ 시간·방향 filter
→ embedding ANN top-K
→ exact reranking
→ MATCHED/UNCERTAIN/NOT_FOUND
```

수천~수만 gallery에서는 HNSW·FAISS·IVF/PQ 등의 ANN을 비교한다.

### Phase 6 — 엣지·FPGA 최적화

기능별로 FPGA·CPU·GPU 위치를 비교한다.

```text
FPGA 후보:
  capture, resize, absdiff, threshold, morphology, DMA

Edge CPU/NPU 후보:
  person detector, local tracker, crop quality

Central GPU/CPU 후보:
  Re-ID embedding, ANN search, cross-camera correlation
```

실측 항목:

- pixel throughput
- edge latency
- end-to-end latency
- FPS
- frame drop
- DMA bandwidth
- camera당 네트워크 사용량
- CPU/GPU/FPGA resource
- 전력

### Phase 7 — 운영·검증

- 모델·threshold 버전 관리
- 카메라 장애·네트워크 단절 복구
- 중복 이벤트 제거
- 검색 결과 audit log
- human review workflow
- 데이터 보존·삭제 확인
- 실제 환경 shadow test
- false match 위험 검토

## 4. 주요 컴포넌트

| 컴포넌트 | 역할 |
|---|---|
| Camera Adapter | 센서·영상 입력 |
| FPGA Pipeline | 저지연 픽셀 전처리 |
| Edge Detector | 사람 bbox·confidence |
| Local Tracker | 카메라 내부 ID 유지 |
| Tracklet Builder | 대표 crop·궤적 집계 |
| Re-ID Encoder | 외형 embedding |
| Camera Graph | 전환 가능성 제한 |
| Vector Search | top-K 후보 검색 |
| Reranker | 시간·방향·유사도 결합 |
| Event Store | 결과·지표·감사 기록 |
| Operator UI | 검색·검토·확정 |

## 5. 최종 평가 계획

### 검출

- precision/recall
- miss rate
- false positive/frame

### 단일 카메라

- ID Switch
- IDF1
- MOTA/HOTA
- fragmentation
- stationary retention
- occlusion recovery

### 다중 카메라

- Rank-1/5/10
- mAP
- cross-camera IDF1
- handoff precision/recall
- false handoff rate
- missed handoff rate
- handoff latency error

### 시스템

- edge FPS
- p95/p99 latency
- bandwidth per camera
- dropped frames
- power/frame
- recovery time

## 6. 단계별 산출물

```text
01_requirements.md
02_camera_graph.yaml
03_edge_protocol.md
04_detector_tracker_baseline/
05_tracklet_schema.json
06_reid_benchmark.md
07_cross_camera_eval.md
08_fpga_driver_interface.md
09_operations_privacy.md
10_final_report.md
```

## 7. 범위와 비범위

### 1차 범위

- 공개·승인된 영상에서 사람 검출
- 단일 카메라 tracking
- 작은 gallery Re-ID
- 카메라 연결 그래프
- 실측 지표
- 엣지·중앙 분할 실험

### 이후 확장

- 수만 명 ANN 검색
- 경량 Re-ID의 FPGA/NPU 이식
- 다중 역사·다중 노선 상관 분석
- 운영자 검토 UI
- 장애·보안·감사 시스템

### 금지 또는 별도 승인 필요

- 승인되지 않은 실제 승객 감시
- 실명·교통카드 정보와 자동 결합
- 임계값 미달 후보의 강제 동일인 판정
- 원본 영상의 무기한 보관
- embedding을 비민감 데이터로 취급
