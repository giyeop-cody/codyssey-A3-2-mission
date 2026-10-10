# 2022년형 지하철 CCTV 사람 추적 시스템 — 추정 아키텍처

> 이 문서는 과거 프로젝트의 실제 소스·회로도·요구사항을 확인한 결과가 아니다. 사용자의 역할과 당시 일반적인 임베디드 비전 구성을 바탕으로 한 **검증 전 가설**이다. 실제 사실은 원본 문서·보드 회로·FPGA RTL·드라이버·프로토콜 캡처로 대조해야 한다.

## 1. 추정 프로젝트 목표

- 지하철 CCTV 영상에서 이동 인물 후보를 실시간 검출
- 카메라 장치 내부에서 저비용 전처리와 단일 카메라 추적 수행
- 이벤트·추적 결과를 중앙 장치로 전송
- 여러 CCTV의 이동 방향·시간·구역 정보를 이용해 동일 인물 후보 연결
- 카메라·FPGA·디바이스 드라이버·통신 규약의 안정적인 동작 확보

2022년의 현실적인 목표는 오늘날의 대규모 딥러닝 Re-ID 전체를 카메라에서 실행하는 것보다는, 카메라/FPGA에서 **프레임 전처리·움직임 후보·메타데이터 생성**을 하고 중앙 PC 또는 서버에서 무거운 분석을 수행하는 구조였을 가능성이 높다.

## 2. 전체 블록도

```text
┌─────────────────────────────────────────────────────────────────────────────┐
│ CCTV Edge Node                                                              │
│                                                                             │
│  ┌──────────────┐   ┌──────────────┐   ┌────────────────────────────────┐  │
│  │ Image Sensor │──▶│ ISP/Decoder  │──▶│ FPGA Video Pipeline             │  │
│  │ MIPI/Parallel│   │ Bayer/YUV    │   │ resize → frame diff → threshold │  │
│  └──────────────┘   └──────────────┘   │ morphology → ROI/metadata       │  │
│                                       └──────────────┬─────────────────┘  │
│                                                      │ DMA/Interrupt        │
│                                       ┌──────────────▼─────────────────┐  │
│                                       │ Embedded CPU / SoC              │  │
│                                       │ driver → buffer → tracker       │  │
│                                       │ timestamp/zone/direction        │  │
│                                       └──────────────┬─────────────────┘  │
│                                                      │                    │
│                               ┌──────────────────────▼────────────────┐   │
│                               │ Network Protocol Adapter               │   │
│                               │ Ethernet/serial/industrial link        │   │
│                               └──────────────────────┬────────────────┘   │
└──────────────────────────────────────────────────────┼────────────────────┘
                                                       │
                                                       ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ Central Server / Station Control                                             │
│  ingest → camera graph → time/direction filter → Re-ID/search              │
│          → event DB → operator UI → audit/logging                          │
└─────────────────────────────────────────────────────────────────────────────┘
```

## 3. 데이터 경로

### 3.1 영상 경로

```text
Sensor
→ FPGA capture
→ line/frame buffer
→ pixel format conversion
→ resize or ROI crop
→ frame difference
→ binary mask
→ morphology
→ connected component / bbox
```

### 3.2 제어·상태 경로

```text
CPU driver
↔ FPGA register map
↔ DMA descriptor/ring buffer
↔ interrupt/status
```

### 3.3 통신 경로

```text
bbox/track event
+ camera_id
+ timestamp
+ local_track_id
+ zone/direction
+ confidence
→ packet framing
→ CRC/sequence number
→ central ingest
```

원본 영상을 항상 전송했을 수도 있지만, 대역폭이 제한된 2022년 임베디드 시스템이라면 이벤트·저해상도 crop·추적 metadata 중심 전송도 충분히 가능한 설계였다. 어느 쪽인지는 당시 네트워크 요구사항과 저장 정책을 확인해야 한다.

## 4. FPGA 회로 추정

### 4.1 후보 RTL 블록

```text
MIPI/parallel receiver
→ pixel unpacker
→ line buffer
→ current/reference frame buffer
→ absdiff
→ threshold
→ 3x3/5x5 morphology
→ connected component 또는 run-length stage
→ bbox FIFO
→ DMA writer
```

### 4.2 Frame Difference

```text
diff(x,y) = |current(x,y) - reference(x,y)|
mask(x,y) = 1 if diff(x,y) > T else 0
```

다음 프레임을 reference로 무조건 교체하면 정지한 사람을 배경으로 흡수할 수 있다. 따라서 다음 정책 중 하나가 필요했을 가능성이 있다.

- 고정 reference frame
- 느린 background update
- 움직임 마스크 영역을 제외한 background update
- MOG2/KNN 같은 통계적 배경 모델을 CPU/GPU에서 수행

### 4.3 FPGA가 담당했을 가능성이 높은 이유

- 픽셀 파이프라인을 매 클럭 처리
- 정해진 latency
- 낮은 전력
- CPU 개입 감소
- 영상 DMA와 전처리 결합
- 네트워크로 보낼 이벤트 데이터 축소

단, 사람 분류·Re-ID 임베딩·수만 명 벡터 검색까지 FPGA에서 처리했다고 단정하면 안 된다. 당시 보드 자원과 모델 크기를 확인해야 한다.

## 5. CPU·디바이스 드라이버 추정

사용자의 카메라·FPGA·드라이버 역할과 연결하면 다음 계층이 자연스럽다.

```text
User-space application
  ioctl/read/poll/mmap
        │
Kernel driver
  probe/remove
  register map
  IRQ handler
  DMA buffer / ring buffer
  mmap or zero-copy interface
        │
FPGA IP register/DMA interface
        │
Video pipeline
```

### 5.1 예상 driver 책임

- FPGA register 초기화
- frame buffer 주소 설정
- DMA 시작·정지
- frame-done interrupt 처리
- overflow/underflow/error 확인
- timestamp 또는 frame counter 전달
- user space에 bbox/event buffer 노출
- `poll()`/event notification
- reset/recovery

### 5.2 예상 레지스터 영역

```text
0x00 CONTROL      enable / reset / start
0x04 STATUS       busy / frame_done / overflow / error
0x08 WIDTH        frame width
0x0C HEIGHT       frame height
0x10 THRESHOLD    diff threshold
0x14 FRAME_ID     current frame counter
0x18 DMA_ADDR     buffer base
0x1C DMA_SIZE     buffer size
0x20 IRQ_ENABLE
0x24 IRQ_STATUS
0x28 BBOX_COUNT
0x2C CONFIG_VERSION
```

이 주소는 실제 값이 아니라 문서화를 위한 예시다. 실제 회로도와 RTL header가 있으면 대조해야 한다.

## 6. 추정 DMA·버퍼 구조

### 6.1 Ring buffer

```text
[buffer 0] FREE → FPGA WRITING → CPU READING → DONE
[buffer 1] FREE → FPGA WRITING → CPU READING → DONE
[buffer 2] FREE → FPGA WRITING → CPU READING → DONE
```

영상 전체를 복사하지 않으려면 다음 중 하나였을 가능성이 있다.

- full-frame DMA 후 CPU 처리
- binary mask DMA
- bbox/event metadata만 DMA
- ROI crop만 DMA

### 6.2 반드시 정의해야 할 동시성

- FPGA가 쓰는 buffer를 CPU가 읽지 않도록 소유권 bit 필요
- frame drop 정책 필요
- DMA cache coherency 처리 필요
- interrupt 폭주 방지 필요
- ring buffer overflow 시 오래된 프레임 폐기 여부 필요
- timestamp와 frame counter의 기준 필요

## 7. 통신 규약 추정

### 7.1 메시지 흐름

```text
EDGE → CENTRAL: HELLO / HEARTBEAT
EDGE → CENTRAL: TRACK_START
EDGE → CENTRAL: TRACK_UPDATE
EDGE → CENTRAL: TRACK_STOP
EDGE → CENTRAL: ALERT 또는 SNAPSHOT
CENTRAL → EDGE: CONFIG_SET
CENTRAL → EDGE: TIME_SYNC
CENTRAL → EDGE: RESET/RESTART
```

### 7.2 예시 binary frame

```text
SOF | VERSION | MSG_TYPE | FLAGS | LENGTH | SEQ | TIMESTAMP |
CAMERA_ID | PAYLOAD | CRC32 | EOF
```

`SEQ`는 누락 검출에, `TIMESTAMP`는 카메라 간 handoff 시간 계산에, `CRC`는 데이터 무결성 확인에 사용한다.

### 7.3 TRACK_UPDATE payload 예시

```text
camera_id
frame_id
timestamp
local_track_id
class_id
confidence
x1, y1, x2, y2
velocity_x, velocity_y
zone_id
direction
quality_flags
```

원본 이미지나 crop을 함께 보내는 경우에는 별도 chunking·압축·재조립·timeout 규칙이 필요하다.

## 8. 사람 검출·추적 알고리즘의 현실적인 분할

```text
FPGA:
  frame diff / threshold / morphology / candidate ROI

Edge CPU 또는 경량 NPU:
  person detector / bbox / local tracker

Central GPU/CPU:
  Re-ID embedding / ANN search / camera handoff
```

사람이 멈췄을 때는 frame diff만 사용하지 않는다.

```text
Detector가 일정 주기로 person을 재확인
+ Tracker가 위치를 유지
+ Kalman이 짧은 검출 공백을 예측
+ Re-ID가 ID 혼동 시 보조
```

## 9. 당시 프로젝트였는지 확인해야 할 증거

추정과 사실을 구분하기 위해 다음 자료를 찾는다.

### 회로/FPGA

- block design 또는 RTL module 목록
- IP 이름: capture, diff, threshold, DMA, bbox
- register map header
- timing constraint·clock frequency
- frame buffer 구조
- FPGA resource utilization
- pixel clock·resolution·FPS

### 드라이버

- `probe`, `remove`, `open`, `release`, `read`, `poll`, `mmap`, `ioctl`
- IRQ handler
- DMA API 사용 여부
- device tree node
- `/dev/video*` 또는 custom character device
- kernel log와 error recovery

### 통신

- packet header 정의
- message type 목록
- CRC/checksum
- sequence number
- heartbeat/timeout
- reconnect·retry 정책
- 카메라 시간 동기화 방법

### 비전

- frame diff인지 MOG2인지
- detector가 있었는지
- bbox 생성 위치
- 사람 class 판정 방식
- local ID 정책
- camera handoff 규칙
- 실제 평가 지표와 test video

## 10. 예상 지표

### 비전

- person precision/recall
- false positive per frame
- ID Switch
- IDF1/MOTA/HOTA
- track fragmentation
- stopped-person retention rate
- occlusion recovery rate
- cross-camera handoff precision/recall

### 임베디드

- pixel throughput
- frame latency
- end-to-end latency
- dropped-frame rate
- DMA throughput
- CPU utilization
- FPGA LUT/FF/BRAM/DSP utilization
- memory bandwidth
- power consumption

### 통신

- packets per second
- bytes per camera per second
- packet loss rate
- retransmission rate
- heartbeat recovery time
- timestamp drift
- event delivery latency

## 11. 결론과 확신도

| 가설 | 확신도 | 확인 방법 |
|---|---|---|
| FPGA에서 frame diff/threshold 수행 | 높음 | RTL·block diagram·register 확인 |
| DMA/ring buffer 사용 | 중간~높음 | driver·DMA descriptor 확인 |
| CPU driver가 FPGA 상태·buffer 관리 | 높음 | kernel driver 확인 |
| bbox/event metadata를 중앙 전송 | 중간 | packet capture·protocol 문서 확인 |
| 중앙에서 CCTV handoff 수행 | 중간 | 서버 코드·DB schema 확인 |
| FPGA에서 딥러닝 Re-ID 수행 | 낮음 | bitstream·IP·모델 파일 확인 |
| 사진 1장으로 수만 명 검색 | 중간 | gallery/index/vector search 확인 |

현재 A3-2 구현은 이 가설 중 `frame diff/MOG2 → detector → tracker → Re-ID`의 알고리즘 프로토타입에 해당한다. 실제 2022년 프로젝트와 연결하려면 회로·드라이버·통신 증거를 추가로 수집해야 한다.
