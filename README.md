# 영상 속 움직이는 사람·물건을 따라가며 표시하기 (OpenCV 고전 CV 추적기)

AI/SW 심화 · 컴퓨터 비전 미션 제출물. 딥러닝 없이 OpenCV 와 NumPy 만으로 움직임 검출(배경 차분) → 물체 분리(윤곽선) → 추적(거리 기반 Tracker, 짝짓기는 직접 구현한 Hungarian) → 재인식(ORB 특징점) 파이프라인을 만들었다. 그리고 정답이 있는 공개 영상으로 "사람이 설계한 규칙"이 어디까지 통하고 어디서 무너지는지 측정했다.

> 처음 보는 분은 **[한눈에 보기 설명서](docs/설명서.md)** 부터 읽으세요. 과제·제출물·코드를 쉬운 말로 정리했습니다.

**한 줄 결론.** 위치만 보는 추적은 **멈춤·겹침·군중·카메라 이동**에서 무너진다. 직접 검토한 실제 영상 구간(MOT17-04)에서는 엇갈림(놓친 비율 55.2%)과 멈춤(47.5%)이 가장 나빴다. 공개 영상 18개 전체에서는 사람의 48.3%를 놓쳤고, 이동 카메라에서는 박스의 83%가 사람 없는 곳에 생겼다. 딥러닝 없이 규칙을 더해 "멈춤"과 "오검출"은 크게 줄였다. 하지만 **엇갈린 두 사람의 번호가 바뀌는 문제(ID Switch)는 어떤 규칙으로도 줄지 않았다.** 이 실패의 공통점은 "위치·색만으로는 누가 누구인지 모른다"이다.

**1차 개선 (7절): 사람 모양 검출기를 더했다.** HOG 보행자 검출과 배경 차분을 합쳤다(`--detector hybrid`). 같은 18개 영상·같은 채점 규칙에서 결과는 다음과 같다.
- 놓친 비율 48.3 → **41.0%**, 엉뚱한 곳 박스 59.1 → **22.8%**, ID Switch 2,528 → 1,847.
- 고정 카메라·10명 이하에서는 놓친 비율이 21.7 → **11.3%** 로 줄었다.
- 대가도 있다. 프레임당 처리 시간이 약 0.02초에서 약 0.26초로 늘어 실시간이 불가능하다.

**2차 개선 (8절): 멈춤 유지 규칙과 외형 지문을 실험했다.** 멈춘 사람의 박스를 색 지문(HSV 히스토그램)이 맞는 동안 유지한다(`--tracker hold`). 규칙과 값은 4개 영상에서만 정하고, **조정에 쓰지 않은 14개 영상**으로 평가했다.
- 놓친 비율 42.4 → **36.4%**.
- 검토 완료된 멈춤 구간의 놓친 프레임 42.1 → **15.4%**.
- 색 지문으로 짝짓기까지 하면 고정 카메라에서 ID Switch 가 오히려 늘었다(1,740 → 2,239). 그래서 이 기능은 **기본값에서 껐다.** 실패한 결과도 증거로 남겼다.

**보너스 4종 (9절).** NumPy 만으로 직접 구현한 Hungarian(퍼텐셜 방식 O(n³), scipy 와 같은 결과)은 **앱의 기본 짝짓기로 적용**했다. 처음 적용했을 때는 실제 영상 18개에서 Switch 가 오히려 늘었다 (2,528 → 2,770). 원인(짝 개수부터 최대로 맞춤)을 찾아 '짝 없음' 비용을 넣자 2,599 로 줄어 greedy 와 거의 같아졌다 (+2.8%, 개선판 기준 1,968 → 1,982 로 +0.7%). 실제 영상에서 greedy 보다 낫다고는 말할 수 없다 (3.4절). 원형 짝짓기는 `--match greedy` 로 언제든 쓸 수 있다. 마우스 드래그로 그리는 침입 감지 구역, IoU 매칭, `cv2.KalmanFilter` 도 구현해 같은 실제 영상(MOT17-02·04·09 각 20초)에서 Switch 와 추적 유지율로 비교했다. 여섯 가지 짝짓기의 Switch 는 313~333 으로 차이가 작았고(칼만이 오히려 약간 많음), 엇갈림 구간에서는 IoU 가 가장 적었다(7 → 4). 칼만 예측 위치에 Hungarian 을 쓴 조합은 실제 영상 평가용 14개에서 Switch 를 1.6~5.0% 줄였지만 조정용 4개에서는 늘어서 옵션으로 두었다. 고정 50px 대신 사람 키·지평선(원근)에 비례한 거리 제한, 키 비교, 가려짐 유지도 18개 영상에서 재 봤지만 Switch 를 줄이지 못했다 (3.9절).

**가정과 검증 (3절).** 요구사항마다 세운 가정, 그 가정을 확인한 방법, 쓴 기법, 코드, 결과를 한곳에 정리했다.

![같은 MOT17 프레임: 위 = 과제 원형(MOG2+위치 추적), 아래 = 개선판(HOG+배경 차분+멈춤 유지). 흰 선 = 정답 사람, 초록 = 프로그램이 찾은 박스](figures/gallery_before_after.jpg)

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

---

## 목차
1. [실행 방법](#1-실행-방법)
2. [레포 구조](#2-레포-구조)
3. [파이프라인: 가정 → 검증 → 기법 → 코드 → 결과](#3-파이프라인-가정--검증--기법--코드--결과)
4. [데이터와 측정 정의](#4-데이터와-측정-정의)
5. [분석 보고서](#5-분석-보고서)
   - 5.1 조건별 추적 성능 · 5.2 특징점 매칭 성능 · 5.3 배경 모델링의 한계 · 5.4 거리 기반 추적의 한계 · 5.5 수작업 특징의 한계 · 5.6 딥러닝이 필요한 이유
6. [실제 영상 확장 검증 (공개 영상 18개)](#6-실제-영상-확장-검증-공개-영상-18개)
7. [1차 개선: 사람 모양 검출기(HOG) 더하기](#7-1차-개선-사람-모양-검출기hog-더하기)
8. [2차 개선: 정교한 규칙과 외형 지문](#8-2차-개선-정교한-규칙과-외형-지문)
9. [보너스 과제](#9-보너스-과제)
10. [요구사항 대조표](#10-요구사항-대조표)
11. [한계와 정직한 메모](#11-한계와-정직한-메모)
12. [정정 이력](#12-정정-이력)

---

## 1. 실행 방법

Python 3.10 이상. 측정 환경은 **OpenCV 4.11 · NumPy 2.2** 이다 (`reports/gates.json` provenance). 딥러닝 프레임워크는 쓰지 않는다.

### 빠른 시연 (블록째 복사해서 붙여 넣기)

**① 설치 + 추적 앱 실행** — 레포에 들어 있는 광장 영상(MOT17-02)으로 바로 돈다. 창이 뜨면 사람마다 박스·`ID n`·이동 경로·FPS 가 보이고, 오른쪽 바닥의 빨간 사각형(침입 구역)에 들어간 사람은 빨간 박스로 바뀐다. 키: `q` 종료, `p` 일시정지, `s` 스냅샷. 마우스 왼쪽 드래그로 구역을 새로 그릴 수 있다.

```bash
git clone https://github.com/giyeop-cody/codyssey-A3-2-mission.git
cd codyssey-A3-2-mission
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -r requirements.txt
python -m src.app --input videos/MOT17-02-FRCNN_960x540_20s.mp4 --zone 600,300,760,420
```

Windows(PowerShell)는 `python3` 대신 `python`, `source .venv/bin/activate` 대신 `.venv\Scripts\Activate.ps1` 를 쓴다.

**② 재인식 (TARGET DETECTED)** — ①의 venv 가 켜진 상태에서 붙여 넣는다. 쇼핑몰 영상(MOT17-11)의 301번째 프레임에서 오른쪽 위 전광판을 잘라 등록 사진(`target.png`)으로 만들고, 같은 영상에서 찾는다. 10~15초 구간(프레임 290~440)에 화면 왼쪽 위에 `TARGET DETECTED` 가 깜빡이며 나온다. 찾고 놓친 기록은 `reid-log.csv` 에 남는다.

```bash
python -c "import cv2; c=cv2.VideoCapture('videos/MOT17-11-FRCNN_960x540_20s.mp4'); [c.read() for _ in range(300)]; ok,f=c.read(); cv2.imwrite('target.png', f[0:120, 760:960]); print('target.png', ok)"
python -m src.app --input videos/MOT17-11-FRCNN_960x540_20s.mp4 --reference target.png --reid-log reid-log.csv
```

**③ 창 없이 확인 (서버·원격 환경)** — 처리 속도, 재인식·침입 로그, 자동 테스트.

```bash
python -m src.batch --input videos/MOT17-11-FRCNN_960x540_20s.mp4 --report bench.json
python scripts/demo_reid_zone.py
python -m pytest -q
```

- `src.batch` 는 프레임 수·검출 수·프레임당 처리 시간(ms)을 출력한다.
- `demo_reid_zone.py` 는 ②와 같은 재인식과 ①과 같은 침입 구역을 창 없이 돌려 `reports/reid-log.csv`·`zone-log.csv`·`reid-zone-demo.json` 을 다시 만든다(내용은 레포의 것과 같다).
- `pytest` 는 OpenCV 4.x 에서 전부 통과해야 한다. 화면이 없는 서버에서 `opencv-python` 이 `libGL` 오류를 내면 `python -m pip install "opencv-python-headless>=4.11,<5"` 로 바꾼다(③만 쓸 수 있다).

### venv 로 설치하기

```bash
python3 -m venv .venv                 # 레포 폴더 안에 가상환경 만들기 (한 번만)
source .venv/bin/activate             # 켜기 — Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -U pip
python -m pip install -r requirements.txt
python -c "import cv2; print(cv2.__version__, hasattr(cv2, 'HOGDescriptor'))"   # 4.x 와 True 가 나와야 한다
deactivate                            # 끄기
```

`requirements.txt` 는 창과 HOG 보행자 검출이 들어 있는 `opencv-python` 4.x 를 설치한다. HOG(7·8절, `--detector hybrid`)는 OpenCV 4.x 에만 있다. OpenCV 5.x 에서는 `--detector hybrid` 를 쓸 수 없고 관련 테스트 1개가 skip 된다. 기본 파이프라인은 4.x·5.x 모두에서 동작한다. 측정 재현(실험 재현 절)에는 공개 영상 원본 프레임이 필요하다(`python scripts/fetch_mot17.py`).

### 영상 내려받기 (curl)

실험에 쓴 MOT17 영상 4개(960×540, 30FPS, 총 약 58MB)는 레포의 [`videos/`](videos/) 에 들어 있다. 레포를 클론하지 않고 영상만 받으려면 다음을 실행한다.

```bash
mkdir -p videos
BASE=https://raw.githubusercontent.com/giyeop-cody/codyssey-A3-2-mission/main/videos
curl -L -o videos/MOT17-02-FRCNN_960x540_20s.mp4   $BASE/MOT17-02-FRCNN_960x540_20s.mp4    # 광장, 고정 카메라 (15MB)
curl -L -o videos/MOT17-04-FRCNN_960x540_20s.mp4   $BASE/MOT17-04-FRCNN_960x540_20s.mp4    # 야간 거리 군중, 고정 (8.6MB)
curl -L -o videos/MOT17-09-FRCNN_960x540_17.5s.mp4 $BASE/MOT17-09-FRCNN_960x540_17.5s.mp4  # 상점가, 고정 (15MB)
curl -L -o videos/MOT17-11-FRCNN_960x540_20s.mp4   $BASE/MOT17-11-FRCNN_960x540_20s.mp4    # 쇼핑몰, 이동 카메라 (20MB)
```

받은 영상은 바로 앱에 넣을 수 있다.

```bash
python -m src.app --input videos/MOT17-04-FRCNN_960x540_20s.mp4
```

정답(GT) 박스 파일은 원본 데이터셋의 고정 리비전에서 받는다. 원본 해상도(1920×1080) 기준 좌표다.

```bash
REV=18fea9c0394dafc611032c5d419ff50b2b28af3f
for s in 02 04 09 11; do
  mkdir -p data/mot17-$s/gt
  curl -L -o data/mot17-$s/gt/gt.txt \
    https://huggingface.co/datasets/Morrison1025/MOT17/resolve/$REV/train/MOT17-$s-FRCNN/gt/gt.txt
done
```

### 영상 전체 내려받기 (curl, 18개 시퀀스 전부)

위 4개는 앞 20초만 자른 영상이다. 측정에 쓴 **공개 영상 18개 전체**(시퀀스 처음부터 끝까지, 원본 해상도)는 원본 데이터셋의 고정 리비전에서 curl 로 받는다. 받은 프레임은 `scripts/frames_to_video.py` 로 mp4 영상으로 묶을 수 있다. 모두 CC BY-NC-SA 3.0 (비영리), 출처는 [videos/README.md](videos/README.md) 와 [docs/data-sources.md](docs/data-sources.md).

| 데이터셋 | 시퀀스 (FPS) | 받는 단위 | 크기 |
|---|---|---|---|
| MOT15 | TUD-Campus (25), KITTI-17 (10), PETS09-S2L1 (7), TUD-Stadtmitte (25), ETH-Sunnyday (14), KITTI-13 (10), ETH-Bahnhof (14) | 시퀀스별 tar 1개 | 합계 약 0.24GB |
| MOT20 | MOT20-01, 02, 03, 05 (모두 25) | 시퀀스별 tar 1개 | 합계 약 3.2GB |
| MOT17 | 02 (30), 04 (30), 05 (14), 09 (30), 10 (30), 11 (30), 13 (25) | 프레임별 JPEG | 합계 약 1.1GB |

**MOT15 · MOT20** (tar 를 받아 풀면 `data/full/<시퀀스>/000001.jpg …`)

```bash
R15=3ab8a61a4fb09d7632e80d9301aa005dac7f3dd5
R20=49a247949cb9b9084d7011222b50ea5fd63da94f
mkdir -p data/full
for s in TUD-Campus KITTI-17 PETS09-S2L1 TUD-Stadtmitte ETH-Sunnyday KITTI-13 ETH-Bahnhof; do
  curl -L -o data/full/$s.tar https://huggingface.co/datasets/trackbench/mot15/resolve/$R15/frames/$s.tar
  tar -xf data/full/$s.tar -C data/full && rm data/full/$s.tar
done
for s in MOT20-01 MOT20-02 MOT20-03 MOT20-05; do
  curl -L -o data/full/$s.tar https://huggingface.co/datasets/trackbench/mot20/resolve/$R20/frames/$s.tar
  tar -xf data/full/$s.tar -C data/full && rm data/full/$s.tar
done
# 정답 박스 (데이터셋별 파일 1개에 모든 시퀀스)
curl -L -o data/full/mot15_boxes.parquet https://huggingface.co/datasets/trackbench/mot15/resolve/$R15/annotations/boxes.parquet
curl -L -o data/full/mot20_boxes.parquet https://huggingface.co/datasets/trackbench/mot20/resolve/$R20/annotations/boxes.parquet
```

**MOT17** (미러에 묶음 파일이 없어 프레임을 병렬로 받는다. 결과는 `data/full/MOT17-XX/img1/000001.jpg …`, `gt/gt.txt`)

```bash
R17=18fea9c0394dafc611032c5d419ff50b2b28af3f
for s in 02 04 05 09 10 11 13; do
  B=https://huggingface.co/datasets/Morrison1025/MOT17/resolve/$R17/train/MOT17-$s-FRCNN
  D=data/full/MOT17-$s
  mkdir -p $D/img1 $D/gt
  curl -sL -o $D/seqinfo.ini $B/seqinfo.ini
  curl -sL -o $D/gt/gt.txt   $B/gt/gt.txt
  n=$(grep seqLength $D/seqinfo.ini | cut -d= -f2 | tr -d '\r')
  for i in $(seq -f %06g 1 $n); do printf 'url = "%s"\noutput = "%s"\n' $B/img1/$i.jpg $D/img1/$i.jpg; done > $D/urls.txt
  curl -sL --parallel --parallel-max 16 -K $D/urls.txt && rm $D/urls.txt
done
```

**프레임 → mp4 영상** (FPS 는 위 표의 값)

```bash
python scripts/frames_to_video.py data/full/MOT17-04/img1 --fps 30 --out videos/full/MOT17-04.mp4
python scripts/frames_to_video.py data/full/MOT20-01 --fps 25 --out videos/full/MOT20-01.mp4 --width 960
python -m src.app --input videos/full/MOT17-04.mp4
```

측정 스크립트(6~8절)는 이 전체 영상 중 앞 최대 600프레임을 쓴다. `python scripts/fetch_mot17.py --sequence 04` 와 `scripts/evaluate_benchmark.py` 는 그 범위만 받아 SHA-256 을 대조한다. `data/`, `videos/full/` 은 레포에 올리지 않는다.

### 추적 앱 (GUI)

```bash
python -m src.app --input 영상.mp4 --reference 타겟.png
```

- `--input` 을 생략하면 웹캠(0번)을 연다.
- 화면에는 Track 박스, `ID n`, 최근 이동 경로(파란 선), `FPS`, 그리고 참조 물체가 보이면 `TARGET DETECTED` 가 표시된다.
- 키: `q` 종료, `s` 스냅샷 저장(시각+프레임 번호 파일명), `p` 일시정지/재개.
- **침입 감지 구역**: 화면에서 마우스 왼쪽 드래그로 구역을 그리고, 오른쪽 클릭으로 지운다. 구역 안에 Track 이 들어오면 박스가 빨간색으로 바뀌고 `INTRUSION: ID n` 경고와 터미널 `[경고] 침입 감지` 가 나온다. `--zone x1,y1,x2,y2` 로 미리 정할 수도 있다.

추가 옵션.

```bash
python -m src.app --input 영상.mp4 --reference 타겟.png \
    --detector hybrid --tracker hold --match hungarian \
    --zone 100,50,300,250 --zone-log reports/zone-log-real.csv \
    --reid-log reports/reid-log-real.csv --snapshot-dir snapshots
```

| 옵션 | 값 | 뜻 |
|---|---|---|
| `--detector` | `mog2`(기본) / `hybrid` | 배경 차분만 / HOG 사람 검출 + 배경 차분 (7절) |
| `--tracker` | `position`(기본) / `hold` / `fingerprint` | 위치만 / 멈춘 사람 유지 / 색 지문 짝짓기까지 (8절) |
| `--match` | `hungarian`(기본) / `greedy` / `iou` / `kalman` / `kalman_hungarian` | 직접 구현 Hungarian / 과제 원형(가까운 쌍부터) / 박스 겹침 / 칼만 예측 위치 / 칼만 예측 + Hungarian (3.4·3.9·9절). `hold`·`fingerprint` 는 `hungarian`·`greedy` 만 |
| `--reid-log` | CSV 경로 | 재인식 이벤트(found / untracked / lost) 기록 |
| `--zone-log` | CSV 경로 | 침입 진입·이탈 기록 |

### 실험 재현

```bash
python scripts/fetch_mot17.py                # MOT17 원본 프레임·정답 (CC BY-NC-SA 3.0)
python -m src.evaluate                       # MOT17-04·02·09 사건 구간·짝짓기·학습률·커널·ORB·처리 시간 → reports/metrics.json · gates.json · measurement-log.csv
python scripts/render_measurement_report.py  # report/measurement-reverification.md
python -m src.batch --input videos/MOT17-11-FRCNN_960x540_20s.mp4 --report reports/video-benchmark.json
python scripts/demo_reid_zone.py             # 재인식 로그(MOT17-11)·침입 구역(MOT17-02) → reports/reid-log.csv · zone-log.csv
python scripts/reid_fullframe.py             # 화면 전체 ORB 재인식, 특징점 500 vs 2000 (5.2절)
python scripts/evaluate_improvements.py      # ORB 민감 설정·SIFT 비교 (5.2절)
python scripts/evaluate_benchmark.py --dataset mot17 --sequence 02   # 공개 영상 18개를 하나씩 (6절, mot15·mot20 은 --sequence 에 영상 이름)
python scripts/summarize_benchmarks.py
python scripts/experiment_improvements.py    # 1차 개선 5가지 방식 비교 (7절, OpenCV 4.x)
python scripts/summarize_improvements.py
python scripts/experiment_rules.py           # 2차 개선 규칙·지문 8가지 조합 (8절, OpenCV 4.x)
python scripts/summarize_rules.py
python scripts/experiment_rules.py --combos AH,CH,C3H --out reports/hungarian/results.json   # Hungarian 적용판 (3.4절)
python scripts/summarize_hungarian.py
python scripts/experiment_matching.py cache  # 18개 영상 검출 결과 저장 (3.9절, OpenCV 4.x, HOG 라 약 40분)
python scripts/experiment_matching.py eval --tuning --combos '<JSON>' --out reports/matching/tuning_grid.json   # 값 고르기 (조정용 4개)
python scripts/experiment_matching.py eval --combos "$(python -c 'import json;print(json.dumps(json.load(open("reports/matching/results.json"))["combos"]))')" --out reports/matching/results.json
python scripts/summarize_matching.py
python scripts/make_readme_figures.py        # README 그림 3개
python -m pytest -q                          # OpenCV 4.11: 60 passed / 5.x: 59 passed, 1 skipped
MISSION_STRICT=1 python -m pytest -q         # + MOT17-04 사건 30구간 재계산 대조 (불일치 시 실패)
```

`reports/*.json` 의 계측 카운트(시나리오·매칭·재인식·검출·Track 수)는 재실행해도 같다. 처리 시간과 타임스탬프만 실행 환경에 따라 달라진다.

---

## 2. 레포 구조

```
src/
  app.py            추적 앱: 입력→검출→추적→재인식→표시, 키 q/s/p, 마우스 침입 구역, 로그 (process_frame 은 화면 없이 테스트 가능)
  bgsubtract.py     MOG2 생성, 수동 EMA 배경 모델 (학습률 α)
  detector.py       모폴로지 열림→닫힘, 윤곽선 → 면적 필터 → 바운딩 박스
  tracker.py        Track / Tracker 클래스: 거리 기반 매칭(+칼만+Hungarian, 키·원근 거리 제한, 가려짐 유지 옵션), max_age 후 삭제, 새 ID
  perspective.py    검출 박스로 사람 키–발 위치 직선(지평선) 추정 (3.9절)
  matcher.py        매칭 전략: Hungarian(NumPy 직접 구현, 기본) / scipy Hungarian(대조용) / greedy / IoU
  kalman.py         cv2.KalmanFilter 등속 모델 래퍼
  reid.py           ORB + 비율 검사 + RANSAC 호모그래피 → 인라이어 ≥10 이면 'TARGET DETECTED'
  evaluate.py       실제 영상(MOT17) 측정기: 사건 구간 ID Switch·추적 실패, 짝짓기 비교, 학습률·커널 비교, ORB, 처리 시간
  batch.py          헤드리스 영상 처리 성능 측정
  people.py         (1차 개선) HOG 보행자 검출, 카메라 이동 판정, HybridDetector
  appearance.py     (2차 개선) HSV 색 지문, FingerprintTracker (멈춤 유지·지문 짝짓기)
scripts/            공개 영상 다운로드, 정답 대조, 벤치마크, 개선 실험, 그림 생성
videos/             MOT17 원본 영상 4개 (960×540, 20초) — 직접 검토에 쓴 영상
reports/            모든 수치의 출처 (metrics.json, benchmarks/, improvements/, rules/, manual-review*/)
report/analysis.md  분석 보고서 원본 (이 README 5~9절의 상세판)
figures/            README 그림
docs/               설명서, 직접 검토 체크리스트, 학습자 본인 측정 체크리스트, 검증 기록
extras/             핵심 범위 밖 탐색 메모 (채점 대상 아님)
tests/              단위·정합성 테스트 60개
```

---

## 3. 파이프라인: 가정 → 검증 → 기법 → 코드 → 결과

과제 원형을 먼저 그대로 만들었다. 요구사항마다 "이렇게 하면 될 것이다"라는 **가정**을 세우고, 정답이 있는 데이터로 **측정해서 확인**했다. 가정이 깨진 곳이 다음 개선의 출발점이 됐다. 원형은 옵션으로 남아 있어 언제든 다시 비교할 수 있다.

| 단계 | 원형 (`--detector mog2 --tracker position --match greedy`) | **기본 실행** (`--match hungarian`) | 1차 개선 (`--detector hybrid`) | 2차 개선 (`--tracker hold`) |
|---|---|---|---|---|
| **배경 모델링** | MOG2 (앱 history 500 / varThreshold 16, 측정기 120 / 32), 그림자 판정 끔 | MOG2 (history 500 / varThreshold 16), 그림자 판정 켬, 그림자 픽셀(127) 제거 | 같음 | 같음 |
| **전처리** | 모폴로지 열림 → 닫힘 (모두 5×5) | 그림자 픽셀(127) 제거 → 3×3 열기 → 11×25 세로 타원 닫기 | 그림자 픽셀(127) 제거 → 열림·닫힘 5×5 유지 | 같음 |
| **물체 분리** | `findContours` → 면적 < 0.0002·W·H 제거 → 바운딩 박스·중심 | 같음 | **고정 카메라**: HOG 사람 박스 ∪ HOG 근처(30px)에 없는 배경 차분 박스. **이동 카메라**: HOG 만 | 같음 |
| **짝짓기** | 중심 거리 ≤ 50px 인 쌍을 가까운 순서로 배정 (greedy) | **직접 구현 Hungarian**: 50px 게이트 안에서 거리 합이 최소인 배정 | 같음 | 같음 |
| **ID 수명** | 25프레임 못 찾으면 삭제, 남은 검출은 새 ID | 같음 | 같음 | + **멈춤 유지**: 직전 프레임까지 보이던 Track 이 사라져도, 그 자리 색 지문이 맞는 동안(최대 150프레임) 박스 유지 |
| **재인식** | 참조 이미지 ORB → KNN 매칭(비율 0.75) → RANSAC 인라이어 ≥ 10 이면 `TARGET DETECTED` | 같음 | 같음 | 같음 |

> **재측정 상태 (2026-12-09 기본값 변경)** — 기본 마스크를 그림자 제거 + 3×3 열기 + 11×25 세로 타원 닫기로 바꿨다(이전 기본값은 `kernel=5`, `shadows=False`로 재현). `reports/metrics.json`, `reports/measurement-log.csv`와 아래 본문 수치는 이전 기본값으로 측정한 것이며, 새 기본값으로 보고서 지표를 다시 재는 작업은 아직 끝나지 않았다. 변경 근거인 `reports/fragmentation.json`(MOT17-02·04·09 평균)에서는 이전 기본 설정 → 새 기본값과 같은 설정으로 쪼개진 사람이 44.99% → 21.60%, 엉뚱한 박스가 22.05% → 19.66%로 줄었지만, 합쳐진 박스는 10.93% → 21.85%로 늘고 잡힌 사람은 53.14% → 51.59%로 조금 줄었다.

### 3.0 가정 한눈에 보기

| # | 요구사항 | 세운 가정 | 확인 방법 | 결과 |
|---|---|---|---|---|
| 1 | 실시간 표시 | 한 프레임 처리가 40ms(25fps) 안이면 실시간이다 | 헤드리스 처리 시간 측정 | **맞음** (원형 약 18ms, 군중 이동 카메라 영상). HOG 를 켜면 약 260ms 로 **깨짐** |
| 2 | 움직임 검출 | 카메라가 고정이면 "배경과 다른 픽셀 = 움직이는 물체" | 고정 11개 / 이동 7개 영상 | 고정에서 **맞음**, 이동 카메라에서 **깨짐** (박스 83% 오검출) |
| 3 | 배경 학습률 | 학습률 하나로 조명 적응과 정지 물체 유지를 함께 만족할 수 있다 | 학습률 6가지 × 실제 영상 3개 (멈춤·밝기 변화 구간) | **깨짐**. 빠르면 멈춘 사람이 사라지고(놓침 100%), 느린 EMA 는 밝기 변화 구간을 71% 놓친다 |
| 4 | 노이즈 제거 | 노이즈는 작고 물체는 크다 | 실제 영상 3개에서 커널 5가지 비교 | **깨짐**. 커널을 키워도 엉뚱한 곳 박스(35%)는 그대로이고 작은 사람만 사라진다 (놓침 49 → 66%) |
| 5 | 거리 기반 추적 | 프레임 사이 이동은 작으니 가장 가까운 검출이 같은 물체다 | 직접 검토 구간 90개 + 실제 영상 18개 | 혼자 걸을 때 **맞음**, 엇갈림·멈춤·군중에서 **깨짐** |
| 6 | Hungarian | 가까운 순서(greedy) 대신 거리 합 최소 배정을 하면 엇갈림에서 번호가 덜 바뀐다 | 같은 실제 영상에서 greedy 와 나란히 | **깨짐**: 처음엔 Switch 가 늘었고(2,528 → 2,770), 원인을 고친 뒤에도 greedy 와 비슷한 수준(2,599)이다 |
| 7 | 특징점 재인식 | 코너 패턴은 회전·부분 가림에도 일부 남는다 | 실제 프레임의 건물 외벽, 5조건 + 블러 등 | 잘라낸 사진끼리는 **맞음** (모든 조건 인라이어 ≥ 23). 하지만 화면 전체에서 찾으면 작은 물체는 600프레임 중 20프레임만 찾음 |
| 8 | 측정 방법 | 정답 박스와 자동 대조하면 사람마다 다르지 않게 셀 수 있다 | 자동 집계 90구간을 학습자가 이미지로 직접 확인 | **맞음** (90구간 모두 일치, 수정 0건) |
| 9 | 1차 개선 | "움직임"이 아니라 "사람 모양"을 찾으면 그림자·카메라 이동에 덜 흔들린다 | 같은 18개 영상, 같은 채점 | **맞음** (놓침 48.3 → 41.0%, 오검출 59.1 → 22.8%). 비용: 속도 1/13 |
| 10 | 2차 개선 (멈춤) | 사라진 자리의 색이 그대로면 그 사람은 멈춰 서 있다 | 조정 안 한 14개 영상 | **맞음** (놓침 42.4 → 36.4%) |
| 11 | 2차 개선 (지문) | 옷 색 조합은 사람마다 달라 엇갈려도 구분된다 | 조정 안 한 14개 영상 | **깨짐** (고정 카메라 Switch 1,740 → 2,239) |

### 3.1 영상 입력과 실시간 표시

- **가정**: 한 프레임 처리가 25fps 예산(40ms) 안이면 웹캠 영상을 끊김 없이 보여 줄 수 있다.
- **검증 방법**: MOT17-11(쇼핑몰, 카메라 이동, 600프레임) 영상을 화면 없이 처리해 프레임당 시간을 쟀다 (`src/batch.py`). 키(`q`/`s`/`p`)와 웹캠은 실제 창에서 직접 눌러 보고 확인했다.
- **기법**: `cv2.VideoCapture` 로 프레임을 읽고, FPS 는 "이번 프레임 시각 − 지난 프레임 시각"의 역수다. `cv2.waitKey` 로 키를 받는다. 일시정지 중에는 같은 프레임을 다시 보여 준다.
- **코드** (`src/app.py`)

```python
now = time.perf_counter()
fps = 1.0 / max(now - last[0], 1e-6)          # 지난 프레임과의 시간 간격
...
cv2.putText(out, f'FPS: {fps:.1f}', (10, 30), 0, .7, (0, 255, 0), 2)
k = cv2.waitKey(30 if paused else 1) & 255
if k == ord('q'): break                        # 종료
if k == ord('s'): cv2.imwrite(str(snapshot_path(state['frame'], snapshot_dir)), out)  # 스냅샷
if k == ord('p'): paused = not paused          # 일시정지
```

- **결과**: 기본 파이프라인은 프레임당 약 18ms (영상 디코딩 포함, 실행 환경에 따라 다름, 프레임당 박스 약 50개)로 예산 안이다. 1차 개선의 HOG 를 켜면 약 260ms 로 실시간이 안 된다.

### 3.2 움직임 검출: 배경 모델링

- **가정 A**: 카메라가 고정이면 "배경과 다른 픽셀 = 움직이는 물체"다.
- **가정 B**: 학습률을 잘 고르면 조명이 바뀌어도 배경을 따라가고, 멈춘 물체도 지울 수 있다.
- **검증 방법**: 실제 영상 3개(MOT17-02·04·09)에서 학습률 6가지로 바꿔, 영상 전체·멈춤 구간·밝기 변화 구간의 놓친 비율을 쟀다. 카메라 고정 11개와 이동 7개 영상도 나눠 비교했다.
- **기법**:
  - **MOG2**: 픽셀마다 밝기 분포를 가우시안 여러 개로 기억하고, 어느 분포에도 맞지 않는 픽셀을 전경으로 본다. `history` 는 몇 프레임을 기억할지이며 학습률 α ≈ 1/history 다.
  - **수동 EMA** (비교용): 배경 B ← (1 − α)·B + α·I, |I − B| > 25 인 픽셀이 전경이다.
- **코드** (`src/bgsubtract.py`)

```python
def create_mog2(history=500, var_threshold=16, detect_shadows=False):
    return cv2.createBackgroundSubtractorMOG2(history=history, varThreshold=var_threshold,
                                              detectShadows=detect_shadows)

class ManualEMA:                                 # 학습률을 직접 보이기 위한 비교 모델
    def apply(self, frame):
        diff = np.abs(x - self.background).max(axis=2)
        mask = (diff > 25).astype(np.uint8) * 255
        self.background = (1 - self.alpha) * self.background + self.alpha * x
```

- **결과**:
  - 가정 A: 고정 카메라에서는 통한다. 이동 카메라에서는 배경 전체가 움직여 박스의 **83.2%** 가 사람 없는 곳에 생겼다.
  - 가정 B: 깨졌다. 빠르면(history 20) 멈춘 사람이 배경에 흡수돼 멈춤 구간을 **100%** 놓친다. 느린 EMA(α = 0.005)는 영상 전체로는 가장 적게 놓치지만(35.9%) 밝기가 바뀐 구간은 **71.4%** 놓친다. 학습률 하나에 두 목표가 반대 방향을 원한다 (5.3절).

### 3.3 노이즈 제거와 물체 분리

- **가정**: 노이즈는 작고 사람·물체는 크다. 그래서 작은 점은 지우고 큰 덩어리만 남기면 물체 하나가 박스 하나가 된다.
- **검증 방법**: 실제 영상 3개(MOT17-02·04·09)에서 모폴로지 커널을 3·5·7·9·11 로 바꿔 프레임당 박스 수·놓친 비율·엉뚱한 곳 박스를 쟀다.
- **기법**:
  - **열림**(침식 → 팽창): 커널보다 작은 점을 지운다.
  - **닫힘**(팽창 → 침식): 물체 안의 작은 구멍을 메운다.
  - `findContours(RETR_EXTERNAL)` 로 바깥 윤곽만 찾고, 화면 면적의 0.02% 보다 작은 것은 버린다. `boundingRect` 로 박스를, 박스 가운데로 중심을 구한다.
- **코드** (`src/detector.py`)

```python
def clean_mask(mask, kernel=5):
    k = np.ones((kernel, kernel), np.uint8)
    return cv2.morphologyEx(cv2.morphologyEx(mask, cv2.MORPH_OPEN, k), cv2.MORPH_CLOSE, k)

def to_bboxes(mask, min_area_frac=0.0002):
    min_area = max(1, int(h * w * min_area_frac))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in contours:
        if cv2.contourArea(c) < min_area: continue
        x, y, bw, bh = cv2.boundingRect(c)
        out.append((x, y, x + bw, y + bh, float(area)))
```

- **결과**: 커널을 3 → 11 로 키우면 프레임당 박스가 17.9 → 10.8개로 줄지만, **엉뚱한 곳 박스 비율은 34.7 → 36.4% 로 그대로**였다. 대신 놓친 비율이 49.3 → 65.8% 로 늘었다. 실제 영상의 오검출은 작은 점이 아니라 그림자·덩어리 같은 큰 영역이라 커널로 지워지지 않고, 먼 곳의 작은 사람만 지워진다. 가정은 깨졌다 (5.3절). 실제 군중에서는 가까운 사람들이 윤곽선 하나로 붙는 "덩어리" 문제도 생겼다.

### 3.4 추적: 거리 기반 매칭과 Hungarian

- **가정 A** (과제 원형): 30fps 에서 사람은 프레임 사이에 몇 px 만 움직인다. 그러니 가장 가까운 검출이 같은 물체다.
- **가정 B** (Hungarian): 두 사람이 가까우면 "가장 가까운 쌍부터" 고르는 greedy 는 앞에서 고른 짝 때문에 뒤의 짝이 엉뚱해질 수 있다. 전체 거리 합이 최소인 배정을 하면 번호가 덜 바뀐다.

  예: 두 사람 A(0)·B(10)가 같은 방향으로 6씩 움직여 검출 x(6)·y(16)가 나왔다. 거리는 A–x 6, A–y 16, B–x 4, B–y 6 이다. greedy 는 가장 가까운 B–x(4)를 먼저 확정하고 남은 A–y(16)를 붙여 합이 20 이고, 두 사람의 번호가 뒤바뀐다. Hungarian 은 A–x(6) + B–y(6) = 12 를 고른다.
- **검증 방법**: 직접 검토한 실제 영상 구간 30개(MOT17-04)와 공개 영상 18개에서 greedy 와 Hungarian 만 바꿔 ID Switch·놓친 비율을 비교했다.
- **기법**:
  1. Track 중심과 검출 중심의 거리 행렬을 만든다.
  2. 50px 를 넘는 칸은 "짝지을 수 없음"으로 먼저 막는다(게이트).
  3. **'짝 없음' 선택지를 더한다.** Track 마다, 검출마다 "짝 없이 남기" 칸을 두고 비용 25px(게이트의 절반)을 매긴다. 행렬은 [[거리, Track 짝 없음], [검출 짝 없음, 0]] 모양의 (Track 수 + 검출 수) 정사각이 된다. 짝 하나(거리 d)는 둘 다 비워 두는 비용 50 보다 쌀 때만 맺어진다. 이 단계가 없으면 Hungarian 은 짝의 **개수**부터 최대로 맞추느라 가까운 짝 하나 대신 먼 짝 둘을 고른다 (아래 결과의 '1차').
  4. 게이트로 이어진 Track·검출 묶음끼리만 따로 푼다. 서로 50px 밖에 있는 묶음은 답에 영향을 주지 않으므로 결과는 같고, 군중에서도 행렬이 작아 빠르다.
  5. **퍼텐셜 방식 Hungarian**: 행(u)과 열(v)에 퍼텐셜을 두고, "축소 비용 C[i,j] − u[i] − v[j] = 0" 인 칸만으로 배정을 늘려 간다. 늘릴 수 없으면 가장 작은 여유만큼 퍼텐셜을 옮겨 새 0 칸을 만든다. 행을 하나씩 추가하며 반복해 O(n³) 이다.
  6. 짝이 된 Track 은 위치를 갱신하고, 25프레임 동안 짝이 없으면 삭제하고, 짝이 없는 검출은 새 ID 를 받는다.
- **코드** (`src/matcher.py`, `src/tracker.py`)

```python
def assign_min_cost(C, max_cost, unmatched_cost=None):
    ok = C <= max_cost                                   # 게이트: 50px 밖은 짝지을 수 없음
    u = max_cost / 2                                     # '짝 없음' 비용 = 25px
    for rows, cols in _components(ok):                   # 게이트로 이어진 묶음별로
        S = np.full((r + c, r + c), big)
        S[:r, :c] = np.where(sok, sub, big)              # 거리 (게이트 밖은 big)
        S[np.arange(r), c + np.arange(r)] = u            # Track i 가 짝 없이 남음
        S[r + np.arange(c), np.arange(c)] = u            # 검출 j 가 짝 없이 남음
        S[r:, c:] = 0.0                                  # 짝 없음끼리
        assign = _hungarian_square(S)                    # NumPy 만 쓴 Hungarian
        pairs += [(rows[i], cols[j]) for i, j in enumerate(assign[:r]) if j < c and sok[i, j]]

# Tracker.update — 짝 갱신, 놓친 Track 나이 증가, 삭제, 새 ID
for ti, di in pairs:
    t.bbox, t.missed = detections[di][:4], 0
    t.recent.append((self.frame, *t.center))            # 화면의 이동 경로(최근 10점)
for i, t in enumerate(self.tracks):
    if i not in used_t: t.missed += 1
self.tracks = [t for t in self.tracks if t.missed <= self.max_age]   # 25프레임
for di, d in enumerate(detections):
    if di not in used_d: self.tracks.append(Track(self.next_id, d[:4])); self.next_id += 1
```

- **검증 테스트** (`tests/test_matcher.py`): 무작위 40×40 행렬에서 scipy `linear_sum_assignment` 와 총비용이 같고, 60명 → 45명 직사각 배정도 같다. 게이트가 가까운 짝을 지키는지, '짝 없음' 비용이 먼 짝 두 개를 막는지, scipy 로 같은 문제를 풀었을 때 총비용이 같은지, 앱이 기본으로 Hungarian 을 쓰는지도 검사한다.
- **결과**:

| 직접 검토 구간 MOT17-04 (Switch 평균 / 놓친 비율) | greedy (원형) | **Hungarian (기본)** |
|---|---|---|
| 단일 이동 10구간 | 0.3 / 13.1% | **0.2** / 13.1% |
| 엇갈림 10구간 | 0.3 / 55.2% | 0.3 / 55.2% |
| 멈춤 5구간 | 0.0 / 47.5% | 0.0 / 47.5% |
| 밝기 변화 5구간 | 0.2 / 38.8% | 0.2 / 38.8% |

| 실제 영상 18개 (놓친 비율 / 엉뚱한 곳 박스 / ID Switch 합) | greedy | Hungarian 1차 (짝 개수 최대화) | **Hungarian 현재 ('짝 없음' 비용)** |
|---|---|---|---|
| MOG2 · 위치 (원형 검출) | 48.3% / 59.2% / 2,528 | 48.3% / 59.2% / 2,770 | 48.3% / 59.2% / **2,599** |
| HOG+배경 · 위치 (1차 개선) | 41.0% / 22.8% / 1,854 | 41.0% / 22.8% / 2,166 | 41.0% / 22.8% / **1,869** |
| HOG+배경 · 위치 + 멈춤 유지 (2차 개선) | 34.8% / 25.8% / 1,968 | 35.3% / 25.7% / 2,238 | 34.8% / 25.8% / **1,982** |
| └ 조정에 안 쓴 14개만 (2차 개선) | 36.4% / 25.6% / 1,697 | 37.0% / 25.3% / 1,904 | 36.4% / 25.5% / 1,712 |
| 직접 검토한 엇갈림 구간 (2차 개선, Switch) | 8 | 12 | 8 |

영상별 결과는 [reports/hungarian/SUMMARY.md](reports/hungarian/SUMMARY.md).

가정 A 는 혼자 걷는 사람에게는 맞았다. 엇갈림·멈춤·군중에서는 깨졌다 (5.4절).

가정 B 는 **실제 영상에서 깨졌다.** 1차 적용판은 짝짓기만 바꿨는데 Switch 가 10~17% 늘었다 (2,528 → 2,770, 1,854 → 2,166). 원인을 따라가 보니 "총거리 최소"를 50px 게이트 안에서 풀면 **짝의 개수를 먼저 최대로** 맞추게 된다. 예를 들어 A–x 5, A–y 45, B–x 30 이면 greedy 는 A–x 만 잇고 B 는 비워 두는데, 1차 Hungarian 은 짝 두 개를 만들려고 A–y(45) + B–x(30) 를 골랐다. 실제 영상에서는 덩어리 박스·잘린 박스·새로 나타난 사람에게 기존 번호가 이렇게 넘어갔다.

그래서 "짝 없이 남기"에도 비용(25px)을 주는 확장 행렬로 고쳤다 (기법 3번). 고친 뒤 Switch 는 greedy 대비 +0.7~2.8% 로 거의 같아졌고, 놓친 비율·오검출은 같다. 18개 중 Switch 가 줄어든 영상은 원형 검출 4개, 1차 개선 5개, 2차 개선 4개이고, 늘어난 영상은 각각 12·9·8개다. 즉 **실제 영상에서 Hungarian 이 greedy 보다 낫다고는 말할 수 없다.** 위치만 보는 짝짓기에서는 "누구와 누구를 잇는가"보다 "검출이 있는가"가 결과를 좌우한다 (7절: 추적기를 바꾸면 −7%~+4%, 검출기를 바꾸면 −27%).

과제 보너스대로 **직접 구현 Hungarian(현재판)을 앱 기본 짝짓기로 적용**했고, 원형은 `--match greedy` 로 남겼다. 엇갈림·멈춤 구간의 놓친 비율은 어느 쪽도 같았다(55.2%, 47.5%). 검출 자체가 사라지는 문제라 짝짓기 방법으로는 풀 수 없다.

### 3.5 재인식: ORB 특징점 매칭

- **가정**: 물체의 코너 패턴(특징점)은 회전이나 부분 가림에도 일부 남는다. 남은 점들이 하나의 기하 변환(호모그래피)으로 설명되면 같은 물체다.
- **검증 방법**: MOT17-02 첫 프레임에서 건물 외벽(발코니·창문, 140×140)을 잘라 등록하고, 300번째 프레임의 같은 자리를 정면 그대로, 30°·60° 회전, 30%·50% 가림, 블러 등으로 바꿔 특징점 수·매칭 수·인라이어 수를 쟀다. 앱처럼 **화면 전체**에서 찾는 경우도 600프레임 모두에서 쟀다.
- **기법**:
  - **ORB** = FAST 코너 + 방향을 맞춘 BRIEF 이진 기술자. 방향을 계산하므로 회전에 어느 정도 강하다.
  - 해밍 거리로 두 후보를 찾고(KNN k=2), 1등이 2등보다 확실히 가까울 때만(비율 0.75, Lowe 비율 검사) 남긴다.
  - 남은 짝으로 `findHomography(RANSAC, 3px)` 를 구해, 같은 변환에 맞는 점(인라이어)이 10개 이상이면 `TARGET DETECTED`.
- **코드** (`src/reid.py`)

```python
orb = cv2.ORB_create(nfeatures, fastThreshold=fast_threshold)
k1, d1 = orb.detectAndCompute(reference, None); k2, d2 = orb.detectAndCompute(current, None)
ms = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(d1, d2, k=2)
good = [p[0] for p in ms if len(p) == 2 and p[0].distance < 0.75 * p[1].distance]
H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 3)
found = int(mask.sum()) >= 10                    # 인라이어 10개 이상 → 'TARGET DETECTED'
```

- **결과**: 잘라낸 사진끼리는 모든 조건에서 판정 기준(인라이어 10)을 넘었다. 정면 123, 30° 91, 60° 90, 30% 가림 61, 50% 가림 31, 블러 11 은 23 이다. 하지만 **화면 전체에서 찾으면** 특징점 수가 중요했다. OpenCV 기본값 500개로는 같은 외벽을 600프레임 중 20프레임에서만 찾았다. 화면 전체에서 500개만 뽑으면 작은 물체에는 점이 거의 남지 않기 때문이다. 2,000개로 늘리면 596프레임에서 찾아(프레임당 약 4ms 추가) 앱 기본값을 2,000개로 바꿨다 (5.2절).

### 3.6 측정 방법: ID Switch·추적 실패를 어떻게 세는가

- **가정**: 사람이 눈으로 세면 기준이 흔들린다. 정답 박스와 자동으로 대조하면 같은 규칙으로 셀 수 있다. 단, 한두 프레임 깜빡이는 것은 번호가 바뀐 것이 아니다.
- **검증 방법**: 실제 영상 90구간(MOT17-04 30, MOT17-02·09 60)을 자동 집계하고, 구간마다 만든 이미지를 **학습자가 직접 보고** 숫자가 맞는지 확인했다. 측정 로그와 요약표가 같은 값을 내는지 테스트로 대조한다.
- **기법**:
  - 매 프레임 정답 사람과 Track 을 거리 순으로 일대일 연결한다 (50px 안).
  - 연결된 Track 번호가 바뀌고 **새 번호가 5프레임 연속** 유지되면 Switch 1회.
  - 보이는 사람이 **10프레임 연속** 연결되지 않으면 추적 실패 1회.
  - 정답 가시도 ≤ 0.5 인 프레임(절반 넘게 가려짐)은 빼고 따로 센다.
- **코드** (`src/evaluate.py:score_tracks`)

```python
if j != last[k]:                                  # 이 사람에게 붙은 Track 번호가 바뀜
    pend[k] = pend[k] + 1 if pending_id[k] == j else 1
    pending_id[k] = j
    if pend[k] >= SW_HOLD:                        # 새 번호가 5프레임 연속 → Switch
        switches += 1; last[k] = j
...
if k not in assignments:                          # 이 프레임에 연결 안 됨
    miss_run[k] += 1
    if miss_run[k] == FAIL_RUN: fails += 1        # 10프레임 연속 → 추적 실패
```

- **결과**: 90구간 모두 학습자가 이미지로 확인한 결과와 자동 집계가 같았다 (수정 0건). 이 채점 규칙을 직접 검토 구간, 실제 영상 18개, 개선 실험 전체에 똑같이 썼다.

### 3.7 1차 개선: 사람 모양을 찾는 검출기

- **가정**: 원형의 실패(그림자, 카메라 이동, 멈춤)는 "움직이는 픽셀"을 찾기 때문이다. "사람 모양"을 찾으면 덜 흔들린다.
- **검증 방법**: 같은 18개 영상, 같은 채점 규칙에서 검출 방식만 5가지로 바꿨다.
- **기법**:
  - **HOG + 선형 SVM** (OpenCV 기본 보행자 검출기): 작은 칸마다 밝기 기울기 방향의 히스토그램을 만들고, 사람 윤곽에서 나오는 패턴인지 선형 분류기로 판정한다. 사람이 작아 1.5배 확대해 돌리고, 점수 > 0.3, NMS 0.4 로 거른다.
  - **카메라 이동 판정**: 앞 60프레임에서 특징점을 LK 광류로 따라가고 RANSAC 으로 화면 전체의 이동량을 구한다. 중앙값이 1px 을 넘으면 "이동"이다.
  - **합치기**: 카메라가 고정이면 HOG 박스 + HOG 가 못 잡은 배경 차분 박스(먼 사람), 이동이면 HOG 만 쓴다.
- **코드** (`src/people.py`)

```python
def global_shift(prev, gray):                     # 카메라가 움직였는가
    pts = cv2.goodFeaturesToTrack(prev, 400, 0.01, 8)
    nxt, st, _ = cv2.calcOpticalFlowPyrLK(prev, gray, pts, None)
    M, _ = cv2.estimateAffinePartial2D(pts[ok], nxt[ok], method=cv2.RANSAC)
    return float(np.hypot(M[0, 2], M[1, 2]))

def combine(self, hog_boxes, bg_boxes):
    if self.moving:                                # 이동 카메라: 배경 차분은 믿을 수 없다
        return list(hog_boxes)
    return list(hog_boxes) + [b for b in bg_boxes if not any(near(b, h) for h in hog_boxes)]
```

- **결과**: 놓친 비율 48.3 → **41.0%**, 엉뚱한 곳 박스 59.1 → **22.8%**. 고정·소수 인원 영상은 21.7 → 11.3%. 이동 카메라는 오검출 83 → 16% 와 놓침 42 → 54% 를 맞바꿨다. 평균 194명이 있는 초밀집 영상은 56.3 → 52.5% 로 거의 그대로였다 (7절).

### 3.8 2차 개선: 멈춤 유지와 색 지문

- **가정 A (멈춤)**: 직전 프레임까지 보이던 사람의 박스가 갑자기 사라졌는데 그 자리의 색이 그대로라면, 사라진 것이 아니라 멈춰 서 있는 것이다 (배경 차분이 멈춘 사람을 배경으로 흡수했을 뿐이다).
- **가정 B (지문)**: 상의·하의 색 조합은 사람마다 다르다. 위치에 색 차이를 더해 짝지으면 엇갈린 두 사람을 구분할 수 있다.
- **검증 방법**: 규칙과 값은 4개 영상에서만 정하고, **조정에 쓰지 않은 14개 영상**으로 평가했다. 직접 검토한 실패 구간(단일·엇갈림·멈춤)도 다시 셌다.
- **기법**:
  - **색 지문**: 박스를 상체(높이 15~50%)·하체(50~90%)로 나누고, 좌우 가장자리(배경)를 뺀 뒤 HSV 히스토그램(색상 16 × 채도 8)을 만든다. 밝기(V)를 빼서 조명 변화에 덜 흔들리게 했다. 두 지문의 거리는 Bhattacharyya 거리(0 같음 ~ 1 다름)다.
  - **멈춤 유지 규칙**: (직전 프레임에 보였음) 그리고 (3회 이상 확인된 Track) 그리고 (그 자리 지문 거리 < 0.3) 이면 박스를 유지한다. 최대 150프레임. 코드에는 속도 조건(< 2px/프레임)도 있지만, 속도 추정은 조정용 영상에서 Switch 를 늘려 기본값에서 껐다. 그래서 기본 설정에서는 속도가 늘 0 이고 이 조건은 항상 통과한다.
- **코드** (`src/appearance.py`)

```python
hist = cv2.calcHist([roi], [0, 1], None, [16, 8], [0, 180, 0, 256])   # 상체·하체 각각
d = np.mean([cv2.compareHist(p, q, cv2.HISTCMP_BHATTACHARYYA) for p, q in zip(a, b)])

if (self.hold and t.missed == 0 and t.hits >= 3 and t.held < self.hold_max
        and np.linalg.norm(t.vel) < self.hold_speed
        and fp_distance(t.fp, fingerprint(hsv, t.bbox)) < self.hold_gate):
    t.held += 1; continue                          # 멈춰 서 있음 → 박스 유지
```

- **결과**:
  - 가정 A 는 맞았다. 조정 안 한 14개에서 놓친 비율 42.4 → **36.4%**, 직접 검토한 멈춤 구간 42.1 → **15.4%**. 대가로 엉뚱한 곳 박스가 22 → 26% 로 늘었다.
  - 가정 B 는 깨졌다. 고정 카메라 Switch 가 1,740 → **2,239** 로 늘었다. 같은 색 옷, 작은 박스, 겹친 박스, 조명 때문에 같은 사람의 지문이 흔들려 새 번호를 받았다. 그래서 `--tracker fingerprint` 는 옵션으로만 남기고 권장 설정에서 뺐다 (8절).
  - 엇갈림의 Switch 는 어떤 규칙으로도 줄지 않았다. "누가 누구인가"는 색 히스토그램 같은 손 설계 특징으로는 정의되지 않는다. 학습된 외형 임베딩이 필요한 지점이다 (5.6절).

### 3.9 3차 시도: 칼만+Hungarian, 사람 구분 규칙, 원근 거리 제한

- **가정 A (칼만+Hungarian)**: 칼만이 예측한 다음 위치로 Hungarian 짝짓기를 하면, 엇갈릴 때 "지금 위치"가 아니라 "가던 방향"으로 짝이 맞는다.
- **가정 B (고정 50px 이 애매함)**: 화면 아래 가까운 사람은 크고 빨리 움직이고, 위쪽 먼 사람은 작고 느리게 움직인다. 거리 제한을 사람 크기에 비례시키면 원근에 맞는다.
  - **키 비례**: 제한 = 그 Track 박스 키 × 0.5.
  - **지평선 기반** (`src/perspective.py`): 바닥이 평평하면 사람 키는 발 위치 y 에 대해 직선이다(키 ≈ a·(y − 지평선)). 검출 박스로 이 직선을 계속 맞추고(덩어리 박스 같은 이상값은 MAD 로 두 번 걸러냄), 제한 = 그 발 위치의 **예상** 키 × 0.5. 박스 하나가 잘리거나 합쳐져 키가 틀려도 제한이 흔들리지 않는다. 배경 이미지의 직선으로 소실점을 찾는 방법은 소실점만으로는 '사람 한 명이 몇 px 인지'(축척)를 모르기 때문에 사람 박스를 직접 썼다.
- **가정 C (사람 구분)**: 한 프레임 사이에 같은 사람의 키는 크게 변하지 않는다. 키가 2배 넘게 다르면 다른 사람이다(키 비교), 또는 키 차이만큼 비용을 더한다(키 차이 비용).
- **가정 D (가려짐 유지)**: 안 보이게 된 Track 의 예측 위치가 다른 사람 박스 안에 있으면 사라진 것이 아니라 그 뒤에 가려진 것이다. 삭제를 10프레임 더 미루고, 덩어리 박스에 붙은 Track 의 칼만은 보정하지 않는다.
- **검증 방법**: 18개 영상의 검출 결과(MOG2, HOG+배경)를 한 번 저장해 두고, **같은 검출 위에서 추적기만** 바꿨다. 값(키 × 0.3/0.5/0.75/1.0, 키 비교 1.3/1.5/2배, 비용 가중 0.3/1.0, 유지 10/25/50)은 조정용 4개에서만 골랐다 ([tuning_grid.json](reports/matching/tuning_grid.json)). 추적기는 박스를 지우거나 만들지 않으므로 놓친 비율·엉뚱한 곳 박스는 모든 행이 같고, ID Switch 만 달라진다.
- **코드** (`src/tracker.py` `Tracker._cost`)

```python
g = np.full(n, self.max_dist) if self.gate == "fixed" else np.maximum(self.min_gate, self.gate_k * ref)
#   ref = Track 박스 키(gate="height") 또는 지평선 모델의 예상 키(gate="scene")
C = D / g[:, None]                                  # 거리를 각자의 제한으로 나눠 비교
r = np.abs(np.log(det_h[None, :] / track_h[:, None]))
bad |= r > math.log(self.size_gate)                 # 키 비교
C = C + self.w_size * r                             # 키 차이 비용
return matcher.assign_min_cost(C, 1e18, unmatched_cost=0.5)   # 칼만 예측 위치 + Hungarian
```

- **결과** (ID Switch 합, 괄호는 현재 기본 Hungarian 대비. 전체 표는 [reports/matching/SUMMARY.md](reports/matching/SUMMARY.md))

| 추적기 | MOG2: 조정용 4 | MOG2: 평가용 14 | HOG+배경: 조정용 4 | HOG+배경: 평가용 14 | 평가용 14개 중 좋아짐/나빠짐 (MOG2 · HOG) |
|---|---:|---:|---:|---:|---|
| Hungarian (현재 기본) | 341 | 2,258 | 261 | 1,614 | — |
| **칼만+Hungarian** | 363 (+6.5%) | 2,222 (−1.6%) | 265 (+1.5%) | **1,533 (−5.0%)** | 12/2 · 10/3 |
| 칼만+greedy | 362 (+6.2%) | 2,205 (−2.3%) | 265 (+1.5%) | 1,536 (−4.8%) | 12/2 · 11/3 |
| 키 비례 거리 제한 | 376 (+10.3%) | 2,464 (+9.1%) | 379 (+45.2%) | 2,189 (+35.6%) | 7/7 · 3/9 |
| 지평선 기반 거리 제한 | 402 (+17.9%) | 2,528 (+12.0%) | 282 (+8.0%) | 1,647 (+2.0%) | 8/6 · 3/8 |
| 키 비교 (2배) | 367 (+7.6%) | 2,246 (−0.5%) | 317 (+21.5%) | 1,830 (+13.4%) | 9/5 · 6/6 |
| 키 차이 비용 (×0.3) | 359 (+5.3%) | 2,189 (−3.1%) | 278 (+6.5%) | 1,639 (+1.5%) | 9/5 · 7/5 |
| 가려짐 유지 (+10) | 346 (+1.5%) | 2,263 (+0.2%) | 267 (+2.3%) | 1,608 (−0.4%) | 2/5 · 3/3 |

직접 검토한 엇갈림 30구간의 Switch: Hungarian 7(MOG2)·6(HOG+배경) → 칼만+Hungarian 6·6. 다른 규칙도 4~10 사이로, 일관되게 줄인 규칙은 없다.

- 가정 A 는 **평가용 14개에서만** 맞았다. HOG+배경 검출에서 Switch −5.0%(14개 중 10개 감소), 특히 이동 카메라 영상에서 −19%. 하지만 값을 고르는 조정용 4개에서는 +1.5~6.5% 로 오히려 늘었다. 미리 정한 규칙(조정용에서 좋은 것만 채택)대로 **기본값은 Hungarian 으로 두고** 칼만+Hungarian 은 `--match kalman_hungarian` 옵션으로 넣었다.
- 가정 B 는 **깨졌다.** 키 비례 제한은 Switch 를 9~36% 늘렸다. 원인 추정(프레임별 확인은 안 함): (1) 고정 50px 자체가 이 영상들의 걷는 속도(30fps 에서 프레임당 수 px)보다 이미 넉넉해서, 먼 사람의 제한을 줄이면 박스가 조금만 흔들려도 끊겨 새 번호가 되고, 가까운 사람의 제한을 늘리면 옆 사람을 잡는다. (2) 배경 차분 박스의 키는 덩어리·잘림 때문에 사람 키가 아니다. 지평선 모델은 (2)를 고쳐 HOG+배경에서 +36% → +2% 로 줄였지만 50px 보다 낫지는 않았다. 이동 카메라 MOG2 에서만 −13% 였다.
- 가정 C 는 깨졌다. 같은 사람의 박스 키가 검출기 때문에 프레임마다 크게 흔들려(다리만 잡힘, 두 사람이 한 박스), 키 비교가 같은 사람을 끊은 것으로 본다(추정).
- 가정 D 는 효과가 없었다(±0.4%). 가려졌다가 다시 나올 때 다른 Track 이 이미 그 자리를 잡고 있기 때문으로 본다(추정).
- **결론**: 위치·크기만 쓰는 규칙으로는 "누가 누구인가"를 더 잘 구분하지 못했다. 원근 보정의 아이디어는 맞지만, 검출 박스의 크기가 사람 크기를 믿을 만하게 나타내지 않는 것이 먼저 풀려야 한다.
- HOG 검출은 같은 영상에서도 실행마다 조금 달라진다(영상당 Switch 0~5개 차이). 그래서 이 절의 Hungarian 수치(HOG+배경 1,875)는 3.4절(1,869)과 조금 다르다. 이 절의 비교는 모두 같은 저장 검출 위에서 했다.

---

## 4. 데이터와 측정 정의

### 4.1 데이터

| 데이터 | 용도 | 내용 |
|---|---|---|
| MOT17 원본 영상 4개 (`videos/`) | 원문 측정 표 10/10/5/5 (직접 검토한 사건 구간), 짝짓기·학습률·커널·특징점 비교 | MOT17-04(야간 거리 군중), MOT17-02(광장), MOT17-09(상점가), MOT17-11(이동 카메라 쇼핑몰). 960×540, 20초 |
| 공개 영상 18개 (MOT15·MOT17·MOT20) | 확장 검증, 개선 실험 | 정답(GT) 박스가 있는 보행자 영상. 같은 원본 프레임인 3쌍(ADL-Rundle-6 = MOT17-09 등)은 한 번만 셌다 |

모든 공개 영상은 CC BY-NC-SA 3.0 이다. 출처는 [docs/data-sources.md](docs/data-sources.md) 와 [reports/benchmarks/SUMMARY.md](reports/benchmarks/SUMMARY.md).

### 4.2 측정 정의

"추적이 잘 됐다"를 사람마다 다르게 판정하지 않도록 정답 박스와 자동 대조한다.

- **ID Switch**: 같은 정답 객체에 붙은 Track ID 가 바뀌고, 그 **같은 새 ID 가 5프레임 연속** 유지되면 1회. 한 프레임 흔들림은 세지 않는다.
- **추적 실패(사건)**: 보이는 객체가 **10프레임 연속** 검출·배정되지 않으면 그 순간 1회.
- **실패율 / 놓친 비율(프레임)**: 놓친 객체-프레임 ÷ 유효 객체-프레임 × 100.
- **가림 제외**: 정답 가시도(visibility) ≤ 0.5 인 프레임은 분모에서 뺀다.
- **엉뚱한 곳 박스**: 프로그램이 그린 박스 중 50px 안에 정답 사람이 없는 비율.
- **추적 유지율**: 보이는 프레임 중 그 객체가 '주 ID'(가장 오래 붙은 ID)로 추적된 비율. 보너스 IoU·칼만 비교용.

정답↔Track 은 거리 순 일대일 배정이고, 그 프레임에 검출이 없어 보관 중인 Track(`missed>0`)은 검출로 치지 않는다.

---

## 5. 분석 보고서

상세판: [report/analysis.md](report/analysis.md). 아래 숫자는 모두 `reports/` 의 실행 결과에서 복사했다.

### 5.1 조건별 추적 성능

**원문 표 형식** — 공개 영상 MOT17-04(야간 거리 군중, 20초)에서 16프레임 사건 구간을 조건별로 골라(단일 10 · 엇갈림 10 · 멈춤 5 · 밝기 변화 5) 정답 박스와 자동 대조했다 (`reports/metrics.json:scenarios`, 사건별 기록 [reports/measurement-log.csv](reports/measurement-log.csv)). 밝기 변화 구간은 원본 프레임의 밝기를 정해진 프레임(100·200·300·400·500)에서 0.6~1.3배로 바꾼 것이다. 검출은 MOG2(500/16) + 모폴로지 5×5, 짝짓기는 greedy(원형).

| 상황 | 테스트 횟수 | ID Switch 평균 [범위] | 추적 실패 평균 [범위] | 실패율(프레임) |
|---|---:|---:|---:|---:|
| 단일 객체 이동 | 10 | 0.3 [0..1] | 0.0 [0..0] | 13.1% |
| 두 객체 겹침 | 10 | 0.3 [0..1] | **0.8** [0..2] | **55.2%** |
| 객체 일시 정지 | 5 | 0.0 [0..0] | 0.2 [0..1] | 47.5% |
| 조명(밝기) 변화 | 5 | 0.2 [0..1] | 0.4 [0..1] | 38.8% |

같은 방식으로 MOT17-02(광장)·09(상점가)를 더한 **3개 영상 합계(30/30/15/15)**:

| 상황 | 구간 수 | ID Switch 평균 | 추적 실패 평균 | 실패율(프레임) |
|---|---:|---:|---:|---:|
| 단일 객체 이동 | 30 | 0.13 | 0.17 | 27.5% |
| 두 객체 겹침 | 30 | 0.23 | 0.57 | **56.6%** |
| 객체 일시 정지 | 15 | 0.20 | 0.27 | 42.1% |
| 조명(밝기) 변화 | 15 | 0.20 | 0.33 | 45.4% |

- **겹침이 가장 어렵다.** 두 사람이 겹치면 윤곽선 하나가 돼 한 사람을 놓친다(실패율 55~57%).
- **멈춤이 그다음이다.** 멈춘 사람이 배경으로 흡수돼 사라진다(42~48%).
- 밝기가 갑자기 바뀌면 화면 전체가 잠시 전경이 돼 사람을 놓친다(39~45%).
- 혼자 걷는 사람도 13~28% 놓친다. 머리나 다리만 잡히는 경우가 많다.
- 짝짓기를 Hungarian 으로 바꿔도 놓친 비율은 같고, Switch 만 단일 0.3 → 0.2 로 조금 줄었다 (`scenarios_hungarian`).

**직접 검토 기록** — 위 MOT17-04 30구간은 구간마다 이미지를 만들어 **학습자가 30장을 직접 검토해 모두 확인**했다 ([docs/직접검토-체크리스트.md](docs/직접검토-체크리스트.md)). 검토 기록은 정답 사람 근처의 박스가 실제로는 다른 사람의 것인 경우를 '놓침'으로 고쳐 센 값이라, 위 자동 집계보다 엄격하다.

| 상황 | 사건 수 | ID Switch | 실패 | 실패율(프레임) |
|---|---:|---:|---:|---:|
| 단일 객체 이동 | 10 | 3 | 0 | 14.4% |
| 두 객체 겹침 | 10 | 2 | 12 | 67.2% |
| 객체 일시 정지 | 5 | 0 | 3 | 68.8% |
| 조명 변화 | 5 | 1 | 2 | 38.8% |

MOT17-02·09 에서도 같은 방식으로 60개 구간을 더 골라 자동 집계했고, **학습자가 60건 모두 직접 확인**했다 (수정 0건, [docs/직접검토-체크리스트-추가.md](docs/직접검토-체크리스트-추가.md)).

| 영상 | single | cross | pause | light |
|---|---|---|---|---|
| MOT17-02 (Switch / 실패 / 놓친 프레임) | 1 / 4 / 47.5% | 1 / 6 / 64.0% | 1 / 3 / 66.3% | 0 / 2 / 58.8% |
| MOT17-09 | 0 / 1 / 21.9% | 3 / 3 / 52.1% | 2 / 0 / 12.5% | 2 / 1 / 38.5% |

MOT17-02·09 의 검토 기록은 자동 집계와 구간마다 같다(테스트 `test_log_reproduces_reviewed_auto_counts`). 어느 기록에서나 겹침과 정지가 가장 어렵다.

### 5.2 특징점 매칭 성능

MOT17-02 1번째 프레임의 건물 외벽(960×540 기준 (80,0)–(220,140))을 등록하고, 300번째 프레임의 같은 자리를 조건별로 바꿔 ORB(기본값) 매칭을 쟀다 (`metrics.json:reid`).

| 조건 | 추출된 특징점 | 매칭된 특징점 | 매칭률 | RANSAC 인라이어 |
|---|---:|---:|---:|---:|
| 정면 | 209 | 137 | 65.6% | 123 |
| 30도 회전 | 209 | 104 | 49.8% | 91 |
| 60도 회전 | 209 | 102 | 48.8% | 90 |
| 30% 가림 | 209 | 72 | 34.4% | 61 |
| 50% 가림 | 209 | 38 | 18.2% | 31 |
| (확장) 블러 11 | 209 | 28 | 13.4% | 23 |
| (확장) 밝기 절반 | 209 | 73 | 34.9% | 68 |
| (확장) 잡음 σ=40 | 209 | 78 | 37.3% | 69 |

- 회전에는 잘 버틴다(인라이어 123 → 91·90). ORB 가 점마다 방향을 계산하기 때문이다.
- 가림과 블러는 점 자체를 없앤다. 50% 가림은 인라이어 31, 블러 11 은 23 까지 떨어졌다. 판정 기준(10)은 넘었다.
- 매칭 수와 인라이어 수가 다르다(정면 137 vs 123). 판정은 RANSAC 인라이어로 한다.
- **화면 전체에서 찾으면 다르다.** 앱은 매 프레임 화면 전체(960×540)에서 특징점을 뽑는다. OpenCV 기본값인 500개면 140×140 외벽에는 점이 거의 남지 않아 600프레임 중 **20프레임**에서만 찾았다. 2,000개면 596프레임(프레임당 약 4ms 추가). 카메라가 움직이는 MOT17-11 의 전광판은 500개로 52프레임, 2,000개로 254프레임이었다 ([reports/reid-fullframe.json](reports/reid-fullframe.json), `scripts/reid_fullframe.py`). 그래서 **앱 기본값을 2,000개로 바꿨다**(`src/reid.py`). 위 표도 2,000개 기준이다.
- 완화 시도 (`reports/evaluation-improvements.json`): 민감한 ORB(`fastThreshold=5, nfeatures=1000`)는 모든 조건에서 인라이어가 약 2배(블러 11: 23 → 52)였다. SIFT 는 ORB 기본값보다 적었다(블러 11: 24).

### 5.3 배경 모델링의 한계

**학습률** — 실제 영상 3개(MOT17-02·04·09 각 20초)에서 학습률 6가지를 비교했다. OpenCV 4.11 Python 의 MOG2 에는 `setLearningRate` 가 없어 `history`(학습률 α ≈ 1/history)로 조절했다. 짝짓기는 앱 기본(Hungarian).

| 모델 | 영상 전체 놓친 비율 | 엉뚱한 곳 박스 | 멈춤 구간 놓침 | 밝기 변화 구간 놓침 |
|---|---:|---:|---:|---:|
| MOG2 history=20 (빠른 학습) | 92.6% | 60.2% | **100%** | 91.6% |
| MOG2 history=500 (기본) | 54.2% | 35.3% | 42.1% | 45.4% |
| MOG2 history=2000 (느린 학습) | 53.1% | 34.5% | 36.3% | **44.5%** |
| 수동 EMA α=0.005 (느림) | **35.9%** | 39.4% | 46.7% | 71.4% |
| 수동 EMA α=0.05 | 49.5% | **33.8%** | 48.8% | 67.7% |
| 수동 EMA α=0.2 (빠름) | 70.8% | 42.7% | 75.8% | 63.9% |

- **학습이 빠르면** 멈춘 사람뿐 아니라 천천히 걷는 사람도 배경이 된다. history=20 은 멈춤 구간을 100% 놓쳤다.
- **학습이 느리면** 멈춘 사람은 남지만 밝기가 바뀔 때 화면 전체가 전경으로 남는다. 영상 전체로는 가장 덜 놓친 EMA α=0.005 가 밝기 변화 구간은 71.4% 놓쳤다.
- 모든 열에서 가장 좋은 설정은 없다. 멈춘 사람 유지와 조명 적응이 **같은 손잡이(학습률) 하나로 반대 방향을 원한다.** MOG2 는 픽셀마다 분포를 여러 개 두어 EMA 보다 밝기 변화에 강했다(45% vs 64~71%).

**모폴로지 커널** — 같은 3개 영상에서 커널만 바꿨다 (`metrics.json:morphology_kernel`).

| 커널 | 박스 수/프레임 | 놓친 비율 | 엉뚱한 곳 박스 | ID Switch |
|---|---:|---:|---:|---:|
| 3 | 17.9 | **49.3%** | 34.7% | 380 |
| 5 (기본) | 15.7 | 54.2% | 35.3% | 315 |
| 7 | 13.9 | 58.4% | 35.7% | 297 |
| 9 | 12.2 | 62.5% | 35.6% | 275 |
| 11 | 10.8 | 65.8% | 36.4% | 219 |

커널을 키우면 박스는 줄지만 **엉뚱한 곳 박스 비율은 그대로**다. 실제 영상의 오검출은 작은 점이 아니라 그림자·흔들리는 나무·덩어리처럼 커서 커널로 지워지지 않는다. 대신 멀리 있는 작은 사람이 지워져 놓친 비율이 늘었다. ID Switch 가 줄어드는 것은 추적이 좋아져서가 아니라 추적하는 사람이 줄어서다.

**그림자와 카메라 이동** — 실제 영상에서는 그림자도 전경이 되고, 카메라가 움직이면 배경 전체가 전경이 된다. 이동 카메라 7개 영상에서 박스의 **83.2%** 가 사람 없는 곳에 생겼다(6절). 그림자 제거·전역 움직임 보정을 시도했지만 오히려 나빠졌다(7절).

### 5.4 거리 기반 추적의 한계

**매칭 전략 비교** — 실제 영상 3개(MOT17-02·04·09 각 20초 전체)에서 같은 검출(MOG2)에 짝짓기만 바꿨다.

![매칭 전략 비교](figures/matching_bonus.png)

| 전략 | greedy(원형) | Hungarian(scipy) | Hungarian(직접, 기본) | IoU | 칼만 | 칼만+Hungarian |
|---|---:|---:|---:|---:|---:|---:|
| ID Switch 합 | 315 | 315 | 315 | **313** | 333 | 331 |
| 추적 유지율 | 21.9% | 22.6% | 22.6% | **22.7%** | 21.8% | 21.4% |
| 직접 검토한 엇갈림 30구간 Switch | 7 | 7 | 7 | **4** | 6 | 6 |

- 여섯 가지의 차이가 작다(Switch 313~333). 놓친 비율은 모두 54.2% 로 같다. 검출이 절반 이상의 사람을 놓치기 때문에 "누구와 누구를 잇는가"보다 "검출이 있는가"가 결과를 좌우한다.
- 추적 유지율이 22% 로 낮은 것도 같은 이유다. 한 사람이 끊길 때마다 새 번호를 받아 '주 번호'로 추적된 프레임이 적다.
- 칼만은 오히려 Switch 가 조금 늘었다. 실제 사람은 멈추고 방향을 바꿔 등속 예측이 빗나간다.
- **어떤 짝짓기도 멈춤 구간의 놓친 비율(47.5%)은 못 고친다.** 원인이 매칭이 아니라 검출(배경 흡수)이기 때문이다.

**실패 패턴 세 가지.**
1. **엇갈림**: 두 사람이 50px 안으로 가까워지면 "가장 가까운 것"이 바뀐다. 위치만 보는 Tracker 는 누가 누구인지 모른다.
2. **멈춤**: 검출이 사라지면 25프레임 뒤 Track 이 삭제되고, 다시 움직이면 새 ID 가 된다.
3. **덩어리**: 겹친 두 사람이 윤곽선 하나가 되면 Track 하나가 둘을 대표하고, 갈라질 때 한쪽이 새 ID 를 받는다.

**규칙을 더하면 해결되는가?** — 2차 개선(8절)에서 실패 패턴마다 규칙을 만들어 직접 확인했다.

| 실패 | 시도한 규칙 | 결과 (조정에 안 쓴 14개 영상) |
|---|---|---|
| 멈춤 | 색 지문이 맞는 동안 박스 유지 | **해결 쪽.** 놓친 비율 42.4 → 36.4%, 멈춤 구간 42.1 → 15.4% |
| 엇갈림 | 색 지문으로 짝짓기 | **악화.** 고정 카메라 Switch 1,740 → 2,239 |
| 엇갈림 | 속도 예측 | 악화 (조정용 영상에서 Switch 증가, 기각) |
| 덩어리 | 사람 키 모델로 가로 분할 | 오검출만 증가 (기각) |
| 덩어리 | 겹친 박스는 지문 무시 | 실제 영상에서 Switch 증가 (기본값 끔) |
| 원근 | 화면 위쪽 작은 조각 허용 | Switch 1,582 → 1,190 로 줄었지만 놓친 비율 증가 |
| 엇갈림 | 칼만 예측 + Hungarian (3.9절) | 평가용 14개 Switch −1.6~−5.0%, 하지만 조정용 4개에서는 증가 (옵션) |
| 원근 | 거리 제한을 사람 키·지평선 모델에 비례 (3.9절) | 악화 (Switch +2~+36%) |
| 엇갈림 | 키 비교·키 차이 비용 (3.9절) | 악화 또는 변화 없음 |
| 가림 | 다른 사람 박스 뒤로 들어간 Track 유지 (3.9절) | 변화 없음 (±0.4%) |

멈춤은 "멈췄다"는 상황을 규칙으로 정의할 수 있어서 풀렸다. 엇갈림은 "누가 누구인가"를 정의해야 하는데, 색 히스토그램은 같은 옷·조명 변화·가림·작은 박스에서 흔들려 같은 사람에게 새 번호를 줬다.

### 5.5 수작업 특징의 한계

- **ORB**: 잘라낸 사진끼리는 블러 11 에서도 인라이어 23, 50% 가림에서 31 로 버텼다 (5.2절). 하지만 화면 전체에서 찾으면 작은 물체에 특징점이 적게 남는다. 특징점 500개로는 600프레임 중 20프레임에서만 찾았다. 2,000개로 늘려 회복했지만, 카메라가 움직이는 영상의 전광판은 여전히 600프레임 중 256프레임에서만 찾았다.
- **HOG**: 사람 모양은 잘 찾지만(오검출 8.6%), 가려진 사람과 작은 사람을 못 찾는다. 평균 194명이 있는 MOT20-05 에서 놓친 비율이 56.3 → 52.5% 로 거의 그대로였다.
- **색 히스토그램**: 같은 색 옷을 입은 사람을 구분하지 못하고, 조명이 바뀌면 같은 사람의 지문이 달라진다.
- 세 특징 모두 **"무엇이 같은가"를 사람이 미리 정했다.** 정한 범위 밖의 변형(블러, 가림, 비슷한 옷)이 오면 숫자를 바꿔도 돌아오지 않는다.

### 5.6 딥러닝이 필요한 이유

평가 3질문에 대한 답이다. 실패는 측정했지만, **딥러닝으로 개선 폭을 측정하지는 않았다.** 아래는 측정된 실패에 연결한 가설이다.

| 질문 | 측정된 실패 | 학습 기반 접근이 바꾸는 것 |
|---|---|---|
| 물체의 외형을 학습하면 겹침 문제가 해결될까? | 재인식이 같은 전광판을 256프레임에서 찾았는데, 거기 붙은 Track 번호는 25가지였음. 색 지문 짝짓기는 Switch 를 늘림 | Re-ID 임베딩은 위치·색이 아니라 수많은 사람 쌍에서 배운 "같은 사람" 기준으로 ID 를 잇는다 |
| 다양한 변형을 학습하면 특징점 매칭이 개선될까? | 블러 11 인라이어 123 → 23, 50% 가림 31. 화면 전체 탐색은 특징점 수에 크게 좌우됨(500개: 20/600프레임) | 블러·가림·회전을 데이터 증강으로 미리 보여 주면 그 변형에 변하지 않는 특징을 배운다 |
| 환경 변화를 학습하면 배경 모델링이 강건해질까? | 멈춤 구간 47.5% 놓침(빠른 학습이면 100%), 이동 카메라 오검출 83.2% | 움직임이 아니라 외형으로 물체를 찾는 검출기는 멈춘 사람과 카메라 이동에 영향을 덜 받는다. HOG(손 설계 외형 검출)만으로도 이동 카메라 오검출이 83 → 16% 로 줄어 방향을 확인했다 |

---

## 6. 실제 영상 확장 검증 (공개 영상 18개)

같은 프로그램·같은 규칙으로 정답이 있는 공개 영상 18개(각 최대 600프레임, 폭 ≤ 960)를 측정했다 (`scripts/evaluate_benchmark.py` → [reports/benchmarks/SUMMARY.md](reports/benchmarks/SUMMARY.md)).

| 묶음 | 영상 수 | 놓친 비율 | 엉뚱한 곳 박스 | ID Switch 합 |
|---|---:|---:|---:|---:|
| 고정 · 평균 10명 이하 | 4 | 21.7% | 33.9% | 99 |
| 고정 · 평균 10명 초과 | 7 | 50.4% | 34.8% | 1,984 |
| 이동 카메라 | 7 | 42.2% | 83.2% | 445 |
| 전체 | 18 | 48.3% | 59.1% | 2,528 |

- **사람 수가 가장 큰 요인이다** (21.7% → 50.4%). Switch 최대는 MOT20-05(평균 194명) 698회.
- 이동 카메라의 놓친 비율이 낮아 보이는 것은 착시다. 박스를 사방에 뿌려서 그중 일부가 우연히 사람 근처에 떨어진다.
- 직접 고른 16프레임 구간에서는 0~1 이던 Switch 가 20초 전체 군중에서는 수십~수백으로 늘어난다.

![같은 18개 영상, 검출·추적 방식만 바꿨을 때](figures/methods_by_group.png)

---

## 7. 1차 개선: 사람 모양 검출기(HOG) 더하기

"움직이는 것"이 아니라 "사람 모양"을 찾으면 그림자·카메라 이동에 덜 흔들리고, 멈춘 사람도 찾을 수 있다는 가설이다. 같은 18개 영상에서 **검출 방식만** 바꿨다 ([reports/improvements/SUMMARY.md](reports/improvements/SUMMARY.md)). 칸 = 놓친 비율 / 엉뚱한 곳 박스 / ID Switch.

| 묶음 | 기본 MOG2 | 그림자 제거 | 움직임 보정 | HOG 만 | **HOG + 배경 차분** |
|---|---|---|---|---|---|
| 고정 · ≤10명 (4) | 21.7 / 33.9 / 99 | 22.6 / 26.3 / 111 | 29.3 / 30.4 / 112 | 24.5 / 4.5 / 54 | **11.3** / 24.9 / 73 |
| 고정 · >10명 (7) | 50.4 / 34.8 / 1984 | 58.4 / 27.4 / 1605 | 83.8 / 21.6 / 683 | 60.5 / 7.0 / 666 | **39.7** / 23.3 / 1603 |
| 이동 (7) | 42.2 / 83.2 / 445 | 42.0 / 79.7 / 490 | 58.3 / 74.8 / 271 | 53.7 / **16.3** / 171 | = HOG 만 |
| 전체 (18) | 48.3 / 59.1 / 2528 | 54.8 / 53.8 / 2206 | 78.3 / 52.8 / 1066 | 58.4 / **8.6** / 891 | **41.0** / 22.8 / 1847 |

- **HOG 만**: 엉뚱한 곳 박스가 59.1 → 8.6% 로 크게 줄지만, 먼 사람·가려진 사람을 놓쳐 놓친 비율은 58.4% 로 늘었다.
- **HOG + 배경 차분**: 카메라가 고정이면 HOG 가 못 잡은 먼 움직임 박스를 더한다. 두 장점을 합쳐 놓친 비율 48.3 → 41.0%, 엉뚱한 곳 박스 59.1 → 22.8%.
- **이동 카메라**: 배경 차분을 쓸 수 없어 HOG 만 쓴다. 오검출 83 → 16% 와 놓침 42 → 54% 를 맞바꿨다.
- **그림자 제거, 전역 움직임 보정**: 효과가 없거나 역효과였다. 움직임 보정은 고정 군중에서 놓친 비율을 83.8% 까지 올렸다.
- **추적기만 바꾸기**: greedy → 칼만으로 바꾸면 Switch 변화가 −7% ~ +4% 였다. 실제 영상의 병목은 매칭이 아니라 검출이다.
- **비용**: HOG 계열은 프레임당 약 0.26초(기본 0.02초)로 실시간이 안 된다.

---

## 8. 2차 개선: 정교한 규칙과 외형 지문

1차 개선 후 남은 실패(멈춤, 엇갈림, 덩어리, 원근)마다 규칙을 만들고, 사람마다 색 지문을 붙였다. 규칙을 영상에 맞추면 점수가 부풀므로 **규칙과 값은 4개 영상(MOT17-02·04·09, TUD-Stadtmitte)에서만 정하고, 나머지 14개로 평가했다** ([reports/rules/SUMMARY.md](reports/rules/SUMMARY.md)).

| 조합 | 조정에 안 쓴 14개 | 전체 18개 |
|---|---|---|
| A 원형 MOG2 · 위치 | 47.4 / 61.4 / 2185 | 48.3 / 59.2 / 2528 |
| A2 원형 · 지문 짝짓기 | 47.4 / 61.4 / 2580 | 48.3 / 59.2 / 2941 |
| C HOG+배경 · 위치 | 42.4 / 22.1 / 1582 | 41.0 / 22.8 / 1854 |
| **C3 HOG+배경 · 위치 + 멈춤 유지** (`--detector hybrid --tracker hold`) | **36.4** / 25.6 / 1697 | **34.8** / 25.8 / 1968 |
| C4 HOG+배경 · 지문 짝짓기 + 멈춤 유지 | 33.7 / 26.6 / 2205 | 32.2 / 26.8 / 2520 |
| D3 + 원근 작은 조각 규칙 · 멈춤 유지 | 44.1 / 23.1 / **1190** | 41.9 / 22.8 / **1430** |

칸 = 놓친 비율 / 엉뚱한 곳 박스 / ID Switch.

**직접 검토한 실패 구간 다시 세기** (MOT17-02·04·09, 놓친 프레임 / Switch)

| 조합 | 단일 | 엇갈림 | 멈춤 |
|---|---|---|---|
| A 원형 | 27.5% / 4 | 56.6% / 7 | 42.1% / 3 |
| C HOG+배경 | 13.5% / 3 | 32.0% / 5 | 17.9% / 2 |
| C3 + 멈춤 유지 | **8.8%** / 3 | **19.7%** / 8 | **15.4%** / 2 |
| C4 + 지문 짝짓기 | 6.5% / 3 | 18.7% / 5 | 15.4% / 3 |

**배운 것.**
- **멈춤 유지는 통했다.** 조정에 안 쓴 14개에서도 놓친 비율 42.4 → 36.4% 로 재현됐다. 대가로 엉뚱한 곳 박스가 22 → 26% 로 늘었다 (사람이 떠난 자리에 박스가 잠시 남는다).
- **색 지문 짝짓기는 역효과였다.** 고정 카메라에서 Switch 1,740 → 2,239 로 늘었다. 이동 카메라에서만 445 → 341 로 줄었다. 그래서 `--tracker fingerprint` 는 옵션으로만 두고 권장 설정에서 뺐다.
- **엇갈림의 Switch 는 어떤 조합에서도 줄지 않았다** (7 → 5~9). 놓친 프레임은 56.6 → 19.7% 로 줄었으니, 이제 "찾기"보다 "누구인지"가 문제다. 학습된 외형 임베딩(Re-ID)이 필요한 지점이다.
- 기각한 규칙: 덩어리 가로 분할, 지문 재연결, 겹친 박스 지문 무시, 속도 예측. 모두 조정용 영상에서 Switch 나 오검출을 늘렸다.

---

## 9. 보너스 과제

### 9.1 Hungarian Algorithm 직접 구현 (보너스 1)

`matcher._hungarian_square` 는 NumPy 만으로 쓴 퍼텐셜(potentials) 방식 Hungarian 이다. O(n³) 이라 수십 명 군중에서도 쓸 수 있다. 정사각이 아닌 비용 행렬은 큰 값으로 채워 정사각으로 만들고, 거리 50px 을 넘는 짝은 버린다.
- 검증 (`tests/test_matcher.py`): 무작위 40×40 행렬에서 scipy `linear_sum_assignment` 와 총비용이 같고, 60명 → 45명 직사각 배정도 같다.
- **적용**: 앱(`src/app.py`)과 배치(`src/batch.py`)의 기본 짝짓기다 (`--match hungarian`). 멈춤 유지 추적기(`--tracker hold`)도 같은 직접 구현을 쓴다. 50px 게이트를 **풀기 전에** 적용해, 먼 짝 하나 때문에 가까운 짝이 밀려나지 않게 했다 (`matcher.assign_min_cost`).
- greedy 대비 (실제 영상 3개, 20초 전체): Switch 315 → 315, 유지율 21.9 → 22.6%. 직접 검토 구간(MOT17-04)에서는 단일 이동 Switch 0.3 → 0.2. scipy 와 직접 구현의 결과가 같다.
- greedy 대비 (실제 영상 18개): 1차 적용판은 Switch 가 2,528 → 2,770 으로 늘었다. 짝 개수를 최대로 맞추느라 먼 짝을 억지로 잇는 것이 원인이었고, '짝 없음' 비용을 넣어 고친 뒤 2,599 (개선판 1,968 → 1,982) 로 greedy 와 거의 같아졌다 (3.4절).

### 9.2 침입 감지 구역 (보너스 2)

- 앱 화면에서 **마우스 왼쪽 드래그로 구역을 그리고**, 오른쪽 클릭으로 지운다 (`app.zone_mouse_handler`). `--zone x1,y1,x2,y2` 로도 정할 수 있다.
- 구역 안의 Track 은 빨간 박스로 바뀌고, 화면에 `INTRUSION: ID n`, 터미널에 `[경고] 침입 감지` 가 나온다.
- 진입·이탈은 `--zone-log` CSV 에 남는다. 시연 로그 [reports/zone-log.csv](reports/zone-log.csv): MOT17-02(광장) 20초에 바닥 구역 (600,300)–(760,420) 을 두자 31개 Track 이 진입·이탈 198건을 남겼다. 처음 10프레임 남짓의 진입·이탈은 MOG2 가 배경을 배우기 전(화면 대부분이 전경)에 생긴 잘못된 기록이다.

### 9.3 IoU 기반 매칭 (보너스 3)

박스 겹침(IoU)으로 짝을 짓는 `match="iou"`. 실제 영상 3개에서 greedy 대비 Switch 315 → 313, 유지율 21.9 → 22.7%, 직접 검토한 엇갈림 30구간 Switch 7 → **4** 로 여섯 전략 중 가장 좋았다. 30fps 에서는 걷는 사람의 박스가 프레임 사이에 많이 겹치고, 겹친 박스끼리만 이어서 엇갈릴 때 옆 사람으로 덜 넘어가는 것으로 본다 (추정, 프레임별 확인은 안 함).

### 9.4 칼만 필터 (보너스 4)

`kalman.CentroidKalman` 은 `cv2.KalmanFilter(4, 2)` 등속 모델이다(상태: x, y, vx, vy). 예측한 위치로 짝을 짓는다.
- 적용 전(greedy) → 후 (실제 영상 3개): Switch 315 → 333, 유지율 21.9 → 21.8%, 엇갈림 30구간 Switch 7 → 6. 전체로는 오히려 조금 나빠졌다.
- 실제 영상 18개에서도 추적기만 칼만으로 바꿨을 때 Switch 변화가 −7% ~ +4% 였다 (7절). 실제 사람은 멈추고 방향을 바꿔 등속 가정이 맞지 않는다.
- **칼만+Hungarian** (`--match kalman_hungarian`): 예측 위치로 직접 구현 Hungarian 짝짓기. 실제 영상 3개에서 Switch 331, 유지율 21.4%. 공개 영상 18개 중 평가용 14개 Switch −1.6% (MOG2) · −5.0% (HOG+배경), 조정용 4개는 +6.5% · +1.5% (3.9절).

### 9.5 재인식 로그 (T11)

`--reid-log` 는 참조 물체를 찾음/추적 끊김/사라짐을 기록한다. 시연 (`scripts/demo_reid_zone.py` → [reports/reid-log.csv](reports/reid-log.csv), [reports/reid-zone-demo.json](reports/reid-zone-demo.json)): MOT17-11(쇼핑몰, 카메라 이동) 300번째 프레임의 오른쪽 위 전광판을 잘라 등록하고, 같은 영상 600프레임 전체에서 찾았다.

| frame | event | track_id | id_status | 의미 |
|---:|---|---:|---|---|
| 56 | found | 126 | new | 전광판 첫 인식, 그 자리의 Track 126 |
| 57 | lost | | | 다음 프레임에 놓침 |
| 59 | found | 60 | new | 다시 찾음, 그런데 **다른 Track(60)** |
| 63 | found | 60 | reused | 다시 찾음, 같은 Track(60) |
| 84 | track_changed | 64 | new | 같은 전광판인데 또 다른 Track(64)이 잡힘 |

- 600프레임 중 **256프레임**(56~514)에서 찾았고, 기록은 133건이다(찾음 25, 놓침 25, Track 바뀜 83). 카메라가 움직여 전광판이 화면 밖으로 나가면 놓쳤다. 특징점 500개였을 때는 50프레임(293~440)에서만 찾았다 (5.2절).
- 특징점 재인식은 물체를 다시 찾지만, Tracker 는 위치만 보므로 같은 전광판에 붙는 Track 번호가 25가지로 바뀌었다. 5.6절 첫 질문의 근거다.

### 9.6 성능

`videos/MOT17-11-FRCNN_960x540_20s.mp4` (600프레임, 이동 카메라 쇼핑몰) 헤드리스 처리: **약 18 ms/프레임** (영상 디코딩 포함, 실행 환경에 따라 다름, `reports/video-benchmark.json`). 25fps 예산 40ms 안이다. HOG 를 켜면 약 260ms/프레임이다.

---

## 10. 요구사항 대조표

| 원문 요구 | 구현 / 근거 |
|---|---|
| `cv2.VideoCapture` 로 웹캠 또는 영상 파일 | `app.run` (`--input`, 생략 시 웹캠 0). 웹캠 동작은 학습자가 직접 확인 |
| 실시간 FPS 표시 | `process_frame` 좌상단 `FPS` |
| 키 `q` 종료, `s` 스냅샷, `p` 일시정지 | `app.run` 키 처리. 학습자가 실제 키보드로 직접 확인 ([reports/gui-native-verification.json](reports/gui-native-verification.json)) |
| MOG2 또는 프레임 차분 | `bgsubtract.create_mog2`, 수동 EMA |
| 모폴로지 열림·닫힘 | `detector.clean_mask` |
| 학습률 3종 이상 비교 | 5.3절 (MOG2 history 3종 + EMA α 3종) |
| 윤곽선, 면적 필터, 바운딩 박스·중심 | `detector.to_bboxes` |
| `tracker.py` 의 Tracker 클래스 | `src/tracker.py` |
| 거리 기반 매칭, 가장 가까운 객체에 같은 ID | `Tracker._pairs` (50px 게이트, 기본 Hungarian · `--match greedy` 로 원형) |
| N 프레임 이상 사라지면 삭제, 새 객체에 새 ID | `max_age=25`, `next_id` |
| 이동 경로 표시 | 최근 위치를 파란 선으로 연결 |
| ORB/SIFT 로 미리 준비한 이미지의 특징점 | `reid.orb_match` (`--reference`) |
| 매 프레임 매칭, 찾으면 `TARGET DETECTED` | `process_frame`, RANSAC 인라이어 ≥ 10 |
| ID Switch, 추적 실패 횟수, 조건별 실패율 측정 | `src/evaluate.py`, 4.2절 정의 |
| 측정 기록 템플릿 (영상명·조건·프레임 범위·Switch·실패·메모) | [reports/measurement-log.csv](reports/measurement-log.csv) |
| 보고서: 조건별 추적 성능 (10/10/5/5) | 5.1절 (실제 영상 MOT17-04 사건 구간, 직접 검토) |
| 보고서: 특징점 매칭 5조건 | 5.2절 |
| 보고서: 배경 모델링의 한계 | 5.3절 |
| 보고서: 거리 기반 추적의 한계 | 5.4절 (+ 규칙 추가 실험) |
| 보고서: 수작업 특징의 한계 | 5.5절 |
| 보고서: 딥러닝이 필요한 이유 3질문 | 5.6절 |
| 보너스 1: Hungarian 직접 구현, greedy 와 비교 | 9.1절 |
| 보너스 2: 마우스로 침입 구역, 경고, 로그 | 9.2절 |
| 보너스 3: IoU 매칭, Switch·유지율 비교 | 9.3절 |
| 보너스 4: `cv2.KalmanFilter`, 적용 전후 비교 | 9.4절 |

---

## 11. 한계와 정직한 메모

- **직접 촬영한 영상 대신 공개 데이터셋을 썼다.** 원문은 20~30초 영상을 직접 찍어 측정하라고 한다. 촬영에 협조해 줄 사람을 구할 수 없었고, 동의 없이 지나가는 사람을 찍는 것은 초상권·개인정보 침해가 될 수 있어 직접 촬영은 할 수 없었다. 대신 연구용으로 공개된(CC BY-NC-SA 3.0) 보행자 영상 MOT17 에서 원문과 같은 조건(단일 10, 겹침 10, 정지 5, 조명 5) 구간을 골라 원문 양식대로 기록했다. 정답 박스가 있어 자동 대조가 가능하다는 장점도 있었다.
- **카메라 고정/이동 기준 1px 은 같은 18개 영상을 보고 정했다.** 다른 영상에서는 기준이 맞지 않을 수 있다.
- **1차 개선(7절)은 조정용/평가용을 나누지 않았다.** HOG 값(확대 1.5, 점수 0.3)을 같은 영상에서 보고 정했다. 2차 개선부터 4개/14개로 나눴다.
- **2차 개선의 원형 수치는 직접 검토 기록과 조금 다르다.** 검토 기록은 다른 OpenCV 빌드로 만들었고, MOT17-04 는 수작업으로 보정했다.
- **OpenCV 버전에 따라 ORB 수치가 조금 달라진다** (예: 30° 인라이어 4.11 에서 29, 5.1 에서 28). 추적 카운트는 같았다.
- **저FPS 영상**(7~14fps)에서는 같은 10프레임이 더 긴 시간이다. MOT15 는 가시도 정답이 없어 가림 제외가 적용되지 않는다.
- **딥러닝은 측정하지 않았다.** 5.6절은 측정된 실패에 연결한 가설이다.

---

## 12. 정정 이력

검증 과정에서 찾은 잘못을 감추지 않고 고쳤다. 날짜별 원문은 git 기록과 [docs/independent-reverification.md](docs/independent-reverification.md).

| 날짜 | 잘못 | 정정 |
|---|---|---|
| 2026-10-10 | `gates.json` 수치를 실행 없이 코드에 직접 적었다 | 실제 측정기로 교체, 테스트가 산출물을 검증 |
| 2026-10-10 | `MISSION_STRICT` 를 문서에만 적고 구현하지 않았다 | conftest 에서 재계산 대조 구현 |
| 2026-10-10 | `hungarian_manual` 이 행 > 열일 때 일부 Track 을 영구 배제 | 정정 + 회귀 테스트 |
| 2026-10-10 | 입력이 없어도 `src.batch` 가 0프레임으로 보고서를 덮어씀 | 명시적 오류 |
| 2026-10-11 | 측정 환경을 OpenCV 5.0 으로 표기, 특징점 표 30° 행 오기 | provenance 대로 4.11, 표 재복사 |
| 2026-10-11 | 화면 문구 `TARGET FOUND` | 원문대로 `TARGET DETECTED` |
| 2026-12-08 | 측정 로그와 요약표가 서로 다른 MOG2 값으로 측정됨 | 단일 출처 + 일치 테스트 |
| 2026-12-08 | 보고서 결론이 정정 전 수치(정지 Switch 4.0 등) | 정정 후 수치로 재작성 |
| 2026-12-08 | "Hungarian 직접 구현"이 실제로는 순열 전수 탐색(n!) | 퍼텐셜 방식 O(n³) 으로 교체, scipy 대조 테스트 |
| 2026-12-08 | 칼만이 `cv2.KalmanFilter` 가 아닌 직접 행렬 계산 | `cv2.KalmanFilter` 로 교체 |
| 2026-12-08 | 침입 구역을 명령줄로만 지정 (원문은 마우스) | 마우스 드래그 지정 추가 |
| 2026-12-08 | IoU·칼만 비교에 원문 지표 '유지율'이 없음 | 추적 유지율 측정 추가 |
| 2026-12-08 | 카메라 이동 판정(위상 상관)이 MOT20 군중을 이동으로 오판 | 특징점 + RANSAC 전역 이동으로 교체 |
| 2026-12-08 | 직접 구현 Hungarian 이 비교용으로만 있고 앱에는 쓰이지 않았다 | 앱·배치·멈춤 유지 추적기의 기본 짝짓기로 적용, 실제 영상에서 greedy 와 비교 |
| 2026-12-08 | 적용한 Hungarian 이 짝 개수를 먼저 최대화해 실제 영상 Switch 를 10~17% 늘렸다 | '짝 없음' 비용(25px)을 둔 확장 행렬로 수정 → greedy 대비 +0.7~2.8% |
| 2026-12-08 | 멈춤 유지 규칙을 "느리게 움직이던 Track"이라고 설명했지만, 기본 설정에서는 속도 추정이 꺼져 있어 속도 조건이 항상 통과했다 | 설명을 실제 동작(직전 프레임에 보였음 + 3회 확인 + 지문 일치)으로 정정 |

학습 계획·결정 기록은 [codyssey-A3-2-studylog](https://github.com/giyeop-cody/codyssey-A3-2-studylog), 일정·게이트는 [docs/learning-map.md](docs/learning-map.md).
