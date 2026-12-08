# 실험에 쓴 실제 영상 (MOT17)

| 파일 | 장면 | 카메라 | 길이 | 쓰인 곳 |
|---|---|---|---|---|
| `MOT17-02-FRCNN_960x540_20s.mp4` | 광장, 보행자 다수 | 고정 | 20초 (600f) | 전체 자동 측정 · 추가 검토 30구간 |
| `MOT17-04-FRCNN_960x540_20s.mp4` | 야간 거리 군중(높은 시점) | 고정 | 20초 (600f) | 전체 자동 측정 · 직접 검토 30구간 |
| `MOT17-09-FRCNN_960x540_17.5s.mp4` | 상점가 보행로 | 고정 | 17.5초 (525f, 시퀀스 전체) | 전체 자동 측정 · 추가 검토 30구간 |
| `MOT17-11-FRCNN_960x540_20s.mp4` | 쇼핑몰 | 이동 | 20초 (600f) | 전체 자동 측정 · 앱 창 확인 |

- 원본 JPEG 1~600프레임(09는 1~525)을 960×540으로 줄여 30FPS mp4로 묶은 것이다. 내용은 바꾸지 않았다.
  밝기 변화 구간(light)은 분석 때 디지털 밝기를 적용했을 뿐, 이 영상 파일에는 적용하지 않았다.
- 원본 프레임의 SHA-256은 `reports/verification-inputs.json`(04·11), `reports/verification-inputs-extra.json`(02·09)에 있다.
- 재생성: `python scripts/fetch_mot17.py --sequence 02` 등으로 받은 뒤 이 폴더의 영상과 같은 방식으로 묶는다.

## 출처와 라이선스

- **MOT17** — MOTChallenge (https://motchallenge.net/data/MOT17/), Milan, Leal-Taixé, Reid, Roth, Schindler,
  "MOT16: A Benchmark for Multi-Object Tracking", arXiv:1603.00831, 2016.
- 받은 곳: Hugging Face 미러 `Morrison1025/MOT17`, 리비전 `18fea9c0394dafc611032c5d419ff50b2b28af3f`.
- 라이선스: **CC BY-NC-SA 3.0** (저작자 표시 · 비영리 · 동일조건 변경허락). 이 폴더의 영상도 같은 조건을 따른다.
  상업적 용도로 쓰지 않는다.
