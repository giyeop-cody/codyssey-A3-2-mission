# 실제 영상 프레임별 시각 검토

30 selected 16-frame event windows within two 20-second streams; not 30 independent clips or a whole-clip manual census. Single means one reviewed target in a crowded scene. Lighting is digital gain stress on real footage, not physical lamp variation.

Codex frame-by-frame first-pass review of 30 contact sheets, assisted by automatic proposals. **Learner visual review (2026-12-08): all 30 contact sheets checked, every count agreed, no corrections** — see `docs/직접검토-체크리스트.md`.

One source frame counted once. New ID >=5 consecutive eligible frames; visible misses >=10 consecutive frames; visibility <=0.5 excluded; initial ID established within each event window.

원본: MOT17-04-FRCNN 1–600프레임, 30 FPS, 20초. 조명 조건: 같은 영상에 명시된 gain_schedule을 적용. 빨강은 GT, 청록은 자동 검출 후보. 잘못된 사람/바닥 매칭은 reviewed.json의 corrections에 수정 이유와 프레임을 기록했다. 자동 전 구간 결과와 이 선택 구간 결과는 서로 다른 측정이다.

|조건|사건 수|ID switch|실패 사건|누락/유효 객체 프레임|누락률|
|---|---:|---:|---:|---:|---:|
|single|10|3|0|23/160|14.37%|
|cross|10|2|12|213/317|67.19%|
|pause|5|0|3|55/80|68.75%|
|light|5|1|2|31/80|38.75%|

## 사건별 기록

|사건|대상 GT ID|프레임|switch|실패|비고|
|---|---|---|---:|---:|---|
|[single-01](single-01.jpg)|[65]|80–95|0|0|Head-only detection; 9 consecutive misses, below failure threshold.|
|[single-02](single-02.jpg)|[68]|80–95|0|0|Stable partial body/shoe detection.|
|[single-03](single-03.jpg)|[75]|80–95|0|0|Stable ID but occasionally merged with companion.|
|[single-04](single-04.jpg)|[80]|80–95|0|0|Transient ID changes last at most 4 frames; no sustained switch.|
|[single-05](single-05.jpg)|[99]|100–115|0|0|Isolated walking target with stable ID.|
|[single-06](single-06.jpg)|[122]|200–215|1|0|Merged foreground box changes from T68 to T79 for 7 frames.|
|[single-07](single-07.jpg)|[1]|240–255|1|0|T104 changes to T105 for 5 frames.|
|[single-08](single-08.jpg)|[70]|240–255|1|0|Partial shoe detection T62 persists 7 frames; companion nearby.|
|[single-09](single-09.jpg)|[83]|240–255|0|0|Stable merged box includes companion; not a clean isolated scene.|
|[single-10](single-10.jpg)|[3]|280–295|0|0|Floor false associations removed; scattered partial detections interrupt miss runs.|
|[cross-01](cross-01.jpg)|[63, 65]|100–115|0|1|Overlapping dark-clothed people; corrected head association. G63 excluded when visibility <=0.5.|
|[cross-02](cross-02.jpg)|[70, 71]|100–115|0|1|Hat detections were assigned to wrong person; corrected.|
|[cross-03](cross-03.jpg)|[83, 89]|100–115|1|1|Foreground white-shirt target changes ID for 5 frames; blonde target missed.|
|[cross-04](cross-04.jpg)|[85, 88]|100–115|0|2|Both visible overlapping targets are missed for 16 frames.|
|[cross-05](cross-05.jpg)|[87, 89]|100–115|0|2|Crowd overlap; third-person boxes cannot count as target detections.|
|[cross-06](cross-06.jpg)|[3, 80]|115–130|0|1|G80 has T33 at 115, T29 at 123–124, 128 and 130, with T33 at 129 and intervening misses; no new ID persists for 5 consecutive frames. G3 is missed for all 16 frames (one failure event).|
|[cross-07](cross-07.jpg)|[84, 87]|115–130|0|1|Rear shoulders detected; foreground jersey target missed.|
|[cross-08](cross-08.jpg)|[2, 89]|130–145|1|1|Blonde head detected only at 142–144; blue-suit ID changes for 6 frames.|
|[cross-09](cross-09.jpg)|[60, 70]|145–160|0|1|Standing rear target missed; hat/shoe boxes belong to foreground walker.|
|[cross-10](cross-10.jpg)|[60, 71]|160–175|0|1|Rear target missed; ambiguous merged legs treated conservatively.|
|[pause-01](pause-01.jpg)|[1]|181–196|0|1|Stationary phone user absorbed into background; wrist detected at final frame.|
|[pause-02](pause-02.jpg)|[4]|406–421|0|1|Stationary gray jacket next to scooter; off-target detections removed.|
|[pause-03](pause-03.jpg)|[5]|306–321|0|0|Stationary body but hand motion creates intermittent partial detections.|
|[pause-04](pause-04.jpg)|[60]|461–476|0|0|Stationary body with hand gestures; tiny hand/upper-body detection remains.|
|[pause-05](pause-05.jpg)|[62]|186–201|0|1|Standing target behind lamp; unrelated bright-area detection removed.|
|[light-01](light-01.jpg)|[2]|95–110|0|1|Digital gain changes 1.0 to 0.6; visible target missed for 11 frames.|
|[light-02](light-02.jpg)|[2]|195–210|0|1|Digital gain changes 0.6 to 1.3; visible target missed for 11 frames.|
|[light-03](light-03.jpg)|[1]|295–310|0|0|Digital gain changes 1.3 to 0.65; 8-frame miss followed by 3-frame new ID, below thresholds.|
|[light-04](light-04.jpg)|[1]|395–410|1|0|Digital gain changes 0.65 to 1.25; T180 changes to T298 for 11 frames.|
|[light-05](light-05.jpg)|[1]|495–510|0|0|Digital gain changes 1.25 to 0.7; T408 appears intermittently for at most 3 consecutive frames.|

## 재현

`python scripts/fetch_real_video.py --sequence 04` 후 `python scripts/prepare_manual_review.py`를 실행해 후보와 이미지들을 생성한다. `python scripts/count_reviewed_events.py`는 버전 관리된 reviewed.json의 수정 이력을 후보에 적용해 계수를 재계산·비교한다. 시각 판단은 별도 검토자가 이미지와 corrections를 검토해야 하며, 재실행이 사람의 판단을 자동 증명하지 않는다.
