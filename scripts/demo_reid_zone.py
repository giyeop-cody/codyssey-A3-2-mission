"""재인식 로그(T11)·침입 감지 구역(보너스) 헤드리스 시연 — 실제 영상(videos/ 의 MOT17).

  재인식: MOT17-11(쇼핑몰, 카메라 이동) 300번째 프레임의 오른쪽 위 전광판을 등록 사진으로 잘라
          같은 영상 전체에서 찾는다 → reports/reid-log.csv
  침입 구역: MOT17-02(광장, 고정 카메라)에서 사람이 지나가는 바닥 구역 → reports/zone-log.csv
src.app.process_frame 을 그대로 쓴다(앱 기본 설정: MOG2 + Hungarian, ORB 특징점 500개).
"""
import json, sys
from pathlib import Path
import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.app import make_state, process_frame, write_event_log  # noqa: E402

REID_VIDEO = ROOT / 'videos' / 'MOT17-11-FRCNN_960x540_20s.mp4'
REID_FRAME, REID_BOX = 300, (760, 0, 960, 120)          # x1, y1, x2, y2 (960×540)
ZONE_VIDEO = ROOT / 'videos' / 'MOT17-02-FRCNN_960x540_20s.mp4'
ZONE = (600, 300, 760, 420)                              # 광장 오른쪽 바닥


def read(path):
    cap = cv2.VideoCapture(str(path))
    while True:
        ok, f = cap.read()
        if not ok:
            break
        yield f
    cap.release()


def main(out_dir=ROOT / 'reports'):
    out_dir = Path(out_dir)
    frames = list(read(REID_VIDEO))
    x1, y1, x2, y2 = REID_BOX
    ref = ROOT / 'data' / 'demo-reference.png'
    ref.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(ref), frames[REID_FRAME][y1:y2, x1:x2])
    state = make_state(reference=str(ref))
    found = []
    for i, f in enumerate(frames):
        if process_frame(f, state)[3]:
            found.append(i + 1)
    write_event_log(out_dir / 'reid-log.csv', state['reid_events'],
                    ['frame', 'event', 'track_id', 'id_status', 'center'])
    zstate = make_state(zone=ZONE)
    n_zone = 0
    for f in read(ZONE_VIDEO):
        process_frame(f, zstate)
        n_zone += 1
    write_event_log(out_dir / 'zone-log.csv', zstate['intrusion_events'], ['frame', 'event', 'track_id'])
    summary = {'reid_video': REID_VIDEO.name, 'reid_reference': {'frame': REID_FRAME + 1, 'box': REID_BOX},
               'frames': len(frames), 'found_frames': len(found),
               'found_first_last': [found[0], found[-1]] if found else None,
               'reid_events': len(state['reid_events']),
               'zone_video': ZONE_VIDEO.name, 'zone': ZONE, 'zone_frames': n_zone,
               'intrusion_events': len(zstate['intrusion_events']),
               'intrusion_tracks': len({e['track_id'] for e in zstate['intrusion_events']})}
    (out_dir / 'reid-zone-demo.json').write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    return summary


if __name__ == '__main__':
    main()
