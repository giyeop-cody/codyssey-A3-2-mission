"""재인식 로그(T11)·침입 감지 구역(보너스) 헤드리스 시연.

결정론적 합성 장면: 사각형 물체가 좌→우로 이동하며 침입 구역을 통과하고,
등록된 타겟(텍스처 패치)이 등장(40f)→사라짐(70f)→재등장(100f)한다.
src.app.process_frame 을 그대로 써서 reports/reid-log.csv·reports/zone-log.csv 를 만든다.
합성 시연이므로 실제 CCTV 재인식 성능을 뜻하지 않는다.
"""
import json, sys
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.app import make_state, process_frame, write_event_log  # noqa: E402

H, W, N = 360, 480, 130
ZONE = (200, 0, 280, 360)


def frames(tex):
    for i in range(N):
        f = np.full((H, W, 3), 40, np.uint8)
        x = 10 + i * 3
        cv2.rectangle(f, (x, 60), (x + 30, 90), (255, 255, 255), -1)
        if 40 <= i < 70:
            f[200:320, 60:180] = tex[:, :, None]       # 1차 등장(왼쪽)
        elif i >= 100:
            f[200:320, 320:440] = tex[:, :, None]      # 재등장(오른쪽)
        yield f


def main(out_dir=ROOT / 'reports'):
    tex = (np.random.default_rng(7).random((120, 120)) * 255).astype(np.uint8)
    ref = ROOT / 'data' / 'demo-reference.png'
    ref.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(ref), tex)
    state = make_state(reference=str(ref), zone=ZONE)
    for f in frames(tex):
        process_frame(f, state)
    out_dir = Path(out_dir)
    write_event_log(out_dir / 'reid-log.csv', state['reid_events'],
                    ['frame', 'event', 'track_id', 'id_status', 'center'])
    write_event_log(out_dir / 'zone-log.csv', state['intrusion_events'], ['frame', 'event', 'track_id'])
    summary = {'frames': N, 'zone': ZONE, 'target_visible_frames': [[41, 70], [101, N]],
               'reid_events': state['reid_events'], 'intrusion_events': state['intrusion_events']}
    print(json.dumps(summary, indent=1))
    return summary


if __name__ == '__main__':
    main()
