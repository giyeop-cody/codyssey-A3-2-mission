"""스냅샷 파일명·침입 감지 구역(보너스)·재인식 로그(T11) 회귀 테스트."""
import csv

import cv2
import numpy as np

from src import app
from src.app import make_state, process_frame, snapshot_path, _log_reid
from src.tracker import Track


def _moving_square_frames(n=40, size=(200, 300)):
    h, w = size
    for i in range(n):
        f = np.zeros((h, w, 3), np.uint8)
        x = 10 + i * 6
        cv2.rectangle(f, (x, 80), (x + 30, 110), (255, 255, 255), -1)
        yield f


def test_snapshot_path_never_overwrites(tmp_path):
    first = snapshot_path(7, tmp_path)
    first.write_bytes(b'x')
    second = snapshot_path(7, tmp_path)
    assert second != first and not second.exists()
    assert first.name.startswith('snapshot-') and 'f000007' in first.name


def test_zone_records_enter_and_exit():
    state = make_state(zone=(150, 0, 220, 200))
    inside_seen = False
    for f in _moving_square_frames():
        out, tracks, _, _ = process_frame(f, state)
        inside_seen |= bool(state['inside_prev'])
    events = [e['event'] for e in state['intrusion_events']]
    assert inside_seen
    assert events[0] == 'enter' and 'exit' in events
    # 구역 테두리가 빨간색으로 그려진다
    assert tuple(out[0, 150]) == (0, 0, 255)


def test_zone_disabled_by_default():
    state = make_state()
    for f in _moving_square_frames(10):
        process_frame(f, state)
    assert state['intrusion_events'] == []


def test_reid_log_found_lost_and_id_reuse():
    state = make_state()
    t5 = Track(5, (0, 0, 50, 50))
    t9 = Track(9, (100, 100, 150, 150))
    seq = [
        (True, (25, 25), [t5]),     # 처음 발견 → ID 5 new
        (True, (25, 25), [t5]),     # 변화 없음 → 기록 안 함
        (False, None, [t5]),        # 소실
        (True, (120, 120), [t9]),   # 재발견, 다른 Track → ID 9 new
        (True, (25, 25), [t5]),     # 다시 ID 5 → reused
    ]
    for i, (found, c, tracks) in enumerate(seq, 1):
        state['frame'] = i
        _log_reid(state, found, c, tracks)
    ev = state['reid_events']
    assert [e['event'] for e in ev] == ['found', 'lost', 'found', 'track_changed']
    assert [e['frame'] for e in ev] == [1, 3, 4, 5]
    assert [e['track_id'] for e in ev] == [5, '', 9, 5]
    assert [e['id_status'] for e in ev] == ['new', '', 'new', 'reused']


def test_run_writes_reid_and_zone_logs(tmp_path, monkeypatch):
    frames = list(_moving_square_frames(30, size=(300, 400)))
    tex = (np.random.default_rng(0).random((120, 120)) * 255).astype(np.uint8)
    for f in frames[10:20]:
        f[150:270, 250:370] = tex[:, :, None]
    ref = tmp_path / 'ref.png'
    cv2.imwrite(str(ref), tex)

    class Cap:
        def __init__(self, *a): self.i = 0
        def isOpened(self): return True
        def read(self):
            if self.i >= len(frames):
                return False, None
            self.i += 1
            return True, frames[self.i - 1]
        def release(self): pass
        def get(self, *a): return 30
    monkeypatch.setattr(cv2, 'VideoCapture', Cap)
    monkeypatch.setattr(cv2, 'imshow', lambda *a: None)
    monkeypatch.setattr(cv2, 'waitKey', lambda *a: 0)
    monkeypatch.setattr(cv2, 'destroyAllWindows', lambda: None)
    reid_log, zone_log = tmp_path / 'reid.csv', tmp_path / 'zone.csv'
    app.run('fake.mp4', reference=str(ref), zone=(150, 0, 220, 200),
            reid_log=str(reid_log), zone_log=str(zone_log))
    reid_rows = list(csv.DictReader(reid_log.open()))
    zone_rows = list(csv.DictReader(zone_log.open()))
    assert reid_rows[0]['event'] == 'found' and reid_rows[0]['frame'] == '11'
    assert any(r['event'] == 'lost' for r in reid_rows)
    assert zone_rows and zone_rows[0]['event'] == 'enter'


def test_zone_set_by_mouse_drag_then_intrusion_logged():
    import cv2
    import numpy as np
    from src.app import make_state, process_frame, zone_mouse_handler
    st = make_state()
    cb = zone_mouse_handler(st)
    cb(cv2.EVENT_LBUTTONDOWN, 120, 10, 0, None)
    cb(cv2.EVENT_LBUTTONUP, 60, 90, 0, None)       # 반대 방향 드래그도 정규화
    assert st['zone'] == (60, 10, 120, 90)
    bg = np.zeros((100, 200, 3), np.uint8)
    for _ in range(5):
        process_frame(bg.copy(), st)
    for x in range(0, 100, 10):                     # 사각형이 오른쪽으로 지나가며 구역을 통과
        f = bg.copy(); f[30:60, x:x + 20] = 255
        process_frame(f, st)
    events = [e['event'] for e in st['intrusion_events']]
    assert events[0] == 'zone_set' and 'enter' in events
    cb(cv2.EVENT_RBUTTONDOWN, 0, 0, 0, None)
    assert st['zone'] is None
