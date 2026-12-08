import numpy as np

from src import appearance as ap
from src import people as pp


def person_frame(boxes_colors, size=(240, 320)):
    f = np.full((*size, 3), 90, np.uint8)
    for (x1, y1, x2, y2), (top, bottom) in boxes_colors:
        mid = (y1 + y2) // 2
        f[y1:mid, x1:x2] = top
        f[mid:y2, x1:x2] = bottom
    return f


RED, BLUE, GREEN, YELLOW = (0, 0, 200), (200, 0, 0), (0, 200, 0), (0, 200, 200)


def test_fingerprint_separates_clothing_colours():
    f = person_frame([((20, 20, 60, 120), (RED, BLUE)), ((120, 20, 160, 120), (GREEN, YELLOW))])
    import cv2
    hsv = cv2.cvtColor(f, cv2.COLOR_BGR2HSV)
    a, b = ap.fingerprint(hsv, (20, 20, 60, 120)), ap.fingerprint(hsv, (120, 20, 160, 120))
    assert ap.fp_distance(a, a) < 0.05 and ap.fp_distance(a, b) > 0.8


def test_fingerprint_none_for_tiny_box():
    assert ap.fingerprint(np.zeros((50, 50, 3), np.uint8), (0, 0, 3, 5)) is None


def _cross(tracker, use_frame):
    seen = []
    for x in (0, 25, 50, 75, 100):  # A 는 오른쪽, B 는 왼쪽으로 — 50~75 사이에서 서로 지나침
        a, b = (40 + x, 20, 80 + x, 120), (160 - x, 20, 200 - x, 120)
        f = person_frame([(a, (RED, BLUE)), (b, (GREEN, YELLOW))])
        dets = [(*a, 1.0), (*b, 1.0)]
        ts = tracker.update(dets, f) if use_frame else tracker.update(dets)
        shown = {t.bbox: t.id for t in ts if t.missed == 0}
        seen.append((shown[a], shown[b]))
    return seen


def test_crossing_people_keep_ids_by_appearance():
    """엇갈리는 순간 위치만 보면 번호가 뒤바뀌지만, 옷 색 지문으로 번호를 지킨다."""
    from src.tracker import Tracker
    by_pos = _cross(Tracker(), use_frame=False)
    assert len(set(by_pos)) > 1  # 위치만: 번호가 바뀐다
    by_fp = _cross(ap.FingerprintTracker(hold=False, occl_frac=0.3), use_frame=True)
    assert len(set(by_fp)) == 1  # 지문: 끝까지 같은 번호


def test_hold_keeps_stopped_person_and_drops_when_gone():
    tr = ap.FingerprintTracker(hold=True)
    box = (100, 40, 140, 140)
    still = person_frame([(box, (RED, BLUE))])
    for _ in range(5):
        tr.update([(*box, 1.0)], still)
    for _ in range(10):  # 검출은 끊겼지만 그 자리에 그대로 서 있음
        ts = tr.update([], still)
    assert [t.missed for t in ts] == [0]
    empty = person_frame([])  # 사람이 떠남 → 지문이 배경과 달라 유지하지 않는다
    ts = tr.update([], empty)
    assert ts[0].missed == 1


def test_size_model_learns_perspective_and_filters_fragments():
    sm = pp.PersonSizeModel(min_n=4)
    # HOG 박스(여백 포함): 화면 아래(발 y 큼)일수록 크다
    sm.add([(0, y - 1.33 * h, 10, y) for y, h in [(100, 40), (200, 80), (300, 120), (150, 60)]])
    assert abs(sm.height(250) - 100) < 8
    kept = pp.refine_boxes([(0, 280, 10, 300), (0, 200, 40, 300)], sm)
    assert kept == [(0, 200, 40, 300)]  # 키 20px 조각은 그 위치 예상 키(약 120px)의 35% 미만이라 버림


def test_app_accepts_hold_tracker():
    from src.app import make_state, process_frame
    st = make_state(tracker='hold')
    frame = np.zeros((120, 160, 3), np.uint8)
    for _ in range(3):
        out, tracks, fps, found = process_frame(frame, st)
    assert out.shape == frame.shape
    import pytest
    with pytest.raises(ValueError):
        make_state(tracker='nope')
