import numpy as np
import pytest

from src import people
from src.app import make_state, process_frame


def test_person_like_drops_flat_boxes():
    assert people.person_like([(0, 0, 100, 20), (0, 0, 20, 60)]) == [(0, 0, 20, 60)]


def test_combine_static_adds_only_far_background_boxes():
    d = people.HybridDetector.__new__(people.HybridDetector)
    d.shifts = [0.1] * 10
    hog = [(100, 100, 140, 200)]
    bg = [(105, 110, 140, 200), (400, 50, 420, 100)]  # 첫 박스는 HOG 근처(중복), 둘째는 먼 사람
    assert d.combine(hog, bg) == hog + [(400, 50, 420, 100)]


def test_combine_moving_uses_hog_only():
    d = people.HybridDetector.__new__(people.HybridDetector)
    d.shifts = [3.0] * 10
    assert d.moving
    assert d.combine([(0, 0, 10, 30)], [(200, 0, 210, 30)]) == [(0, 0, 10, 30)]


def test_global_shift_measures_translation():
    rng = np.random.default_rng(0)
    a = (rng.random((240, 320)) * 255).astype(np.uint8)
    import cv2
    a = cv2.GaussianBlur(a, (5, 5), 0)
    b = np.roll(a, 3, axis=1)
    assert abs(people.global_shift(a[:, 10:-10], b[:, 10:-10]) - 3.0) < 0.5


def test_unknown_detector_rejected():
    with pytest.raises(ValueError):
        make_state(detector='nope')


@pytest.mark.skipif(not people.hog_available(), reason='이 OpenCV 빌드에는 HOG 가 없음(4.x 필요)')
def test_hybrid_runs_in_app_pipeline():
    st = make_state(detector='hybrid')
    frame = np.zeros((240, 320, 3), np.uint8)
    for _ in range(3):
        out, tracks, fps, found = process_frame(frame, st)
    # 빈 화면: 첫 프레임 MOG2 초기화 박스(기본 파이프라인과 동일) 외에 새로 검출되는 것이 없다
    assert out.shape == frame.shape and all(t.missed > 0 for t in tracks) and not st['hybrid'].moving
