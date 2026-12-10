"""기본 검출기(src.detector.Detector): 큰 입력 축소 처리, 원근 크기 거르기, 그림자 제거."""
import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from src.detector import Detector, PerspectiveSizeFilter, clean_mask  # noqa: E402


def test_shadow_pixels_removed():
    m = np.zeros((100, 100), np.uint8)
    m[10:60, 10:30] = 127          # MOG2 그림자
    m[10:60, 60:80] = 255          # 전경
    out = clean_mask(m)
    assert out[30, 20] == 0 and out[30, 70] == 255


def test_large_input_processed_at_work_width_and_mapped_back():
    d = Detector(perspective=None)
    bg = np.full((1080, 1920, 3), 40, np.uint8)
    for _ in range(30):
        d(bg)
    fr = bg.copy()
    fr[400:800, 900:1100] = 220
    boxes = d(fr)
    assert d.mask.shape == (540, 960)          # 960 폭으로 줄여 처리
    big = max(boxes, key=lambda b: b[4])
    assert abs(big[0] - 900) < 20 and abs(big[2] - 1100) < 20
    assert abs(big[1] - 400) < 30 and abs(big[3] - 800) < 30


def test_perspective_filter_drops_small_pieces_once_model_learned():
    f = PerspectiveSizeFilter(0.5)
    # 발 위치 y 가 아래(클수록) 일수록 키가 큰 사람 박스들로 모델을 배운다: h = 0.4·y − 40
    for _ in range(30):
        f([(x, y - (0.4 * y - 40), x + 0.3 * (0.4 * y - 40), y, 1.0)
           for x, y in ((100, 200), (300, 300), (500, 400), (700, 500))])
    assert f.model.coef is not None
    person = (100, 400 - 120, 130, 400, 1.0)       # 예상 키 120 과 같은 키
    piece = (200, 400 - 30, 215, 400, 1.0)         # 키 30 < 0.5 × 120
    assert f([person, piece]) == [person]
