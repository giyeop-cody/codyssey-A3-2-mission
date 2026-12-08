def test_manual_hungarian_matches_simple_assignment():
 from src.matcher import hungarian_manual
 assert hungarian_manual([(0,0,10,10),(100,0,110,10)],[(1,0,11,10),(99,0,109,10)],20)==[(0,0),(1,1)]
def test_manual_hungarian_rectangular_more_old_than_new():
 # 2026-10-10 회귀 테스트: 행>열 일 때 첫 r행만 보는 버그(트랙 배제→난립) 재발 방지
 from src.matcher import hungarian_manual, hungarian
 old=[(0,0,10,10),(100,0,110,10),(200,0,210,10)]
 new=[(101,1,111,11),(1,1,11,11)]
 got=sorted(hungarian_manual(old,new,20)); want=sorted(hungarian(old,new,20))
 assert got==want==[(0,1),(1,0)]
def test_kalman_predict_update():
 from src.kalman import CentroidKalman
 k=CentroidKalman(0,0); k.update(1,0); assert k.predict()[0] > 0


def test_manual_hungarian_matches_scipy_cost_on_random_matrices():
    import numpy as np
    from scipy.optimize import linear_sum_assignment
    from src.matcher import _hungarian_square
    rng = np.random.default_rng(0)
    for n in (1, 2, 5, 12, 40):
        C = rng.random((n, n)) * 100
        a = _hungarian_square(C)
        r, c = linear_sum_assignment(C)
        assert sorted(a) == list(range(n))
        assert abs(C[np.arange(n), a].sum() - C[r, c].sum()) < 1e-9


def test_manual_hungarian_rectangular_and_large_crowd():
    import numpy as np
    from src.matcher import hungarian_manual, hungarian
    rng = np.random.default_rng(1)
    pts = rng.random((60, 2)) * 500
    old = [(x, y, x + 10, y + 10) for x, y in pts]
    new = [(x + 3, y - 2, x + 13, y + 8) for x, y in pts[:45]]  # 60명 → 45명 (n! 전수 탐색이면 불가능한 크기)
    assert sorted(hungarian_manual(old, new, 50)) == sorted(hungarian(old, new, 50))


def test_kalman_uses_cv2_kalmanfilter_and_predicts_motion():
    import cv2
    from src.kalman import CentroidKalman
    k = CentroidKalman(0, 0)
    assert isinstance(k.kf, cv2.KalmanFilter)
    for x in range(1, 8):
        k.predict(); k.update(10 * x, 0)
    assert k.predict()[0] > 70
