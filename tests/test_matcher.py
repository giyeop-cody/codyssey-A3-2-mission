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


def test_gate_keeps_near_pair_that_ungated_total_cost_would_drop():
    # 트랙0 은 검출0(10px) 에만 가깝다. 트랙1 은 두 검출 모두 게이트(50px) 밖.
    # 게이트 없이 총거리만 최소화하면 트랙0 이 검출1 로 밀릴 수 있다 → 게이트를 먼저 적용해야 한다.
    import numpy as np
    from src.matcher import assign_min_cost
    C = np.array([[10.0, 30.0], [12.0, 400.0]])
    assert assign_min_cost(C, 20) == [(0, 0)]
    assert assign_min_cost(np.array([[60.0]]), 50) == []


def test_app_uses_manual_hungarian_by_default():
    from src.app import make_state
    assert make_state()["tr"].match == "hungarian_manual"
    assert make_state(match="greedy")["tr"].match == "greedy"
    assert make_state(tracker="hold")["tr"].assign == "hungarian"


def test_hold_tracker_hungarian_uses_numpy_implementation():
    import numpy as np
    from src import appearance
    assert not hasattr(appearance, "linear_sum_assignment")
    tr = appearance.FingerprintTracker(hold=False, assign="hungarian")
    frame = np.zeros((120, 200, 3), np.uint8)
    for x in range(0, 40, 4):
        ts = tr.update([(10 + x, 10, 40 + x, 90), (150 - x, 10, 180 - x, 90)], frame)
    assert sorted(t.id for t in ts) == [1, 2]


def test_handout_example_greedy_swaps_but_hungarian_keeps_ids():
    # 설명서 2.6 / README 3.4 예: A(0)·B(10) 가 6씩 이동 → x(6)·y(16)
    from src.matcher import greedy, hungarian_manual
    box = lambda c: (c - 1, 0, c + 1, 2)
    old, new = [box(0), box(10)], [box(6), box(16)]
    assert sorted(greedy(old, new)) == [(0, 1), (1, 0)]            # B–x(4) 먼저 → 뒤바뀜
    assert sorted(hungarian_manual(old, new)) == [(0, 0), (1, 1)]  # 합 12 → 그대로


def test_unmatched_cost_prevents_forcing_two_far_pairs():
    # A–x 5, A–y 45, B–x 30, B–y 게이트 밖. 짝 개수 최대화(이전 판)는 A–y + B–x(합 75)를 골랐다.
    # '짝 없음' 비용 25 를 두면 A–x(5) + B 없음(25) + y 없음(25) = 55 가 더 싸다 → 가까운 짝만 맺는다.
    import numpy as np
    from src.matcher import assign_min_cost
    C = np.array([[5.0, 45.0], [30.0, 99.0]])
    assert assign_min_cost(C, 50) == [(0, 0)]
    assert assign_min_cost(C, 50, unmatched_cost=1000) == [(0, 1), (1, 0)]   # 짝 없음이 비싸면 개수 최대화


def test_manual_and_scipy_hungarian_agree_on_tracker_problem():
    import numpy as np
    from src.matcher import hungarian, hungarian_manual
    rng = np.random.default_rng(3)
    for _ in range(30):
        old = [tuple(b) for b in np.c_[rng.uniform(0, 300, (12, 2)), np.zeros((12, 2))]]
        new = [tuple(b) for b in np.c_[rng.uniform(0, 300, (10, 2)), np.zeros((10, 2))]]
        old = [(x, y, x + 10, y + 10) for x, y, *_ in old]; new = [(x, y, x + 10, y + 10) for x, y, *_ in new]
        cost = lambda P: sum(np.hypot(old[i][0] - new[j][0], old[i][1] - new[j][1]) for i, j in P) + 25 * (22 - 2 * len(P))
        assert abs(cost(hungarian(old, new)) - cost(hungarian_manual(old, new))) < 1e-6
