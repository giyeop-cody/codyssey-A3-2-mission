from src.tracker import Tracker

def test_tracker_keeps_id_for_nearby_detection():
    tr=Tracker(max_dist=20,max_age=2)
    a=tr.update([(0,0,10,10,100)])[0].id
    assert tr.update([(2,1,12,11,100)])[0].id==a

def test_tracker_drops_after_max_age():
    tr=Tracker(max_dist=20,max_age=1); tr.update([(0,0,10,10,100)])
    tr.update([]); assert len(tr.tracks)==1
    tr.update([]); assert not tr.tracks

def test_iou_matching_prefers_overlap():
    from src.matcher import iou_match
    assert iou_match([(0,0,10,10)],[(1,1,11,11)],.1)==[(0,0)]


def _shown(ts):
    return [t.id for t in ts if t.missed == 0]


def test_kalman_hungarian_keeps_ids_through_crossing():
    # 두 사람이 마주 보고 지나간다: 칼만 예측 위치로 Hungarian 짝짓기
    frames = [[(10 + 6 * f, 0, 20 + 6 * f, 40, 1), (110 - 6 * f, 4, 120 - 6 * f, 44, 1)] for f in range(18)]
    tr = Tracker(max_dist=50, match="kalman_hungarian")
    first = tr.update(frames[0]); left = min(first, key=lambda t: t.center[0]).id
    for d in frames[1:]:
        ts = tr.update(d)
    assert max(ts, key=lambda t: t.center[0]).id == left   # 왼쪽에서 출발한 사람이 오른쪽 끝에 있다


def test_height_gate_scales_with_person_size():
    # 키 200px 인 가까운 사람은 60px 이동도 같은 사람, 키 40px 인 먼 사람은 같은 60px 이 거부된다
    near = Tracker(match="hungarian_manual", gate="height", gate_k=0.5)
    a = near.update([(0, 0, 60, 200, 1)])[0].id
    assert _shown(near.update([(60, 0, 120, 200, 1)])) == [a]
    far = Tracker(match="hungarian_manual", gate="height", gate_k=0.5)
    b = far.update([(0, 0, 15, 40, 1)])[0].id
    assert b not in _shown(far.update([(60, 0, 75, 40, 1)]))


def test_size_gate_rejects_very_different_height():
    tr = Tracker(match="hungarian_manual", size_gate=1.5)
    a = tr.update([(0, 0, 20, 100, 1)])[0].id
    assert a not in _shown(tr.update([(2, 0, 22, 40, 1)]))      # 키가 2.5배 차이 → 다른 사람
    tr2 = Tracker(match="hungarian_manual", size_gate=1.5)
    b = tr2.update([(0, 0, 20, 100, 1)])[0].id
    assert _shown(tr2.update([(2, 0, 22, 90, 1)])) == [b]     # 10% 차이 → 같은 사람


def test_occlusion_hold_keeps_hidden_track_longer():
    # 작은 사람이 큰 사람 박스 뒤로 들어가 오래 안 보이다가 다시 나온다
    big = (0, 0, 100, 200, 1)
    def scenario(hold):
        tr = Tracker(max_age=3, match="hungarian_manual", occlusion_hold=hold)
        ts = tr.update([big, (40, 50, 60, 120, 1)])
        small = [t.id for t in ts if t.bbox[2] == 60][0]
        for _ in range(6):
            tr.update([big])
        ts = tr.update([big, (40, 50, 60, 120, 1)])
        return small in [t.id for t in ts]
    assert scenario(10) and not scenario(0)


def test_ground_plane_scale_finds_horizon():
    import numpy as np
    from src.perspective import GroundPlaneScale
    g = GroundPlaneScale(min_samples=20, refit_every=1)
    rng = np.random.default_rng(0)
    for _ in range(40):                       # h = 0.5 (y - 100): 지평선 y0 = 100
        y = rng.uniform(150, 400, 5)
        g.observe([(0, yy - 0.5 * (yy - 100), 10, yy) for yy in y])
    g.observe([(0, 0, 10, 300)])              # 덩어리 박스 같은 이상값 1개
    assert abs(g.horizon - 100) < 3
    assert abs(float(g.expected_height(300)) - 100) < 3
    tr = Tracker(match="hungarian_manual", gate="scene")
    assert tr.update([(0, 0, 10, 40, 1)])     # 모델이 없을 때도 동작(키 비례로 대체)
