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
