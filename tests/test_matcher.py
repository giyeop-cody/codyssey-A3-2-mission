def test_manual_hungarian_matches_simple_assignment():
 from src.matcher import hungarian_manual
 assert hungarian_manual([(0,0,10,10),(100,0,110,10)],[(1,0,11,10),(99,0,109,10)],20)==[(0,0),(1,1)]
def test_kalman_predict_update():
 from src.kalman import CentroidKalman
 k=CentroidKalman(0,0); k.update(1,0); assert k.predict()[0] > 0
