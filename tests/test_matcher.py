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
