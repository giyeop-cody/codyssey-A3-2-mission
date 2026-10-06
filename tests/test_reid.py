import cv2, numpy as np
from src.reid import orb_match

def test_orb_reidentifies_transformed_patch():
    rng=np.random.default_rng(3)
    ref=np.zeros((180,240),np.uint8)
    for _ in range(80):
        x=int(rng.integers(10,230)); y=int(rng.integers(10,170)); cv2.circle(ref,(x,y),int(rng.integers(1,4)),255,-1)
    cur=cv2.warpAffine(ref,cv2.getRotationMatrix2D((120,90),12,1),(240,180))
    result=orb_match(ref,cur,min_inliers=5)
    assert result['good'] >= 5 and result['inliers'] >= 5 and result['found']
