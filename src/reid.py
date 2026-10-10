"""ORB 특징점 재인식.

2026-10-10: 원문 표 형식(추출된 특징점 수·매칭된 특징점 수·매칭률)을 채울 수 있도록
kp_ref·kp_cur·rate 를 추가로 돌려준다(기존 good/inliers/found 계약은 유지).
"""
import cv2
import numpy as np


def orb_match(reference, current, min_inliers=10):
    orb = cv2.ORB_create(500)
    k1, d1 = orb.detectAndCompute(reference, None)
    k2, d2 = orb.detectAndCompute(current, None)
    if d1 is None or d2 is None:
        return {'good': 0, 'inliers': 0, 'found': False,
                'kp_ref': 0, 'kp_cur': 0, 'rate': 0.0}
    ms = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(d1, d2, k=2)
    good = [a for a, b in ms if a.distance < .75 * b.distance]
    inl = 0
    if len(good) >= 4:
        _, mask = cv2.findHomography(
            np.float32([k1[m.queryIdx].pt for m in good]),
            np.float32([k2[m.trainIdx].pt for m in good]), cv2.RANSAC, 3)
        inl = int(mask.sum()) if mask is not None else 0
    return {'good': len(good), 'inliers': inl, 'found': inl >= min_inliers,
            'kp_ref': len(k1), 'kp_cur': len(k2),
            'rate': round(len(good) / max(1, len(k1)), 4)}
