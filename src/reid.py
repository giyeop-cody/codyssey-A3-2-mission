"""ORB 특징점 재인식.

2026-10-10: 원문 표 형식(추출된 특징점 수·매칭된 특징점 수·매칭률)을 채울 수 있도록
kp_ref·kp_cur·rate 를 추가로 돌려준다(기존 good/inliers/found 계약은 유지).
"""
import cv2
import numpy as np


def orb_match(reference, current, min_inliers=10, *, nfeatures=2000, fast_threshold=20,
              ratio=0.75, method="orb"):
    if method not in {"orb", "sift"}:
        raise ValueError(f"Unknown feature method: {method}")
    orb = (cv2.ORB_create(nfeatures, fastThreshold=fast_threshold) if method == "orb"
           else cv2.SIFT_create(nfeatures=nfeatures))
    k1, d1 = orb.detectAndCompute(reference, None)
    k2, d2 = orb.detectAndCompute(current, None)
    if d1 is None or d2 is None:
        return {'good': 0, 'inliers': 0, 'found': False,
                'kp_ref': len(k1), 'kp_cur': len(k2), 'rate': 0.0, 'center': None}
    ms = cv2.BFMatcher((cv2.NORM_HAMMING if method == "orb" else cv2.NORM_L2)).knnMatch(d1, d2, k=2)
    good = [pair[0] for pair in ms if len(pair) == 2 and pair[0].distance < ratio * pair[1].distance]
    inl, center = 0, None
    if len(good) >= 4:
        H, mask = cv2.findHomography(
            np.float32([k1[m.queryIdx].pt for m in good]),
            np.float32([k2[m.trainIdx].pt for m in good]), cv2.RANSAC, 3)
        inl = int(mask.sum()) if mask is not None else 0
        if H is not None:
            # 참조 이미지 중심을 현재 프레임 좌표로 투영 → 어떤 Track 이 타겟인지 연결(재인식 로그)
            h, w = reference.shape[:2]
            c = cv2.perspectiveTransform(np.float32([[[w / 2, h / 2]]]), H)[0, 0]
            center = (float(c[0]), float(c[1]))
    found = inl >= min_inliers
    return {'good': len(good), 'inliers': inl, 'found': found,
            'kp_ref': len(k1), 'kp_cur': len(k2),
            'rate': round(len(good) / max(1, len(k1)), 4),
            'center': center if found else None}
