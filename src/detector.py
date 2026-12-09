"""Convert a foreground mask into bounding-box detections.

기본 마스크 정리(2026-12-09 변경): 그림자(MOG2 가 127 로 표시) 제거 → 3×3 열기 → 세로로 긴 11×25 타원 닫기.
사람 몸은 세로로 길어서 머리·몸통·다리 사이 틈이 세로로 생긴다. 5×5 정사각형으로는 이 틈이 메워지지 않아
한 사람에게 박스가 여러 개 붙었다(쪼개진 사람 45% → 22%, reports/fragmentation.json).
이전 방식(5×5 열기·닫기)은 kernel=5 로 재현한다.
"""
import numpy as np

TALL_CLOSE = (11, 25)


def clean_mask(mask, kernel=None, iterations=1):
    import cv2
    mask = np.where(mask >= 200, 255, 0).astype(np.uint8)   # 그림자(127) 제거
    if kernel is None:
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8), iterations=iterations)
        return cv2.morphologyEx(mask, cv2.MORPH_CLOSE,
                                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, TALL_CLOSE), iterations=iterations)
    k = np.ones((kernel, kernel), np.uint8)
    return cv2.morphologyEx(cv2.morphologyEx(mask, cv2.MORPH_OPEN, k, iterations=iterations),
                            cv2.MORPH_CLOSE, k, iterations=iterations)


def to_bboxes(mask, min_area_frac=0.0002):
    import cv2
    h,w=mask.shape[:2]; min_area=max(1, int(h*w*min_area_frac))
    contours,_=cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out=[]
    for c in contours:
        area=cv2.contourArea(c)
        if area < min_area: continue
        x,y,bw,bh=cv2.boundingRect(c); out.append((x,y,x+bw,y+bh,float(area)))
    return sorted(out, key=lambda b:b[0])
