"""Convert a foreground mask into bounding-box detections."""
import numpy as np

def clean_mask(mask, kernel=5, iterations=1):
    import cv2
    k=np.ones((kernel,kernel), np.uint8)
    return cv2.morphologyEx(cv2.morphologyEx(mask, cv2.MORPH_OPEN,k,iterations=iterations), cv2.MORPH_CLOSE,k,iterations=iterations)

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
