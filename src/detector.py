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


WORK_WIDTH = 960          # 측정을 모두 960×540 에서 했다. 더 큰 입력은 이 폭으로 줄여 처리한다.
PERSPECTIVE_FRAC = 0.5    # 그 자리 예상 키의 이 비율보다 작은 박스는 사람 조각으로 보고 버린다(30~60% 비교: reports/box-filters-perspective.json).


class PerspectiveSizeFilter:
    """원근 크기 거르기: 지난 박스들로 '발 위치 y → 키' 직선(src/perspective.py)을 배우고,
    그 자리 예상 키의 frac 보다 키가 작은 박스를 버린다. 모델이 생기기 전(처음 약 25프레임)에는 그대로 둔다.
    학습에는 세로가 가로의 0.6배 이상인 박스만 쓴다(납작한 잡음 제외)."""

    def __init__(self, frac=PERSPECTIVE_FRAC):
        from .perspective import GroundPlaneScale
        self.frac, self.model = frac, GroundPlaneScale()

    def __call__(self, boxes):
        if boxes and self.model.coef is not None:
            exp = self.model.expected_height([b[3] for b in boxes])
            boxes = [b for b, e in zip(boxes, exp) if (b[3] - b[1]) >= self.frac * e]
        self.model.observe([tuple(b[:4]) for b in boxes if (b[3] - b[1]) >= 0.6 * (b[2] - b[0])])
        return boxes


class Detector:
    """앱·일괄 처리·평가가 함께 쓰는 기본 검출기.

    프레임 → (가로 WORK_WIDTH 보다 크면 줄임) → 배경 차분(MOG2, 그림자 판정) → clean_mask
    → 윤곽선 박스 → 원근 크기 거르기 → 원래 좌표의 박스 (x1, y1, x2, y2, 넓이).

    kernel=5, shadows=False, perspective=None 이면 이전 기본값과 같다.
    subtractor 로 다른 배경 모델(예: ManualEMA)을 넣을 수 있다.
    """

    def __init__(self, history=500, var_threshold=16, shadows=True, kernel=None,
                 perspective=PERSPECTIVE_FRAC, work_width=WORK_WIDTH, subtractor=None):
        from .bgsubtract import create_mog2
        self.sub = subtractor or create_mog2(history=history, var_threshold=var_threshold, detect_shadows=shadows)
        self.kernel, self.work_width = kernel, work_width
        self.filter = PerspectiveSizeFilter(perspective) if perspective else None
        self.mask = None

    def __call__(self, frame):
        import cv2
        h, w = frame.shape[:2]
        s = min(1.0, self.work_width / w) if self.work_width else 1.0
        small = cv2.resize(frame, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else frame
        self.mask = clean_mask(self.sub.apply(small), kernel=self.kernel)
        boxes = to_bboxes(self.mask)
        if self.filter:
            boxes = self.filter(boxes)
        if s < 1:
            boxes = [(x1 / s, y1 / s, x2 / s, y2 / s, a / (s * s)) for x1, y1, x2, y2, a in boxes]
        return boxes
