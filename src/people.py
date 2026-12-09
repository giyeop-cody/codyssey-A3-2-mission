"""개선 검출기(선택): HOG 보행자 검출 + 배경 차분 결합 — 딥러닝 없음.

18개 공개 영상 실험(scripts/experiment_improvements.py, reports/improvements/)에서 나온 결론을 코드로 옮긴 것.
- HOG+선형 SVM(OpenCV 기본 보행자 검출기)은 사람 모양을 직접 찾아 군중 덩어리를 사람 단위로 나누고,
  움직이는 배경에 속지 않는다.
- 카메라 고정이면 HOG 박스 ∪ (HOG 박스 근처가 아닌 배경 차분 박스) — 멀리 있어 HOG 가 못 잡는 작은 사람 보완.
- 카메라 이동이면 배경 차분은 화면 전체가 '움직임'이 되므로 버리고 HOG 만 쓴다.
- 카메라 이동 판정: 처음 60프레임의 전역 이동량(특징점 LK + RANSAC) 중앙값 > 1px.
대가: CPU 에서 프레임당 약 0.2~0.35초(기본 MOG2 의 10배 이상) — 실시간이 아니다.
HOG 는 OpenCV 4.x 메인 모듈에 있다(5.x 기본 패키지에는 없음).
"""
import cv2
import numpy as np

from .bgsubtract import create_mog2
from .detector import clean_mask, to_bboxes

MOVE_PX = 1.0       # 전역 이동 중앙값이 이보다 크면 카메라 이동
CAMERA_FRAMES = 60  # 카메라 판정에 쓰는 앞 프레임 수
HOG_UPSCALE = 1.5   # HOG 창(64x128)보다 작은 사람도 잡도록 확대
HOG_MIN_SCORE = 0.3
NEAR_PX = 30


def hog_available():
    return hasattr(cv2, 'HOGDescriptor')


def global_shift(prev, gray):
    """특징점 LK 추적 + RANSAC 으로 배경의 전역 이동량(px). 위상상관과 달리 밀집 군중 움직임에 덜 속는다."""
    pts = cv2.goodFeaturesToTrack(prev, 400, 0.01, 8)
    if pts is None or len(pts) < 10:
        return 0.0
    nxt, st, _ = cv2.calcOpticalFlowPyrLK(prev, gray, pts, None)
    ok = st.ravel() == 1
    if ok.sum() < 10:
        return 0.0
    M, _ = cv2.estimateAffinePartial2D(pts[ok], nxt[ok], method=cv2.RANSAC, ransacReprojThreshold=1.0)
    return 0.0 if M is None else float(np.hypot(M[0, 2], M[1, 2]))


def person_like(boxes, min_ratio=0.6):
    """세로가 가로의 0.6배 이상인 박스만 — 납작한 그림자·잡음 조각 제거."""
    return [b for b in boxes if (b[3] - b[1]) >= min_ratio * (b[2] - b[0])]


def near(a, b, d=NEAR_PX):
    ca = ((a[0] + a[2]) / 2, (a[1] + a[3]) / 2)
    cb = ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
    return abs(ca[0] - cb[0]) < d and abs(ca[1] - cb[1]) < d


class HogPeople:
    def __init__(self, upscale=HOG_UPSCALE, min_score=HOG_MIN_SCORE):
        if not hog_available():
            raise RuntimeError('이 OpenCV 에는 HOGDescriptor 가 없습니다 — opencv-python-headless 4.x 를 쓰세요')
        self.hog = cv2.HOGDescriptor()
        self.hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
        self.up, self.min_score = upscale, min_score

    def __call__(self, frame):
        big = cv2.resize(frame, None, fx=self.up, fy=self.up)
        rects, w = self.hog.detectMultiScale(big, winStride=(8, 8), padding=(8, 8), scale=1.06)
        up = self.up
        hb = [(x / up, y / up, (x + bw) / up, (y + bh) / up)
              for (x, y, bw, bh), sc in zip(rects, np.ravel(w)) if sc > self.min_score]
        if hb:
            keep = cv2.dnn.NMSBoxes([[b[0], b[1], b[2] - b[0], b[3] - b[1]] for b in hb], [1.0] * len(hb), 0.0, 0.4)
            hb = [hb[i] for i in np.ravel(keep)]
        return hb


class ShadowFreeMog2:
    """MOG2(그림자 판정 켬) → 그림자(127) 제거 → 사람 모양 박스."""
    def __init__(self):
        self.sub = create_mog2(detect_shadows=True)

    def __call__(self, frame):
        m = self.sub.apply(frame)
        m[m == 127] = 0
        return person_like([tuple(b[:4]) for b in to_bboxes(clean_mask(m, kernel=5))])  # 조정된 개선 검출기: 이전 5×5 유지


class PersonSizeModel:
    """원근 규칙: 고정 카메라에서 사람 키는 화면 아래(가까움)로 갈수록 커진다.
    HOG 가 찾은 사람 박스들로 '발 위치 y → 키' 직선을 학습한다(최근 400개, 20개 이상일 때 사용)."""
    def __init__(self, keep=400, min_n=20):
        self.samples, self.keep, self.min_n, self.coef = [], keep, min_n, None

    # HOG 기본 검출기의 창(64x128)은 사람(약 96px) 위아래에 여백을 둔다 → 박스 키 ≈ 실제 키 × 1.33
    HOG_PAD = 128 / 96

    def add(self, boxes):
        # 발 위치도 여백만큼 아래로 밀려 있으므로 사람 키·발 위치로 되돌려 저장
        for b in boxes:
            h = (b[3] - b[1]) / self.HOG_PAD
            foot = b[3] - (b[3] - b[1] - h) / 2
            self.samples.append((foot, h))
        self.samples = self.samples[-self.keep:]
        if len(self.samples) >= self.min_n:
            y, h = np.array(self.samples, float).T
            self.coef = np.polyfit(y, h, 1) if np.ptp(y) > 20 else np.array([0.0, float(np.median(h))])

    def height(self, y_bottom):
        if self.coef is None:
            return None
        return max(8.0, float(np.polyval(self.coef, y_bottom)))


def refine_boxes(boxes, size, split_ratio=None, min_frac=0.35, person_aspect=0.41):
    """배경 차분 박스 정교화 규칙.
    - 그 위치의 예상 키의 35% 미만인 박스는 잡음(손·가방·그림자 조각)으로 버린다.
    - (선택, split_ratio) 가로가 예상 사람 폭의 split_ratio 배를 넘으면 합쳐진 덩어리로 보고 사람 폭 단위로 나눈다.
      조정용 영상 4개에서 엉뚱한 곳 박스만 늘고 놓친 비율은 줄지 않아 기본값은 끔(None).
    """
    out = []
    for b in boxes:
        x1, y1, x2, y2 = b[:4]
        eh = size.height(y2)
        if eh is None:
            out.append(tuple(b[:4])); continue
        if (y2 - y1) < min_frac * eh:
            continue
        ew = person_aspect * eh
        k = int(round((x2 - x1) / ew))
        if split_ratio and k >= 2 and (x2 - x1) > split_ratio * ew:
            step = (x2 - x1) / k
            out += [(x1 + i * step, y1, x1 + (i + 1) * step, y2) for i in range(k)]
        else:
            out.append(tuple(b[:4]))
    return out


class HybridDetector:
    """frame(BGR) → [(x1, y1, x2, y2)].  카메라 판정 결과는 .moving 에 있다.
    rules=True 면 배경 차분 박스에 원근 크기 규칙(refine_boxes)을 적용한다."""
    def __init__(self, rules=False):
        self.hog, self.bg = HogPeople(), ShadowFreeMog2()
        self.prev, self.shifts, self.n = None, [], 0
        self.rules, self.size = rules, PersonSizeModel()

    @property
    def moving(self):
        return bool(self.shifts) and float(np.median(self.shifts)) > MOVE_PX

    def observe(self, frame):
        """카메라 판정만 갱신(앞 60프레임)."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if self.prev is not None and self.n <= CAMERA_FRAMES:
            self.shifts.append(global_shift(self.prev, gray))
        self.prev = gray
        self.n += 1

    def combine(self, hog_boxes, bg_boxes):
        if self.moving:
            return list(hog_boxes)
        return list(hog_boxes) + [b for b in bg_boxes if not any(near(b, h) for h in hog_boxes)]

    def combine_rules(self, hog_boxes, bg_boxes):
        """규칙 적용판 combine: HOG 박스로 크기 모델을 갱신하고, 배경 차분 박스를 정교화한 뒤 합친다."""
        self.size.add(hog_boxes)
        if self.moving:
            return list(hog_boxes)
        return self.combine(hog_boxes, refine_boxes(bg_boxes, self.size))

    def __call__(self, frame):
        self.observe(frame)
        bg = self.bg(frame)  # 배경 모델은 매 프레임 갱신해야 한다
        hb = self.hog(frame)
        return self.combine_rules(hb, bg) if self.rules else self.combine(hb, bg)
