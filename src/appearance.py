"""외형 지문(fingerprint) 추적기 — 위치에 '어떻게 생겼나'를 더한다 (딥러닝 없음).

지문: 박스의 상반신·하반신 HSV 색 히스토그램(색상 16 × 채도 8). 옷 위·아래 색 조합이 사람마다 달라
위치만으로는 구별이 안 되는 순간(엇갈림·가림 뒤 재등장)에 '같은 사람'을 가린다.

정교한 규칙:
1. 짝짓기 비용 = 위치(예측 위치와의 거리) + 외형(지문 거리). 외형이 확실히 다르면(>app_gate) 가까워도 잇지 않는다.
2. 재연결: 잠시 놓친 트랙은 더 넓은 반경(reid_dist)까지 찾되, 외형이 아주 비슷할 때만(<reid_gate) 같은 번호로 잇는다.
3. 가림 규칙(occl_frac): 다른 박스와 많이 겹친 박스의 지문은 쓰지 않는다. 합성 엇갈림에서는 필요했지만 실제 영상(조정용 4개)에서는 Switch 를 늘려 기본값은 끔(1.0).
4. 멈춤 유지(hold): 검출이 끊긴 트랙이 직전까지 느리게 움직였고, 그 자리 화면의 지문이 여전히 그 사람과 같으면
   '멈춰 서 있음'으로 보고 박스를 유지한다(배경 차분은 멈춘 사람을 배경으로 흡수하므로).
   속도 조건(hold_speed)은 use_velocity=True 일 때만 의미가 있다. 기본값(use_velocity=False)에서는 속도가 늘 0 이라
   항상 통과하고, 실제 판단은 '직전 프레임에 보였음 + 3회 이상 확인 + 그 자리 지문 일치'다.
"""
import cv2
import numpy as np

from .matcher import assign_min_cost

BINS, RANGES = [16, 8], [0, 180, 0, 256]


def fingerprint(hsv, box):
    """(상반신 hist, 하반신 hist) — 너무 작거나 화면 밖이면 None."""
    H, W = hsv.shape[:2]
    x1, y1, x2, y2 = (int(round(v)) for v in box[:4])
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(W, x2), min(H, y2)
    w, h = x2 - x1, y2 - y1
    if w < 6 or h < 12:
        return None
    xa, xb = x1 + w // 5, x2 - w // 5  # 좌우 가장자리(배경) 제외
    parts = []
    for a, b in ((0.15, 0.5), (0.5, 0.9)):
        roi = hsv[y1 + int(a * h): y1 + int(b * h), xa:xb]
        if roi.size == 0:
            return None
        hist = cv2.calcHist([roi], [0, 1], None, BINS, RANGES)
        parts.append(cv2.normalize(hist, None, 1, 0, cv2.NORM_L1).astype(np.float32))
    return tuple(parts)


def fp_distance(a, b):
    """0(같음) ~ 1(전혀 다름). 상·하반신 Bhattacharyya 거리의 평균."""
    if a is None or b is None:
        return 0.5
    return float(np.mean([cv2.compareHist(p, q, cv2.HISTCMP_BHATTACHARYYA) for p, q in zip(a, b)]))


def overlap_frac(a, b):
    """a 의 면적 중 b 와 겹친 비율."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    area = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
    return ix * iy / area


def blend(old, new, alpha=0.1):
    if old is None:
        return new
    if new is None:
        return old
    return tuple(cv2.normalize((1 - alpha) * p + alpha * q, None, 1, 0, cv2.NORM_L1) for p, q in zip(old, new))


class FPTrack:
    def __init__(self, tid, bbox, fp, frame):
        self.id, self.bbox, self.fp = tid, tuple(bbox), fp
        self.missed, self.age, self.hits, self.held = 0, 1, 1, 0
        self.vel = np.zeros(2)
        self.recent = [(frame, *self.center)]

    @property
    def center(self):
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) / 2, (y1 + y2) / 2)

    def predict(self):
        return np.array(self.center) + self.vel * (self.missed + 1)


class FingerprintTracker:
    """Tracker 와 같은 사용법 + update(detections, frame) 에 프레임(BGR)을 함께 넘긴다."""

    def __init__(self, max_dist=50, max_age=25, reid_dist=120, w_app=0.5, app_gate=0.5,
                 reid_gate=0.3, hold=True, hold_gate=0.3, hold_speed=2.0, hold_max=150, assign='greedy',
                 use_velocity=False, min_app_h=0, occl_frac=1.0):
        self.max_dist, self.max_age, self.reid_dist = max_dist, max_age, reid_dist
        self.w_app, self.app_gate, self.reid_gate = w_app, app_gate, reid_gate
        self.hold, self.hold_gate, self.hold_speed, self.hold_max = hold, hold_gate, hold_speed, hold_max
        self.assign, self.use_velocity, self.min_app_h = assign, use_velocity, min_app_h
        self.occl_frac = occl_frac
        self.tracks, self.next_id, self.frame = [], 1, 0

    def _gate(self, t):
        return self.max_dist if t.missed == 0 else min(self.reid_dist, self.max_dist + 10 * t.missed)

    def update(self, detections, frame):
        self.frame += 1
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        dets = [tuple(d[:4]) for d in detections]
        # 규칙: 너무 작은 박스는 색 히스토그램이 불안정하므로 외형을 쓰지 않는다(위치만)
        fps = [fingerprint(hsv, b) if b[3] - b[1] >= self.min_app_h else None for b in dets]
        # 규칙: 다른 박스와 많이 겹친 박스는 남의 옷 색이 섞이므로 지문을 믿지 않는다(위치만, 지문 갱신 안 함)
        for j, b in enumerate(dets):
            if fps[j] is not None and any(overlap_frac(b, o) > self.occl_frac for k, o in enumerate(dets) if k != j):
                fps[j] = None
        cents = [np.array(((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)) for b in dets]
        pairs = []
        if self.tracks and dets:
            BIG = 1e6
            C = np.full((len(self.tracks), len(dets)), BIG)
            for i, t in enumerate(self.tracks):
                p, g = t.predict(), self._gate(t)
                for j, c in enumerate(cents):
                    d = float(np.linalg.norm(p - c))
                    if d > g:
                        continue
                    if t.fp is None or fps[j] is None:
                        if t.missed > 0 and d > self.max_dist:
                            continue  # 외형 확인 없이 먼 재연결은 하지 않는다
                        C[i, j] = d / self.max_dist
                        continue
                    a = fp_distance(t.fp, fps[j])
                    if a > self.app_gate or (t.missed > 0 and d > self.max_dist and a > self.reid_gate):
                        continue
                    C[i, j] = (1 - self.w_app) * d / self.max_dist + self.w_app * a
            if self.assign == 'hungarian':
                pairs = assign_min_cost(C, BIG / 2, unmatched_cost=0.5)   # 직접 구현 Hungarian, 짝 없음 = 거리 25px 상당
            else:  # greedy: 비용 낮은 쌍부터 (과제 원형과 같은 방식에 외형 비용만 더함)
                ut, ud = set(), set()
                for flat in np.argsort(C, axis=None):
                    i, j = divmod(int(flat), C.shape[1])
                    if C[i, j] >= BIG:
                        break
                    if i not in ut and j not in ud:
                        pairs.append((i, j)); ut.add(i); ud.add(j)
        used_t, used_d = {i for i, _ in pairs}, {j for _, j in pairs}
        for i, j in pairs:
            t = self.tracks[i]
            old = np.array(t.center)
            t.bbox = dets[j]
            step = (np.array(t.center) - old) / (t.missed + 1)
            t.vel = 0.7 * t.vel + 0.3 * step if self.use_velocity else t.vel
            t.fp = blend(t.fp, fps[j])
            t.missed, t.held = 0, 0
            t.age += 1; t.hits += 1
            t.recent = (t.recent + [(self.frame, *t.center)])[-10:]
        for i, t in enumerate(self.tracks):
            if i in used_t:
                continue
            if (self.hold and t.missed == 0 and t.hits >= 3 and t.held < self.hold_max
                    and np.linalg.norm(t.vel) < self.hold_speed
                    and fp_distance(t.fp, fingerprint(hsv, t.bbox)) < self.hold_gate):
                t.held += 1; t.age += 1
                t.vel = 0.9 * t.vel
                continue  # 멈춰 서 있음 — 박스 유지(missed 0)
            t.missed += 1
        self.tracks = [t for t in self.tracks if t.missed <= self.max_age]
        for j, b in enumerate(dets):
            if j not in used_d:
                self.tracks.append(FPTrack(self.next_id, b, fps[j], self.frame))
                self.next_id += 1
        return list(self.tracks)
