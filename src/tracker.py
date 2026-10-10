"""Simple center-distance multi-object tracker with explicit ID lifecycle.

2026-10-10: 매칭 전략 통합 — 이전에는 src/matcher.py·src/kalman.py 가 단위 테스트에서만
쓰이는 고아 모듈이었다. 이제 Tracker(match=...) 로 5전략(greedy·hungarian·
hungarian_manual·iou·kalman)을 실제 파이프라인에서 비교할 수 있다(게이트 G2 근거).
기본값은 원문 요구 그대로 중심점 거리 greedy.
"""
from dataclasses import dataclass, field
import math

from . import matcher
from .kalman import CentroidKalman


@dataclass
class Track:
    id: int
    bbox: tuple
    missed: int = 0
    age: int = 1
    recent: list = field(default_factory=list)
    kalman: object = None

    @property
    def center(self):
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) / 2, (y1 + y2) / 2)


class Tracker:
    def __init__(self, max_dist=50, max_age=25, min_hits=1, match="greedy"):
        assert match in ("greedy", "hungarian", "hungarian_manual", "iou", "kalman")
        self.max_dist = max_dist
        self.max_age = max_age
        self.min_hits = min_hits
        self.match = match
        self.next_id = 1
        self.tracks = []
        self.frame = 0

    def _pairs(self, detections):
        old = [t.bbox for t in self.tracks]
        new = [tuple(d[:4]) for d in detections]
        if self.match == "iou":
            return matcher.iou_match(old, new, min_iou=0.1)
        if self.match == "hungarian":
            return matcher.hungarian(old, new, self.max_dist)
        if self.match == "hungarian_manual":
            return matcher.hungarian_manual(old, new, self.max_dist)
        if self.match == "kalman":
            preds = [t.kalman.predict() if t.kalman else t.center for t in self.tracks]
            if not preds or not new:
                return []
            D = matcher.distance_matrix([ (p[0], p[1], p[0], p[1]) for p in preds ], new)
            pairs = []
            for flat in sorted(range(D.size), key=lambda k: D.ravel()[k]):
                i, j = divmod(flat, D.shape[1])
                if D[i, j] > self.max_dist or i in [x for x, _ in pairs] or j in [y for _, y in pairs]:
                    continue
                pairs.append((int(i), int(j)))
            return pairs
        # greedy (기본): 중심점 거리 오름차순
        candidates = []
        for ti, t in enumerate(self.tracks):
            for di, d in enumerate(detections):
                x1, y1, x2, y2 = d[:4]
                c = ((x1 + x2) / 2, (y1 + y2) / 2)
                candidates.append((math.dist(t.center, c), ti, di))
        pairs, used_t, used_d = [], set(), set()
        for dist, ti, di in sorted(candidates):
            if dist <= self.max_dist and ti not in used_t and di not in used_d:
                pairs.append((ti, di))
                used_t.add(ti)
                used_d.add(di)
        return pairs

    def update(self, detections):
        self.frame += 1
        detections = list(detections)
        pairs = self._pairs(detections)
        used_t = {i for i, _ in pairs}
        used_d = {j for _, j in pairs}
        for ti, di in pairs:
            t = self.tracks[ti]
            t.bbox = tuple(detections[di][:4])
            t.missed = 0
            t.age += 1
            t.recent.append((self.frame, *t.center))
            t.recent = t.recent[-10:]
            if t.kalman is not None:
                t.kalman.update(*t.center)
        for i, t in enumerate(self.tracks):
            if i not in used_t:
                t.missed += 1
        self.tracks = [t for t in self.tracks if t.missed <= self.max_age]
        for di, d in enumerate(detections):
            if di not in used_d:
                t = Track(self.next_id, tuple(d[:4]))
                self.next_id += 1
                t.recent = [(self.frame, *t.center)]
                t.kalman = CentroidKalman(*t.center) if self.match == "kalman" else None
                self.tracks.append(t)
        return list(self.tracks)
