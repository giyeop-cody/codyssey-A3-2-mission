"""Simple center-distance multi-object tracker with explicit ID lifecycle.

2026-10-10: 매칭 전략 통합 — 이전에는 src/matcher.py·src/kalman.py 가 단위 테스트에서만
쓰이는 고아 모듈이었다. 이제 Tracker(match=...) 로 5전략(greedy·hungarian·
hungarian_manual·iou·kalman)을 실제 파이프라인에서 비교할 수 있다(게이트 G2 근거).
기본값은 원문 요구 그대로 중심점 거리 greedy.
"""
from dataclasses import dataclass, field
import math

import numpy as np

from . import matcher
from .kalman import CentroidKalman
from .perspective import GroundPlaneScale


@dataclass
class Track:
    id: int
    bbox: tuple
    missed: int = 0
    age: int = 1
    recent: list = field(default_factory=list)
    kalman: object = None
    hidden: bool = False      # 다른 사람 박스 뒤에 가려져 있다고 본 상태(occlusion_hold)

    @property
    def center(self):
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) / 2, (y1 + y2) / 2)


class Tracker:
    """중심 거리 기반 다중 물체 추적기.

    match: greedy(기본, 과제 원형) · hungarian(scipy, 대조용) · hungarian_manual(직접 구현) · iou ·
           kalman(칼만 예측 위치 + greedy) · kalman_hungarian(칼만 예측 위치 + 직접 구현 Hungarian)

    인물 구분 규칙(기본값은 모두 꺼짐 → 과제 원형과 같은 결과):
      gate="height": 고정 50px 대신 '사람 키 × gate_k' 를 거리 제한으로 쓴다(원근: 가까운 큰 사람은 넓게,
                     먼 작은 사람은 좁게). 거리 비용도 그 제한으로 나눠 비교한다. 최소 min_gate px.
      gate="scene":  사람 키를 Track 박스 대신 '그 발 위치에서의 예상 키'(src/perspective.py, 검출 박스로 맞춘
                     지평선 모델 h = a·(y − y0))로 잡는다. 덩어리·잘린 박스의 키가 틀려도 제한이 흔들리지 않는다.
                     모델이 아직 없으면 gate="height" 와 같다.
      size_gate:     박스 키 비율이 이 값(예: 1.5배)을 넘게 달라지면 잇지 않는다.
      w_size:        키 차이 |log(새 키/이전 키)| 를 비용에 더하는 가중치.
      occlusion_hold: 못 본 Track 의 (예측) 중심이 다른 Track 이 잡은 박스 안에 있으면 '가려짐'으로 보고
                     삭제를 이만큼 프레임 미룬다. 그 덩어리 박스에 붙은 Track 의 칼만은 보정하지 않아
                     (두 사람 중간 위치로) 속도가 틀어지지 않게 한다.
    """
    MATCHES = ("greedy", "hungarian", "hungarian_manual", "iou", "kalman", "kalman_hungarian")

    def __init__(self, max_dist=50, max_age=25, min_hits=1, match="greedy",
                 gate="fixed", gate_k=0.5, min_gate=10.0, size_gate=None, w_size=0.0, occlusion_hold=0):
        assert match in self.MATCHES, match
        assert gate in ("fixed", "height", "scene"), gate
        self.max_dist = max_dist
        self.max_age = max_age
        self.min_hits = min_hits
        self.match = match
        self.gate, self.gate_k, self.min_gate = gate, gate_k, min_gate
        self.size_gate, self.w_size, self.occlusion_hold = size_gate, w_size, occlusion_hold
        self.next_id = 1
        self.tracks = []
        self.frame = 0
        self._pos = []
        self.scene = GroundPlaneScale() if gate == "scene" else None

    @property
    def uses_kalman(self):
        return self.match in ("kalman", "kalman_hungarian")

    def _cost(self, detections):
        """정규화 비용표: 거리 / 거리 제한(+ 키 차이). 제한 밖은 inf. 1 보다 작아야 짝 후보다."""
        pos = np.array(self._pos, float)
        dets = np.array([d[:4] for d in detections], float)
        dc = np.c_[(dets[:, 0] + dets[:, 2]) / 2, (dets[:, 1] + dets[:, 3]) / 2]
        D = np.linalg.norm(pos[:, None, :] - dc[None, :, :], axis=2)
        th = np.array([max(t.bbox[3] - t.bbox[1], 1.0) for t in self.tracks])
        if self.gate == "fixed":
            g = np.full(len(self.tracks), float(self.max_dist))
        else:
            ref = th
            if self.scene is not None and self.scene.coef is not None:
                ref = self.scene.expected_height([t.bbox[3] for t in self.tracks])
            g = np.maximum(self.min_gate, self.gate_k * ref)
        C = D / g[:, None]
        bad = D > g[:, None]
        if self.size_gate or self.w_size:
            dh = np.maximum(dets[:, 3] - dets[:, 1], 1.0)
            r = np.abs(np.log(dh[None, :] / th[:, None]))
            if self.size_gate:
                bad |= r > math.log(self.size_gate)
            C = C + self.w_size * r
        C[bad] = np.inf
        return C

    def _pairs(self, detections):
        old = [t.bbox for t in self.tracks]
        new = [tuple(d[:4]) for d in detections]
        self._pos = [tuple(t.kalman.predict()) if t.kalman is not None else t.center for t in self.tracks]
        if not old or not new:
            return []
        if self.match == "iou":
            return matcher.iou_match(old, new, min_iou=0.1)
        if self.match == "hungarian":
            return matcher.hungarian(old, new, self.max_dist)
        C = self._cost(detections)
        if self.match in ("hungarian_manual", "kalman_hungarian"):
            # 짝 없음 비용 0.5 = 거리 제한의 절반 (고정 50px 이면 25px, matcher.hungarian_manual 과 같은 문제)
            return matcher.assign_min_cost(C, 1e18, unmatched_cost=0.5)
        # greedy · kalman: 비용 낮은 쌍부터 (같은 값이면 Track·검출 순서)
        pairs, used_t, used_d = [], set(), set()
        for c, ti, di in sorted((C[i, j], i, j) for i, j in zip(*np.nonzero(np.isfinite(C)))):
            if c <= 1.0 and ti not in used_t and di not in used_d:
                pairs.append((int(ti), int(di)))
                used_t.add(ti)
                used_d.add(di)
        return pairs

    def _inside_other(self, ti, pairs, detections):
        """Track ti 의 (예측) 중심이 다른 Track 과 짝지어진 박스 안에 있는가 → 그 박스 번호."""
        x, y = self._pos[ti]
        for tj, dj in pairs:
            if tj == ti:
                continue
            x1, y1, x2, y2 = detections[dj][:4]
            if x1 <= x <= x2 and y1 <= y <= y2:
                return dj
        return None

    def update(self, detections):
        self.frame += 1
        detections = list(detections)
        pairs = self._pairs(detections)
        if self.scene is not None:
            self.scene.observe([d[:4] for d in detections])
        used_t = {i for i, _ in pairs}
        used_d = {j for _, j in pairs}
        merged = set()          # 가려진 Track 을 품은 덩어리 박스
        if self.occlusion_hold:
            for i, t in enumerate(self.tracks):
                if i not in used_t:
                    dj = self._inside_other(i, pairs, detections)
                    t.hidden = dj is not None
                    if dj is not None:
                        merged.add(dj)
        for ti, di in pairs:
            t = self.tracks[ti]
            t.bbox = tuple(detections[di][:4])
            t.missed = 0
            t.hidden = False
            t.age += 1
            t.recent.append((self.frame, *t.center))
            t.recent = t.recent[-10:]
            if t.kalman is not None and di not in merged:
                t.kalman.update(*t.center)
        for i, t in enumerate(self.tracks):
            if i not in used_t:
                t.missed += 1
        self.tracks = [t for t in self.tracks
                       if t.missed <= self.max_age + (self.occlusion_hold if t.hidden else 0)]
        for di, d in enumerate(detections):
            if di not in used_d:
                t = Track(self.next_id, tuple(d[:4]))
                self.next_id += 1
                t.recent = [(self.frame, *t.center)]
                t.kalman = CentroidKalman(*t.center) if self.uses_kalman else None
                self.tracks.append(t)
        return list(self.tracks)
