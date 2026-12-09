"""원근(지평선) 추정 — 화면 아래쪽(가까운 곳) 사람일수록 키가 크다는 관계를 검출 박스에서 직접 맞춘다.

바닥이 평평하고 카메라가 고정이면 사람 키 h 는 발 위치 y 에 대해 거의 직선이다:
    h ≈ a · (y − y0)        y0 = 지평선(소실선) 높이, 이 위로는 사람이 서 있을 수 없다.
배경 영상의 직선으로 소실점을 찾는 방법보다(군중·나무에 약하고, 소실점만으로는 '키'를 모른다)
사람 박스 자체를 쓰는 쪽이 키 축척을 바로 준다. 덩어리 박스 같은 이상값은 MAD 기준으로 두 번 걸러낸다.
"""
import numpy as np


class GroundPlaneScale:
    def __init__(self, min_samples=60, keep=3000, refit_every=25, min_height=8.0):
        self.min_samples, self.keep, self.refit_every, self.min_height = min_samples, keep, refit_every, min_height
        self.ys, self.hs = [], []
        self.coef = None          # (a, b): h = a*y + b
        self._n = 0

    def observe(self, boxes):
        for x1, y1, x2, y2 in boxes:
            h = y2 - y1
            if h >= self.min_height:
                self.ys.append(float(y2)); self.hs.append(float(h))
        if len(self.ys) > self.keep:
            self.ys, self.hs = self.ys[-self.keep:], self.hs[-self.keep:]
        self._n += 1
        if self._n % self.refit_every == 0 and len(self.ys) >= self.min_samples:
            self.coef = self._fit(np.array(self.ys), np.array(self.hs))

    @staticmethod
    def _fit(y, h):
        keep = np.ones(len(y), bool)
        a = b = None
        for _ in range(3):
            if keep.sum() < 10:
                break
            a, b = np.polyfit(y[keep], h[keep], 1)
            r = h - (a * y + b)
            mad = np.median(np.abs(r[keep])) + 1e-6
            keep = np.abs(r) < 2.5 * 1.4826 * mad
        return (a, b) if a is not None and a > 0 else None   # 아래로 갈수록 커지지 않으면 원근 모델 없음

    @property
    def horizon(self):
        return None if self.coef is None else -self.coef[1] / self.coef[0]

    def expected_height(self, y_foot):
        """발 위치 y 에서의 예상 키. 모델이 없으면 None."""
        if self.coef is None:
            return None
        a, b = self.coef
        return np.maximum(a * np.asarray(y_foot, float) + b, self.min_height)
