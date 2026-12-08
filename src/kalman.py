"""cv2.KalmanFilter 기반 중심점 등속 예측기 — 보너스 4.

상태 [x, y, vx, vy], 관측 [x, y]. 2026-12-08: 원문이 'cv2.KalmanFilter 를 활용'을 요구하므로
NumPy 직접 계산판을 같은 행렬(A·H·Q=0.01I·R=I·P0=I)의 cv2.KalmanFilter 로 바꿨다.
"""
import cv2
import numpy as np


class CentroidKalman:
    def __init__(self, x, y):
        kf = cv2.KalmanFilter(4, 2)
        kf.transitionMatrix = np.array([[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]], np.float32)
        kf.measurementMatrix = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], np.float32)
        kf.processNoiseCov = np.eye(4, dtype=np.float32) * 0.01
        kf.measurementNoiseCov = np.eye(2, dtype=np.float32)
        kf.errorCovPost = np.eye(4, dtype=np.float32)
        kf.statePost = np.array([[x], [y], [0], [0]], np.float32)
        # predict() 없이 바로 correct() 해도 초기 상태·공분산(I)을 쓰도록 사전값도 같게 둔다
        kf.statePre = kf.statePost.copy()
        kf.errorCovPre = kf.errorCovPost.copy()
        self.kf = kf

    def predict(self):
        return self.kf.predict()[:2, 0].astype(float)

    def update(self, x, y):
        return self.kf.correct(np.array([[x], [y]], np.float32))[:2, 0].astype(float)
