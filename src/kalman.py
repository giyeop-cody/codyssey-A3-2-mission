import numpy as np
class CentroidKalman:
    """Small constant-velocity Kalman predictor for bbox centers."""
    def __init__(self, x, y):
        self.state=np.array([x,y,0.,0.]); self.P=np.eye(4); self.A=np.array([[1,0,1,0],[0,1,0,1],[0,0,1,0],[0,0,0,1.]])
        self.H=np.array([[1,0,0,0],[0,1,0,0.]]); self.Q=np.eye(4)*.01; self.R=np.eye(2)*1.;
    def predict(self): self.state=self.A@self.state; self.P=self.A@self.P@self.A.T+self.Q; return self.state[:2].copy()
    def update(self, x, y):
        z=np.array([x,y]); S=self.H@self.P@self.H.T+self.R; K=self.P@self.H.T@np.linalg.inv(S); self.state=self.state+K@(z-self.H@self.state); self.P=(np.eye(4)-K@self.H)@self.P; return self.state[:2].copy()
