"""Background subtraction primitives used by the A3-2 pipeline."""
import numpy as np

class ManualEMA:
    def __init__(self, alpha=0.05):
        if not 0 < alpha <= 1: raise ValueError('alpha must be in (0, 1]')
        self.alpha, self.background = alpha, None
    def apply(self, frame):
        x = frame.astype(np.float32)
        if self.background is None: self.background = x.copy(); return np.zeros(x.shape[:2], dtype=np.uint8)
        diff = np.abs(x - self.background).max(axis=2) if x.ndim == 3 else np.abs(x-self.background)
        mask = (diff > 25).astype(np.uint8) * 255
        self.background = (1-self.alpha)*self.background + self.alpha*x
        return mask

def mog2_available():
    try:
        import cv2
        return True
    except ImportError:
        return False

def create_mog2(history=500, var_threshold=16, detect_shadows=True):
    """기본은 그림자 판정을 켠다(그림자=127, clean_mask 가 지운다)."""
    import cv2
    return cv2.createBackgroundSubtractorMOG2(history=history, varThreshold=var_threshold, detectShadows=detect_shadows)
