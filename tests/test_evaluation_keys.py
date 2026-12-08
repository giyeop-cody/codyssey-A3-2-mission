import cv2
import numpy as np
from src import app

def test_quit_and_snapshot_while_paused(monkeypatch):
    class Cap:
        def __init__(self,*a): self.reads=0;self.released=False
        def isOpened(self):return True
        def read(self):self.reads+=1;return True,np.zeros((100,100,3),np.uint8)
        def release(self):self.released=True
    cap=Cap();keys=iter([ord('p'),ord('s'),ord('q')]);saved=[]
    monkeypatch.setattr(cv2,'VideoCapture',lambda *a:cap)
    monkeypatch.setattr(cv2,'imshow',lambda *a:None)
    monkeypatch.setattr(cv2,'waitKey',lambda *a:next(keys))
    monkeypatch.setattr(cv2,'destroyAllWindows',lambda:None)
    monkeypatch.setattr(cv2,'imwrite',lambda *a:saved.append(a) or True)
    app.run('fake.mp4', snapshot_dir='.')
    assert cap.reads==1 and cap.released and len(saved)==1
