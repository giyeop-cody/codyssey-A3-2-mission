import argparse, time, cv2
from .bgsubtract import create_mog2
from .detector import clean_mask,to_bboxes
from .tracker import Tracker

def run(path, output=None):
 cap=cv2.VideoCapture(0 if path=='0' else path); sub=create_mog2(); tr=Tracker(); writer=None
 while True:
  ok,frame=cap.read()
  if not ok: break
  mask=clean_mask(sub.apply(frame)); tracks=tr.update(to_bboxes(mask));
  for t in tracks:
   x1,y1,x2,y2=t.bbox; cv2.rectangle(frame,(int(x1),int(y1)),(int(x2),int(y2)),(0,255,0),2); cv2.putText(frame,f'ID {t.id}',(int(x1),int(y1)-5),0,.6,(0,255,0),2)
  if output and writer is None: writer=cv2.VideoWriter(output,cv2.VideoWriter_fourcc(*'mp4v'),25,(frame.shape[1],frame.shape[0]))
  if writer: writer.write(frame)
  cv2.imshow('A3-2',frame); k=cv2.waitKey(1)&255
  if k==ord('q'): break
  if k==ord('s'): cv2.imwrite('snapshot.jpg',frame)
  if k==ord('p'):
   while cv2.waitKey(0)&255!=ord('p'): pass
 cap.release(); writer and writer.release(); cv2.destroyAllWindows()
if __name__=='__main__':
 p=argparse.ArgumentParser(); p.add_argument('--input',default='0'); p.add_argument('--output'); a=p.parse_args(); run(a.input,a.output)
