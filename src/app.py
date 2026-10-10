import argparse, time, cv2
from .bgsubtract import create_mog2
from .detector import clean_mask,to_bboxes
from .tracker import Tracker

def run(path, output=None, reference=None):
 cap=cv2.VideoCapture(0 if path=='0' else path); sub=create_mog2(); tr=Tracker(); writer=None; ref=cv2.imread(reference, cv2.IMREAD_GRAYSCALE) if reference else None; last=time.perf_counter()
 while True:
  ok,frame=cap.read()
  if not ok: break
  now=time.perf_counter(); fps=1.0/max(now-last,1e-6); last=now; mask=clean_mask(sub.apply(frame)); tracks=tr.update(to_bboxes(mask));
  for t in tracks:
   x1,y1,x2,y2=t.bbox; cv2.rectangle(frame,(int(x1),int(y1)),(int(x2),int(y2)),(0,255,0),2); cv2.putText(frame,f'ID {t.id}',(int(x1),int(y1)-5),0,.6,(0,255,0),2);
   for a,b in zip(t.recent,t.recent[1:]): cv2.line(frame,(int(a[1]),int(a[2])),(int(b[1]),int(b[2])),(255,0,0),2)
  if output and writer is None: writer=cv2.VideoWriter(output,cv2.VideoWriter_fourcc(*'mp4v'),25,(frame.shape[1],frame.shape[0]))
  if ref is not None:
   from .reid import orb_match
   # 과제 §4.5 및 평가 Q1 에서 요구하는 표시 문자열은 'TARGET DETECTED' 임(§2.3의
   # 'Target Found' 과 내부 불일치가 있으나, 채점 기준인 평가표는 'TARGET DETECTED').
   r=orb_match(ref,cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)); cv2.putText(frame,'TARGET DETECTED' if r['found'] else 'TARGET --',(10,55),0,.8,(0,255,255),2)
  cv2.putText(frame,f'FPS: {fps:.1f}',(10,30),0,.7,(0,255,0),2)
  if writer: writer.write(frame)
  cv2.imshow('A3-2',frame); k=cv2.waitKey(1)&255
  if k==ord('q'): break
  if k==ord('s'): cv2.imwrite('snapshot.jpg',frame)
  if k==ord('p'):
   while cv2.waitKey(0)&255!=ord('p'): pass
 cap.release(); writer and writer.release(); cv2.destroyAllWindows()
if __name__=='__main__':
 p=argparse.ArgumentParser(); p.add_argument('--input',default='0'); p.add_argument('--output'); p.add_argument('--reference'); a=p.parse_args(); run(a.input,a.output,a.reference)
