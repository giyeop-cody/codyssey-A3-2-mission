"""Headless video pipeline for reproducible validation."""
import argparse, json, time, cv2
from .bgsubtract import create_mog2
from .detector import clean_mask,to_bboxes
from .tracker import Tracker

def process(input_path, report_path):
 cap=cv2.VideoCapture(str(input_path)); sub=create_mog2(); tracker=Tracker(); frames=0; detections=0; t0=time.perf_counter()
 while True:
  ok,frame=cap.read()
  if not ok: break
  mask=clean_mask(sub.apply(frame)); boxes=to_bboxes(mask); tracks=tracker.update(boxes)
  frames+=1; detections+=len(boxes)
 cap.release(); elapsed=time.perf_counter()-t0
 result={'input':str(input_path),'frames':frames,'detections':detections,'tracks_created':tracker.next_id-1,'elapsed_seconds':round(elapsed,4),'ms_per_frame':round(elapsed*1000/max(frames,1),3)}
 import pathlib; p=pathlib.Path(report_path); p.parent.mkdir(parents=True,exist_ok=True); p.write_text(json.dumps(result,indent=2)); return result
if __name__=='__main__':
 p=argparse.ArgumentParser(); p.add_argument('--input',required=True); p.add_argument('--report',default='reports/video-benchmark.json'); a=p.parse_args(); print(process(a.input,a.report))
