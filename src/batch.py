"""Headless video pipeline for reproducible validation."""
import argparse, json, time, cv2
from .bgsubtract import create_mog2
from .detector import clean_mask,to_bboxes
from .tracker import Tracker

def process(input_path, report_path, match='hungarian_manual'):
 import pathlib as _pl
 if not _pl.Path(input_path).exists():
  raise SystemExit(f"error: input not found: {input_path} (예: videos/MOT17-11-FRCNN_960x540_20s.mp4)")
 cap=cv2.VideoCapture(str(input_path)); sub=create_mog2(); tracker=Tracker(match=match); frames=0; detections=0; t0=time.perf_counter()
 while True:
  ok,frame=cap.read()
  if not ok: break
  mask=clean_mask(sub.apply(frame)); boxes=to_bboxes(mask); tracks=tracker.update(boxes)
  frames+=1; detections+=len(boxes)
 cap.release(); elapsed=time.perf_counter()-t0
 if frames == 0:
  raise SystemExit(f"error: 0 frames decoded from {input_path} — 코덱/파일 손상 또는 빈 영상 (이전 버전은 여기서 종료 0 으로 침묵하고 reports 를 0 으로 덮어썼다)")
 result={'input':str(input_path),'frames':frames,'detections':detections,'match':match,'tracks_created':tracker.next_id-1,'elapsed_seconds':round(elapsed,4),'ms_per_frame':round(elapsed*1000/max(frames,1),3)}
 import pathlib; p=pathlib.Path(report_path); p.parent.mkdir(parents=True,exist_ok=True); p.write_text(json.dumps(result,indent=2)); return result
if __name__=='__main__':
 p=argparse.ArgumentParser(); p.add_argument('--input',required=True); p.add_argument('--report',default='reports/video-benchmark.json')
 p.add_argument('--match',default='hungarian_manual',choices=['hungarian_manual','greedy','hungarian','iou','kalman','kalman_hungarian'])
 a=p.parse_args(); print(process(a.input,a.report,a.match))
