"""Public real-video benchmark, separate from the manual condition event windows.

Download 600 original MOT17-11 frames via fetch_real_video.py; run unchanged MOG2,
mask cleaning, detector and greedy tracker. Ground truth is MOT pedestrian class 1,
marked valid, at least 50% visible. Absent IDs are excluded, never counted as occlusion.
This benchmark does not claim to replace manual 10/10/5/5 condition observations.
"""
import sys,json,hashlib,pathlib,time,argparse
import cv2,numpy as np
ROOT=pathlib.Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.evaluate import _measure
from src.bgsubtract import create_mog2
from src.detector import clean_mask,to_bboxes

def main():
 parser=argparse.ArgumentParser();parser.add_argument('--sequence',default='11');args=parser.parse_args()
 r=ROOT/f'data/mot17-{args.sequence}'
 N=min(600,len(list((r/'img1').glob('*.jpg'))))
 if not (r/'real-20s.mp4').exists():
  writer=cv2.VideoWriter(str(r/'real-20s.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),30,(960,540))
  if not writer.isOpened():raise RuntimeError('VideoWriter failed')
  for n in range(1,N+1):writer.write(cv2.resize(cv2.imread(str(r/f'img1/{n:06}.jpg')),(960,540)))
  writer.release()
 gt=np.loadtxt(r/'gt/gt.txt',delimiter=',')
 gt=gt[(gt[:,0]<=N)&(gt[:,6]==1)&(gt[:,7]==1)]
 ids=sorted(set(map(int,gt[:,1])));idx={v:i for i,v in enumerate(ids)}
 truth=np.zeros((N,len(ids),2));occl=np.ones((N,len(ids)))
 presence=np.zeros((N,len(ids)),bool)
 for row in gt:
  f,i=int(row[0])-1,idx[int(row[1])]
  truth[f,i]=[(row[2]+row[4]/2)/2,(row[3]+row[5]/2)/2]
  occl[f,i]=1-row[8];presence[f,i]=True
 det=[];sub=create_mog2(detect_shadows=False);start=time.perf_counter();frame_hashes=[]
 for f in range(1,N+1):
  p=r/f'img1/{f:06}.jpg';frame_hashes.append(hashlib.sha256(p.read_bytes()).hexdigest())
  im=cv2.resize(cv2.imread(str(p)),(960,540));mask=clean_mask(sub.apply(im))
  det.append([tuple(b[:4]) for b in to_bboxes(mask)])
 # _measure's occlusion mask skips absent columns; strip their bookkeeping count.
 measured=_measure(None,truth,occl,det,'greedy')
 measured['occlusion_excluded']-=int((~presence).sum())
 # Its miss streak clears on absence, so leaving the FOV cannot become a trailing failure.
 result={'source':'https://huggingface.co/datasets/Morrison1025/MOT17',
 'official_source':'https://motchallenge.net/data/MOT17/',
 'sequence':f'MOT17-{args.sequence}-FRCNN','original_frames':[1,N],'fps':30,'duration_seconds':round(N/30,2),
 'evaluation_resolution':[960,540],'resize_scale':.5,'truth_ids':ids,'metrics':measured,
 'absent_object_frames_excluded':int((~presence).sum()),
 'source_gt_sha256':hashlib.sha256((r/'gt/gt.txt').read_bytes()).hexdigest(),
 'source_frame_sha256':frame_hashes,'video_sha256':hashlib.sha256((r/'real-20s.mp4').read_bytes()).hexdigest(),
 'wall_seconds':time.perf_counter()-start,
 'manual_protocol_complete':False,
 'visual_review':('Six frames at 1,120,240,360,480,600 visually inspected: real shopping mall with moving camera, multiple pedestrians crossing, reflections and changing scene brightness. This does not establish five physical lighting-change or stop-and-resume events.' if args.sequence=='11' else 'First frame visually reviewed: fixed high-angle night street, pedestrians and a parked vehicle. No completed manual event protocol claimed.' if args.sequence=='04' else 'Automated diagnostic only; event-level visual review is recorded separately under reports/manual-review-'+args.sequence+'/.'),
 'limitations':['scene motion, reflections and partial occlusion challenge basic MOG2','no claim of human manual 30-event counting','GT-to-track center matching <=50 pixels can misassign dense pedestrians; this is an automated diagnostic']}
 (ROOT/('reports/real-video-benchmark.json' if args.sequence=='11' else f'reports/real-video-benchmark-{args.sequence}.json')).write_text(json.dumps(result,indent=2));print(json.dumps({k:v for k,v in result.items() if k!='source_frame_sha256'},indent=2))
if __name__=='__main__':main()
