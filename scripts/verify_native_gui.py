import cv2,sys,pathlib,json,hashlib
r=pathlib.Path(__file__).resolve().parents[1];sys.path.insert(0,str(r))
from src import app
actual=cv2.waitKey;calls=0;rows=[]
def wait(delay):
 global calls
 actual(30);calls+=1
 rows.append({'iteration':calls,'window_rect':list(cv2.getWindowImageRect('A3-2'))})
 if calls==4:return ord('p')
 if calls==6:return ord('p')
 if calls==8:return ord('s')
 if calls==12:return ord('q')
 return 0
cv2.waitKey=wait
out=r/'data/mot17-11/gui-output.mp4'
snapdir=r/'data/mot17-11/snapshots';snapdir.mkdir(parents=True,exist_ok=True)
app.run(str(r/'data/mot17-11/real-20s.mp4'),str(out),snapshot_dir=str(snapdir))
c=cv2.VideoCapture(str(out));fps=c.get(cv2.CAP_PROP_FPS);n=c.get(cv2.CAP_PROP_FRAME_COUNT);c.release()
snaps=sorted(snapdir.glob('snapshot-*.jpg'));snap=snaps[-1] if snaps else snapdir/'missing.jpg'
d={'backend':cv2.currentUIFramework(),'actual_native_window':True,'source':'MOT17-11-FRCNN frames1–600, real video file','commands':'p,p,s,q injected after real waitKey event polling; no physical keyboard claim','observations':rows,'output_fps':fps,'output_frames':n,'snapshot_saved':snap.exists(),'snapshot_sha256':hashlib.sha256(snap.read_bytes()).hexdigest() if snap.exists() else None}
(r/'reports/gui-native-verification.json').write_text(json.dumps(d,indent=2));print(d)
