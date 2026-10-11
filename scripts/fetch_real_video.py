from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import urllib.request, time, hashlib, json, argparse
p=argparse.ArgumentParser();p.add_argument("--sequence",default="11");p.add_argument("--frames",type=int,default=600);a=p.parse_args()
root=Path(__file__).resolve().parents[1]/f'data/mot17-{a.sequence}'
root.mkdir(parents=True,exist_ok=True)
manifest=json.loads((root.parents[1]/'reports/verification-inputs.json').read_text())
expected={Path(i['path']).relative_to(root.relative_to(root.parents[1])).as_posix():i['sha256'] for i in manifest['files'] if i['path'].startswith(root.relative_to(root.parents[1]).as_posix()+'/')}
base=f'https://huggingface.co/datasets/Morrison1025/MOT17/resolve/18fea9c0394dafc611032c5d419ff50b2b28af3f/train/MOT17-{a.sequence}-FRCNN/'
def fetch(name):
 p=root/name;p.parent.mkdir(parents=True,exist_ok=True)
 if p.exists() and hashlib.sha256(p.read_bytes()).hexdigest()==expected[name]:return
 for retry in range(5):
  try:
   with urllib.request.urlopen(base+name,timeout=45) as r:data=r.read()
   if hashlib.sha256(data).hexdigest()!=expected[name]:raise ValueError('Source hash mismatch: '+name)
   temporary=p.with_name(p.name+'.download');temporary.write_bytes(data);temporary.replace(p);return
  except Exception:
   if retry==4:raise
   time.sleep(1+retry)
files=['seqinfo.ini','gt/gt.txt']+[f'img1/{i:06}.jpg' for i in range(1,a.frames+1)]
with ThreadPoolExecutor(max_workers=8) as ex:
 for n,_ in enumerate(ex.map(fetch,files),1):
  if n%100==0:print(n,flush=True)
print('download complete',flush=True)
