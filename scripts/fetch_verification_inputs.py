"""Fetch recorded verification inputs atomically and verify SHA256; --check is offline."""
from pathlib import Path
import argparse, hashlib, json, urllib.request, os
ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('--check',action='store_true');a=p.parse_args()
def digest(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
items=json.loads((ROOT/'reports/verification-inputs.json').read_text())['files']
for n,item in enumerate(items,1):
 path=ROOT/item['path']
 if path.is_file() and digest(path)==item['sha256']:continue
 if a.check:raise SystemExit(f"Missing or changed input: {item['path']}")
 path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_name(path.name+'.download')
 try:
  with urllib.request.urlopen(item['url'],timeout=90) as response,tmp.open('wb') as out:
   while True:
    block=response.read(1024*1024)
    if not block:break
    out.write(block)
  if digest(tmp)!=item['sha256']:raise ValueError(f"Source hash mismatch: {item['path']}")
  os.replace(tmp,path)
 finally:
  if tmp.exists():tmp.unlink()
 if n%100==0:print(f'{n}/{len(items)}',flush=True)
print(f'{len(items)} input hashes verified')
