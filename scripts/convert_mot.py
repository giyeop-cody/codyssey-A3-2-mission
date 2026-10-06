import argparse,csv,pathlib
p=argparse.ArgumentParser(); p.add_argument('--root',required=True); p.add_argument('--out',required=True); a=p.parse_args(); root=pathlib.Path(a.root); rows=[]
for gt in root.rglob('gt/gt.txt'):
 for row in csv.reader(gt.open()):
  if len(row)<6 or (len(row)>6 and row[6]=='0'): continue
  frame,tid,x,y,w,h=map(int,map(float,row[:6])); rows.append([frame,tid,x,y,x+w,y+h])
out=pathlib.Path(a.out); out.parent.mkdir(parents=True,exist_ok=True)
with out.open('w',newline='') as f:
 w=csv.writer(f); w.writerow(['frame','truth_id','x1','y1','x2','y2']); w.writerows(rows)
print(f'wrote {len(rows)} rows to {out}')
