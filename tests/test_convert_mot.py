import csv, subprocess, sys
from pathlib import Path

def test_mot_converter(tmp_path):
    gt=tmp_path/'seq'/'gt'; gt.mkdir(parents=True)
    (gt/'gt.txt').write_text('1,7,10,20,30,40,1,1,1\n2,7,11,21,30,40,1,1,1\n',encoding='utf8')
    out=tmp_path/'out.csv'
    subprocess.run([sys.executable,'scripts/convert_mot.py','--root',str(tmp_path),'--out',str(out)],check=True)
    rows=list(csv.DictReader(out.open()))
    assert rows[0]['truth_id']=='7' and rows[1]['x2']=='41'
