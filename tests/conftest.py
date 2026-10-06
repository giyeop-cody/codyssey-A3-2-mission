import pathlib,sys,json,pytest
ROOT=pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
def needs():
 def deco(fn): return fn
 return deco
def gate_record(name):
 p=ROOT/'reports'/'gates.json'; assert p.exists(); assert json.loads(p.read_text())[name] is True
