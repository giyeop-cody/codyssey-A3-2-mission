"""동일 합성 조건의 특징점 대조 및 객체-프레임 실패율 측정."""
import json,sys,pathlib
ROOT=pathlib.Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.evaluate import reid_table,measure_scenario
out={'reid':{n:reid_table(**kw) for n,kw in [('orb_default',{}),('orb_sensitive',{'fast_threshold':5,'nfeatures':1000}),('sift',{'method':'sift'})]},
     'scenarios':{m:measure_scenario(m,3) for m in ['single','cross','pause','light']},
     'protocol':'3 deterministic trials; object-frame failure denominators; event count is reported separately'}
(ROOT/'reports/evaluation-improvements.json').write_text(json.dumps(out,indent=2))
print({m:v['failure_rate_pct']['mean'] for m,v in out['scenarios'].items()})
