"""특징점 매칭 완화 시도 — 같은 실제 프레임 조건(MOT17-02 건물 외벽)에서 ORB 기본값 · 민감 ORB · SIFT 비교."""
import json, sys, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from src.evaluate import reid_table
out = {'reid': {n: reid_table(**kw) for n, kw in [('orb_default', {}),
                                                   ('orb_sensitive', {'fast_threshold': 5, 'nfeatures': 1000}),
                                                   ('sift', {'method': 'sift'})]},
       'protocol': 'MOT17-02 frame 1 building facade (80,0)-(220,140) at 960x540 registered; frame 300 same region transformed'}
(ROOT / 'reports/evaluation-improvements.json').write_text(json.dumps(out, indent=2))
print({n: [(r['condition'], r['inliers']) for r in rows] for n, rows in out['reid'].items()})
