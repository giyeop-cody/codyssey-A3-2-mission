"""사건 로그(measurement-log.csv)와 요약표(metrics.json)가 같은 측정에서 나왔는지 대조한다.

이전에는 로그만 다른 MOG2 파라미터(500/16)로 측정해 pause Switch 1.0(로그) vs 3.0(요약)처럼
두 산출물이 어긋났다 — 같은 수치를 두 곳에 쓰는 보고서가 서로 모순되지 않도록 고정한다.
"""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_log_means_match_metrics():
    m = json.loads((ROOT / 'reports/metrics.json').read_text())['scenarios']
    rows = list(csv.DictReader((ROOT / 'reports/measurement-log.csv').open(encoding='utf-8')))
    for cond, s in m.items():
        sub = [r for r in rows if r['condition'] == cond]
        assert len(sub) == s['n_trials'], cond
        for key in ('id_switch', 'tracking_failure', 'trailing', 'occlusion_excluded',
                    'missed_object_frames'):
            mean = sum(float(r[key]) for r in sub) / len(sub)
            assert abs(mean - s[key]['mean']) < 1e-3, (cond, key, mean, s[key]['mean'])
