"""사건 로그(measurement-log.csv)와 요약표(metrics.json)가 같은 측정에서 나왔는지 대조한다.

같은 수치를 두 곳에 쓰는 보고서가 서로 모순되지 않도록 고정한다(이전에 로그와 요약표가
서로 다른 MOG2 값으로 측정돼 어긋난 적이 있다).
"""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KEYS = {"scenarios": ("greedy", ["MOT17-04"]), "scenarios_hungarian": ("hungarian_manual", ["MOT17-04"]),
        "scenarios_3videos": ("greedy", ["MOT17-04", "MOT17-02", "MOT17-09"]),
        "scenarios_3videos_hungarian": ("hungarian_manual", ["MOT17-04", "MOT17-02", "MOT17-09"])}


def test_log_matches_metrics():
    m = json.loads((ROOT / 'reports/metrics.json').read_text())
    rows = list(csv.DictReader((ROOT / 'reports/measurement-log.csv').open(encoding='utf-8')))
    for key, (match, videos) in KEYS.items():
        for cond, s in m[key].items():
            sub = [r for r in rows if r['condition'] == cond and r['match'] == match and r['video'] in videos]
            assert len(sub) == s['n_trials'], (key, cond)
            for col in ('id_switch', 'tracking_failure'):
                mean = sum(float(r[col]) for r in sub) / len(sub)
                assert abs(mean - s[col]['mean']) < 1e-3, (key, cond, col, mean, s[col]['mean'])
            assert sum(int(r['missed_object_frames']) for r in sub) == s['missed_object_frames']


def test_log_reproduces_reviewed_auto_counts():
    """greedy(원형) 사건 집계가 직접 검토 기록의 자동 집계와 같다(02·09)."""
    rows = list(csv.DictReader((ROOT / 'reports/measurement-log.csv').open(encoding='utf-8')))
    for seq in ('02', '09'):
        evs = json.loads((ROOT / f'reports/manual-review-{seq}/events.json').read_text())['events']
        mine = {r['event_id']: r for r in rows if r['video'] == f'MOT17-{seq}' and r['match'] == 'greedy'}
        for e in evs:
            r = mine[e['event_id']]
            assert (int(r['id_switch']), int(r['tracking_failure'])) == (e['auto_id_switch'], e['auto_tracking_failure']), e['event_id']
