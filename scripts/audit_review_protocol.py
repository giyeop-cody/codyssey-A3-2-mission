"""Audit review scope separately from correct ID-switch/failure counting.

Motion statistics are diagnostic evidence, not an automatic human observation.
No guessed threshold can certify a stop/resume event from sparse context frames.
"""
from pathlib import Path
import hashlib
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

def audit():
    review = json.loads((ROOT / 'reports/manual-review/reviewed.json').read_text(encoding='utf-8'))
    gt_path = ROOT / 'data/mot17-04/gt/gt.txt'
    gt = np.loadtxt(gt_path, delimiter=',')
    gt = gt[(gt[:, 6] == 1) & (gt[:, 7] == 1)]
    diagnostics = []
    for event in review['events']:
        if event['condition'] != 'pause':
            continue
        target = event['ids'][0]
        start = min(event['context_frames'] + [event['start']])
        end = max(event['context_frames'] + [event['end']])
        rows = gt[(gt[:, 1] == target) & (gt[:, 0] >= start) & (gt[:, 0] <= end)]
        rows = rows[np.argsort(rows[:, 0])]
        centers = rows[:, 2:4] + rows[:, 4:6] / 2
        gaps = np.diff(rows[:, 0])
        delta = np.linalg.norm(np.diff(centers, axis=0), axis=1)
        consecutive = gaps == 1
        diagnostics.append(dict(event_id=event['event_id'], truth_id=target,
                                context_frame_range=[start, end],
                                frame_count=len(rows), missing_frames=end-start+1-len(rows),
                                center_displacement_px=float(np.linalg.norm(centers[-1]-centers[0])),
                                consecutive_step_px=dict(min=float(delta[consecutive].min()),
                                                         median=float(np.median(delta[consecutive])),
                                                         max=float(delta[consecutive].max())),
                                stop_and_resume_visually_certified=False))
    report = dict(
        source_gt_sha256=hashlib.sha256(gt_path.read_bytes()).hexdigest(),
        reviewer=review['reviewer'], duration_seconds=review['duration_seconds'],
        counts_by_condition={name: sum(e['condition'] == name for e in review['events'])
                             for name in ['single', 'cross', 'pause', 'light']},
        pause_diagnostics=diagnostics,
        required_next_steps=[
            'Record the visual qualification of pause candidates and expand context if temporary stopping is ambiguous.',
            'Retain crowd-source qualification for single-target events; the original does not explicitly require an isolated scene.',
            'Keep digital gain labelled as lighting stress; the original does not explicitly require a physical lamp test.',
            'Learner must perform and attest their own manual observation if personal experience is required; Codex cannot attest it.',
        ],
        original_protocol_note='Original requires temporary stopping and manual observation; physical lamps, isolated scenes and a separately demonstrated resumption are not explicit requirements.',
        all_requirements_certified=False,
        scope='Protocol evidence audit only; counting and image integrity are independently checked.')
    dest = ROOT / 'reports/manual-review/protocol-audit.json'
    dest.write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False), flush=True)

if __name__ == '__main__':
    audit()
