"""정교한 규칙 + 외형 지문 실험 — 같은 18개 영상 · 같은 채점 규칙 (딥러닝 없음).

검출 → 추적 조합:
  A   MOG2                       → 위치만(greedy)                 ← 과제 원형
  A2  MOG2                       → 지문 매칭(위치+외형)
  A3  MOG2                       → 위치 + 지문으로 확인한 멈춤 유지
  C   HOG+배경차분               → 위치만                          ← 직전 개선안
  C2  HOG+배경차분               → 지문 매칭
  C3  HOG+배경차분               → 위치 + 지문 확인 멈춤 유지
  C4  HOG+배경차분               → 지문 매칭 + 멈춤 유지
  D3  HOG+배경차분+작은조각 규칙 → 위치 + 지문 확인 멈춤 유지
규칙과 값은 조정용 영상 4개(MOT17-02·04·09, TUD-Stadtmitte)에서 정했다. 나머지 14개는 조정에 쓰지 않았다.
지표: 놓친 비율 · 엉뚱한 곳 박스(화면에 표시된 트랙 박스 중 50px 안에 정답 없음) · ID Switch · 추적 실패.
추가로 MOT17-02/04/09 에서 검토를 마친 single/cross/pause 사건 구간(75개)을 같은 규칙으로 다시 센다.
"""
import argparse, importlib.util, json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.evaluate import score_tracks, FAIL_RUN, SW_HOLD, OCCL_EXCL  # noqa: E402
from src.bgsubtract import create_mog2  # noqa: E402
from src.detector import clean_mask, to_bboxes  # noqa: E402
from src.tracker import Tracker  # noqa: E402
from src.appearance import FingerprintTracker  # noqa: E402
from src.people import HogPeople, HybridDetector, ShadowFreeMog2  # noqa: E402

spec = importlib.util.spec_from_file_location('ei', ROOT / 'scripts/experiment_improvements.py')
ei = importlib.util.module_from_spec(spec); spec.loader.exec_module(ei)
eb = ei.eb

COMBOS = {'A': ('base', 'greedy'), 'A2': ('base', 'fp'), 'A3': ('base', 'pos_hold'),
          'C': ('hyb', 'greedy'), 'C2': ('hyb', 'fp'), 'C3': ('hyb', 'pos_hold'), 'C4': ('hyb', 'fp_hold'),
          'D3': ('hyb_r', 'pos_hold')}
# Hungarian 적용판(직접 구현, src/matcher.py) — `--combos AH,CH,C3H --out reports/hungarian/results.json`
HUNG_COMBOS = {'AH': ('base', 'hung'), 'CH': ('hyb', 'hung'), 'C3H': ('hyb', 'pos_hold_h')}
NAMES = {'A': 'MOG2 · 위치만(원형)', 'A2': 'MOG2 · 지문 매칭', 'A3': 'MOG2 · 위치+멈춤유지',
         'C': 'HOG+배경 · 위치만', 'C2': 'HOG+배경 · 지문 매칭', 'C3': 'HOG+배경 · 위치+멈춤유지',
         'C4': 'HOG+배경 · 지문 매칭+멈춤유지', 'D3': 'HOG+배경+작은조각 규칙 · 위치+멈춤유지',
         'AH': 'MOG2 · 위치(Hungarian)', 'CH': 'HOG+배경 · 위치(Hungarian)',
         'C3H': 'HOG+배경 · 위치(Hungarian)+멈춤유지'}
TUNING = {'MOT17-02', 'MOT17-04', 'MOT17-09', 'TUD-Stadtmitte'}


def load_events(name):
    if name == 'MOT17-04':
        evs = json.loads((ROOT / 'reports/manual-review/reviewed.json').read_text())['events']
    elif name in ('MOT17-02', 'MOT17-09'):
        evs = json.loads((ROOT / f'reports/manual-review-{name[-2:]}/events.json').read_text())['events']
    else:
        return []
    return [e for e in evs if e['source'] == 'original' and e['condition'] in ('single', 'cross', 'pause')]


def score_event(e, record, occl, col):
    sw = fail = eligible = missed = 0
    for gid in e['ids']:
        k = col[gid]
        last = pend_id = None; pend = run = 0
        for f in range(e['start'], e['end'] + 1):
            if occl[f - 1][k] >= OCCL_EXCL:
                run, pend, pend_id = 0, 0, None; continue
            eligible += 1
            j = record[f - 1].get(k)
            if j is None:
                missed += 1; run += 1
                if run == FAIL_RUN: fail += 1
                pend, pend_id = 0, None; continue
            run = 0
            if last is None: last = j
            elif j != last:
                pend = pend + 1 if pend_id == j else 1; pend_id = j
                if pend >= SW_HOLD: sw += 1; last, pend = j, 0
            else:
                pend, pend_id = 0, None
    return dict(id_switch=sw, tracking_failure=fail, eligible=eligible, missed=missed)


def make_tracker(kind):
    if kind == 'greedy':
        return Tracker(max_dist=50, max_age=25)
    if kind == 'hung':
        return Tracker(max_dist=50, max_age=25, match='hungarian_manual')
    if kind == 'pos_hold_h':
        return FingerprintTracker(hold=True, w_app=0.0, app_gate=1.0, reid_gate=1.0, reid_dist=50, assign='hungarian')
    if kind == 'pos_hold':  # 짝짓기는 위치만, 지문은 '멈춰 서 있음' 확인에만 사용
        return FingerprintTracker(hold=True, w_app=0.0, app_gate=1.0, reid_gate=1.0, reid_dist=50)
    return FingerprintTracker(hold=(kind == 'fp_hold'))


def run(job):
    ds, seq, combos = job
    COMBOS = combos
    if ds == 'mot17':
        paths, gt, fps, (W, H), _ = eb.load_mot17(seq); name = f'MOT17-{seq}'
    else:
        paths, gt, fps, (W, H), _ = eb.load_trackbench(ds, seq); name = seq
    n = len(paths); s = min(1.0, 960 / W); size = (round(W * s), round(H * s))
    ids = sorted(set(map(int, gt[:, 1]))); col = {v: i for i, v in enumerate(ids)}
    truth = np.zeros((n, len(ids), 2)); occl = np.ones((n, len(ids))); present = np.zeros((n, len(ids)), bool)
    for f, i, x, y, w, h, v in gt:
        f, k = int(f) - 1, col[int(i)]
        truth[f, k] = [(x + w / 2) * s, (y + h / 2) * s]; occl[f, k] = 1 - v; present[f, k] = True
    mog, shadow_det, hogp, hyb = create_mog2(detect_shadows=False), ShadowFreeMog2(), HogPeople(), HybridDetector(rules=True)
    trackers = {c: make_tracker(k) for c, (_, k) in COMBOS.items()}
    cur = {c: [] for c in COMBOS}; nbox = {c: 0 for c in COMBOS}; nfalse = {c: 0 for c in COMBOS}
    for fi, p in enumerate(paths):
        im = cv2.imread(str(p)); im = cv2.resize(im, size) if s < 1 else im
        hyb.observe(im)
        base = [tuple(b[:4]) for b in to_bboxes(clean_mask(mog.apply(im)))]
        shadow = shadow_det(im); hb = hogp(im)
        streams = {'base': base, 'hyb': hyb.combine(hb, shadow), 'hyb_r': hyb.combine_rules(hb, shadow)}
        gts = truth[fi][present[fi]]
        for c, (det_kind, kind) in COMBOS.items():
            dets = [(*b, 1.0) for b in streams[det_kind]]
            ts = trackers[c].update(dets) if isinstance(trackers[c], Tracker) else trackers[c].update(dets, im)
            shown = [t for t in ts if t.missed == 0]
            cur[c].append({t.id: np.array(t.center) for t in shown})
            for t in shown:
                nbox[c] += 1
                if len(gts) == 0 or np.min(np.linalg.norm(gts - np.array(t.center), axis=1)) > 50:
                    nfalse[c] += 1
    events = [e for e in load_events(name) if e['end'] <= n]
    out = {'sequence': name, 'tuning': name in TUNING, 'camera': 'moving' if hyb.moving else 'static',
           'mean_people_per_frame': round(float(present.sum(1).mean()), 1), 'frames': n, 'results': {}, 'events': {}}
    for c in COMBOS:
        rec = []
        m = score_tracks(truth, occl, cur[c], record=rec)
        out['results'][c] = dict(missed_pct=round(m['failure_rate_pct'], 1), id_switch=m['id_switch'],
                                 tracking_failure=m['tracking_failure'], eligible=m['eligible_object_frames'],
                                 missed=m['missed_object_frames'], shown_per_frame=round(nbox[c] / n, 2),
                                 false_box_pct=round(100 * nfalse[c] / nbox[c], 1) if nbox[c] else 0.0,
                                 n_box=nbox[c], n_false=nfalse[c])
        if events:
            out['events'][c] = {e['event_id']: dict(condition=e['condition'], **score_event(e, rec, occl, col)) for e in events}
    print(name, json.dumps({c: (r['missed_pct'], r['false_box_pct'], r['id_switch']) for c, r in out['results'].items()}), flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--only', default='')
    ap.add_argument('--maxf', type=int, default=600)
    ap.add_argument('--out', default='reports/rules/results.json')
    ap.add_argument('--combos', default='', help='예: AH,CH,C3H (기본 = 규칙 실험 8개)')
    a = ap.parse_args()
    allc = {**COMBOS, **HUNG_COMBOS}
    combos = {c: allc[c] for c in a.combos.split(',')} if a.combos else COMBOS
    eb.MAXF = a.maxf
    vids = [v for v in ei.VIDEOS if not a.only or v[1] in a.only.split(',')]
    with ProcessPoolExecutor(4) as ex:
        res = list(ex.map(run, [(*v, combos) for v in vids]))
    p = ROOT / a.out; p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(dict(maxf=a.maxf, combos=combos, names=NAMES, videos=res), indent=1, ensure_ascii=False))


if __name__ == '__main__':
    main()
