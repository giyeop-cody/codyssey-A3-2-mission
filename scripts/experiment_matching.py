"""짝짓기·인물 구분 규칙 실험 — 같은 18개 영상 · 같은 채점 규칙 (딥러닝 없음).

1단계 `cache`: 영상마다 검출 결과(배경 차분 MOG2 박스, HOG+배경 hybrid 박스)를 한 번만 계산해
               data/detcache/<영상>.pkl 에 저장한다(HOG 가 느려서). experiment_rules.py 와 같은 검출기·같은 순서.
2단계 `eval`:  저장한 검출 위에서 추적기 설정만 바꿔 가며 채점한다(빠름).

규칙·값은 조정용 4개(MOT17-02·04·09, TUD-Stadtmitte)에서만 고르고(`--tuning`), 고른 값으로 18개 전체를 잰다.
결과: reports/matching/results.json · SUMMARY.md (scripts/summarize_matching.py)
"""
import argparse, importlib.util, json, pickle, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.evaluate import score_tracks  # noqa: E402
from src.tracker import Tracker  # noqa: E402

spec = importlib.util.spec_from_file_location('er', ROOT / 'scripts/experiment_rules.py')
er = importlib.util.module_from_spec(spec); spec.loader.exec_module(er)
CACHE = ROOT / 'data/detcache'

# 조정용 4개에서 고른 설정(README 3.9절). 이름 = 검출(A: MOG2, C: HOG+배경) + 추적기
#   G = greedy(원형) · H = Hungarian · K = 칼만+greedy · KH = 칼만+Hungarian
#   +P = 원근 거리 제한(키 비례) · +S = 키 비교 · +O = 가려짐 유지
BASE = dict(max_dist=50, max_age=25)
TRACKERS = {
    'G': dict(match='greedy'),
    'H': dict(match='hungarian_manual'),
    'K': dict(match='kalman'),
    'KH': dict(match='kalman_hungarian'),
}


def make(cfg):
    return Tracker(**{**BASE, **cfg})


def cache_one(job):
    ds, seq = job
    if ds == 'mot17':
        paths, gt, fps, (W, H), _ = er.eb.load_mot17(seq); name = f'MOT17-{seq}'
    else:
        paths, gt, fps, (W, H), _ = er.eb.load_trackbench(ds, seq); name = seq
    out = CACHE / f'{name}.pkl'
    if out.exists():
        return name
    n = len(paths); s = min(1.0, 960 / W); size = (round(W * s), round(H * s))
    ids = sorted(set(map(int, gt[:, 1]))); col = {v: i for i, v in enumerate(ids)}
    truth = np.zeros((n, len(ids), 2)); occl = np.ones((n, len(ids))); present = np.zeros((n, len(ids)), bool)
    for f, i, x, y, w, h, v in gt:
        f, k = int(f) - 1, col[int(i)]
        truth[f, k] = [(x + w / 2) * s, (y + h / 2) * s]; occl[f, k] = 1 - v; present[f, k] = True
    mog = er.create_mog2(detect_shadows=False)
    shadow_det, hogp, hyb = er.ShadowFreeMog2(), er.HogPeople(), er.HybridDetector(rules=True)
    base, hybs = [], []
    for p in paths:
        im = cv2.imread(str(p)); im = cv2.resize(im, size) if s < 1 else im
        hyb.observe(im)
        base.append([tuple(map(float, b[:4])) for b in er.to_bboxes(er.clean_mask(mog.apply(im)))])
        shadow = shadow_det(im); hb = hogp(im)
        hybs.append([tuple(map(float, b)) for b in hyb.combine(hb, shadow)])
        hyb.combine_rules(hb, shadow)   # experiment_rules 와 같은 상태 갱신 순서
    events = [e for e in er.load_events(name) if e['end'] <= n]
    CACHE.mkdir(parents=True, exist_ok=True)
    out.write_bytes(pickle.dumps(dict(
        name=name, tuning=name in er.TUNING, camera='moving' if hyb.moving else 'static',
        mean_people=round(float(present.sum(1).mean()), 1), frames=n, truth=truth, occl=occl, present=present,
        col=col, events=events, dets={'A': base, 'C': hybs})))
    print('cached', name, flush=True)
    return name


def evaluate(name, combos):
    d = pickle.loads((CACHE / f'{name}.pkl').read_bytes())
    truth, occl, present, n = d['truth'], d['occl'], d['present'], d['frames']
    res, evs = {}, {}
    for cname, (det, cfg) in combos.items():
        tr = make(cfg)
        cur, nbox, nfalse = [], 0, 0
        for fi in range(n):
            ts = tr.update([(*b, 1.0) for b in d['dets'][det][fi]])
            shown = [t for t in ts if t.missed == 0]
            cur.append({t.id: np.array(t.center) for t in shown})
            gts = truth[fi][present[fi]]
            for t in shown:
                nbox += 1
                if len(gts) == 0 or np.min(np.linalg.norm(gts - np.array(t.center), axis=1)) > 50:
                    nfalse += 1
        rec = []
        m = score_tracks(truth, occl, cur, record=rec)
        res[cname] = dict(missed_pct=round(m['failure_rate_pct'], 1), id_switch=m['id_switch'],
                          tracking_failure=m['tracking_failure'], eligible=m['eligible_object_frames'],
                          missed=m['missed_object_frames'], n_box=nbox, n_false=nfalse,
                          false_box_pct=round(100 * nfalse / nbox, 1) if nbox else 0.0)
        if d['events']:
            evs[cname] = {e['event_id']: dict(condition=e['condition'], **er.score_event(e, rec, occl, d['col']))
                          for e in d['events']}
    return dict(sequence=name, tuning=d['tuning'], camera=d['camera'], mean_people_per_frame=d['mean_people'],
                frames=n, results=res, events=evs)


def _eval_job(job):
    return evaluate(*job)


def combos_from(spec):
    """'A:G,C:KH' 또는 JSON {"이름": ["C", {...Tracker 인자}]}"""
    if spec.strip().startswith('{'):
        return {k: (v[0], v[1]) for k, v in json.loads(spec).items()}
    out = {}
    for item in spec.split(','):
        det, t = item.split(':')
        out[f'{det}{t}'] = (det, TRACKERS[t])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('step', choices=['cache', 'eval'])
    ap.add_argument('--combos', default='A:G,A:H,A:K,A:KH,C:G,C:H,C:K,C:KH')
    ap.add_argument('--tuning', action='store_true', help='조정용 4개만')
    ap.add_argument('--out', default='')
    a = ap.parse_args()
    if a.step == 'cache':
        with ProcessPoolExecutor(4) as ex:
            list(ex.map(cache_one, er.ei.VIDEOS))
        return
    names = [(f'MOT17-{s}' if ds == 'mot17' else s) for ds, s in er.ei.VIDEOS]
    if a.tuning:
        names = [n for n in names if n in er.TUNING]
    combos = combos_from(a.combos)
    with ProcessPoolExecutor(4) as ex:
        res = list(ex.map(_eval_job, [(n, combos) for n in names]))
    tot = {}
    for r in res:
        for c, v in r['results'].items():
            t = tot.setdefault(c, [0, 0, 0, 0, 0])
            t[0] += v['missed']; t[1] += v['eligible']; t[2] += v['id_switch']; t[3] += v['n_false']; t[4] += v['n_box']
    for c, t in tot.items():
        print(f'{c:28s} missed {100 * t[0] / t[1]:5.1f}%  false {100 * t[3] / max(t[4], 1):5.1f}%  switch {t[2]}')
    if a.out:
        p = ROOT / a.out; p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(dict(combos={k: [v[0], v[1]] for k, v in combos.items()}, videos=res),
                                indent=1, ensure_ascii=False))


if __name__ == '__main__':
    main()
