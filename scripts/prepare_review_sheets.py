"""MOT17 시퀀스에서 10/10/5/5 사건 구간을 자동 선택하고 검토 이미지·자동 집계를 만든다.

prepare_manual_review.py(MOT17-04 전용)를 시퀀스 무관하게 일반화한 것이다.
- 선택은 GT(정답)만 보고 한다: single=반경 120px(원본 해상도) 안에 다른 사람이 없고 이동, cross=두 사람 박스가 12~42% 겹침,
  pause=16프레임 동안 중심 이동 10px 이하(직전 40프레임에 이동했으면 stop_after_motion=True),
  light=같은 영상에 디지털 밝기(gain) 변화를 적용(실제 조명 변화 아님).
- 판정(ID Switch·추적 실패)은 원문 규칙으로 자동 집계하며 status=auto_counted_pending_learner_review.
  사람이 이미지를 보고 확인하기 전에는 검토 완료로 표기하지 않는다.
출력: reports/manual-review-<seq>/<event>.jpg · events.json · README.md
"""
import argparse, json, sys
from pathlib import Path

import cv2
import numpy as np

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R))
from src.bgsubtract import create_mog2  # noqa: E402
from src.detector import clean_mask, to_bboxes  # noqa: E402
from src.tracker import Tracker  # noqa: E402

SW_HOLD, FAIL_RUN, VIS_MIN, LEN = 5, 10, 0.5, 16
GAINS = {100: .6, 200: 1.3, 300: .65, 400: 1.25, 500: .7}


def centre(z):
    return z[2:4] + z[4:6] / 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sequence', required=True)
    a = ap.parse_args()
    D = R / f'data/mot17-{a.sequence}'
    out = R / f'reports/manual-review-{a.sequence}'
    out.mkdir(parents=True, exist_ok=True)
    N = min(600, len(list((D / 'img1').glob('*.jpg'))))
    g = np.loadtxt(D / 'gt/gt.txt', delimiter=',')
    g = g[(g[:, 0] <= N) & (g[:, 6] == 1) & (g[:, 7] == 1)]
    by = {f: g[g[:, 0] == f] for f in range(1, N + 1)}

    def track_of(i, f0, f1):
        return g[(g[:, 1] == i) & (g[:, 0] >= f0) & (g[:, 0] <= f1)]

    def full(i, f):
        return len(track_of(i, f, f + LEN - 1)) == LEN

    events = []
    # single: isolated walker
    seen = set()
    for f in range(40, N - LEN - 40, 10):
        for row in by[f][by[f][:, 8] > .75]:
            i = int(row[1])
            if i in seen or not full(i, f):
                continue
            if any(np.linalg.norm(centre(z) - centre(row)) < 120 for z in by[f] if int(z[1]) != i):
                continue
            t = track_of(i, f, f + LEN - 1)
            if min(t[:, 8]) < .6 or np.linalg.norm(centre(t[-1]) - centre(t[0])) < 8:
                continue
            seen.add(i)
            events.append(dict(event_id=f'single-{len(seen):02}', condition='single', ids=[i], start=f,
                               end=f + LEN - 1, source='original'))
            if len(seen) == 10:
                break
        if len(seen) == 10:
            break
    # cross: two people partly overlapping
    pairs, n_cross = set(), 0
    for f in range(40, N - LEN - 40, 15):
        a_ = by[f][by[f][:, 8] > .5]
        done = False
        for n, r1 in enumerate(a_):
            for r2 in a_[n + 1:]:
                pair = tuple(sorted((int(r1[1]), int(r2[1]))))
                if pair in pairs:
                    continue
                ix = max(0, min(r1[2] + r1[4], r2[2] + r2[4]) - max(r1[2], r2[2]))
                iy = max(0, min(r1[3] + r1[5], r2[3] + r2[5]) - max(r1[3], r2[3]))
                ov = ix * iy / min(r1[4] * r1[5], r2[4] * r2[5])
                if .12 < ov < .42 and all(full(i, f) for i in pair):
                    pairs.add(pair)
                    n_cross += 1
                    events.append(dict(event_id=f'cross-{n_cross:02}', condition='cross', ids=list(pair),
                                       start=f, end=f + LEN - 1, source='original', proposal_overlap=round(float(ov), 3)))
                    done = True
                    break
            if done:
                break
        if n_cross == 10:
            break
    # pause: (nearly) stationary window, prefer stop after motion
    cands = []
    for i in sorted(set(map(int, g[:, 1]))):
        for f in range(41, N - LEN - 40, 10):
            if not full(i, f):
                continue
            t = track_of(i, f, f + LEN - 1)
            if min(t[:, 8]) < .5:
                continue
            still = max(np.linalg.norm(centre(z) - centre(t[0])) for z in t)
            if still > 10:
                continue
            prev = track_of(i, f - 40, f - 1)
            moved = len(prev) > 30 and np.linalg.norm(centre(prev[0]) - centre(t[0])) > 40
            cands.append((not moved, -float(t[0, 4] * t[0, 5]), i, f, moved))
    used = set()
    for _, _, i, f, moved in sorted(cands):
        if i in used:
            continue
        used.add(i)
        events.append(dict(event_id=f'pause-{len(used):02}', condition='pause', ids=[i], start=f,
                           end=f + LEN - 1, source='original', stop_after_motion=bool(moved)))
        if len(used) == 5:
            break
    # light: digital gain stress (not a physical lamp change)
    n_light = 0
    for at, gain in GAINS.items():
        if at - 5 + LEN > N:
            continue
        row = next((z for z in by[at][by[at][:, 8] > .9] if full(int(z[1]), at - 5)), None)
        if row is None:
            continue
        n_light += 1
        events.append(dict(event_id=f'light-{n_light:02}', condition='light', ids=[int(row[1])], start=at - 5,
                           end=at + LEN - 6, source='gain-stress', gain_change_frame=at, gain=gain))

    # run the unchanged pipeline over the whole stream, original and gain-stressed
    traces = {}
    for mode in ('original', 'gain-stress'):
        sub, tracker, trace, gain = create_mog2(detect_shadows=False), Tracker(), {}, 1.
        for f in range(1, N + 1):
            im = cv2.resize(cv2.imread(str(D / f'img1/{f:06}.jpg')), (960, 540))
            if mode != 'original':
                gain = GAINS.get(f, gain)
                im = np.clip(im.astype(float) * gain, 0, 255).astype('uint8')
            ts = tracker.update(to_bboxes(clean_mask(sub.apply(im), kernel=5)))
            cur = {t.id: t for t in ts if t.missed == 0}
            cand = sorted((float(np.linalg.norm(np.array(t.center) - centre(z) / 2)), int(z[1]), i)
                          for z in by[f] if z[8] > VIS_MIN for i, t in cur.items())
            assign, usedt = {}, set()
            for dist, truth, i in cand:
                if dist <= 50 and truth not in assign and i not in usedt:
                    assign[truth] = i
                    usedt.add(i)
            trace[f] = dict(assign=assign, boxes={i: list(map(float, t.bbox)) for i, t in cur.items()})
        traces[mode] = trace

    def gain_at(f):
        v = 1.
        for at, gv in GAINS.items():
            if at <= f:
                v = gv
        return v

    totals = {}
    for e in events:
        fs = list(range(e['start'], e['end'] + 1))
        ctx = sorted({max(1, e['start'] - 20), min(N, e['end'] + 20)})
        tr = traces[e['source']]
        # automatic counting with the original rules
        sw = fail = eligible = missed = 0
        for i in e['ids']:
            last = pend_id = None
            pend = run = 0
            for f in fs:
                z = next(z for z in by[f] if int(z[1]) == i)
                if z[8] <= VIS_MIN:
                    run, pend, pend_id = 0, 0, None
                    continue
                eligible += 1
                j = tr[f]['assign'].get(i)
                if j is None:
                    missed += 1
                    run += 1
                    if run == FAIL_RUN:
                        fail += 1
                    pend, pend_id = 0, None
                    continue
                run = 0
                if last is None:
                    last = j
                elif j != last:
                    pend = pend + 1 if pend_id == j else 1
                    pend_id = j
                    if pend >= SW_HOLD:
                        sw += 1
                        last, pend = j, 0
                else:
                    pend, pend_id = 0, None
        e.update(auto_id_switch=sw, auto_tracking_failure=fail, eligible_object_frames=eligible,
                 missed_object_frames=missed, status='auto_counted_pending_learner_review')
        t = totals.setdefault(e['condition'], dict(events=0, id_switch=0, tracking_failure=0, eligible=0, missed=0))
        t['events'] += 1; t['id_switch'] += sw; t['tracking_failure'] += fail
        t['eligible'] += eligible; t['missed'] += missed
        # contact sheet
        rows = g[np.isin(g[:, 1], e['ids']) & (g[:, 0] >= min(ctx)) & (g[:, 0] <= max(ctx))]
        x = int(max(0, rows[:, 2].min() / 2 - 25)); y = int(max(0, rows[:, 3].min() / 2 - 25))
        x2 = int(min(960, np.max((rows[:, 2] + rows[:, 4]) / 2) + 25)); y2 = int(min(540, np.max((rows[:, 3] + rows[:, 5]) / 2) + 25))
        W, H = 260, 240
        tiles = []
        for f in [ctx[0]] + fs + [ctx[-1]]:
            im = cv2.resize(cv2.imread(str(D / f'img1/{f:06}.jpg')), (960, 540))
            if e['source'] == 'gain-stress':
                im = np.clip(im.astype(float) * gain_at(f), 0, 255).astype('uint8')
            desc = []
            for i in e['ids']:
                z = next((z for z in by[f] if int(z[1]) == i), None)
                if z is None:
                    desc.append(f'G{i}: absent')
                    continue
                bb = (z[2:4] / 2).astype(int); wh = (z[4:6] / 2).astype(int)
                cv2.rectangle(im, tuple(bb), tuple(bb + wh), (0, 0, 255), 2)
                j = tr[f]['assign'].get(i)
                desc.append(f'G{i}:T{j if j else "MISS"} v{z[8]:.2f}')
                if j:
                    b = list(map(int, tr[f]['boxes'][j]))
                    cv2.rectangle(im, (b[0], b[1]), (b[2], b[3]), (255, 200, 0), 2)
            tile = np.zeros((H, W, 3), np.uint8)
            crop = im[y:y2, x:x2]
            s = min(W / crop.shape[1], (H - 48) / crop.shape[0])
            crop = cv2.resize(crop, None, fx=s, fy=s)
            tile[48:48 + crop.shape[0], :crop.shape[1]] = crop
            label = 'COUNT' if f in fs else 'CONTEXT'
            for n, txt in enumerate([f"{e['event_id']} f{f} {label}"] + desc):
                cv2.putText(tile, txt, (4, 13 + n * 14), cv2.FONT_HERSHEY_SIMPLEX, .38, (255, 255, 255), 1)
            tiles.append(tile)
        while len(tiles) % 6:
            tiles.append(np.zeros_like(tiles[0]))
        sheet = np.vstack([np.hstack(tiles[k:k + 6]) for k in range(0, len(tiles), 6)])
        cv2.imwrite(str(out / f"{e['event_id']}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
        e['review_image'] = f"reports/manual-review-{a.sequence}/{e['event_id']}.jpg"

    for t in totals.values():
        t['missed_pct'] = round(100 * t['missed'] / t['eligible'], 2) if t['eligible'] else 0.0
    result = dict(source_sequence=f'MOT17-{a.sequence}-FRCNN', frames=[1, N], fps=30,
                  duration_seconds=round(N / 30, 2), rules=dict(id_switch_hold=SW_HOLD, failure_run=FAIL_RUN,
                  visibility_excluded_at_or_below=VIS_MIN), gain_schedule=GAINS,
                  reviewer='automatic count only — pending learner visual review',
                  totals=totals, events=events)
    (out / 'events.json').write_text(json.dumps(result, indent=1, ensure_ascii=False))
    print(json.dumps(dict(sequence=result['source_sequence'], totals=totals,
                          n=len(events), pause_after_motion=sum(e.get('stop_after_motion', False) for e in events)),
                     ensure_ascii=False))


if __name__ == '__main__':
    main()
