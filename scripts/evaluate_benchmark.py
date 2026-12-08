"""여러 공개 추적 데이터셋(MOT15·MOT17·MOT20)에서 같은 파이프라인을 같은 규칙으로 자동 측정한다.

- 프레임: MOT15/MOT20 은 Hugging Face `trackbench/<ds>` 의 tar 에서 HTTP Range 로 앞 최대 600장만 받는다.
  MOT17 은 scripts/fetch_mot17.py 로 받은 data/mot17-XX 를 쓴다.
- 해상도: 가로 960 을 넘으면 960 으로 줄인다(MOT17 측정과 같은 조건). 거리 임계 50px·최소 면적 비율은 그대로.
- 정답: 보행자(무시 표시 제외). 가시도(visibility) ≤0.5 는 제외. MOT15 에는 가시도가 없어 모두 보이는 것으로 본다.
- 카메라 움직임: 연속 프레임의 위상 상관(phase correlation) 이동량 중앙값으로 실측한다(사전 지식으로 라벨링하지 않음).
- 지표: src.evaluate._measure (ID Switch 5프레임 유지 · 추적 실패 10프레임 연속 · 놓친 프레임 비율).
  프레임 수 기준 규칙이라 FPS 가 낮은 영상(7~14fps)에서는 같은 '10프레임'이 더 긴 시간이다.
"""
import argparse, hashlib, io, json, sys, time, urllib.request
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.evaluate import _measure  # noqa: E402
from src.bgsubtract import create_mog2  # noqa: E402
from src.detector import clean_mask, to_bboxes  # noqa: E402

REVS = {'mot15': '3ab8a61a4fb09d7632e80d9301aa005dac7f3dd5', 'mot20': '49a247949cb9b9084d7011222b50ea5fd63da94f'}
MAXF = 600


def get(url, rng=None):
    req = urllib.request.Request(url, headers={'Range': f'bytes={rng[0]}-{rng[1]}'} if rng else {})
    for k in range(5):
        try:
            with urllib.request.urlopen(req, timeout=90) as r:
                return r.read()
        except Exception:
            if k == 4:
                raise
            time.sleep(1 + k)


def load_trackbench(ds, seq):
    import pandas as pd
    base = f'https://huggingface.co/datasets/trackbench/{ds}/resolve/{REVS[ds]}/'
    meta = ROOT / f'data/trackbench/{ds}'
    for f in ('sequences.parquet', 'annotations/boxes.parquet', 'frames/index_full.parquet'):
        p = meta / f
        if not p.exists():
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(get(base + f))
    info = pd.read_parquet(meta / 'sequences.parquet').set_index('sequence').loc[seq]
    n = int(min(MAXF, info.num_frames))
    idx = pd.read_parquet(meta / 'frames/index_full.parquet')
    idx = idx[(idx.sequence == seq) & (idx.frame < n)].sort_values('frame')
    cache = ROOT / f'data/trackbench/{ds}/{seq}'
    cache.mkdir(parents=True, exist_ok=True)
    from concurrent.futures import ThreadPoolExecutor

    def fetch(row):
        p = cache / f'{row.frame + 1:06}.jpg'
        if not p.exists() or p.stat().st_size != row.size:
            p.write_bytes(get(base + row.shard, (row.offset, row.offset + row.size - 1)))
        return p
    with ThreadPoolExecutor(8) as ex:
        paths = list(ex.map(fetch, idx.itertuples()))
    b = pd.read_parquet(meta / 'annotations/boxes.parquet')
    b = b[(b.sequence == seq) & (b.frame < n) & (~b.ignore) & (b.category == 'person')]
    gt = np.array([[r.frame + 1, r.track_id, r.x, r.y, r.w, r.h,
                    1.0 if np.isnan(r.visibility) else r.visibility] for r in b.itertuples()], float)
    src = dict(dataset=ds.upper(), mirror=f'https://huggingface.co/datasets/trackbench/{ds}', revision=REVS[ds],
               official=f'https://motchallenge.net/data/{ds.upper()}/', license='CC BY-NC-SA 3.0',
               visibility_available=not b.visibility.isna().all())
    return paths, gt, float(info.fps), (int(info.width), int(info.height)), src


def load_mot17(seq):
    r = ROOT / f'data/mot17-{seq}'
    n = min(MAXF, len(list((r / 'img1').glob('*.jpg'))))
    g = np.loadtxt(r / 'gt/gt.txt', delimiter=',')
    g = g[(g[:, 0] <= n) & (g[:, 6] == 1) & (g[:, 7] == 1)]
    gt = g[:, [0, 1, 2, 3, 4, 5, 8]]
    im = cv2.imread(str(r / 'img1/000001.jpg'))
    src = dict(dataset='MOT17', mirror='https://huggingface.co/datasets/Morrison1025/MOT17',
               revision='18fea9c0394dafc611032c5d419ff50b2b28af3f', official='https://motchallenge.net/data/MOT17/',
               license='CC BY-NC-SA 3.0', visibility_available=True)
    return [r / f'img1/{i:06}.jpg' for i in range(1, n + 1)], gt, 30.0, (im.shape[1], im.shape[0]), src


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', required=True, choices=['mot15', 'mot17', 'mot20'])
    ap.add_argument('--sequence', required=True)
    a = ap.parse_args()
    if a.dataset == 'mot17':
        paths, gt, fps, (W, H), src = load_mot17(a.sequence)
        name = f'MOT17-{a.sequence}'
    else:
        paths, gt, fps, (W, H), src = load_trackbench(a.dataset, a.sequence)
        name = a.sequence
    n = len(paths)
    s = min(1.0, 960 / W)
    size = (round(W * s), round(H * s))
    ids = sorted(set(map(int, gt[:, 1])))
    col = {v: i for i, v in enumerate(ids)}
    truth = np.zeros((n, len(ids), 2))
    occl = np.ones((n, len(ids)))
    present = np.zeros((n, len(ids)), bool)
    for f, i, x, y, w, h, v in gt:
        f, k = int(f) - 1, col[int(i)]
        truth[f, k] = [(x + w / 2) * s, (y + h / 2) * s]
        occl[f, k] = 1 - v
        present[f, k] = True
    sub = create_mog2(detect_shadows=False)
    det, hashes, shifts, prev = [], [], [], None
    t0 = time.perf_counter()
    for p in paths:
        raw = Path(p).read_bytes()
        hashes.append(hashlib.sha256(raw).hexdigest())
        im = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        im = cv2.resize(im, size) if s < 1 else im
        gray = np.float32(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY))
        if prev is not None:
            (dx, dy), _ = cv2.phaseCorrelate(prev, gray)
            shifts.append(float(np.hypot(dx, dy)))
        prev = gray
        det.append([tuple(b[:4]) for b in to_bboxes(clean_mask(sub.apply(im)))])
    elapsed = time.perf_counter() - t0
    m = _measure(None, truth, occl, det, 'greedy')
    # 오검출: 정답 중심(가려진 사람 포함) 50px 안에 아무도 없는 검출 박스
    n_det = false_det = 0
    for f, boxes in enumerate(det):
        gts = truth[f][present[f]]
        for x1, y1, x2, y2 in boxes:
            n_det += 1
            c = np.array([(x1 + x2) / 2, (y1 + y2) / 2])
            if len(gts) == 0 or np.min(np.linalg.norm(gts - c, axis=1)) > 50:
                false_det += 1
    m['occlusion_excluded'] -= int((~present).sum())
    motion = float(np.median(shifts)) if shifts else 0.0
    res = dict(sequence=name, **src, frames=[1, n], fps=fps, duration_seconds=round(n / fps, 2),
               original_resolution=[W, H], evaluation_resolution=list(size),
               camera_motion_median_px_per_frame=round(motion, 3),
               camera='moving' if motion > 0.5 else 'static',
               people=len(ids), mean_people_per_frame=round(float(present.sum(1).mean()), 1),
               metrics=m, detections_per_frame=round(n_det / n, 2),
               false_detection_pct=round(100 * false_det / n_det, 1) if n_det else 0.0,
               ms_per_frame=round(1000 * elapsed / n, 2),
               frame_sha256_of_concat=hashlib.sha256(''.join(hashes).encode()).hexdigest(),
               note='Automated diagnostic with the unchanged A3-2 pipeline; frame-count rules (5/10 frames) span longer time at low fps.')
    out = ROOT / 'reports/benchmarks'
    out.mkdir(parents=True, exist_ok=True)
    (out / f'{name}.json').write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ('sequence', 'camera', 'camera_motion_median_px_per_frame', 'fps', 'frames',
                                           'mean_people_per_frame')} | {'missed_pct': round(m['failure_rate_pct'], 1), 'det_per_frame': res['detections_per_frame'], 'false_det_pct': res['false_detection_pct'],
                                           'id_switch': m['id_switch'], 'failures': m['tracking_failure']}))


if __name__ == '__main__':
    main()
