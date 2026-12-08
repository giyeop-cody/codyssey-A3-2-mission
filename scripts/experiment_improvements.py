"""개선안 실험: 같은 18개 영상·같은 규칙으로 검출 방식만 바꿔 비교한다 (딥러닝 없음).

방식(--variants):
  base     지금 파이프라인 — MOG2 + 모폴로지 + 윤곽선
  shadow   MOG2 그림자 판정 켜고 그림자(127) 제거 + 사람 모양(세로>가로*0.6) 아닌 작은 조각 제거
  stab     카메라 움직임 보정: 이전 프레임 특징점(LK)으로 전역 어파인 추정 → 이전 프레임을 현재에 맞춰
           정렬한 뒤 차분. 화면 전체 이동이 지워지고 실제로 움직인 것만 남는다.
  hog      HOG+선형 SVM 보행자 검출기(OpenCV 기본, 고전 CV) — 덩어리를 사람 단위로 나눈다.
  hybrid   카메라 움직임을 처음 60프레임(특징점+RANSAC 전역 이동 중앙값 > 1px)으로 실측해 고정이면 hog ∪ (hog 근처가 아닌 shadow 박스), 이동이면 hog 만
트래커: greedy(현재) / kalman.  지표: 놓친 비율, 엉뚱한 곳 박스 비율(50px 안에 정답 없음), ID Switch.
"""
import argparse, importlib.util, json, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.evaluate import _measure  # noqa: E402
from src.bgsubtract import create_mog2  # noqa: E402
from src.detector import clean_mask, to_bboxes  # noqa: E402

spec = importlib.util.spec_from_file_location('eb', ROOT / 'scripts/evaluate_benchmark.py')
eb = importlib.util.module_from_spec(spec); spec.loader.exec_module(eb)

VIDEOS = [('mot15', 'TUD-Campus'), ('mot15', 'KITTI-17'), ('mot15', 'PETS09-S2L1'), ('mot15', 'TUD-Stadtmitte'),
          ('mot17', '09'), ('mot20', 'MOT20-01'), ('mot20', 'MOT20-02'), ('mot20', 'MOT20-03'), ('mot17', '04'),
          ('mot20', 'MOT20-05'), ('mot17', '02'), ('mot15', 'ETH-Sunnyday'), ('mot15', 'KITTI-13'),
          ('mot15', 'ETH-Bahnhof'), ('mot17', '05'), ('mot17', '11'), ('mot17', '13'), ('mot17', '10')]


MOVE_PX = 1.0


def global_shift(prev, gray):
    """특징점 LK 추적 + RANSAC 으로 배경의 전역 이동량(px)을 잰다. 위상상관과 달리 밀집 군중의 움직임에 덜 속는다."""
    pts = cv2.goodFeaturesToTrack(prev, 400, 0.01, 8)
    if pts is None or len(pts) < 10:
        return 0.0
    nxt, st, _ = cv2.calcOpticalFlowPyrLK(prev, gray, pts, None)
    ok = st.ravel() == 1
    if ok.sum() < 10:
        return 0.0
    M, _ = cv2.estimateAffinePartial2D(pts[ok], nxt[ok], method=cv2.RANSAC, ransacReprojThreshold=1.0)
    return 0.0 if M is None else float(np.hypot(M[0, 2], M[1, 2]))


def person_like(boxes, min_ratio=0.6):
    return [b for b in boxes if (b[3] - b[1]) >= min_ratio * (b[2] - b[0])]


def iou_near(a, b, d=30):
    ca = ((a[0] + a[2]) / 2, (a[1] + a[3]) / 2); cb = ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
    return abs(ca[0] - cb[0]) < d and abs(ca[1] - cb[1]) < d


class Stabilized:
    """전역 움직임 보정 후 3프레임 차분."""
    def __init__(self):
        self.prev = None; self.prev2 = None

    def apply(self, gray):
        out = np.zeros_like(gray)
        if self.prev is not None:
            pts = cv2.goodFeaturesToTrack(self.prev, 400, 0.01, 8)
            M = None
            if pts is not None and len(pts) >= 10:
                nxt, st, _ = cv2.calcOpticalFlowPyrLK(self.prev, gray, pts, None)
                ok = st.ravel() == 1
                if ok.sum() >= 10:
                    M, _ = cv2.estimateAffinePartial2D(pts[ok], nxt[ok], method=cv2.RANSAC, ransacReprojThreshold=2.0)
            if M is None:
                M = np.float32([[1, 0, 0], [0, 1, 0]])
            h, w = gray.shape
            warped = cv2.warpAffine(self.prev, M, (w, h))
            valid = cv2.warpAffine(np.full_like(gray, 255), M, (w, h))
            d = cv2.absdiff(cv2.GaussianBlur(gray, (5, 5), 0), cv2.GaussianBlur(warped, (5, 5), 0))
            d[cv2.erode(valid, np.ones((15, 15), np.uint8)) == 0] = 0
            out = (d > 30).astype(np.uint8) * 255
            out = cv2.dilate(out, np.ones((7, 7), np.uint8))
        self.prev = gray
        return out


def run(job):
    (ds, seq), variants = job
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
    hog = cv2.HOGDescriptor(); hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
    mog_a, mog_b = create_mog2(detect_shadows=False), create_mog2(detect_shadows=True)
    stab = Stabilized()
    dets = {v: [] for v in variants}; shifts = []; prev = None; times = {v: 0.0 for v in variants}
    up = 1.0
    for fi, p in enumerate(paths):
        im = cv2.imread(str(p)); im = cv2.resize(im, size) if s < 1 else im
        gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        if prev is not None and fi <= 60:
            shifts.append(global_shift(prev, gray))
        prev = gray
        moving = len(shifts) > 0 and float(np.median(shifts)) > MOVE_PX
        t = time.perf_counter()
        base = [tuple(b[:4]) for b in to_bboxes(clean_mask(mog_a.apply(im)))]
        times['base'] = times.get('base', 0) + time.perf_counter() - t
        t = time.perf_counter()
        m = mog_b.apply(im); m[m == 127] = 0
        shadow = person_like([tuple(b[:4]) for b in to_bboxes(clean_mask(m))])
        t_sh = time.perf_counter() - t
        t = time.perf_counter()
        st = person_like([tuple(b[:4]) for b in to_bboxes(clean_mask(stab.apply(gray)), min_area_frac=0.0004)])
        t_st = time.perf_counter() - t
        need_hog = any(v in ('hog', 'hybrid') for v in variants)
        hb = []
        if need_hog:
            t = time.perf_counter()
            # 사람이 작은 영상도 잡도록 1.5배 확대해 검출(HOG 창 64x128)
            up = 1.5
            big = cv2.resize(im, None, fx=up, fy=up)
            rects, w_ = hog.detectMultiScale(big, winStride=(8, 8), padding=(8, 8), scale=1.06)
            hb = [(x / up, y / up, (x + w) / up, (y + h) / up) for (x, y, w, h), sc in zip(rects, np.ravel(w_)) if sc > 0.3]
            # 겹친 창 정리
            if hb:
                keep = cv2.dnn.NMSBoxes([[b[0], b[1], b[2] - b[0], b[3] - b[1]] for b in hb], [1.0] * len(hb), 0.0, 0.4)
                hb = [hb[i] for i in np.ravel(keep)]
            t_hog = time.perf_counter() - t
        for v in variants:
            if v == 'base': dets[v].append(base)
            elif v == 'shadow': dets[v].append(shadow); times[v] += t_sh
            elif v == 'stab': dets[v].append(st); times[v] += t_st
            elif v == 'hog': dets[v].append(hb); times[v] += t_hog
            elif v == 'hybrid':
                if not moving:
                    extra = [b for b in shadow if not any(iou_near(b, h) for h in hb)]
                    dets[v].append(hb + extra); times[v] += t_sh + t_hog
                else:
                    # 이동 카메라: 배경 차분은 화면 전체가 움직여 믿을 수 없으므로 HOG 만 쓴다
                    dets[v].append(hb); times[v] += t_hog
    out = {'sequence': name, 'camera': 'moving' if float(np.median(shifts)) > MOVE_PX else 'static',
           'camera_shift_median_px_first60': round(float(np.median(shifts)), 2),
           'mean_people_per_frame': round(float(present.sum(1).mean()), 1), 'frames': n, 'results': {}}
    for v in variants:
        nd = fd = 0
        for f, boxes in enumerate(dets[v]):
            gts = truth[f][present[f]]
            for x1, y1, x2, y2 in boxes:
                nd += 1; c = np.array([(x1 + x2) / 2, (y1 + y2) / 2])
                if len(gts) == 0 or np.min(np.linalg.norm(gts - c, axis=1)) > 50: fd += 1
        for match in ('greedy', 'kalman'):
            m = _measure(None, truth, occl, dets[v], match)
            out['results'][f'{v}/{match}'] = dict(missed_pct=round(m['failure_rate_pct'], 1), id_switch=m['id_switch'],
                                                  tracking_failure=m['tracking_failure'],
                                                  eligible=m.get('eligible_object_frames'),
                                                  missed=m.get('missed_object_frames'),
                                                  det_per_frame=round(nd / n, 2),
                                                  false_det_pct=round(100 * fd / nd, 1) if nd else 0.0,
                                                  ms_per_frame=round(1000 * times[v] / n, 1))
    print(name, json.dumps({k: (r['missed_pct'], r['false_det_pct'], r['id_switch']) for k, r in out['results'].items()}), flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--variants', default='base,shadow,stab,hog,hybrid')
    ap.add_argument('--only', default='')
    ap.add_argument('--maxf', type=int, default=600)
    ap.add_argument('--out', default='reports/improvements/results.json')
    a = ap.parse_args()
    eb.MAXF = a.maxf
    vids = [v for v in VIDEOS if not a.only or v[1] in a.only.split(',')]
    variants = a.variants.split(',')
    with ProcessPoolExecutor(4) as ex:
        res = list(ex.map(run, [(v, variants) for v in vids]))
    p = ROOT / a.out; p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(dict(maxf=a.maxf, variants=variants, videos=res), indent=1, ensure_ascii=False))


if __name__ == '__main__':
    main()
