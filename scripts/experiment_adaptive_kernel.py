"""모폴로지 커널을 크기에 맞추면 나아지는가 — 두 가지 실험.

A. 영상 크기(해상도): 같은 영상을 640×360 · 960×540 · 1920×1080 으로 처리한다.
   고정 커널(3×3 열기 + 11×25 닫기, 960×540 기준으로 고름)과
   해상도에 비례한 커널(960×540 기준 크기 × 화면 높이/540)을 비교한다.
B. 물체 크기(960×540): 화면 전체에 같은 커널 대신 덩어리 크기에 맞춘 커널로 닫는다.
   - blob   : 3×3 열기 후 덩어리마다, 그 덩어리 키 h 에 비례한 커널(가로 0.12h · 세로 0.3h)로
              그 주변 영역을 닫는다. 큰 덩어리(몸통)는 큰 커널로 근처 조각(머리·발)까지 붙인다.
   - rows   : 원근. 지난 프레임 박스들로 '발 위치 y → 박스 키' 직선을 배우고,
              화면을 가로 띠 6개로 나눠 띠마다 예상 키에 비례한 커널로 닫는다.

쪼개짐 지표는 scripts/experiment_fragmentation.py 와 같다. B 는 추적 지표(놓친 비율·엉뚱한 곳 박스·Switch)도 잰다.

    python scripts/experiment_adaptive_kernel.py     # → reports/adaptive-kernel.json
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import evaluate as ev  # noqa: E402
from src.bgsubtract import create_mog2  # noqa: E402
from scripts.experiment_fragmentation import score  # noqa: E402

SEQS = ("04", "02", "09")
BASE_H = 540
OPEN, CLOSE = 3, (11, 25)
RATIO_W, RATIO_H = 0.12, 0.30
MIN_AREA = 0.0002


def odd(x):
    x = max(1, int(round(x)))
    return x if x % 2 else x + 1


def ell(w, h):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (odd(w), odd(h)))


def boxes_of(mask):
    h, w = mask.shape
    cs, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return [(x, y, x + bw, y + bh) for c in cs if cv2.contourArea(c) >= h * w * MIN_AREA
            for x, y, bw, bh in [cv2.boundingRect(c)]]


def fg(sub, im):
    return np.where(sub.apply(im) == 255, 255, 0).astype(np.uint8)


def fixed(m, s=1.0):
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((odd(OPEN * s),) * 2, np.uint8))
    return cv2.morphologyEx(m, cv2.MORPH_CLOSE, ell(CLOSE[0] * s, CLOSE[1] * s))


def blob_adaptive(m, min_h=8, max_k=61):
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    out = m.copy()
    H, W = m.shape
    n, _, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    for i in range(1, n):
        x, y, w, h, area = st[i]
        if h < min_h or area < 20:
            continue
        kw, kh = min(max_k, RATIO_W * h), min(max_k, RATIO_H * h)
        px, py = int(kw) + 2, int(kh) + 2
        x0, y0, x1, y1 = max(0, x - px), max(0, y - py), min(W, x + w + px), min(H, y + h + py)
        roi = cv2.morphologyEx(m[y0:y1, x0:x1], cv2.MORPH_CLOSE, ell(kw, kh))
        out[y0:y1, x0:x1] |= roi
    return out


class RowAdaptive:
    """발 위치 y → 박스 키 직선(최근 박스들, 가로 띠별 중앙값으로 강건하게)."""
    def __init__(self, bands=6, keep=3000):
        self.samples, self.keep, self.bands, self.coef = [], keep, bands, None

    def __call__(self, m):
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        if self.coef is None:
            out = cv2.morphologyEx(m, cv2.MORPH_CLOSE, ell(*CLOSE))
        else:
            H = m.shape[0]
            out = np.zeros_like(m)
            edges = np.linspace(0, H, self.bands + 1).astype(int)
            for a, b in zip(edges[:-1], edges[1:]):
                foot = (a + b) / 2
                h = float(np.clip(self.coef[0] * foot + self.coef[1], 20, 300))
                # 띠보다 넉넉히 잘라 닫고 띠 부분만 쓴다(경계 효과 방지)
                pad = int(RATIO_H * h) + 2
                lo, hi = max(0, a - pad), min(H, b + pad)
                out[a:b] = cv2.morphologyEx(m[lo:hi], cv2.MORPH_CLOSE, ell(RATIO_W * h, RATIO_H * h))[a - lo:b - lo]
        bx = boxes_of(out)
        self.samples += [(b[3], b[3] - b[1]) for b in bx]
        self.samples = self.samples[-self.keep:]
        if len(self.samples) >= 300:
            s = np.array(self.samples, float)
            q = np.linspace(s[:, 0].min(), s[:, 0].max(), 9)
            pts = [(c, np.median(s[(s[:, 0] >= lo) & (s[:, 0] < hi), 1]))
                   for lo, hi, c in zip(q[:-1], q[1:], (q[:-1] + q[1:]) / 2)
                   if ((s[:, 0] >= lo) & (s[:, 0] < hi)).sum() >= 10]
            if len(pts) >= 3:
                p = np.array(pts)
                self.coef = np.polyfit(p[:, 0], p[:, 1], 1)
        return out


def gt_scaled(seq, sc):
    d = ev._seq_dir(seq)
    g = np.loadtxt(d / "gt" / "gt.txt", delimiter=",")
    g = g[(g[:, 0] <= ev.MAX_FRAMES) & (g[:, 6] == 1) & (g[:, 7] == 1)]
    out = {}
    for f, _, x, y, w, h, *_r, vis in g[:, :9]:
        out.setdefault(int(f) - 1, []).append((x * sc, y * sc, (x + w) * sc, (y + h) * sc, vis))
    return out


def frames_at(seq, size):
    d = ev._seq_dir(seq)
    for f in range(1, ev.MAX_FRAMES + 1):
        p = d / "img1" / f"{f:06}.jpg"
        if not p.exists():
            break
        yield cv2.resize(cv2.imread(str(p)), size)


def exp_resolution():
    res = {}
    for W, H in ((640, 360), (960, 540), (1920, 1080)):
        s = H / BASE_H
        per = {"fixed": {}, "scaled": {}}
        for seq in SEQS:
            sub = create_mog2()
            fx, scd = [], []
            for im in frames_at(seq, (W, H)):
                m = fg(sub, im)
                fx.append(boxes_of(fixed(m)))
                scd.append(boxes_of(fixed(m, s)))
            gt = gt_scaled(seq, W / 1920)
            per["fixed"][seq] = score(fx, gt)
            per["scaled"][seq] = score(scd, gt)
        for k in per:
            mean = {m: round(float(np.mean([per[k][q][m] for q in SEQS])), 2) for m in per[k][SEQS[0]]}
            res[f"{W}x{H} {k}"] = {"kernel_close": [odd(CLOSE[0] * (s if k == 'scaled' else 1)),
                                                     odd(CLOSE[1] * (s if k == 'scaled' else 1))],
                                   "mean_3videos": mean, "per_video": per[k]}
            print(f"{W}x{H} {k}", mean, flush=True)
    return res


def track_metrics(seq, det):
    data = ev.load_truth(seq)
    cur = ev.track(det, "hungarian_manual")
    m = ev.score_tracks(data["truth"], data["occl"], cur)
    return {"missed_pct": round(100 * m["missed_object_frames"] / max(1, m["eligible_object_frames"]), 2),
            "track_false_box_pct": ev.false_box_pct(cur, data), "id_switch": m["id_switch"]}


def exp_object_size():
    res = {}
    for name in ("fixed 11x25 (default)", "blob", "rows"):
        per = {}
        for seq in SEQS:
            sub = create_mog2()
            post = fixed if name.startswith("fixed") else blob_adaptive if name == "blob" else RowAdaptive()
            det = [boxes_of(post(fg(sub, im))) for im in ev.frames(seq)]
            per[seq] = {**score(det, gt_scaled(seq, 0.5)), **track_metrics(seq, det)}
            if name == "rows":
                per[seq]["height_model"] = [round(float(c), 4) for c in post.coef] if post.coef is not None else None
        keys = [k for k in per[SEQS[0]] if k != "height_model"]
        mean = {k: round(float(np.mean([per[q][k] for q in SEQS])), 2) for k in keys}
        mean["id_switch"] = int(sum(per[q]["id_switch"] for q in SEQS))
        res[name] = {"mean_3videos": mean, "per_video": per}
        print(name, mean, flush=True)
    return res


def main():
    out = {"definition": __doc__.strip().splitlines()[2:12], "object_size": exp_object_size(),
           "resolution": exp_resolution()}
    p = ROOT / "reports" / "adaptive-kernel.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(p)


if __name__ == "__main__":
    main()
