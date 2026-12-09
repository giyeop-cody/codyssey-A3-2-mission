"""한 사람에게 박스가 여러 개 생기는 문제(쪼개짐) 측정.

실제 영상 MOT17-02·04·09 앞 600프레임(960×540)에서, 배경 차분 설정과 마스크 후처리를 바꿔 가며
정답 사람 박스와 검출 박스를 비교한다.

  사람당 박스   : 박스 중심이 정답 사람 박스 안에 있으면 그 사람의 박스로 센다. 1개 이상 잡힌 사람의 평균.
  쪼개진 사람   : 박스가 2개 이상 붙은 사람의 비율.
  잡힌 사람     : 박스가 1개 이상 붙은 사람의 비율 (가시도 > 0.5 인 사람만).
  합쳐진 박스   : 정답 사람 중심을 2개 이상 품은 박스의 비율 (여러 사람이 한 덩어리).
  엉뚱한 박스   : 중심이 어떤 정답 사람 박스(가림 포함)에도 들지 않는 박스의 비율.

    python scripts/experiment_fragmentation.py      # → reports/fragmentation.json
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

SEQS = ("04", "02", "09")
SUBTRACTORS = {
    "mog2_500_16": dict(history=500, var=16),       # 앱 기본
    "mog2_500_40": dict(history=500, var=40),
    "mog2_2000_16": dict(history=2000, var=16),
    "mog2_500_16_shadow": dict(history=500, var=16, shadows=True),  # 그림자(127) 제거
}


def gt_boxes(seq):
    d = ev._seq_dir(seq)
    g = np.loadtxt(d / "gt" / "gt.txt", delimiter=",")
    g = g[(g[:, 0] <= ev.MAX_FRAMES) & (g[:, 6] == 1) & (g[:, 7] == 1)]
    out = {}
    for f, _, x, y, w, h, *_rest, vis in g[:, :9]:
        out.setdefault(int(f) - 1, []).append((x / 2, y / 2, (x + w) / 2, (y + h) / 2, vis))
    return out


def raw_masks(seq, history, var, shadows=False):
    sub = create_mog2(history=history, var_threshold=var, detect_shadows=shadows)
    return [np.where(sub.apply(im) == 255, 255, 0).astype(np.uint8) for im in ev.frames(seq)]


def ell(w, h):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (w, h))


def post_base(m):  # 앱 기본: 5×5 열기 → 5×5 닫기
    k = np.ones((5, 5), np.uint8)
    return cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_OPEN, k), cv2.MORPH_CLOSE, k)


def post_close(w, h):
    def f(m):
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        return cv2.morphologyEx(m, cv2.MORPH_CLOSE, ell(w, h))
    return f


def post_median_close(w, h):
    def f(m):
        m = cv2.medianBlur(m, 5)
        return cv2.morphologyEx(m, cv2.MORPH_CLOSE, ell(w, h))
    return f


def boxes_of(mask, min_area_frac=0.0002):
    h, w = mask.shape
    cs, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return [(x, y, x + bw, y + bh) for c in cs if cv2.contourArea(c) >= h * w * min_area_frac
            for x, y, bw, bh in [cv2.boundingRect(c)]]


def merge_near(boxes, gx=0.2, gy=0.5):
    """가까운 박스 합치기: 박스를 가로 gx·세로 gy(박스 크기 비율)만큼 넓혀 겹치면 하나로."""
    boxes = [list(b) for b in boxes]
    changed = True
    while changed:
        changed = False
        out = []
        while boxes:
            a = boxes.pop()
            i = 0
            while i < len(boxes):
                b = boxes[i]
                ax, ay = (a[2] - a[0]) * gx, (a[3] - a[1]) * gy
                bx, by = (b[2] - b[0]) * gx, (b[3] - b[1]) * gy
                if (a[0] - ax <= b[2] + bx and b[0] - bx <= a[2] + ax and
                        a[1] - ay <= b[3] + by and b[1] - by <= a[3] + ay):
                    a = [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]
                    boxes.pop(i)
                    changed = True
                else:
                    i += 1
            out.append(a)
        boxes = out
    return [tuple(b) for b in boxes]


def drop_contained(boxes, frac=0.8):
    """다른 박스 안에 넓이의 frac 이상이 들어간 작은 박스를 지운다."""
    keep = []
    for i, a in enumerate(boxes):
        area = (a[2] - a[0]) * (a[3] - a[1])
        inside = False
        for j, b in enumerate(boxes):
            if i == j or (b[2] - b[0]) * (b[3] - b[1]) <= area:
                continue
            iw = min(a[2], b[2]) - max(a[0], b[0])
            ih = min(a[3], b[3]) - max(a[1], b[1])
            if iw > 0 and ih > 0 and iw * ih >= frac * area:
                inside = True
                break
        if not inside:
            keep.append(a)
    return keep


def score(det_seq, gts):
    persons = frag = hit = 0
    per_person = []
    n_box = merged = false = 0
    for f, dets in enumerate(det_seq):
        g = gts.get(f, [])
        cen = [((b[0] + b[2]) / 2, (b[1] + b[3]) / 2) for b in dets]
        for x1, y1, x2, y2, vis in g:
            if vis <= 0.5:
                continue
            n = sum(x1 <= cx <= x2 and y1 <= cy <= y2 for cx, cy in cen)
            persons += 1
            if n:
                hit += 1
                per_person.append(n)
                frag += n >= 2
        gc = [((x1 + x2) / 2, (y1 + y2) / 2) for x1, y1, x2, y2, _ in g]
        for b, (cx, cy) in zip(dets, cen):
            n_box += 1
            if sum(b[0] <= px <= b[2] and b[1] <= py <= b[3] for px, py in gc) >= 2:
                merged += 1
            if not any(x1 <= cx <= x2 and y1 <= cy <= y2 for x1, y1, x2, y2, _ in g):
                false += 1
    return {
        "boxes_per_frame": round(n_box / len(det_seq), 2),
        "boxes_per_detected_person": round(float(np.mean(per_person)), 3) if per_person else 0,
        "split_person_pct": round(100 * frag / max(1, hit), 2),
        "detected_person_pct": round(100 * hit / max(1, persons), 2),
        "merged_box_pct": round(100 * merged / max(1, n_box), 2),
        "false_box_pct": round(100 * false / max(1, n_box), 2),
    }


POSTS = {
    "base_open5_close5": lambda m: boxes_of(post_base(m)),
    "base + merge_near": lambda m: merge_near(boxes_of(post_base(m))),
    "close_ellipse_9x15": lambda m: boxes_of(post_close(9, 15)(m)),
    "close_ellipse_11x25": lambda m: boxes_of(post_close(11, 25)(m)),
    "median5 + close_11x25": lambda m: boxes_of(post_median_close(11, 25)(m)),
    "median5 + close_11x25 + merge_near": lambda m: merge_near(boxes_of(post_median_close(11, 25)(m))),
    "base, min_area x5": lambda m: boxes_of(post_base(m), 0.001),
    "base + drop_contained": lambda m: drop_contained(boxes_of(post_base(m))),
    "median5 + close_11x25 + drop_contained": lambda m: drop_contained(boxes_of(post_median_close(11, 25)(m))),
}


def main():
    res = {}
    gts = {s: gt_boxes(s) for s in SEQS}
    for sname, sp in SUBTRACTORS.items():
        masks = {s: raw_masks(s, **sp) for s in SEQS}
        posts = POSTS if sname in ("mog2_500_16", "mog2_500_16_shadow") else {k: POSTS[k] for k in
                                                     ("base_open5_close5", "median5 + close_11x25 + drop_contained")}
        for pname, post in posts.items():
            key = f"{sname} | {pname}"
            per = {s: score([post(m) for m in masks[s]], gts[s]) for s in SEQS}
            tot = {k: round(float(np.mean([per[s][k] for s in SEQS])), 2) for k in per[SEQS[0]]}
            res[key] = {"mean_3videos": tot, "per_video": per}
            print(key, tot, flush=True)
    out = ROOT / "reports" / "fragmentation.json"
    out.write_text(json.dumps({"definition": __doc__.strip().splitlines()[3:8], "results": res},
                              ensure_ascii=False, indent=1))
    print(out)


if __name__ == "__main__":
    main()
