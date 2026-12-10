"""화면에 박스가 너무 많다 — 어떤 거르기가 박스를 줄이면서 사람은 덜 잃는가.

새 기본 검출(그림자 제거 + 3×3 열기 + 11×25 세로 닫기) 위에 거르기를 하나씩 얹어
MOT17-04·02·09 앞 600프레임(960×540)에서 '화면에 보이는 박스'를 잰다.

  보이는 박스/프레임 : 이번 프레임에 짝지어져 화면에 그려지는 Track 수
  놓친 비율          : 보이는 사람(가시도 > 0.5) 중 50px 안에 표시 박스가 없던 비율 (앱 지표와 같음)
  엉뚱한 곳 박스     : 50px 안에 정답 사람이 없는 표시 박스 비율
  쪼개진 사람        : 표시 박스가 2개 이상 붙은 사람 비율
  ID Switch          : 3개 영상 합

거르기
  confirm N  : N 프레임 이상 이어진 Track 만 표시 (잠깐 생겼다 사라지는 박스 숨김)
  area xK    : 최소 넓이 K 배 (기본 화면의 0.02%)
  shape      : 세로 ≥ 0.6 × 가로 인 박스만 (src/people.py person_like)
  perspective: 지난 박스로 '발 위치 → 키' 직선을 배우고(src/perspective.py), 그 자리 예상 키의 40% 보다
               작은 박스를 버림
  contained  : 다른 박스 안에 넓이 80% 이상 들어간 박스를 버림

    python scripts/experiment_box_filters.py    # → reports/box-filters.json
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import evaluate as ev  # noqa: E402
from src.bgsubtract import create_mog2  # noqa: E402
from src.detector import clean_mask, to_bboxes  # noqa: E402
from src.people import person_like  # noqa: E402
from src.perspective import GroundPlaneScale  # noqa: E402
from src.tracker import Tracker  # noqa: E402
from scripts.experiment_fragmentation import drop_contained, gt_boxes, score  # noqa: E402

SEQS = ("04", "02", "09")
BASE_AREA = 960 * 540 * 0.0002


def raw(seq):
    sub = create_mog2()
    return [[(*b[:4], b[4]) for b in to_bboxes(clean_mask(sub.apply(im)))] for im in ev.frames(seq)]


def area_filter(k):
    return lambda dets: [b for b in dets if b[4] >= BASE_AREA * k]


def shape_filter(dets):
    return person_like(dets)


def contained_filter(dets):
    keep = set(map(tuple, drop_contained([tuple(b[:4]) for b in dets])))
    return [b for b in dets if tuple(b[:4]) in keep]


def perspective_filter(frac=0.4):
    gp = GroundPlaneScale()

    def f(dets):
        exp = gp.expected_height([b[3] for b in dets]) if dets else None
        out = dets if exp is None else [b for b, e in zip(dets, exp) if (b[3] - b[1]) >= frac * e]
        gp.observe([tuple(b[:4]) for b in person_like(out)])
        return out
    return f


def chain(*fs):
    def f(dets):
        for g in fs:
            dets = g(dets)
        return dets
    return f


def run(det_seq, filt, confirm):
    tr = Tracker(max_dist=ev.MATCH_DIST, max_age=25, match="hungarian_manual")
    centers, boxes = [], []
    for dets in det_seq:
        d = filt(dets) if filt else dets
        shown = [t for t in tr.update([(*b[:4], 1.0) for b in d]) if t.missed == 0 and t.age >= confirm]
        centers.append({t.id: np.array(t.center) for t in shown})
        boxes.append([t.bbox[:4] for t in shown])
    return centers, boxes


VARIANTS = {
    "default": (None, 1),
    "confirm 3": (None, 3),
    "confirm 5": (None, 5),
    "area x3": ("area3", 1),
    "shape": ("shape", 1),
    "perspective": ("persp", 1),
    "perspective 0.3": ("persp0.3", 1),
    "perspective 0.5": ("persp0.5", 1),
    "perspective 0.6": ("persp0.6", 1),
    "contained": ("cont", 1),
    "shape + perspective + confirm 3": ("shape+persp", 3),
    "shape + perspective + contained + confirm 3": ("shape+persp+cont", 3),
    "area x3 + shape + confirm 3": ("area3+shape", 3),
}


def make(name):
    if name and name.startswith("persp0."):
        return perspective_filter(float(name[5:]))
    return {None: None, "area3": area_filter(3), "shape": shape_filter, "persp": perspective_filter(),
            "cont": contained_filter, "shape+persp": chain(shape_filter, perspective_filter()),
            "shape+persp+cont": chain(shape_filter, perspective_filter(), contained_filter),
            "area3+shape": chain(area_filter(3), shape_filter)}[name]


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="", help="쉼표로 구분한 VARIANTS 이름만")
    ap.add_argument("--out", default="reports/box-filters.json")
    a = ap.parse_args()
    variants = {k: v for k, v in VARIANTS.items() if not a.only or k in a.only.split(",")}
    dets = {s: raw(s) for s in SEQS}
    truth = {s: ev.load_truth(s) for s in SEQS}
    gts = {s: gt_boxes(s) for s in SEQS}
    res = {}
    for name, (fname, confirm) in variants.items():
        per = {}
        for s in SEQS:
            cur, bx = run(dets[s], make(fname), confirm)
            m = ev.score_tracks(truth[s]["truth"], truth[s]["occl"], cur)
            fr = score(bx, gts[s])
            per[s] = {"shown_boxes_per_frame": round(sum(map(len, cur)) / len(cur), 2),
                      "missed_pct": round(100 * m["missed_object_frames"] / max(1, m["eligible_object_frames"]), 2),
                      "false_box_pct": ev.false_box_pct(cur, truth[s]),
                      "split_person_pct": fr["split_person_pct"], "id_switch": m["id_switch"]}
        mean = {k: round(float(np.mean([per[s][k] for s in SEQS])), 2) for k in per[SEQS[0]]}
        mean["id_switch"] = int(sum(per[s]["id_switch"] for s in SEQS))
        res[name] = {"mean_3videos": mean, "per_video": per}
        print(name, mean, flush=True)
    p = ROOT / a.out
    p.write_text(json.dumps({"definition": __doc__.strip().splitlines()[3:21], "results": res},
                            ensure_ascii=False, indent=1))
    print(p)


if __name__ == "__main__":
    main()
