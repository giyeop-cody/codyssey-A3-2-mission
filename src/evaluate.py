"""A3-2 측정 드라이버 — 정답 박스가 있는 실제 공개 영상(MOT17) 위에서 모든 표를 실측한다.

입력: scripts/fetch_mot17.py 로 받은 data/mot17-02·04·09(원본 프레임 + 정답), videos/ 의 MOT17-11 영상.
측정하는 것(결과: reports/metrics.json · gates.json · measurement-log.csv):
  - 조건별 추적 성능: 직접 검토한 사건 구간 — 영상마다 단일 이동 10 · 엇갈림 10 · 멈춤 5 · 밝기 변화 5
    (밝기 변화 = 원본 프레임 밝기를 정해진 프레임에서 바꾼 구간, reports/manual-review*/).
    MOT17-04 가 원문 표(10/10/5/5), 02·09 를 더한 30/30/15/15 를 함께 낸다.
  - 짝짓기 6가지 비교: 같은 3개 영상 20초 전체에서 ID Switch · 추적 유지율 · 엇갈림 구간 Switch.
  - 배경 학습률 6가지: MOG2 history 3종 + 수동 EMA α 3종, 원본·밝기 변화 영상에서 놓친 비율 · 엉뚱한 곳 박스.
  - 모폴로지 커널 5가지: 놓친 비율 · 엉뚱한 곳 박스 · 프레임당 박스 수.
  - 특징점 매칭: MOT17-02 첫 프레임의 건물 외벽을 등록, 300번째 프레임의 같은 자리를 회전·가림·흐림 등으로 변형.
  - 처리 시간: videos/MOT17-11 영상 전체.

측정 정의(원문):
  - ID Switch: 같은 정답 사람에게 붙은 번호가 바뀌고, 새 번호가 5프레임 이상 유지되면 1회.
  - 추적 실패: 보이는 사람이 10프레임 이상 연속으로 검출·배정되지 않으면 1회(10프레임째에 센다).
    영상 끝까지 다시 잡히지 않은 구간(trailing)은 전체 사건의 부분집합으로 따로 적는다.
  - 가시도 ≤ 0.5(가림 ≥ 50%) 프레임은 제외한다.
"""
import csv
import json
import pathlib
import sys
import time

import cv2
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import reid as reid_mod
from src.bgsubtract import ManualEMA, create_mog2
from src.detector import PERSPECTIVE_FRAC, Detector
from src.tracker import Tracker

CONDITIONS = {"single": 10, "cross": 10, "pause": 5, "light": 5}   # 원문 표의 테스트 횟수(영상당)
SEQS = ("04", "02", "09")      # 직접 검토한 사건 구간이 있는 영상. 04 가 원문 표의 기준 영상
MAIN_SEQ = "04"
STRATEGIES = ("greedy", "hungarian", "hungarian_manual", "iou", "kalman", "kalman_hungarian")
MATCH_DIST = 50.0
SW_HOLD = 5      # ID Switch 유지 창(원문)
FAIL_RUN = 10    # 추적 실패 미검출 창(원문)
OCCL_EXCL = 0.5  # 가림 제외 임계(원문)
MAX_FRAMES = 600  # 20초(30fps)
SIZE = (960, 540)


# ---------------------------------------------------------------- 데이터
def _seq_dir(seq):
    return ROOT / "data" / f"mot17-{seq}"


def data_available(seqs=SEQS):
    return all((_seq_dir(s) / "gt" / "gt.txt").exists() for s in seqs)


def load_truth(seq):
    """정답(보행자·유효)을 960×540 좌표로. truth[f,k]=중심, occl[f,k]=1-가시도(없는 사람은 1), present[f,k]."""
    d = _seq_dir(seq)
    n = min(MAX_FRAMES, len(list((d / "img1").glob("*.jpg"))))
    g = np.loadtxt(d / "gt" / "gt.txt", delimiter=",")
    g = g[(g[:, 0] <= n) & (g[:, 6] == 1) & (g[:, 7] == 1)]
    ids = sorted(set(map(int, g[:, 1])))
    col = {v: i for i, v in enumerate(ids)}
    truth = np.zeros((n, len(ids), 2))
    occl = np.ones((n, len(ids)))
    present = np.zeros((n, len(ids)), bool)
    for row in g:
        f, k = int(row[0]) - 1, col[int(row[1])]
        truth[f, k] = [(row[2] + row[4] / 2) / 2, (row[3] + row[5] / 2) / 2]
        occl[f, k] = 1 - row[8]
        present[f, k] = True
    return dict(seq=seq, n=n, truth=truth, occl=occl, present=present, col=col)


def load_events(seq):
    """직접 검토한 사건 구간과 밝기 변화 일정."""
    if seq == "04":
        d = json.loads((ROOT / "reports/manual-review/reviewed.json").read_text())
    else:
        d = json.loads((ROOT / f"reports/manual-review-{seq}/events.json").read_text())
    gains = {int(k): float(v) for k, v in d["gain_schedule"].items()}
    evs = [dict(event_id=e["event_id"], condition=e["condition"], ids=e["ids"], start=e["start"],
                end=e["end"], source=e["source"]) for e in d["events"]]
    return evs, gains


def frames(seq, gains=None):
    """원본 프레임(960×540). gains 를 주면 그 프레임부터 밝기 배율을 바꾼다(밝기 변화 구간)."""
    d = _seq_dir(seq)
    n = min(MAX_FRAMES, len(list((d / "img1").glob("*.jpg"))))
    gain = 1.0
    for f in range(1, n + 1):
        im = cv2.resize(cv2.imread(str(d / "img1" / f"{f:06}.jpg")), SIZE)
        if gains:
            gain = gains.get(f, gain)
            im = np.clip(im.astype(float) * gain, 0, 255).astype(np.uint8)
        yield im


def detect(seq, gains=None, model="mog2", history=500, var=16, alpha=None, kernel=None, shadows=True,
           perspective=PERSPECTIVE_FRAC):
    """프레임별 검출 박스 목록 — 앱과 같은 src.detector.Detector.
    model='mog2'(앱 기본 500/16) 또는 'ema'(수동 EMA, alpha).
    기본: 그림자 제거 + 3×3 열기 + 11×25 세로 타원 닫기 + 원근 크기 거르기(0.5).
    이전 기본값은 kernel=5, shadows=False, perspective=None."""
    d = Detector(history=history, var_threshold=var, shadows=shadows, kernel=kernel, perspective=perspective,
                 subtractor=ManualEMA(alpha=alpha) if model == "ema" else None)
    return [[tuple(b[:4]) for b in d(im)]
            for im in frames(seq, gains)]


def track(det_seq, match):
    """화면에 표시되는 Track(이번 프레임에 짝지어진 것)만 프레임별 {id: 중심} 으로."""
    tr = Tracker(max_dist=MATCH_DIST, max_age=25, match=match)
    return [{t.id: np.array(t.center) for t in tr.update([(*b, 1.0) for b in dets]) if t.missed == 0}
            for dets in det_seq]


def false_box_pct(cur_seq, data):
    """엉뚱한 곳 박스: 50px 안에 정답 사람(가림 포함)이 하나도 없는 표시 박스의 비율."""
    n_box = n_false = 0
    for f, cur in enumerate(cur_seq):
        gts = data["truth"][f][data["present"][f]]
        for c in cur.values():
            n_box += 1
            if len(gts) == 0 or np.min(np.linalg.norm(gts - c, axis=1)) > MATCH_DIST:
                n_false += 1
    return round(100 * n_false / n_box, 2) if n_box else 0.0


def score_event(e, record, occl, col):
    """사건 구간 하나를 같은 규칙(5프레임 유지 Switch, 10프레임 실패, 가림 제외)으로 센다.
    번호는 구간 첫 배정에서 정한다."""
    sw = fail = eligible = missed = 0
    for gid in e["ids"]:
        k = col[gid]
        last = pend_id = None
        pend = run = 0
        for f in range(e["start"], e["end"] + 1):
            if occl[f - 1][k] >= OCCL_EXCL:
                run, pend, pend_id = 0, 0, None
                continue
            eligible += 1
            j = record[f - 1].get(k)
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
    return dict(id_switch=sw, tracking_failure=fail, eligible_object_frames=eligible,
                missed_object_frames=missed)


def _measure(frames, truth, occl, det_seq, match):
    """truth↔track 배정 후 Switch/실패/트레일링/가림제외 를 센다."""
    tr = Tracker(max_dist=MATCH_DIST, max_age=25, match=match)
    # Retained tracks with missed>0 are predictions, not current detections.
    cur_seq = ({t.id: np.array(t.center) for t in tr.update([(b[0], b[1], b[2], b[3], 1.0) for b in dets])
                if t.missed == 0} for dets in det_seq)
    return score_tracks(truth, occl, cur_seq)


def score_tracks(truth, occl, cur_seq, record=None):
    """프레임별 {track_id: 중심} 을 정답과 대조해 지표를 센다(추적기와 무관한 단일 채점 규칙).

    record 에 리스트를 주면 프레임별 배정 {정답 열 번호: track_id} 를 담는다(사건 구간 채점용).
    """
    n_obj = len(truth[0])
    last = {k: None for k in range(n_obj)}
    pend = {k: 0 for k in range(n_obj)}
    pending_id = {k: None for k in range(n_obj)}
    miss_run = {k: 0 for k in range(n_obj)}
    switches = fails = trailing = excluded = 0
    eligible = missed = 0
    id_counts = {k: {} for k in range(n_obj)}  # 정답별로 붙은 Track ID 프레임 수(ID 유지율용)
    for f, (cur, tp) in enumerate(zip(cur_seq, truth)):
        # One detected track must not explain two different ground-truth objects.
        assignments, used = {}, set()
        candidates = sorted((float(np.linalg.norm(center - np.array(g))), k, j)
                            for k, g in enumerate(tp) if occl[f][k] < OCCL_EXCL
                            for j, center in cur.items())
        for distance, k, j in candidates:
            if distance <= MATCH_DIST and k not in assignments and j not in used:
                assignments[k] = j
                used.add(j)
        if record is not None:
            record.append(dict(assignments))
        for k, g in enumerate(tp):
            g = np.array(g)
            if occl[f][k] >= OCCL_EXCL:
                excluded += 1
                miss_run[k] = 0
                pend[k], pending_id[k] = 0, None
                continue
            eligible += 1
            if k not in assignments:
                missed += 1
                miss_run[k] += 1
                if miss_run[k] == FAIL_RUN:
                    fails += 1
                pend[k], pending_id[k] = 0, None
                continue
            j = assignments[k]
            miss_run[k] = 0
            id_counts[k][j] = id_counts[k].get(j, 0) + 1
            if last[k] is None:
                last[k] = j
                continue
            if j != last[k]:
                pend[k] = pend[k] + 1 if pending_id[k] == j else 1
                pending_id[k] = j
                if pend[k] >= SW_HOLD:
                    switches += 1
                    last[k] = j
                    pend[k] = 0
            else:
                pend[k], pending_id[k] = 0, None
    for k in range(n_obj):
        if miss_run[k] >= FAIL_RUN:
            trailing += 1
    return dict(id_switch=switches, tracking_failure=fails, trailing=trailing,
                occlusion_excluded=excluded, eligible_object_frames=eligible,
                missed_object_frames=missed,
                failure_rate_pct=100 * missed / eligible if eligible else 0.0,
                # 추적 유지율: 보이는 프레임 중 그 객체가 '주 ID'(가장 오래 붙은 ID)로 추적된 비율
                id_retention_pct=100 * sum(max(c.values()) for c in id_counts.values() if c) / eligible
                if eligible else 0.0)




def _stats(values):
    a = np.array(values, float)
    return {"mean": round(float(a.mean()), 3), "sd": round(float(a.std()), 3),
            "min": float(a.min()), "max": float(a.max())}


# ---------------------------------------------------------------- 측정
def run_sequence(seq, matches=STRATEGIES, **det_kw):
    """한 영상: 원본·밝기 변화 두 흐름을 한 번씩 검출하고, 짝짓기마다 영상 전체와 사건 구간을 센다.
    det_kw 로 검출 설정을 바꾼다(이전 기본값: kernel=5, shadows=False)."""
    data = load_truth(seq)
    events, gains = load_events(seq)
    det = {"original": detect(seq, **det_kw), "gain-stress": detect(seq, gains, **det_kw)}
    out = {}
    for m in matches:
        rec, whole = {}, {}
        for src, d in det.items():
            rec[src] = []
            cur = track(d, m)
            whole[src] = {**score_tracks(data["truth"], data["occl"], cur, record=rec[src]),
                          "false_box_pct": false_box_pct(cur, data)}
        rows = [dict(sequence=f"MOT17-{seq}", event_id=e["event_id"], condition=e["condition"],
                     frame_range=f"{e['start']}-{e['end']}", source=e["source"],
                     **score_event(e, rec[e["source"]], data["occl"], data["col"])) for e in events]
        out[m] = dict(whole=whole["original"], events=rows)
    return out


def condition_table(rows):
    out = {}
    for cond in CONDITIONS:
        sub = [r for r in rows if r["condition"] == cond]
        el = sum(r["eligible_object_frames"] for r in sub)
        mi = sum(r["missed_object_frames"] for r in sub)
        out[cond] = {"n_trials": len(sub),
                     "id_switch": _stats([r["id_switch"] for r in sub]),
                     "tracking_failure": _stats([r["tracking_failure"] for r in sub]),
                     "eligible_object_frames": el, "missed_object_frames": mi,
                     "failure_rate_pct": round(100 * mi / el, 2) if el else 0.0}
    return out


def background_learning_rate_sweep(seqs=SEQS):
    """원문 요구: 배경 모델 학습률 ≥3종. MOG2 history 3종(학습률 ≈ 1/history) + 수동 EMA α 3종.
    원본 영상의 놓친 비율·엉뚱한 곳 박스, 멈춤 구간 놓친 비율, 밝기 변화 구간 놓친 비율을 본다."""
    models = [("MOG2 history=20", dict(history=20)), ("MOG2 history=500", dict(history=500)),
              ("MOG2 history=2000", dict(history=2000)),
              ("manual EMA alpha=0.005", dict(model="ema", alpha=0.005)),
              ("manual EMA alpha=0.05", dict(model="ema", alpha=0.05)),
              ("manual EMA alpha=0.2", dict(model="ema", alpha=0.2))]
    out = []
    for name, kw in models:
        el = mi = nb = nf = 0
        cond = {"pause": [0, 0], "light": [0, 0]}
        for seq in seqs:
            data = load_truth(seq)
            events, gains = load_events(seq)
            rec = {}
            for src, g in (("original", None), ("gain-stress", gains)):
                cur = track(detect(seq, g, **kw), "hungarian_manual")
                rec[src] = []
                m = score_tracks(data["truth"], data["occl"], cur, record=rec[src])
                if src == "original":
                    el += m["eligible_object_frames"]
                    mi += m["missed_object_frames"]
                    for f, c in enumerate(cur):
                        gts = data["truth"][f][data["present"][f]]
                        for v in c.values():
                            nb += 1
                            nf += len(gts) == 0 or np.min(np.linalg.norm(gts - v, axis=1)) > MATCH_DIST
            for e in events:
                if e["condition"] in cond:
                    r = score_event(e, rec[e["source"]], data["occl"], data["col"])
                    cond[e["condition"]][0] += r["missed_object_frames"]
                    cond[e["condition"]][1] += r["eligible_object_frames"]
        out.append({"model": name, "missed_pct": round(100 * mi / el, 2),
                    "false_box_pct": round(100 * nf / nb, 2) if nb else 0.0,
                    "pause_missed_pct": round(100 * cond["pause"][0] / cond["pause"][1], 2),
                    "light_missed_pct": round(100 * cond["light"][0] / cond["light"][1], 2)})
    return out


_NP = dict(perspective=None)
KERNEL_SWEEP = (("5x5 square, shadows kept (previous default)", dict(kernel=5, shadows=False, **_NP)),
                ("3x3 square", dict(kernel=3, **_NP)), ("5x5 square", dict(kernel=5, **_NP)),
                ("7x7 square", dict(kernel=7, **_NP)), ("9x9 square", dict(kernel=9, **_NP)),
                ("11x11 square", dict(kernel=11, **_NP)),
                ("open 3x3 + close 11x25 tall ellipse", dict(kernel=None, **_NP)),
                ("open 3x3 + close 11x25 tall ellipse + perspective size filter (default)", dict()))


def morphology_kernel_sweep(seqs=SEQS, kernels=KERNEL_SWEEP):
    """원문 §4.3: 커널 크기에 따른 박스 수·놓친 비율·엉뚱한 곳 박스·ID Switch.
    '이전 기본값' 행 외에는 모두 그림자를 지운 마스크다. 마지막 행만 원근 크기 거르기까지 켠 기본값이다."""
    out = []
    from scripts.experiment_fragmentation import gt_boxes, score as frag_score
    for k, kw in kernels:
        el = mi = nb = nf = sw = nd = nfr = 0
        split = []
        for seq in seqs:
            data = load_truth(seq)
            det = detect(seq, **kw)
            split.append(frag_score(det, gt_boxes(seq)))
            cur = track(det, "hungarian_manual")
            m = score_tracks(data["truth"], data["occl"], cur)
            el += m["eligible_object_frames"]
            mi += m["missed_object_frames"]
            sw += m["id_switch"]
            nd += sum(map(len, det))
            nfr += len(det)
            for f, c in enumerate(cur):
                gts = data["truth"][f][data["present"][f]]
                for v in c.values():
                    nb += 1
                    nf += len(gts) == 0 or np.min(np.linalg.norm(gts - v, axis=1)) > MATCH_DIST
        out.append({"kernel": k, "boxes_per_frame": round(nd / nfr, 2), "missed_pct": round(100 * mi / el, 2),
                    "false_box_pct": round(100 * nf / nb, 2), "id_switch": sw,
                    "split_person_pct": round(float(np.mean([x["split_person_pct"] for x in split])), 2),
                    "merged_box_pct": round(float(np.mean([x["merged_box_pct"] for x in split])), 2)})
    return out


ORB_SEQ, ORB_BOX, ORB_LATER = "02", (80, 0, 220, 140), 300   # 왼쪽 건물 외벽(발코니·창문), 사람이 지나가지 않는 곳


def reid_images():
    """등록 사진 = 1번째 프레임의 건물 외벽, 비교 사진 = 300번째 프레임의 같은 자리(실제 다른 프레임)."""
    x1, y1, x2, y2 = ORB_BOX
    d = _seq_dir(ORB_SEQ) / "img1"
    grab = lambda f: cv2.resize(cv2.imread(str(d / f"{f:06}.jpg"), cv2.IMREAD_GRAYSCALE), SIZE)[y1:y2, x1:x2]
    return grab(1), grab(ORB_LATER)


def reid_table(**match_options):
    """원문 표 5조건(정면·30도·60도·30%·50% 가림) + 확장 5조건, 추출·매칭·매칭률·인라이어."""
    ref, obj = reid_images()
    h, w = obj.shape
    rng = np.random.default_rng(7)
    rot = lambda a: cv2.warpAffine(obj, cv2.getRotationMatrix2D((w / 2, h / 2), a, 1.0), (w, h))
    occl30, occl50 = obj.copy(), obj.copy()
    occl30[: h * 3 // 10] = 255                      # 위쪽 30% 가림
    occl50[:, : w // 2] = 255                        # 왼쪽 50% 가림
    conds = [("front", obj), ("30deg", rot(30)), ("60deg", rot(60)),
             ("30pct occlusion", occl30), ("50pct occlusion", occl50),
             ("blur5", cv2.GaussianBlur(obj, (5, 5), 0)), ("blur11", cv2.GaussianBlur(obj, (11, 11), 0)),
             ("brightness", (obj * 0.5).astype(np.uint8)),
             ("noise40", np.clip(obj.astype(int) + rng.normal(0, 40, obj.shape), 0, 255).astype(np.uint8)),
             ("90deg", rot(90))]
    rows = []
    for name, im in conds:
        r = reid_mod.orb_match(ref, im, **match_options)
        rows.append({"condition": name, "kp_extracted": r["kp_ref"], "kp_matched": r["good"],
                     "match_rate": r["rate"], "inliers": r["inliers"], "found": bool(r["found"])})
    return rows


PERF_VIDEO = ROOT / "videos" / "MOT17-11-FRCNN_960x540_20s.mp4"


def performance_check(video=PERF_VIDEO):
    """앱 기본 파이프라인(MOG2 → 모폴로지 → 윤곽선 → Hungarian 추적)의 프레임당 처리 시간."""
    from src.batch import process
    r = process(str(video), str(ROOT / "reports" / "video-benchmark.json"))
    r["input"] = str(pathlib.Path(r["input"]).relative_to(ROOT))
    return r


def measurement_log(rows, out="reports"):
    """원문 §4.6 측정 프로토콜 기록 템플릿: 영상명 - 조건 - 프레임 범위 - ID Switch - 실패 - 메모."""
    p = pathlib.Path(out) / "measurement-log.csv"
    cols = ["video", "event_id", "condition", "frame_range", "match", "id_switch", "tracking_failure",
            "eligible_object_frames", "missed_object_frames", "note"]
    with p.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({"video": r["sequence"], "event_id": r["event_id"], "condition": r["condition"],
                        "frame_range": r["frame_range"], "match": r["match"], "id_switch": r["id_switch"],
                        "tracking_failure": r["tracking_failure"],
                        "eligible_object_frames": r["eligible_object_frames"],
                        "missed_object_frames": r["missed_object_frames"],
                        "note": "MOG2 500/16, 밝기 변화 구간" if r["source"] == "gain-stress" else "MOG2 500/16"})
    return str(p)


def write_reports(out="reports"):
    out = pathlib.Path(out)
    out.mkdir(exist_ok=True)
    if not data_available():
        raise SystemExit("data/mot17-02·04·09 가 필요합니다: python scripts/fetch_mot17.py")
    runs = {seq: run_sequence(seq) for seq in SEQS}
    rows = lambda m, seqs: [r for s in seqs for r in runs[s][m]["events"]]
    log_rows = [dict(r, match=m) for m in ("greedy", "hungarian_manual") for r in rows(m, SEQS)]
    matching, retention, cross_sw, missed = {}, {}, {}, {}
    for m in STRATEGIES:
        w = [runs[s][m]["whole"] for s in SEQS]
        matching[m] = sum(x["id_switch"] for x in w)
        el = sum(x["eligible_object_frames"] for x in w)
        retention[m] = round(100 * sum(x["id_retention_pct"] * x["eligible_object_frames"] for x in w) / 100 / el, 2)
        missed[m] = round(100 * sum(x["missed_object_frames"] for x in w) / el, 2)
        cross_sw[m] = sum(r["id_switch"] for r in rows(m, SEQS) if r["condition"] == "cross")
    metrics = {
        "definition": {
            "id_switch": "same truth person maps to a different track ID for >=5 consecutive frames",
            "failure_rate_pct": "100 * missed person-frames / eligible person-frames; visibility <=0.5 excluded",
            "tracking_failure": "visible person undetected or without ID for >=10 consecutive frames; visibility <=0.5 excluded",
        },
        "data": {"sequences": [f"MOT17-{s}" for s in SEQS], "frames_per_sequence": MAX_FRAMES,
                 "resolution": list(SIZE), "events": "reports/manual-review*/ (single 10 · cross 10 · pause 5 · light 5 per video)",
                 "detector": "MOG2 history=500 varThreshold=16, morphology 5x5, contour area >= 0.0002*W*H"},
        "scenarios": condition_table(rows("greedy", [MAIN_SEQ])),
        "scenarios_hungarian": condition_table(rows("hungarian_manual", [MAIN_SEQ])),
        "scenarios_3videos": condition_table(rows("greedy", SEQS)),
        "scenarios_3videos_hungarian": condition_table(rows("hungarian_manual", SEQS)),
        "matching": matching,
        "matching_retention_pct": retention,
        "matching_cross_switch": cross_sw,
        "matching_missed_pct": missed,
        "whole_video": {f"MOT17-{s}": {m: {k: round(v, 2) if isinstance(v, float) else v
                                           for k, v in runs[s][m]["whole"].items()}
                                       for m in ("greedy", "hungarian_manual")} for s in SEQS},
        "reid": reid_table(),
        "reid_source": {"sequence": f"MOT17-{ORB_SEQ}", "box_960x540": list(ORB_BOX),
                        "reference_frame": 1, "query_frame": ORB_LATER},
        "background_learning_rate": background_learning_rate_sweep(),
        "morphology_kernel": morphology_kernel_sweep(),
        "performance": performance_check(),
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False))
    gates = {
        "G1": bool(metrics["definition"]["id_switch"])
              and {k: v["n_trials"] for k, v in metrics["scenarios"].items()} == CONDITIONS,
        "G2": set(STRATEGIES) <= set(matching),
        "G3": all(any(r["condition"] == c for r in metrics["reid"])
                  for c in ("front", "30deg", "60deg", "30pct occlusion", "50pct occlusion")),
        "measured": True,
        "measured_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "environment": {"cv2": cv2.__version__, "numpy": np.__version__},
        "source": "src/evaluate.py measured on public MOT17 video (02/04/09 reviewed event windows, 20 s each)",
    }
    (out / "gates.json").write_text(json.dumps(gates, indent=2, ensure_ascii=False))
    return metrics, measurement_log(log_rows, out)


if __name__ == "__main__":
    write_reports()
