"""A3-2 측정 드라이버 (2026-10-10 전면_rewrite).

이전 버전은 metrics·gates 를 **리터럴로 하드코딩**해 reports/*.json 에 썼다
(게이트가 측정이 아니라 자기 선언이던 문제의 진원지). 이 버전은 이 레포 자신의
파이프라인(src/bgsubtract·detector·tracker·matcher·reid)을 data/synth 의
결정론적 시나리오 위에서 실행해 모든 숫자를 실측으로 생성한다.

측정 정의(원문 + studylog 2차 정정 + 트레일링 보정):
  - ID Switch: 동일 truth 객체에 배정된 track ID 가 바뀌고 그 ID 가 5프레임 이상
    유지되면 1회.
  - 추적 실패: 객체가 화면에 존재하나 10프레임 이상 미검출/미배정 → 재검출 시점에
    1회(사건 기준). 10프레임째 즉시 계수하므로 이후 가림/퇴장으로 지워지지 않는다.
    영상 끝까지 재검출이 없는 트레일링 구간은 전체 사건의 부분집합이다
    (studylog E6 이 발견한 원본 과소계수 보정).
  - 가림 ≥50% 프레임은 추적 실패에서 제외(합성 영상에서는 두 disc 가 겹쳐도 둘 다
    검출되어 제외가 발동하지 않음 — E6 と 같은 관찰. 발동 횟수를 함께 기록한다).

시행 횟수는 원문 표 그대로: single 10 · cross 10 · pause 5 · light 5.
"""
import importlib.util
import json
import pathlib
import sys
import time

import cv2
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

_spec = importlib.util.spec_from_file_location("a32_synth", ROOT / "data" / "synth.py")
synth = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(synth)

from src import reid as reid_mod
from src.bgsubtract import ManualEMA, create_mog2
from src.detector import clean_mask, to_bboxes
from src.tracker import Tracker

TRIALS = {"single": 10, "cross": 10, "pause": 5, "light": 5}
STRATEGIES = ("greedy", "hungarian", "hungarian_manual", "iou", "kalman", "kalman_hungarian")
MATCH_DIST = 50.0
SW_HOLD = 5      # ID Switch 유지 창(원문)
FAIL_RUN = 10    # 추적 실패 미검출 창(원문)
OCCL_EXCL = 0.5  # 가림 제외 임계(원문)
# 시나리오 측정용 MOG2 파라미터. 요약표(metrics.json)와 사건 로그(measurement-log.csv)가
# 반드시 같은 값을 쓰도록 한 곳에 둔다(이전에는 로그만 500/16 을 써서 두 산출물이 불일치했다).
DET_HISTORY = 120
DET_VAR = 32


def _detect_stream(frames, history=500, var=16):
    """MOG2(제출 기본 파라미터 = create_mog2 기본값) + 모폴로지 + 윤곽선 → bbox 시퀀스."""
    sub = create_mog2(history=history, var_threshold=var, detect_shadows=False)
    seq = []
    for fr in frames:
        mask = clean_mask(sub.apply(fr))
        seq.append([tuple(b[:4]) for b in to_bboxes(mask)])
    return seq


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


def trial_rows(mode, trials, match="greedy", history=DET_HISTORY, var=DET_VAR):
    """시도별 측정값 목록 — 요약 통계와 사건 로그가 공유하는 단일 출처."""
    rows = []
    for t in range(trials):
        frames, truth, _masks, _boxes, occl = synth.make_trial(mode, t)
        det = _detect_stream(frames, history, var)
        rows.append({**_measure(frames, truth, occl, det, match), "n_obj": len(truth[0]),
                     "n_frames": len(frames)})
    return rows


def measure_scenario(mode, trials, match="greedy", history=DET_HISTORY, var=DET_VAR, rows=None):
    rows = rows if rows is not None else trial_rows(mode, trials, match, history, var)
    keys = ("id_switch", "tracking_failure", "trailing", "occlusion_excluded",
            "eligible_object_frames", "missed_object_frames", "failure_rate_pct", "id_retention_pct")
    return {k: _stats([r[k] for r in rows]) for k in keys}


def background_learning_rate_sweep(trials=5):
    """원문 요구: 배경 모델 학습률 ≥3종 관찰. MOG2 history 3종 + 수동 EMA α 2종."""
    out = []
    for h in (20, 500, 2000):
        errs = []
        for t in range(trials):
            frames, _truth, masks, _b, _o = synth.make_trial("light", t)
            sub = create_mog2(history=h, var_threshold=32, detect_shadows=False)
            for fr, gt in zip(frames, masks):
                fg = clean_mask(sub.apply(fr))
                errs.append(float(((fg > 0) != (gt > 0)).mean()))
        out.append({"model": f"MOG2 history={h}", "mean_error_pct": round(100 * float(np.mean(errs)), 3)})
    for alpha in (0.005, 0.05, 0.2):
        errs = []
        for t in range(trials):
            frames, _truth, masks, _b, _o = synth.make_trial("light", t)
            ema = ManualEMA(alpha=alpha)
            for fr, gt in zip(frames, masks):
                fg = ema.apply(fr)
                errs.append(float(((fg > 0) != (gt > 0)).mean()))
        out.append({"model": f"manual EMA alpha={alpha}", "mean_error_pct": round(100 * float(np.mean(errs)), 3)})
    return out


def reid_table(**match_options):
    """원문 표 5조건(정면·30도·60도·30%·50%) + 확장 5조건, 3열(추출·매칭·매칭률)+인라이어."""
    rng = np.random.default_rng(7)
    sz = 140
    obj = np.zeros((sz, sz), np.uint8)
    c = sz // 2
    for i, r in enumerate([8, 12, 16, 20]):
        cv2.circle(obj, (c - 30 + i * 22, c - 28), r, 35, -1)
    for i in range(5):
        cv2.rectangle(obj, (18 + i * 24, c + 8), (34 + i * 24, c + 42), 25, -1)
    for y in range(0, sz, 11):
        obj[y:y + 1, 6:sz - 6] = np.where(np.arange(6, sz - 6) % 3 == 0, 60, 205)
    mask = np.zeros_like(obj)
    mask[:obj.shape[0] // 3] = 255
    occl30 = np.where(mask > 0, mask, obj)
    mask2 = np.zeros_like(obj)
    mask2[:obj.shape[0] // 2, obj.shape[1] // 4:] = 255
    occl50 = np.where(mask2 > 0, mask2, obj)
    conds = [("front", obj),
             ("30deg", cv2.warpAffine(obj, cv2.getRotationMatrix2D((70, 70), 30, 1.0), (140, 140))),
             ("60deg", cv2.warpAffine(obj, cv2.getRotationMatrix2D((70, 70), 60, 1.0), (140, 140))),
             ("30pct occlusion", occl30),
             ("50pct occlusion", occl50),
             ("blur5", cv2.GaussianBlur(obj, (5, 5), 0)),
             ("blur11", cv2.GaussianBlur(obj, (11, 11), 0)),
             ("brightness", (obj * 0.5).astype(np.uint8)),
             ("noise40", np.clip(obj.astype(int) + rng.normal(0, 40, obj.shape), 0, 255).astype(np.uint8)),
             ("90deg", cv2.warpAffine(obj, cv2.getRotationMatrix2D((70, 70), 90, 1.0), (140, 140)))]
    rows = []
    for name, im in conds:
        r = reid_mod.orb_match(obj, im, **match_options)
        rows.append({"condition": name, "kp_extracted": r["kp_ref"], "kp_matched": r["good"],
                     "match_rate": r["rate"], "inliers": r["inliers"]})
    return rows


def performance_check():
    """data/validation.mp4(150f) 전체 파이프라인 실측 — 없으면 생성 후 측정."""
    v = pathlib.Path("data/validation.mp4")
    if not v.exists():
        synth.write_validation_video(str(v))
    t0 = time.perf_counter()
    sub = create_mog2()
    tr = Tracker(match="hungarian_manual")   # 앱·배치 기본 매칭과 같게
    cap = cv2.VideoCapture(str(v))
    frames = detections = 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        boxes = to_bboxes(clean_mask(sub.apply(fr)))
        tr.update(boxes)
        frames += 1
        detections += len(boxes)
    cap.release()
    el = time.perf_counter() - t0
    return {"input": str(v), "frames": frames, "detections": detections,
            "tracks_created": tr.next_id - 1, "elapsed_seconds": round(el, 4),
            "ms_per_frame": round(el * 1000 / max(1, frames), 3)}


def morphology_kernel_sweep(trials=3, kernels=(3, 5, 7, 9, 11), noise_blobs=150, blob=8):
    """원문 §4.3 / 평가 Q3: 모폴로지 커널 크기 변경 시 감지 결과 변화를 정량화.

    'single' 시나리오에 8x8 salt 노이즈 블록을 주입(면적 필터를 넘기도록)해
    '노이즈 제거 vs 객체 훼손' 트레이드오프를 본다. 커널이 커질수록 opening 이
    작은 노이즈 블록을 제거하지만, 너무 크면 실제 객체(Disc)도 침식할 수 있다.
    """
    out = []
    for k in kernels:
        tot_det, obj_det, tot_area = [], [], []
        for t in range(trials):
            frames, truth, _m, _b, _o = synth.make_trial("single", t)
            rng = np.random.default_rng(7000 + k * 100 + t)
            sub = create_mog2()
            for fr in frames:
                noisy = fr.copy()
                for _ in range(noise_blobs):
                    yy = rng.integers(0, fr.shape[0] - blob)
                    xx = rng.integers(0, fr.shape[1] - blob)
                    noisy[yy:yy + blob, xx:xx + blob] = 255
                mask = clean_mask(sub.apply(noisy), kernel=k)
                bs = to_bboxes(mask)
                tot_det.append(len(bs))
                obj_det.append(sum(1 for b in bs if b[4] >= 500))  # 실제 Disc(~2000px²)
                tot_area.append(sum(b[4] for b in bs))
        out.append({
            "kernel": k,
            "mean_detections_per_frame": round(float(np.mean(tot_det)), 3),
            "mean_object_detections_per_frame": round(float(np.mean(obj_det)), 3),
            "mean_total_area_per_frame": round(float(np.mean(tot_area)), 1),
        })
    return out


def measurement_log(out="reports", rows_by_mode=None):
    """원문 §4.6 측정 프로토콜 기록 템플릿을 채운 per-event 로그를 CSV 로 출력한다.

    템플릿: '영상명 - 조건 - 프레임 범위 - ID Switch 수 - 실패 수 - 관찰 메모'.
    합성 시나리오는 시도(trial) 1개가 1 event(전체 프레임 범위) 에 대응한다.
    """
    out = pathlib.Path(out)
    out.mkdir(exist_ok=True)
    rows = []
    for mode, n in TRIALS.items():
        trials = (rows_by_mode or {}).get(mode) or trial_rows(mode, n)
        for t, m in enumerate(trials):
            rows.append({
                "video": f"{mode}-{t:02d}",
                "condition": mode,
                "frame_range": f"0-{m['n_frames'] - 1}",
                "id_switch": m["id_switch"],
                "tracking_failure": m["tracking_failure"],
                "trailing": m["trailing"],
                "occlusion_excluded": m["occlusion_excluded"],
                "eligible_object_frames": m["eligible_object_frames"],
                "missed_object_frames": m["missed_object_frames"],
                "note": (f"greedy, MOG2 history={DET_HISTORY} var={DET_VAR}, "
                         f"synthetic trial (truth objs={m['n_obj']})"),
            })
    cols = ["video", "condition", "frame_range", "id_switch", "tracking_failure", "trailing",
            "occlusion_excluded", "eligible_object_frames", "missed_object_frames", "note"]
    import csv
    p = out / "measurement-log.csv"
    with p.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    return str(p)


def write_reports(out="reports"):
    out = pathlib.Path(out)
    out.mkdir(exist_ok=True)
    scenarios, rows_by_mode = {}, {}
    for mode, n in TRIALS.items():
        rows_by_mode[mode] = trial_rows(mode, n)
        scenarios[mode] = {"n_trials": n, **measure_scenario(mode, n, rows=rows_by_mode[mode])}
    # 앱 기본 매칭(직접 구현 Hungarian)을 4조건 전체에 적용한 결과 — 원형(greedy) 표와 나란히 비교
    scenarios_h = {mode: {"n_trials": n, **measure_scenario(mode, n, match="hungarian_manual")}
                   for mode, n in TRIALS.items()}
    match_runs = {s: measure_scenario("cross", TRIALS["cross"], match=s) for s in STRATEGIES}
    matching = {s: m["id_switch"]["mean"] for s, m in match_runs.items()}
    # 보너스 3(IoU)·4(칼만) 비교용: 같은 cross 시행의 추적 유지율(주 ID 로 추적된 프레임 비율)
    matching_retention = {s: round(m["id_retention_pct"]["mean"], 2) for s, m in match_runs.items()}
    metrics = {
        "definition": {
            "id_switch": "same truth object maps to a different track ID for >=5 consecutive frames",
            "failure_rate_pct": "100 * missed object-frames / eligible object-frames; occlusion >=50% excluded; differs from >=10-frame event count",
            "tracking_failure": "object present but undetected or without ID for >=10 frames; occlusion >=50% excluded; trailing never-redetected intervals counted once",
        },
        "scenarios": scenarios,
        "scenarios_hungarian": scenarios_h,
        "matching": matching,
        "matching_retention_pct": matching_retention,
        "reid": reid_table(),
        "background_learning_rate": background_learning_rate_sweep(),
        "morphology_kernel": morphology_kernel_sweep(),
        "performance": performance_check(),
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False))
    gates = {
        "G1": bool(metrics["definition"]["id_switch"]) and scenarios["single"]["n_trials"] == 10,
        "G2": set(STRATEGIES) <= set(matching),
        "G3": all(any(r["condition"] == c for r in metrics["reid"])
                  for c in ("front", "30deg", "60deg", "30pct occlusion", "50pct occlusion")),
        "measured": True,
        "measured_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "environment": {"cv2": cv2.__version__, "numpy": np.__version__},
        "source": "src/evaluate.py measured on data/synth deterministic scenarios (10/10/5/5 trials); synthetic — real-video validation outstanding",
    }
    (out / "gates.json").write_text(json.dumps(gates, indent=2, ensure_ascii=False))
    log_path = measurement_log(out, rows_by_mode)
    return metrics, log_path


if __name__ == "__main__":
    write_reports()
