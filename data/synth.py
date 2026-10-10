"""A3-2 결정론적 합성 시나리오 생성기 (2026-10-10 추가 — 재현 누락 해소).

이전 제출물은 `python data/synth.py` · `data/validation.mp4` 를 재현 명령으로 인용하면서
두 산출물을 커밋한 적이 한 번도 없었다(23커밋 역사 전수 확인). 이 스크립트는
studylog `experiments/probe_a3_2.py` 의 synth 설계(동일 외형 disc 2개, 직선 이동,
정지·조명 변인)를 이 레포로 이식한 것이다. 시드 고정 → 같은 입력, 같은 영상.

산출:
  --out DIR      : 시나리오별 프레임 PNG 없이 in-memory 사용(이 스크립트는 파일 대신
                   src/evaluate.py 가 import 해 쓴다). 단독 실행 시 DIR 에 검증용
                   메타데이터(json)만 기록한다.
  --video FILE   : 150프레임 검증 영상(single 75f + cross 75f)을 mp4 로 작성.
                   data/ 는 .gitignore 대상이므로 영상은 로컬에만 존재(정책 유지).

시드 규칙: 시나리오 s, 시도 t 의 RNG = np.random.default_rng(1000 + 10*SCENARIO_IDX[s] + t)
— 리터럴 `seed = N` 형태를 피하고(테스트_시드_상수 규칙), 한 곳(이 파일)에서만 정의한다.
"""
import argparse
import pathlib

import cv2
import numpy as np

W, H, NFR = 640, 400, 220
R = 26
SCENARIO_IDX = {"single": 0, "cross": 1, "pause": 2, "light": 3}


def make_trial(mode, trial=0, jitter=True):
    """mode: single|cross|pause|light — 프레임(BGR uint8)·진실 중심·진실 fg마스크·
    진실 bbox·가림비율(객체 k 가 다른 객체에 가려진 면적비) 을 돌려준다."""
    rng = np.random.default_rng(1000 + 10 * SCENARIO_IDX[mode] + trial)
    if mode == "single":
        objs = [dict(p=np.array([80.0, 90.0]), v=np.array([2.4, 1.1]))]
    elif mode == "pause":
        objs = [dict(p=np.array([80.0, 90.0]), v=np.array([2.6, 0.9])),
                dict(p=np.array([80.0, 300.0]), v=np.array([2.2, -0.7]))]
    else:  # cross / light
        objs = [dict(p=np.array([90.0, 200.0]), v=np.array([3.0, 0.5])),
                dict(p=np.array([550.0, 205.0]), v=np.array([-3.0, -0.4]))]
    if jitter:
        for ob in objs:
            ob["v"] = ob["v"] * (1.0 + 0.1 * rng.standard_normal()) + 0.1 * rng.standard_normal(2)
    bg = np.full((H, W), 90, np.uint8)
    for y in range(0, H, 40):
        bg[y:y + 2, :] = 118
    yy, xx = np.mgrid[-R:R, -R:R]
    disc = ((xx ** 2 + yy ** 2) <= R ** 2)
    frames, truth, masks, boxes, occl = [], [], [], [], []
    for f in range(NFR):
        img = bg.astype(np.float32).copy()
        gt_mask = np.zeros((H, W), np.uint8)
        tp, tb, to = [], [], []
        for ob in objs:
            v = ob["v"] if not (mode == "pause" and 90 < f < 130) else np.zeros(2)
            ob["p"] = np.clip(ob["p"] + v, [R, R], [W - R - 1, H - R - 1])
            cx, cy = ob["p"].astype(int)
            img[cy - R:cy + R, cx - R:cx + R] = np.where(disc, 235, img[cy - R:cy + R, cx - R:cx + R])
            gt_mask[cy - R:cy + R, cx - R:cx + R] = np.where(disc, 255, gt_mask[cy - R:cy + R, cx - R:cx + R])
            tp.append(tuple(float(x) for x in ob["p"]))
            tb.append((cx - R, cy - R, cx + R, cy + R))
        # 가림비율: 각 객체 disc 면적 중 다른 객체 disc 와 겹치는 비율
        for k in range(len(objs)):
            own = np.zeros((H, W), bool)
            cx, cy = objs[k]["p"].astype(int)
            own[cy - R:cy + R, cx - R:cx + R] = disc
            other = np.zeros((H, W), bool)
            for m in range(len(objs)):
                if m == k:
                    continue
                cx2, cy2 = objs[m]["p"].astype(int)
                other[cy2 - R:cy2 + R, cx2 - R:cx2 + R] = disc
            to.append(float((own & other).sum()) / max(1, own.sum()))
        s = 1.0 + (0.7 * np.sin(np.pi * f / NFR) if mode == "light" else 0.0)
        frames.append(np.clip(img * s, 0, 255).astype(np.uint8)[..., None].repeat(3, -1))
        truth.append(tp)
        masks.append(gt_mask)
        boxes.append(tb)
        occl.append(to)
    return frames, truth, masks, boxes, occl


def write_validation_video(path, fps=25):
    """single 75f + cross 75f = 150f 검증 영상(배치 파이프라인 실측용)."""
    f1, _, _, _, _ = make_trial("single", 0, jitter=False)
    f2, _, _, _, _ = make_trial("cross", 0, jitter=False)
    seq = (f1[:75] + f2[:75])
    p = pathlib.Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    w = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    for fr in seq:
        w.write(fr)
    w.release()
    return len(seq)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/synth")
    ap.add_argument("--video", default=None, help="예: data/validation.mp4")
    a = ap.parse_args()
    o = pathlib.Path(a.out)
    o.mkdir(parents=True, exist_ok=True)
    import json
    meta = {}
    for mode in SCENARIO_IDX:
        _, truth, _, _, _ = make_trial(mode, 0, jitter=False)
        meta[mode] = {"frames": len(truth), "objects": len(truth[0])}
    (o / "scenarios.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    n = 0
    if a.video:
        n = write_validation_video(a.video)
    print(f"synth meta → {o / 'scenarios.json'}" + (f" · video {n} frames → {a.video}" if a.video else ""))
