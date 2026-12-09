"""화면 전체에서 등록 물체 찾기 — 앱처럼 매 프레임 960×540 전체에서 ORB 매칭할 때 몇 프레임에서 찾는가.

등록 사진: MOT17-02 1번째 프레임의 건물 외벽 / MOT17-11 301번째 프레임의 전광판(재인식 시연과 같은 자리).
ORB 특징점 수(nfeatures) 500(앱 기본)과 2000 을 비교한다. 결과: reports/reid-fullframe.json
"""
import json, sys, time
from pathlib import Path
import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.reid import orb_match  # noqa: E402

CASES = {'MOT17-02 건물 외벽 (고정 카메라)': ('MOT17-02-FRCNN_960x540_20s.mp4', 0, (80, 0, 220, 140)),
         'MOT17-11 전광판 (카메라 이동)': ('MOT17-11-FRCNN_960x540_20s.mp4', 300, (760, 0, 960, 120))}


def gray_frames(name):
    cap = cv2.VideoCapture(str(ROOT / 'videos' / name))
    out = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        out.append(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY))
    return out


def main():
    res = {}
    for label, (video, fi, (x1, y1, x2, y2)) in CASES.items():
        fr = gray_frames(video)
        ref = fr[fi][y1:y2, x1:x2]
        for nf in (500, 2000):
            t = time.perf_counter()
            hits = [i + 1 for i, f in enumerate(fr) if orb_match(ref, f, nfeatures=nf)['found']]
            ms = (time.perf_counter() - t) * 1000 / len(fr)
            res.setdefault(label, {})[f'nfeatures={nf}'] = dict(
                frames=len(fr), found_frames=len(hits), first=hits[0] if hits else None,
                last=hits[-1] if hits else None, ms_per_frame=round(ms, 1))
    (ROOT / 'reports/reid-fullframe.json').write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == '__main__':
    main()
