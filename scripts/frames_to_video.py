"""프레임 JPEG 폴더 → mp4 영상. README '영상 전체 내려받기' 에서 curl 로 받은 원본 프레임을 앱에 넣을 영상으로 묶는다.

예) python scripts/frames_to_video.py data/full/MOT17-04/img1 --fps 30 --out data/full/MOT17-04.mp4
    python scripts/frames_to_video.py data/full/MOT20-01 --fps 25 --out data/full/MOT20-01.mp4 --width 960
프레임은 파일 이름(000001.jpg …) 순서로 쓴다. --width 를 주면 비율을 유지해 그 폭으로 줄인다(기본: 원본 크기).
"""
import argparse
from pathlib import Path

import cv2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('frames', help='JPEG 가 들어 있는 폴더 (하위 폴더까지 찾음)')
    ap.add_argument('--fps', type=float, required=True, help='원본 프레임률 (MOT17-04: 30, MOT20: 25 …)')
    ap.add_argument('--out', required=True)
    ap.add_argument('--width', type=int, default=0)
    a = ap.parse_args()
    paths = sorted(Path(a.frames).rglob('*.jpg'), key=lambda p: p.name)
    if not paths:
        raise SystemExit(f'error: JPEG 가 없습니다: {a.frames}')
    first = cv2.imread(str(paths[0]))
    h, w = first.shape[:2]
    if a.width and a.width < w:
        h, w = round(h * a.width / w), a.width
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    vw = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*'mp4v'), a.fps, (w, h))
    for p in paths:
        im = cv2.imread(str(p))
        vw.write(im if im.shape[1] == w else cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA))
    vw.release()
    print(f'{a.out}: {len(paths)} 프레임, {w}x{h}, {a.fps} FPS')


if __name__ == '__main__':
    main()
