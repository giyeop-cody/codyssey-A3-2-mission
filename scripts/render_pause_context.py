"""Render every context frame of pause candidates for visual qualification.

Use a fixed crop over each complete context, so camera/target motion remains
visible. Ground-truth rectangles identify the target; they do not certify a stop.
"""
from pathlib import Path
import json
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

def render():
    review = json.loads((ROOT/'reports/manual-review/reviewed.json').read_text(encoding='utf-8'))
    gt = np.loadtxt(ROOT/'data/mot17-04/gt/gt.txt', delimiter=',')
    dest = ROOT/'reports/manual-review/pause-context'
    dest.mkdir(parents=True, exist_ok=True)
    for event in review['events']:
        if event['condition'] != 'pause':
            continue
        start, end = min(event['context_frames']), max(event['context_frames'])
        rows = gt[(gt[:,1] == event['ids'][0]) & (gt[:,0] >= start) & (gt[:,0] <= end)]
        x0 = max(0, int(rows[:,2].min())-60)
        y0 = max(0, int(rows[:,3].min())-40)
        x1 = int((rows[:,2]+rows[:,4]).max())+60
        y1 = int((rows[:,3]+rows[:,5]).max())+40
        tiles = []
        for frame in range(start, end+1):
            im = cv2.imread(str(ROOT/f'data/mot17-04/img1/{frame:06}.jpg'))
            if im is None:
                raise ValueError(f'Missing frame {frame}')
            row = rows[rows[:,0] == frame]
            if len(row) != 1:
                raise ValueError(f'Missing/duplicate target at {frame}')
            x,y,w,h = row[0,2:6].astype(int)
            cv2.rectangle(im, (x,y), (x+w,y+h), (0,255,0), 2)
            tile = cv2.resize(im[y0:y1,x0:x1], (180,200))
            cv2.putText(tile, f'{frame} G{event["ids"][0]}', (4,18),
                        cv2.FONT_HERSHEY_SIMPLEX,.48,(0,0,255),1,cv2.LINE_AA)
            tiles.append(tile)
        while len(tiles) % 10:
            tiles.append(np.full_like(tiles[0],255))
        sheet = np.vstack([np.hstack(tiles[i:i+10]) for i in range(0,len(tiles),10)])
        path = dest/f'{event["event_id"]}.jpg'
        if not cv2.imwrite(str(path),sheet):
            raise RuntimeError(f'Could not write {path}')
        print(path,flush=True)

if __name__ == '__main__':
    render()
