"""MOT17 시퀀스(원본 JPEG·GT·seqinfo)를 고정 리비전에서 받아 SHA-256 을 기록한다.

fetch_real_video.py 는 이미 해시가 기록된 04·11 전용이다. 이 스크립트는 다른 시퀀스를 처음 받을 때
해시를 reports/verification-inputs-extra.json 에 남기고, 이후 실행에서는 그 해시로 검증한다.
"""
import argparse, hashlib, json, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REV = '18fea9c0394dafc611032c5d419ff50b2b28af3f'
MANIFEST = ROOT / 'reports/verification-inputs-extra.json'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sequence', required=True)
    ap.add_argument('--frames', type=int, default=600)
    a = ap.parse_args()
    seq = f'MOT17-{a.sequence}-FRCNN'
    base = f'https://huggingface.co/datasets/Morrison1025/MOT17/resolve/{REV}/train/{seq}/'
    root = ROOT / f'data/mot17-{a.sequence}'
    manifest = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else {'revision': REV, 'files': []}
    known = {f['path']: f['sha256'] for f in manifest['files']}

    def get(url):
        for retry in range(5):
            try:
                with urllib.request.urlopen(url, timeout=60) as r:
                    return r.read()
            except Exception:
                if retry == 4:
                    raise
                time.sleep(1 + retry)

    info = get(base + 'seqinfo.ini').decode()
    length = int(next(l.split('=')[1] for l in info.splitlines() if l.startswith('seqLength')))
    n = min(a.frames, length)
    names = ['seqinfo.ini', 'gt/gt.txt'] + [f'img1/{i:06}.jpg' for i in range(1, n + 1)]

    def fetch(name):
        rel = f'data/mot17-{a.sequence}/{name}'
        p = ROOT / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        if p.exists() and rel in known and hashlib.sha256(p.read_bytes()).hexdigest() == known[rel]:
            return None
        data = get(base + name)
        h = hashlib.sha256(data).hexdigest()
        if rel in known and known[rel] != h:
            raise ValueError(f'hash mismatch: {rel}')
        p.write_bytes(data)
        return dict(path=rel, url=base + name, sha256=h, bytes=len(data))

    with ThreadPoolExecutor(max_workers=8) as ex:
        new = [r for r in ex.map(fetch, names) if r]
    paths = {f['path'] for f in manifest['files']}
    manifest['files'] += [r for r in new if r['path'] not in paths]
    manifest['files'].sort(key=lambda f: f['path'])
    MANIFEST.write_text(json.dumps(manifest, indent=1))
    print(f'{seq}: {n} frames ({length} total), {len(new)} new files')


if __name__ == '__main__':
    main()
