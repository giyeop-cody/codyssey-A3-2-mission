"""reports/improvements/results.json → reports/improvements/SUMMARY.md (개선안 비교표)."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / 'reports/improvements'
NAMES = {'base': '기본(MOG2)', 'shadow': '그림자 제거', 'stab': '카메라 움직임 보정', 'hog': 'HOG만', 'hybrid': 'HOG+배경차분(hybrid)'}
GROUPS = [('static_small', '카메라 고정 · 평균 10명 이하'), ('static_crowd', '카메라 고정 · 평균 10명 초과'),
          ('moving', '카메라 이동'), ('all', '전체')]


def group(r):
    if r['camera'] == 'moving':
        return 'moving'
    return 'static_small' if r['mean_people_per_frame'] <= 10 else 'static_crowd'


def main():
    d = json.loads((D / 'results.json').read_text())
    V = d['variants']
    agg, frames = {}, {}
    for r in d['videos']:
        for g in (group(r), 'all'):
            frames[g] = frames.get(g, 0) + r['frames']
            for v in V:
                x = r['results'][f'{v}/greedy']
                a = agg.setdefault((g, v), dict(missed=0, eligible=0, sw=0, fd=0.0, nd=0.0, ms=0.0, n=0))
                nd = x['det_per_frame'] * r['frames']
                a['missed'] += x['missed']; a['eligible'] += x['eligible']; a['sw'] += x['id_switch']
                a['fd'] += x['false_det_pct'] * nd / 100; a['nd'] += nd; a['ms'] += x['ms_per_frame'] * r['frames']
    n_by = {g: sum(1 for r in d['videos'] if group(r) == g) for g, _ in GROUPS}
    n_by['all'] = len(d['videos'])
    L = ['# 개선안 비교 — 같은 18개 영상 · 같은 규칙 · 검출 방식만 변경', '',
         '`scripts/experiment_improvements.py` 로 측정(OpenCV 4.11, 영상당 최대 600프레임, 폭 ≤960). 딥러닝 없음.',
         '칸 = **놓친 비율 / 엉뚱한 곳 박스 / ID Switch 합계**. 엉뚱한 곳 박스 = 50px 안에 정답 사람이 없는 박스 비율.',
         '카메라 고정·이동은 앞 60프레임의 전역 이동(특징점+RANSAC) 중앙값 > 1px 로 판정했다.', '',
         '## 묶음별', '', '| 묶음 | 영상 | ' + ' | '.join(NAMES[v] for v in V) + ' |', '|---|---:|' + '---|' * len(V)]
    for g, label in GROUPS:
        cells = []
        for v in V:
            a = agg[(g, v)]
            cells.append(f"{100 * a['missed'] / a['eligible']:.1f}% / {100 * a['fd'] / a['nd']:.1f}% / {a['sw']}")
        L.append(f'| {label} | {n_by[g]} | ' + ' | '.join(cells) + ' |')
    L += ['', '## 처리 시간(프레임당 ms, 4코어 CPU에서 영상 4개를 동시에 처리하며 잰 값 — 상대 비교용)', '', '| 방식 | ms/프레임 |', '|---|---:|']
    for v in V:
        L.append(f"| {NAMES[v]} | {agg[('all', v)]['ms'] / frames['all']:.0f} |")
    L += ['', '## 영상별 (놓친 비율 / 엉뚱한 곳 박스 / ID Switch)', '',
          '| 영상 | 카메라(이동 px) | 평균 인원 | ' + ' | '.join(NAMES[v] for v in V) + ' |', '|---|---|---:|' + '---|' * len(V)]
    for r in d['videos']:
        cells = [f"{r['results'][v + '/greedy']['missed_pct']}% / {r['results'][v + '/greedy']['false_det_pct']}% / {r['results'][v + '/greedy']['id_switch']}" for v in V]
        L.append(f"| {r['sequence']} | {'이동' if r['camera'] == 'moving' else '고정'}({r['camera_shift_median_px_first60']}) | {r['mean_people_per_frame']} | " + ' | '.join(cells) + ' |')
    ks = {v: sum(r['results'][f'{v}/kalman']['id_switch'] for r in d['videos']) for v in V}
    gs = {v: sum(r['results'][f'{v}/greedy']['id_switch'] for r in d['videos']) for v in V}
    L += ['', '## 추적기만 바꾸면? (greedy → Kalman, ID Switch 합계)', '', '| 방식 | greedy | Kalman |', '|---|---:|---:|']
    L += [f'| {NAMES[v]} | {gs[v]} | {ks[v]} |' for v in V]
    L += ['', '## 주의', '',
          '- 카메라 판정 기준(1px)은 이 18개 영상의 분포(고정 ≤0.78, 이동 ≥1.10)를 보고 정했다. 다른 영상에서 맞는다는 보장은 없다.',
          '- HOG 는 멀티스레드 부동소수 합산 때문에 실행마다 박스가 아주 조금 달라질 수 있다(재실행 시 ID Switch ±1~3 수준).',
          '- HOG 는 OpenCV 4.x 메인 모듈에만 있다(5.x 기본 패키지에는 없음).']
    (D / 'SUMMARY.md').write_text('\n'.join(L) + '\n')
    print('\n'.join(L[:16]))


if __name__ == '__main__':
    main()
