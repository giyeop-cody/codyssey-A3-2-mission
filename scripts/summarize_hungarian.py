"""greedy(원형) vs 직접 구현 Hungarian — 같은 18개 영상 · 같은 채점 규칙.

입력: reports/rules/results.json (A·C·C3 = greedy)
      reports/hungarian/results_count_max.json (1차 적용판: 짝 개수 최대화 — 실제 영상에서 Switch 증가)
      reports/hungarian/results.json (현재판: '짝 없음' 비용 추가)
출력: reports/hungarian/SUMMARY.md
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAIRS = [('A', 'AH', 'MOG2 · 위치 (과제 원형 검출)'), ('C', 'CH', 'HOG+배경 · 위치'),
         ('C3', 'C3H', 'HOG+배경 · 위치 + 멈춤 유지')]


def load(p):
    return {v['sequence']: v for v in json.loads((ROOT / p).read_text())['videos']}


def agg(vids, combo):
    rs = [v['results'][combo] for v in vids]
    el, mi = sum(r['eligible'] for r in rs), sum(r['missed'] for r in rs)
    nb, nf = sum(r['n_box'] for r in rs), sum(r['n_false'] for r in rs)
    return (round(100 * mi / el, 1), round(100 * nf / nb, 1) if nb else 0.0,
            sum(r['id_switch'] for r in rs), sum(r['tracking_failure'] for r in rs))


def fmt(t):
    return f'{t[0]}% / {t[1]}% / {t[2]:,} / {t[3]:,}'


def events(vids, combo):
    out = {}
    for v in vids:
        for e in v.get('events', {}).get(combo, {}).values():
            c = out.setdefault(e['condition'], [0, 0, 0, 0])
            c[0] += e['missed']; c[1] += e['eligible']; c[2] += e['id_switch']; c[3] += e['tracking_failure']
    return out


def main():
    g, h = load('reports/rules/results.json'), load('reports/hungarian/results.json')
    old = load('reports/hungarian/results_count_max.json')
    ren = lambda d: {k + '_v1': v for k, v in d.items()}
    names = [n for n in g if n in h]
    vids = [{**g[n], 'results': {**g[n]['results'], **h[n]['results'], **ren(old[n]['results'])},
             'events': {**g[n].get('events', {}), **h[n].get('events', {}), **ren(old[n].get('events', {}))}}
            for n in names]
    groups = [('조정 안 한 14개', [v for v in vids if not v['tuning']]),
              ('　└ 카메라 고정', [v for v in vids if not v['tuning'] and v['camera'] == 'static']),
              ('　└ 카메라 이동', [v for v in vids if not v['tuning'] and v['camera'] == 'moving']),
              ('조정용 4개', [v for v in vids if v['tuning']]),
              ('전체 18개', vids)]
    L = ['# greedy(원형) vs 직접 구현 Hungarian', '',
         '`scripts/experiment_rules.py --combos AH,CH,C3H` (OpenCV 4.11, 영상당 최대 600프레임, 폭 ≤960) → '
         '`scripts/summarize_hungarian.py`. 검출은 그대로 두고 **짝짓기만** 바꿨다. greedy 열은 `reports/rules/results.json` 의 A·C·C3.',
         '', '- **Hungarian 1차**: 게이트(50px) 안에서 총거리 최소. 결과적으로 짝의 개수부터 최대화한다 (`results_count_max.json`).',
         "- **Hungarian 현재**: 행·열마다 '짝 없음' 선택지(비용 = 게이트/2 = 25px)를 둔 확장 행렬. 먼 짝 둘보다 가까운 짝 하나 + 짝 없음 둘이 싸면 그쪽을 고른다.",
         '칸 = **놓친 비율 / 엉뚱한 곳 박스 / ID Switch / 추적 실패**.', '']
    for gk, hk, label in PAIRS:
        L += [f'## {label}', '', '| 묶음 | greedy | Hungarian 1차 | Hungarian 현재 |', '|---|---|---|---|']
        for gname, vs in groups:
            L.append(f'| {gname} | {fmt(agg(vs, gk))} | {fmt(agg(vs, hk + "_v1"))} | {fmt(agg(vs, hk))} |')
        L.append('')
    L += ['## 직접 검토한 실패 구간 (MOT17-02·04·09, 놓친 프레임 / Switch / 실패)', '',
          '| 조합 | 단일 | 엇갈림 | 멈춤 |', '|---|---|---|---|']
    for gk, hk, label in PAIRS:
        for k, tag in ((gk, 'greedy'), (hk + '_v1', 'Hungarian 1차'), (hk, 'Hungarian 현재')):
            ev = events(vids, k)
            cells = [f'{100 * ev[c][0] / ev[c][1]:.1f}% / {ev[c][2]} / {ev[c][3]}' if c in ev else '-'
                     for c in ('single', 'cross', 'pause')]
            L.append(f'| {label} · {tag} | ' + ' | '.join(cells) + ' |')
    L += ['', '## 영상별 ID Switch (greedy → Hungarian 1차 → Hungarian 현재)', '',
          '| 영상 | 조정용 | 카메라 | ' + ' | '.join(p[2] for p in PAIRS) + ' |', '|---|---|---|---|---|---|']
    for v in vids:
        cells = [f"{v['results'][a]['id_switch']} → {v['results'][b + '_v1']['id_switch']} → {v['results'][b]['id_switch']}"
                 for a, b, _ in PAIRS]
        L.append(f"| {v['sequence']} | {'예' if v['tuning'] else ''} | {'이동' if v['camera'] == 'moving' else '고정'} | "
                 + ' | '.join(cells) + ' |')
    (ROOT / 'reports/hungarian/SUMMARY.md').write_text('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
