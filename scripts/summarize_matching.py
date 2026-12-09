"""reports/matching/results.json → SUMMARY.md (ID 바뀜 합계, 영상별 좋아짐/나빠짐, 검수 이벤트)."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NAMES = {'G': '거리 greedy(원형)', 'H': 'Hungarian(현재 기본)', 'K': '칼만+greedy', 'KH': '칼만+Hungarian',
         'H|height0.5': 'Hungarian+키 비례 거리 제한(키×0.5)', 'H|scene0.5': 'Hungarian+지평선 기반 거리 제한(예상 키×0.5)',
         'H|sg2.0': 'Hungarian+키 비교(2배 넘게 다르면 거부)', 'H|w0.3': 'Hungarian+키 차이 비용(×0.3)',
         'H|o10': 'Hungarian+가려짐 유지(+10프레임)'}
DET = {'A': 'MOG2 검출', 'C': 'HOG+배경 검출'}


def main():
    d = json.loads((ROOT / 'reports/matching/results.json').read_text())
    V, combos = d['videos'], list(d['combos'])
    groups = [('조정용 4', lambda v: v['tuning']), ('평가용 14', lambda v: not v['tuning']),
              ('평가용·고정 카메라', lambda v: not v['tuning'] and v['camera'] == 'static'),
              ('평가용·이동 카메라', lambda v: not v['tuning'] and v['camera'] == 'moving'), ('전체 18', lambda v: True)]
    L = ['# 짝짓기·인물 구분 규칙 실측 (18개 영상)', '',
         '같은 검출 결과 위에서 추적기만 바꿔 잰 ID 바뀜 합계. 놓침·헛박스는 추적기와 무관(모든 검출이 박스로 표시)해서 행마다 같다.',
         '규칙 값은 조정용 4개에서만 골랐다(`reports/matching/tuning_grid.json`). 괄호는 Hungarian 대비 변화.', '']
    for det in 'AC':
        base = f'{det}|H'
        miss = sum(v['results'][base]['missed'] for v in V) / sum(v['results'][base]['eligible'] for v in V) * 100
        fb = sum(v['results'][base]['n_false'] for v in V) / sum(v['results'][base]['n_box'] for v in V) * 100
        L += [f'## {DET[det]} (놓침 {miss:.1f}% · 헛박스 {fb:.1f}%, 18개 합)', '',
              '| 추적기 | ' + ' | '.join(g for g, _ in groups) + ' | 평가용 14개 중 좋아짐/나빠짐 |',
              '|---|' + '---:|' * len(groups) + '---|']
        for c in [c for c in combos if c.startswith(det + '|')]:
            cells = []
            for _, f in groups:
                x = sum(v['results'][c]['id_switch'] for v in V if f(v))
                y = sum(v['results'][base]['id_switch'] for v in V if f(v))
                cells.append(f'{x}' if c == base else f'{x} ({100 * (x - y) / y:+.1f}%)')
            held = [v for v in V if not v['tuning']]
            b = sum(v['results'][c]['id_switch'] < v['results'][base]['id_switch'] for v in held)
            w = sum(v['results'][c]['id_switch'] > v['results'][base]['id_switch'] for v in held)
            L.append(f'| {NAMES[c.split("|", 1)[1]]} | ' + ' | '.join(cells) + f' | {"—" if c == base else f"{b} / {w}"} |')
        L.append('')
    L += ['## 직접 검수한 이벤트(MOT17-02·04·09, 교차 30·멈춤 15·단독 30구간): ID 바뀜 합', '',
          '| 추적기 | 교차 | 멈춤 | 단독 |', '|---|---:|---:|---:|']
    for c in combos:
        t = {}
        for v in V:
            for e in v['events'].get(c, {}).values():
                t[e['condition']] = t.get(e['condition'], 0) + e['id_switch']
        L.append(f'| {DET[c[0]]} · {NAMES[c.split("|", 1)[1]]} | {t.get("cross", 0)} | {t.get("pause", 0)} | {t.get("single", 0)} |')
    (ROOT / 'reports/matching/SUMMARY.md').write_text('\n'.join(L) + '\n')


if __name__ == '__main__':
    main()
