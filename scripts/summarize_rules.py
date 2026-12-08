"""reports/rules/results.json → reports/rules/SUMMARY.md (정교한 규칙·외형 지문 실험 표)."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / 'reports/rules'


def agg(videos, combo):
    a = dict(missed=0, eligible=0, sw=0, fail=0, nb=0, nf=0)
    for r in videos:
        x = r['results'][combo]
        a['missed'] += x['missed']; a['eligible'] += x['eligible']; a['sw'] += x['id_switch']
        a['fail'] += x['tracking_failure']; a['nb'] += x['n_box']; a['nf'] += x['n_false']
    return a


def cell(a):
    return f"{100 * a['missed'] / a['eligible']:.1f}% / {100 * a['nf'] / max(1, a['nb']):.1f}% / {a['sw']}"


def main():
    d = json.loads((D / 'results.json').read_text())
    V, names = d['videos'], d['names']
    combos = list(d['combos'])
    groups = [('조정용 4개(MOT17-02·04·09, TUD-Stadtmitte)', [r for r in V if r['tuning']]),
              ('조정에 안 쓴 14개', [r for r in V if not r['tuning']]),
              ('  └ 그중 카메라 고정', [r for r in V if not r['tuning'] and r['camera'] == 'static']),
              ('  └ 그중 카메라 이동', [r for r in V if not r['tuning'] and r['camera'] == 'moving']),
              ('전체 18개', V)]
    L = ['# 정교한 규칙 + 외형 지문 실험', '',
         '`scripts/experiment_rules.py` (OpenCV 4.11, 영상당 최대 600프레임, 폭 ≤960). 딥러닝 없음.',
         '칸 = **놓친 비율 / 엉뚱한 곳 박스 / ID Switch 합계**. 엉뚱한 곳 박스는 화면에 표시된 트랙 박스 기준.',
         '규칙과 값은 조정용 4개 영상에서 정했다 — **조정에 안 쓴 14개** 줄이 공정한 평가다.', '',
         '| 조합 | ' + ' | '.join(g for g, _ in groups) + ' |', '|---|' + '---|' * len(groups)]
    for c in combos:
        L.append(f'| {c} {names[c]} | ' + ' | '.join(cell(agg(vs, c)) for _, vs in groups) + ' |')
    # failure-case segments
    L += ['', '## 실패 사례 구간 다시 세기 (MOT17-02·04·09, 검토 완료 구간)', '',
          '조건별 합계: **놓친 프레임 비율 / ID Switch / 추적 실패**. 이 구간들은 조정용 영상에 속한다.', '',
          '| 조합 | single | cross(엇갈림) | pause(멈춤) |', '|---|---|---|---|']
    for c in combos:
        t = {}
        for r in V:
            for e in r.get('events', {}).get(c, {}).values():
                x = t.setdefault(e['condition'], dict(m=0, el=0, sw=0, f=0, n=0))
                x['m'] += e['missed']; x['el'] += e['eligible']; x['sw'] += e['id_switch']; x['f'] += e['tracking_failure']; x['n'] += 1
        L.append(f'| {c} {names[c]} | ' + ' | '.join(
            f"{100 * t[k]['m'] / t[k]['el']:.1f}% / {t[k]['sw']} / {t[k]['f']} ({t[k]['n']}구간)" if k in t else '-'
            for k in ('single', 'cross', 'pause')) + ' |')
    L += ['', '## 영상별 (놓친 비율 / 엉뚱한 곳 박스 / ID Switch)', '',
          '| 영상 | 조정용 | 카메라 | ' + ' | '.join(combos) + ' |', '|---|---|---|' + '---|' * len(combos)]
    for r in V:
        L.append(f"| {r['sequence']} | {'예' if r['tuning'] else ''} | {'이동' if r['camera'] == 'moving' else '고정'} | " +
                 ' | '.join(f"{r['results'][c]['missed_pct']}/{r['results'][c]['false_box_pct']}/{r['results'][c]['id_switch']}" for c in combos) + ' |')
    (D / 'SUMMARY.md').write_text('\n'.join(L) + '\n')
    print('\n'.join(L[:30]))


if __name__ == '__main__':
    main()
