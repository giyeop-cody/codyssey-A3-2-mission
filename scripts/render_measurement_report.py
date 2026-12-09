"""Render measured tables without copying numbers by hand."""
from pathlib import Path
import json
ROOT = Path(__file__).resolve().parents[1]
NAMES = {'single': '단일 이동', 'cross': '엇갈림', 'pause': '멈춤', 'light': '밝기 변화'}


def table(rows):
    out = ['| 조건 | 구간 수 | ID Switch 평균 [범위] | 추적 실패 평균 [범위] | 놓친 비율 |', '|---|---:|---:|---:|---:|']
    for name, s in rows.items():
        sw, fa = s['id_switch'], s['tracking_failure']
        out.append(f"| {NAMES[name]} | {s['n_trials']} | {sw['mean']} [{sw['min']:.0f}..{sw['max']:.0f}] | "
                   f"{fa['mean']} [{fa['min']:.0f}..{fa['max']:.0f}] | {s['failure_rate_pct']}% |")
    return out


def render():
    m = json.loads((ROOT/'reports/metrics.json').read_text())
    env = json.loads((ROOT/'reports/gates.json').read_text())['environment']
    lines = ['# A3-2 재검증 측정 보고서', '',
             f'환경: {env}. 입력: 공개 영상 MOT17-04·02·09 각 20초(960×540), 직접 검토한 사건 구간(영상마다 단일 10 · 엇갈림 10 · 멈춤 5 · 밝기 변화 5). 검출: MOG2 500/16 + 모폴로지 5×5.', '',
             'ID Switch는 같은 새 ID가 검출된 상태로 5프레임 연속 유지될 때만 센다. 미검출·가림 프레임은 연속성을 끊는다. 정답과 현재 검출 Track은 거리 순서로 일대일 배정한다. missed>0인 보관 Track은 검출 성공이 아니다.',
             '추적 실패는 10프레임 이상 연속 미검출이다. 가시도 ≤0.5 프레임은 제외한다.', '',
             '## MOT17-04 (원문 표 10/10/5/5) — greedy(원형)', ''] + table(m['scenarios'])
    lines += ['', '## MOT17-04 — Hungarian(앱 기본)', ''] + table(m['scenarios_hungarian'])
    lines += ['', '## MOT17-04·02·09 합계 (30/30/15/15) — greedy(원형)', ''] + table(m['scenarios_3videos'])
    lines += ['', '## 짝짓기 비교 (MOT17-02·04·09 각 20초 전체)', '', '| 전략 | ID Switch 합 | 추적 유지율 | 엇갈림 구간 Switch |', '|---|---:|---:|---:|']
    for name, v in m['matching'].items():
        lines.append(f"| {name} | {v} | {m['matching_retention_pct'][name]}% | {m['matching_cross_switch'][name]} |")
    lines += ['', '## ORB 조건별 측정 (MOT17-02 건물 외벽: 1번째 프레임 등록, 300번째 프레임 변형)', '', '| 조건 | 참조 특징점 | good 매칭 | 매칭률 | 인라이어 |', '|---|---:|---:|---:|---:|']
    for s in m['reid']:
        lines.append(f"| {s['condition']} | {s['kp_extracted']} | {s['kp_matched']} | {s['match_rate']*100:.1f}% | {s['inliers']} |")
    lines += ['', '결과는 고전적 방법이 모든 조건에서 ID를 유지한다고 증명하지 않는다. 멈춤·엇갈림·밝기 변화에서 검출 누락과 ID 변경이 남는다. 외형 학습은 위치만 사용하는 매칭의 정보를 보완할 수 있지만, 이 측정은 딥러닝을 직접 검증한 실험이 아니다.', '',
              '원시 로그: [measurement-log.csv](../reports/measurement-log.csv). 전체 결과: [metrics.json](../reports/metrics.json).']
    p = ROOT/'report/measurement-reverification.md'; p.write_text('\n'.join(lines)+'\n'); return p


if __name__ == '__main__': print(render())
