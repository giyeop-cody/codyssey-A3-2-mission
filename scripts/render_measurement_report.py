"""Render measured tables without copying numbers by hand."""
from pathlib import Path
import json
ROOT = Path(__file__).resolve().parents[1]

def render():
    m = json.loads((ROOT/'reports/metrics.json').read_text())
    env = json.loads((ROOT/'reports/gates.json').read_text())['environment']
    lines = ['# A3-2 재검증 측정 보고서', '', f'환경: {env}. 원문 시행 횟수 10/10/5/5. 합성 측정이다. 실제 영상 결과는 analysis.md §6·§8, 학습자 본인 측정은 미완료(docs/learner-self-measurement.md).', '',
             'ID Switch는 같은 새 ID가 검출된 상태로 5프레임 연속 유지될 때만 센다. 미검출·가림 프레임은 연속성을 끊는다. truth와 현재 검출 track은 거리 순서로 일대일 배정한다. missed>0인 보관 track은 검출 성공이 아니다.',
             '추적 실패는 10프레임 이상 미검출 사건이며 영상 끝까지 이어진 사건도 포함한다. trailing은 총 실패 중 끝까지 미검출인 사건의 부분집합으로 중복 합산하지 않는다. 가림≥50%는 실패 분모에서 제외한다.', '',
             '| 조건 | 시행 | ID Switch 평균 | 실패 사건 평균 | 그중 trailing | 미검출 객체-프레임 비율 |', '|---|---:|---:|---:|---:|---:|']
    for name,s in m['scenarios'].items():
        lines.append(f"| {name} | {s['n_trials']} | {s['id_switch']['mean']} | {s['tracking_failure']['mean']} | {s['trailing']['mean']} | {s['failure_rate_pct']['mean']}% |")
    lines += ['', '## 동일 cross 입력의 매칭 전략', '', '| 전략 | ID Switch 평균 |', '|---|---:|']
    for name,v in m['matching'].items():lines.append(f'| {name} | {v} |')
    lines += ['', '## ORB 조건별 측정', '', '| 조건 | 참조 특징점 | good 매칭 | 매칭률 | 인라이어 |', '|---|---:|---:|---:|---:|']
    for s in m['reid']:lines.append(f"| {s['condition']} | {s['kp_extracted']} | {s['kp_matched']} | {s['match_rate']*100:.1f}% | {s['inliers']} |")
    lines += ['', '결과는 고전적 방법이 모든 조건에서 ID를 유지한다고 증명하지 않는다. 정지·조명·가림에서 검출 누락과 ID 변경이 남는다. 외형 학습은 위치만 사용하는 매칭의 정보를 보완할 수 있지만, 이 측정은 딥러닝을 직접 검증한 실험이 아니다.', '',
              '원시 로그: [measurement-log.csv](../reports/measurement-log.csv). 전체 결과: [metrics.json](../reports/metrics.json).']
    p=ROOT/'report/measurement-reverification.md';p.write_text('\n'.join(lines)+'\n');return p

if __name__=='__main__': print(render())
