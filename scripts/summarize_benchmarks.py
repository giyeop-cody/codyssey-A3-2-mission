"""reports/benchmarks/*.json 을 표 하나(reports/benchmarks/SUMMARY.md)로 모은다. 숫자는 json 에서만 가져온다."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
B = ROOT / 'reports/benchmarks'


def main():
    allrows = [json.loads(p.read_text()) for p in sorted(B.glob('*.json'))]
    # 같은 원본 프레임(해시 동일)을 쓰는 영상은 하나만 센다 — 가시도 정답이 있는 쪽(MOT17/20)을 남긴다.
    keep, dropped = {}, []
    for r in sorted(allrows, key=lambda r: not r['visibility_available']):
        h = r['frame_sha256_of_concat']
        if h in keep:
            dropped.append((r['sequence'], keep[h]['sequence']))
        else:
            keep[h] = r
    rows = list(keep.values())
    rows.sort(key=lambda r: (r['camera'] != 'static', r['metrics']['failure_rate_pct']))
    L = ['# 여러 공개 영상 자동 측정 요약', '',
         '같은 파이프라인(MOG2 + 모폴로지 5×5 + 윤곽선 + 거리 50px greedy Tracker)과 같은 규칙으로 측정했다.',
         '카메라 고정/이동은 연속 프레임 위상 상관 이동량 중앙값(0.5px/프레임 초과 = 이동)으로 실측했다.', '',
         '| 영상 | 데이터셋 | 카메라 | FPS | 프레임 | 길이(초) | 평균 인원 | 놓친 비율 | ID Switch | 추적 실패 | 박스/프레임 | 오검출 비율 | 처리 ms/프레임 |',
         '|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        m = r['metrics']
        L.append(f"| {r['sequence']} | {r['dataset']} | {'고정' if r['camera'] == 'static' else '이동'} "
                 f"({r['camera_motion_median_px_per_frame']}px) | {r['fps']:g} | {r['frames'][1]} | {r['duration_seconds']} | "
                 f"{r['mean_people_per_frame']} | {m['failure_rate_pct']:.1f}% | {m['id_switch']} | {m['tracking_failure']} | {r['detections_per_frame']} | {r['false_detection_pct']}% | {r['ms_per_frame']} |")
    def agg(sel):
        e = sum(r['metrics']['eligible_object_frames'] for r in sel)
        mi = sum(r['metrics']['missed_object_frames'] for r in sel)
        nd = sum(r['detections_per_frame'] * r['frames'][1] for r in sel)
        fd = sum(r['detections_per_frame'] * r['frames'][1] * r['false_detection_pct'] / 100 for r in sel)
        return len(sel), (100 * mi / e if e else 0), sum(r['metrics']['id_switch'] for r in sel), (100 * fd / nd if nd else 0)
    L += ['', '## 묶음별 합계 (놓친 비율 = 전체 놓친 객체-프레임 ÷ 전체 유효 객체-프레임)', '',
          '| 묶음 | 영상 수 | 놓친 비율 | ID Switch 합 | 오검출 비율 |', '|---|---:|---:|---:|---:|']
    groups = [('카메라 고정', [r for r in rows if r['camera'] == 'static']),
              ('카메라 이동', [r for r in rows if r['camera'] != 'static']),
              ('고정 · 평균 10명 이하', [r for r in rows if r['camera'] == 'static' and r['mean_people_per_frame'] <= 10]),
              ('고정 · 평균 10명 초과', [r for r in rows if r['camera'] == 'static' and r['mean_people_per_frame'] > 10]),
              ('전체', rows)]
    for name, sel in groups:
        n, pct, sw, fp = agg(sel)
        L.append(f'| {name} | {n} | {pct:.1f}% | {sw} | {fp:.1f}% |')
    if dropped:
        L += ['', '## 중복 제외', '', '같은 원본 프레임(해시 동일)이라 한쪽만 셌다(MOT17 이 MOT15 영상을 다시 라벨링해 포함):', '']
        L += [f'- {a} = {b} → {b} 만 사용' for a, b in dropped]
    L += ['', '## 주의', '',
          '- 규칙이 프레임 수 기준(ID Switch 5프레임, 실패 10프레임)이라 7~14fps 영상에서는 같은 규칙이 더 긴 시간을 뜻한다.',
          '- MOT15 정답에는 가시도가 없어 가림 제외 규칙이 적용되지 않는다(놓친 비율이 높게 나올 수 있음).',
          '- 오검출 비율 = 정답 사람(가려진 사람 포함) 중심 50px 안에 아무도 없는 박스 ÷ 전체 박스.',
          '- 정답 중심과 50px 안의 박스를 검출로 친다. 박스가 사람 일부만 잡거나 여러 사람을 합쳐도 검출로 셀 수 있다.',
          '- 출처·라이선스: MOTChallenge MOT15/MOT17/MOT20, CC BY-NC-SA 3.0. 미러와 리비전은 각 json 에 있다.', '']
    (B / 'SUMMARY.md').write_text('\n'.join(L), encoding='utf-8')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
