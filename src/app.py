import argparse, csv, time, cv2
from pathlib import Path
from .bgsubtract import create_mog2
from .detector import clean_mask, to_bboxes
from .tracker import Tracker
from .reid import orb_match


def make_state(reference=None, zone=None, detector="mog2", tracker="position", match="hungarian"):
    """GUI 와 무관한 파이프라인 상태(배경모델·트래커·참조이미지·FPS 타임스탬프)를 만든다.

    detector: "mog2"(기본, 과제 원형) 또는 "hybrid"(HOG 보행자 검출 + 배경 차분, src/people.py).
    tracker: "position"(기본, 중심 거리 greedy) · "hold"(위치 + 지문으로 확인한 멈춤 유지) ·
             "fingerprint"(위치+외형 지문 매칭 + 멈춤 유지). src/appearance.py

    match: 검출↔Track 짝짓기. "hungarian"(기본, NumPy 직접 구현 src/matcher.py — 보너스 1) ·
           "greedy"(과제 원형, 가장 가까운 쌍부터) · "iou" · "kalman"(cv2.KalmanFilter 예측 위치 + greedy) · "kalman_hungarian"(예측 위치 + Hungarian).
           hold/fingerprint 추적기는 hungarian·greedy 만 지원한다.

    zone: (x1, y1, x2, y2) 침입 감지 구역(보너스). None 이면 비활성.
    """
    ref = cv2.imread(reference, cv2.IMREAD_GRAYSCALE) if reference else None
    if detector not in ("mog2", "hybrid"):
        raise ValueError(f"알 수 없는 검출기: {detector}")
    if tracker not in ("position", "hold", "fingerprint"):
        raise ValueError(f"알 수 없는 추적기: {tracker}")
    if match not in ("hungarian", "greedy", "iou", "kalman", "kalman_hungarian"):
        raise ValueError(f"알 수 없는 매칭: {match}")
    if tracker != "position" and match not in ("hungarian", "greedy"):
        raise ValueError(f"{tracker} 추적기는 hungarian·greedy 매칭만 지원합니다")
    tr = Tracker(match="hungarian_manual" if match == "hungarian" else match)
    if tracker == "hold":
        from .appearance import FingerprintTracker
        tr = FingerprintTracker(hold=True, w_app=0.0, app_gate=1.0, reid_gate=1.0, reid_dist=50, assign=match)
    elif tracker == "fingerprint":
        from .appearance import FingerprintTracker
        tr = FingerprintTracker(hold=True, assign=match)
    hybrid = None
    if detector == "hybrid":
        from .people import HybridDetector
        hybrid = HybridDetector()
    return {"sub": create_mog2(), "hybrid": hybrid, "tr": tr, "ref": ref, "last": [time.perf_counter()],
            "zone": tuple(zone) if zone else None, "frame": 0,
            # 재인식 로그(태스크 T11): 타겟 등장·소실·연결된 Track ID 변경 시점
            "reid_events": [], "target_prev": None, "target_ids": [],
            # 침입 로그(보너스): 구역에 들어온 Track ID 와 첫 진입 프레임
            "intrusion_events": [], "inside_prev": set()}


def _contains(box, pt):
    x1, y1, x2, y2 = box
    return x1 <= pt[0] <= x2 and y1 <= pt[1] <= y2


def _log_reid(state, found, center, tracks):
    """타겟이 나타나거나 사라지거나, 연결된 Track ID 가 바뀔 때만 한 줄 기록한다."""
    tid = None
    if found and center is not None:
        hits = [t for t in tracks if t.missed == 0 and _contains(t.bbox, center)]
        if hits:
            tid = min(hits, key=lambda t: (t.bbox[2] - t.bbox[0]) * (t.bbox[3] - t.bbox[1])).id
    cur = (found, tid)
    prev = state["target_prev"]
    if cur == prev:
        return
    if not found and (prev is None or not prev[0]):
        state["target_prev"] = cur   # 한 번도 보이지 않은 상태 → 'lost' 아님
        return
    if found and (prev is None or not prev[0]):
        event = "found"
    elif not found:
        event = "lost"
    elif tid is None:
        event = "untracked"      # 타겟은 보이지만 연결된 Track 이 없음(정지→배경 흡수 등)
    else:
        event = "track_changed"
    reused = tid is not None and tid in state["target_ids"]
    if tid is not None and not reused:
        state["target_ids"].append(tid)
    state["reid_events"].append({
        "frame": state["frame"], "event": event, "track_id": "" if tid is None else tid,
        # 같은 타겟에 예전 ID 가 다시 붙었는지(재사용) / 새 ID 가 붙었는지
        "id_status": "" if tid is None else ("reused" if reused else "new"),
        "center": "" if center is None else f"{center[0]:.1f},{center[1]:.1f}"})
    state["target_prev"] = cur


def _check_zone(state, tracks):
    zone = state["zone"]
    inside = {t.id for t in tracks if t.missed == 0 and _contains(zone, t.center)}
    for tid in sorted(inside - state["inside_prev"]):
        state["intrusion_events"].append({"frame": state["frame"], "event": "enter", "track_id": tid})
        print(f'[경고] 침입 감지: ID {tid} 가 구역에 들어왔습니다 (frame {state["frame"]})')
    for tid in sorted(state["inside_prev"] - inside):
        state["intrusion_events"].append({"frame": state["frame"], "event": "exit", "track_id": tid})
    state["inside_prev"] = inside
    return inside


def zone_mouse_handler(state):
    """보너스 2: 마우스로 침입 구역 지정. 왼쪽 버튼 드래그 = 사각형 구역, 오른쪽 클릭 = 구역 해제.
    cv2.setMouseCallback 에 넘기는 콜백을 돌려준다(헤드리스 테스트를 위해 분리)."""
    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            state["drag"] = (x, y)
        elif event == cv2.EVENT_LBUTTONUP and state.get("drag"):
            x0, y0 = state.pop("drag")
            x1, x2, y1, y2 = min(x0, x), max(x0, x), min(y0, y), max(y0, y)
            if x2 - x1 >= 5 and y2 - y1 >= 5:
                state["zone"] = (x1, y1, x2, y2)
                state["inside_prev"] = set()
                state["intrusion_events"].append({"frame": state["frame"], "event": "zone_set",
                                                  "track_id": f"{x1},{y1},{x2},{y2}"})
                print(f'침입 구역 설정: {x1},{y1},{x2},{y2}')
        elif event == cv2.EVENT_RBUTTONDOWN:
            state["zone"] = None
            state["inside_prev"] = set()
    return on_mouse


def process_frame(frame, state):
    """1프레임 처리 — 입출력/표시와 분리해 헤드리스 테스트 가능.

    반환: (오버레이 프레임, tracks, fps, found)
      - tracks: 이번 프레임의 Track 목록(bbox·ID·궤적 포함)
      - fps: 현재 프레임 레이트
      - found: 참조 물체(reference) 매칭 성공 여부 → 화면에 'TARGET DETECTED' 표시
    재인식·침입 이벤트는 state['reid_events']·state['intrusion_events'] 에 누적된다.
    """
    sub, tr, ref, last = state["sub"], state["tr"], state["ref"], state["last"]
    state["frame"] += 1
    now = time.perf_counter()
    fps = 1.0 / max(now - last[0], 1e-6)
    last[0] = now
    if state.get("hybrid") is not None:
        dets = [(*b, 1.0) for b in state["hybrid"](frame)]
    else:
        dets = to_bboxes(clean_mask(sub.apply(frame)))
    tracks = tr.update(dets) if isinstance(tr, Tracker) else tr.update(dets, frame)
    out = frame.copy()
    inside = _check_zone(state, tracks) if state["zone"] else set()
    for t in tracks:
        x1, y1, x2, y2 = t.bbox
        color = (0, 0, 255) if t.id in inside else (0, 255, 0)
        cv2.rectangle(out, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
        cv2.putText(out, f'ID {t.id}', (int(x1), int(y1) - 5), 0, .6, color, 2)
        for a, b in zip(t.recent, t.recent[1:]):
            cv2.line(out, (int(a[1]), int(a[2])), (int(b[1]), int(b[2])), (255, 0, 0), 2)
    if state["zone"]:
        zx1, zy1, zx2, zy2 = (int(v) for v in state["zone"])
        cv2.rectangle(out, (zx1, zy1), (zx2, zy2), (0, 0, 255), 2)
        if inside:
            ids = ','.join(str(i) for i in sorted(inside))
            cv2.putText(out, f'INTRUSION: ID {ids}', (10, 80), 0, .7, (0, 0, 255), 2)
    found = False
    if ref is not None:
        r = orb_match(ref, cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
        found = r["found"]
        _log_reid(state, found, r.get("center"), tracks)
        cv2.putText(out, 'TARGET DETECTED' if found else 'TARGET --', (10, 55), 0, .8, (0, 255, 255), 2)
    cv2.putText(out, f'FPS: {fps:.1f}', (10, 30), 0, .7, (0, 255, 0), 2)
    return out, tracks, fps, found


def snapshot_path(frame_no, directory='.'):
    """스냅샷마다 다른 파일명(시각+프레임 번호) — 이전 스냅샷을 덮어쓰지 않는다."""
    stamp = time.strftime('%Y%m%d-%H%M%S')
    base = Path(directory) / f'snapshot-{stamp}-f{frame_no:06d}.jpg'
    p, n = base, 1
    while p.exists():
        p = base.with_name(f'{base.stem}-{n}.jpg')
        n += 1
    return p


def write_event_log(path, rows, fields):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    return p


def run(path, output=None, reference=None, zone=None, reid_log=None, zone_log=None,
        snapshot_dir='.', detector='mog2', tracker='position', match='hungarian'):
    cap = cv2.VideoCapture(0 if path == '0' else path)
    state = make_state(reference, zone, detector, tracker, match)
    writer = None
    paused, out, mouse_ready = False, None, False
    try:
        if not cap.isOpened():
            raise ValueError(f"입력을 열 수 없습니다: {path}")
        while True:
            if not paused:
                ok, frame = cap.read()
                if not ok:
                    break
                out, tracks, fps, found = process_frame(frame, state)
                if output and writer is None:
                    writer = cv2.VideoWriter(output, cv2.VideoWriter_fourcc(*'mp4v'),
                                             cap.get(cv2.CAP_PROP_FPS) or 25,
                                             (frame.shape[1], frame.shape[0]))
                    if not writer.isOpened():
                        raise ValueError(f"출력을 열 수 없습니다: {output}")
                if writer:
                    writer.write(out)
            cv2.imshow('A3-2', out)
            if not mouse_ready:  # 창이 생긴 뒤 한 번만: 마우스 드래그로 침입 구역 지정(보너스 2)
                cv2.setMouseCallback('A3-2', zone_mouse_handler(state))
                mouse_ready = True
            k = cv2.waitKey(30 if paused else 1) & 255
            if k == ord('q'):
                break
            if k == ord('s'):
                sp = snapshot_path(state['frame'], snapshot_dir)
                if cv2.imwrite(str(sp), out):
                    print(f'스냅샷 저장: {sp}')
                else:
                    print('스냅샷 저장 실패')
            if k == ord('p'):
                paused = not paused
                state['last'][0] = time.perf_counter()
    finally:
        cap.release()
        if writer:
            writer.release()
        cv2.destroyAllWindows()
        if reid_log and reference:
            write_event_log(reid_log, state['reid_events'],
                            ['frame', 'event', 'track_id', 'id_status', 'center'])
        if zone_log and (zone or state['intrusion_events']):
            write_event_log(zone_log, state['intrusion_events'], ['frame', 'event', 'track_id'])
    return state


def _zone_arg(text):
    v = [int(x) for x in text.split(',')]
    if len(v) != 4 or v[0] >= v[2] or v[1] >= v[3]:
        raise argparse.ArgumentTypeError('--zone 은 x1,y1,x2,y2 (x1<x2, y1<y2)')
    return tuple(v)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--input', default='0')
    p.add_argument('--output')
    p.add_argument('--reference')
    p.add_argument('--zone', type=_zone_arg, help='침입 감지 구역 x1,y1,x2,y2')
    p.add_argument('--reid-log', help='재인식 이벤트 CSV (예: reports/reid-log.csv)')
    p.add_argument('--zone-log', help='침입 이벤트 CSV (예: reports/zone-log.csv)')
    p.add_argument('--snapshot-dir', default='.')
    p.add_argument('--detector', choices=['mog2', 'hybrid'], default='mog2',
                   help='hybrid = HOG 보행자 검출 + 배경 차분(정확도↑, 속도 약 1/10, OpenCV 4.x 필요)')
    p.add_argument('--tracker', choices=['position', 'hold', 'fingerprint'], default='position',
                   help='hold = 지문으로 확인한 멈춤 유지(권장), fingerprint = 외형 지문 매칭 + 멈춤 유지')
    p.add_argument('--match', choices=['hungarian', 'greedy', 'iou', 'kalman', 'kalman_hungarian'], default='hungarian',
                   help='hungarian = NumPy 직접 구현 Hungarian(기본), greedy = 과제 원형(가장 가까운 쌍부터)')
    a = p.parse_args()
    run(a.input, a.output, a.reference, a.zone, a.reid_log, a.zone_log, a.snapshot_dir, a.detector, a.tracker,
        a.match)
