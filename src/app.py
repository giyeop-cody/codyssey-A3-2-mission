import argparse, time, cv2
from .bgsubtract import create_mog2
from .detector import clean_mask, to_bboxes
from .tracker import Tracker
from .reid import orb_match


def make_state(reference=None):
    """GUI 와 무관한 파이프라인 상태(배경모델·트래커·참조이미지·FPS 타임스탬프)를 만든다."""
    ref = cv2.imread(reference, cv2.IMREAD_GRAYSCALE) if reference else None
    return {"sub": create_mog2(), "tr": Tracker(), "ref": ref, "last": [time.perf_counter()]}


def process_frame(frame, state):
    """1프레임 처리 — 입출력/표시와 분리해 헤드리스 테스트 가능.

    반환: (오버레이 프레임, tracks, fps, found)
      - tracks: 이번 프레임의 Track 목록(bbox·ID·궤적 포함)
      - fps: 현재 프레임 레이트
      - found: 참조 물체(reference) 매칭 성공 여부 → 화면에 'TARGET DETECTED' 표시
    """
    sub, tr, ref, last = state["sub"], state["tr"], state["ref"], state["last"]
    now = time.perf_counter()
    fps = 1.0 / max(now - last[0], 1e-6)
    last[0] = now
    mask = clean_mask(sub.apply(frame))
    tracks = tr.update(to_bboxes(mask))
    out = frame.copy()
    for t in tracks:
        x1, y1, x2, y2 = t.bbox
        cv2.rectangle(out, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
        cv2.putText(out, f'ID {t.id}', (int(x1), int(y1) - 5), 0, .6, (0, 255, 0), 2)
        for a, b in zip(t.recent, t.recent[1:]):
            cv2.line(out, (int(a[1]), int(a[2])), (int(b[1]), int(b[2])), (255, 0, 0), 2)
    found = False
    if ref is not None:
        r = orb_match(ref, cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
        found = r["found"]
        cv2.putText(out, 'TARGET DETECTED' if found else 'TARGET --', (10, 55), 0, .8, (0, 255, 255), 2)
    cv2.putText(out, f'FPS: {fps:.1f}', (10, 30), 0, .7, (0, 255, 0), 2)
    return out, tracks, fps, found


def run(path, output=None, reference=None):
    cap = cv2.VideoCapture(0 if path == '0' else path)
    state = make_state(reference)
    writer = None
    paused, out = False, None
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
            k = cv2.waitKey(30 if paused else 1) & 255
            if k == ord('q'):
                break
            if k == ord('s') and not cv2.imwrite('snapshot.jpg', out):
                print('스냅샷 저장 실패')
            if k == ord('p'):
                paused = not paused
                state['last'][0] = time.perf_counter()
    finally:
        cap.release()
        if writer:
            writer.release()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--input', default='0')
    p.add_argument('--output')
    p.add_argument('--reference')
    a = p.parse_args()
    run(a.input, a.output, a.reference)
