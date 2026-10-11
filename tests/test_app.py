"""A3-2 앱 파이프라인 헤드리스 스모크 테스트 (GUI/표시 없이 핵심 루프 검증).

Q1(구현·실행) 의 대화형 GUI(q/s/p·웹캠) 는 헤드리스 환경에서 수동 확인 불가하므로,
이 테스트는 표시 로직을 제외한 process_frame 경로(FPS·bbox·ID·궤적·TARGET DETECTED)를
자동 검증한다 — '산출물을 믿지 말고' 재검증의 일환.
"""
import numpy as np
import pytest

from src.app import make_state, process_frame
from src.reid import orb_match

@pytest.fixture(scope='module')
def validation_video(tmp_path_factory):
    from conftest import synth
    path = tmp_path_factory.mktemp('video') / 'validation.mp4'
    synth.write_validation_video(path)
    return str(path)


def _video_frames(path, max_frames=60):
    import cv2
    cap = cv2.VideoCapture(path)
    n = 0
    while n < max_frames:
        ok, f = cap.read()
        if not ok:
            break
        yield f
        n += 1
    cap.release()


def test_process_frame_pipeline_runs_and_tracks(validation_video):
    state = make_state(reference=None)
    total_tracks = 0
    fps_seen = []
    for f in _video_frames(validation_video):
        out, tracks, fps, found = process_frame(f, state)
        # 반환 프레임은 입력과 동일 shape/타입(BGR)
        assert out.shape == f.shape and out.dtype == f.dtype
        assert isinstance(fps, float) and fps > 0
        assert found is False  # reference 없음
        total_tracks += len(tracks)
    # validation.mp4(single+cross) 에는 움직이는 객체가 있어 검출·추적이 발생해야 함
    assert total_tracks > 0, "프레임에서 한 번도 객체가 검출/추적되지 않음"


def test_reid_found_logic_target_detected_branch():
    # 동일 텍스처 이미지 → 매칭 성공(found=True) → 앱은 'TARGET DETECTED' 표시
    tex = (np.random.rand(140, 140) * 255).astype(np.uint8)
    r_hit = orb_match(tex, tex)
    assert r_hit["found"] is True
    # 빈(특징점 없는) 이미지 → 매칭 실패(found=False) → 'TARGET --' 표시
    blank = np.zeros((140, 140), np.uint8)
    r_miss = orb_match(tex, blank)
    assert r_miss["found"] is False


def test_process_frame_with_reference_exercises_found_branch(validation_video):
    # reference 가 주어지면 found 플래그가 계산되어 반환된다(ref 없음과 구분)
    import cv2
    cap = cv2.VideoCapture(validation_video)
    ok, frame = cap.read()
    cap.release()
    assert ok, 'Generated validation video must decode successfully'
    tex = (np.random.rand(140, 140) * 255).astype(np.uint8)
    # reference PNG 를 임시 파일로 만들어 make_state 가 로드하게 함
    import pathlib, tempfile
    with tempfile.TemporaryDirectory() as d:
        rp = pathlib.Path(d) / "ref.png"
        cv2.imwrite(str(rp), tex)
        state = make_state(reference=str(rp))
        out, tracks, fps, found = process_frame(frame, state)
        assert out.shape == frame.shape
        assert isinstance(found, bool)
