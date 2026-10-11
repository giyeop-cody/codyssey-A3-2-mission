"""Independent traces derived from taskmap's five/ten-frame definitions."""
from types import SimpleNamespace
import numpy as np
import pytest
from src import evaluate


def measure(monkeypatch, trace, truth=None, occlusion=None):
    class RecordedTracker:
        def __init__(self, **kwargs):
            self.frames = iter(trace)
        def update(self, detections):
            return [SimpleNamespace(id=i, center=c, missed=m) for i, c, m in next(self.frames)]
    monkeypatch.setattr(evaluate, 'Tracker', RecordedTracker)
    n = len(trace)
    truth = truth or [[(0, 0)] for _ in trace]
    occlusion = occlusion or [[0] * len(truth[0]) for _ in trace]
    return evaluate._measure([None] * n, truth, occlusion, [[]] * n, 'greedy')


def test_switch_requires_same_new_id_for_five_consecutive_frames(monkeypatch):
    trace = [[(i, (0, 0), 0)] for i in [1, 2, 3, 2, 3, 2]]
    assert measure(monkeypatch, trace)['id_switch'] == 0
    trace = [[(i, (0, 0), 0)] for i in [1, 2, 2, 2, 2, 2]]
    assert measure(monkeypatch, trace)['id_switch'] == 1


@pytest.mark.parametrize('gap', [[], [(2, (0, 0), 1)]])
def test_missing_frame_breaks_switch_hold(monkeypatch, gap):
    trace = [[(1, (0, 0), 0)]] + [[(2, (0, 0), 0)]] * 3 + [gap] + [[(2, (0, 0), 0)]] * 2
    assert measure(monkeypatch, trace)['id_switch'] == 0


def test_stale_track_is_not_detection_and_trailing_failure_is_counted(monkeypatch):
    trace = [[(1, (0, 0), 0)]] + [[(1, (0, 0), i)] for i in range(1, 11)]
    result = measure(monkeypatch, trace)
    assert result['missed_object_frames'] == 10
    assert result['tracking_failure'] == result['trailing'] == 1


def test_single_track_cannot_cover_two_truth_objects(monkeypatch):
    trace = [[(1, (0, 0), 0)]] * 10
    result = measure(monkeypatch, trace, truth=[[(0, 0), (10, 0)]] * 10)
    assert result['missed_object_frames'] == 10
    assert result['tracking_failure'] == 1


def test_occlusion_breaks_hold_and_excludes_failure(monkeypatch):
    trace = [[(i, (0, 0), 0)] for i in [1, 2, 2, 2, 2, 2, 2]]
    result = measure(monkeypatch, trace, occlusion=[[0], [0], [0], [.5], [0], [0], [0]])
    assert result['id_switch'] == 0
    assert result['occlusion_excluded'] == 1
    assert result['tracking_failure'] == 0


def test_completed_failure_is_not_erased_by_later_occlusion(monkeypatch):
    trace = [[]] * 11
    result = measure(monkeypatch, trace, occlusion=[[0]] * 10 + [[.5]])
    assert result['tracking_failure'] == 1
    assert result['missed_object_frames'] == 10
    assert result['trailing'] == 0
