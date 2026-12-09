"""A3-2 테스트 계약.

  - 기본 pytest : reports/* 산출물의 구조·정합성·provenance 를 검사(빠름).
  - MISSION_STRICT=1 : 추가로 MOT17-04 사건 구간(30개)을 실제 영상에서 **재계산**해 metrics.json 의
    조건별 표와 대조하고, gates.json 이 measured=True 가 아니면 실패. 영상(data/mot17-04)이 없으면 실패한다
    (python scripts/fetch_mot17.py 로 받는다).
"""
import json
import os
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def gates_record():
    p = ROOT / "reports" / "gates.json"
    assert p.exists(), "reports/gates.json 필요 — `python -m src.evaluate` 로 생성"
    return json.loads(p.read_text(encoding="utf-8"))


def metrics_record():
    p = ROOT / "reports" / "metrics.json"
    assert p.exists(), "reports/metrics.json 필요 — `python -m src.evaluate` 로 생성"
    return json.loads(p.read_text(encoding="utf-8"))


_PARITY_DONE = {"done": False}


def strict_parity():
    """MISSION_STRICT=1 재계산 대조(세션 1회)."""
    if _PARITY_DONE["done"]:
        return
    _PARITY_DONE["done"] = True
    g = gates_record()
    assert g.get("measured") is True, "MISSION_STRICT: gates.json 이 measured=True 가 아니다(하드코딩 시대 산출물)"
    from src import evaluate as ev
    assert ev.data_available([ev.MAIN_SEQ]), "MISSION_STRICT: data/mot17-04 필요 (python scripts/fetch_mot17.py)"
    rec = metrics_record()["scenarios"]
    got = ev.condition_table(ev.run_sequence(ev.MAIN_SEQ, ("greedy",))["greedy"]["events"])
    for mode in ev.CONDITIONS:
        for k in ("id_switch", "tracking_failure"):
            assert got[mode][k] == rec[mode][k], f"MISSION_STRICT 재계산 불일치: {mode}.{k} {got[mode][k]} != {rec[mode][k]}"
        assert got[mode]["missed_object_frames"] == rec[mode]["missed_object_frames"], mode


def needs():
    def deco(fn):
        def wrapped():
            if os.environ.get("MISSION_STRICT"):
                strict_parity()
            return fn()
        wrapped.__name__ = fn.__name__
        wrapped.__doc__ = fn.__doc__
        return wrapped
    return deco
