"""A3-2 테스트 계약 (2026-10-10 정정).

이전 conftest 의 `needs()` 는 아무 것도 하지 않는 데코레이터였고, README 가 광고한
`MISSION_STRICT=1` 의미("skip 도 실패로")를 구현하는 코드는 어디에도 없었다.
이제:
  - 기본 pytest : reports/* 산출물의 구조·정합성·provenance 를 검사(빠름).
  - MISSION_STRICT=1 : 추가로 single/cross 시나리오 2시도씩 **재계산**해 기록된
    min..max 범위와 대조하고, gates.json 이 measured=True 가 아니면 실패.
"""
import importlib.util
import json
import os
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

_SPEC = importlib.util.spec_from_file_location("a32_synth", ROOT / "data" / "synth.py")
synth = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(synth)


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
    rec = metrics_record()["scenarios"]
    for mode in ("single", "cross"):
        r = ev.measure_scenario(mode, 2)
        for k in ("id_switch", "tracking_failure"):
            lo, hi = rec[mode][k]["min"], rec[mode][k]["max"]
            assert lo <= r[k]["mean"] <= hi, f"MISSION_STRICT 재계산 불일치: {mode}.{k} 재계산 {r[k]['mean']} ∉ [{lo},{hi}]"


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
