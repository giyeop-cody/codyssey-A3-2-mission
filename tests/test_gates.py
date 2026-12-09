"""A3-2 통과 게이트 테스트 — 게이트가 가리키는 산출물의 구조와 provenance 를 직접 검사한다.

판정 근거는 이 레포가 실제 영상(MOT17)에서 실행해 만든 파일(reports/metrics.json · reports/gates.json).
MISSION_STRICT=1 이면 conftest.needs() 가 MOT17-04 사건 구간 재계산 대조를 추가한다.
"""
import sys
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(pathlib.Path(__file__).parent))

from conftest import gates_record, metrics_record, needs  # noqa: E402

SPEC_TRIALS = {"single": 10, "cross": 10, "pause": 5, "light": 5}
SPEC_STRATEGIES = {"greedy", "hungarian", "hungarian_manual", "iou", "kalman", "kalman_hungarian"}
SPEC_REID = {"front", "30deg", "60deg", "30pct occlusion", "50pct occlusion"}


@needs()
def test_01_G1_정의_시행횟수_실측():
    """[G1] Switch·추적실패 정의 문단 + 원문 시행 횟수(10/10/5/5) + measured provenance."""
    g = gates_record()
    m = metrics_record()
    assert g.get("G1") is True
    assert g.get("measured") is True, "gates.json 이 실측 provenance 를 가져야 한다"
    assert "5" in m["definition"]["id_switch"] and "10" in m["definition"]["tracking_failure"]
    got = {k: v["n_trials"] for k, v in m["scenarios"].items()}
    assert got == SPEC_TRIALS, f"원문 표의 테스트 횟수 10/10/5/5 와 다름: {got}"
    assert {k: v["n_trials"] for k, v in m["scenarios_3videos"].items()} == {k: 3 * v for k, v in SPEC_TRIALS.items()}
    assert "MOT17" in g["source"]
    for k, v in m["scenarios"].items():
        for col in ("id_switch", "tracking_failure"):
            assert set(v[col]) >= {"mean", "sd", "min", "max"}


@needs()
def test_02_G2_5전략_동일_시나리오_표():
    """[G2] 6전략(greedy·hungarian·직접구현·iou·kalman·칼만+직접구현) × 같은 실제 영상."""
    g = gates_record()
    m = metrics_record()
    assert g.get("G2") is True
    assert SPEC_STRATEGIES <= set(m["matching"]), f"전략 표 미완: {set(m['matching'])}"


@needs()
def test_03_G3_원문_5조건_매칭률_인라이어():
    """[G3] 원문 5조건(정면·30도·60도·30%·50%) + 추출/매칭/매칭률 + 인라이어."""
    g = gates_record()
    m = metrics_record()
    assert g.get("G3") is True
    conds = {r["condition"]: r for r in m["reid"]}
    assert SPEC_REID <= set(conds)
    for c, r in conds.items():
        assert set(r) >= {"kp_extracted", "kp_matched", "match_rate", "inliers"}, c
