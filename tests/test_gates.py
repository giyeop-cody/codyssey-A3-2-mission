"""A3-2 통과 게이트 테스트 — 자동 생성(hub/tools/gen_mission_repos.py).

각 함수의 docstring 이 곧 검수표다. 조건에 적힌 숫자는 학습기록 레포의 실측값이며,
판정은 **이 레포의 산출물**(reports/*.json, figures/*, *.md)에 대해 내린다.
"""
import json
import pathlib
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
import sys; sys.path.insert(0, str(pathlib.Path(__file__).parent))
from conftest import needs  # noqa: E402

def metric(name):
    f = ROOT / 'reports' / name
    return json.loads(f.read_text(encoding='utf-8')) if f.exists() else None

@needs()
def test_01_G1_Switch_추적실패_정의_문단_재현_커맨드():
    """[G1] Switch·추적실패 정의 문단 + 재현 커맨드 | 근거(학습기록 실측): """
    from conftest import gate_record
    gate_record("G1")

@needs()
def test_02_G2_5전략_동일_시나리오_표():
    """[G2] 5전략 × 동일 시나리오 표 | 근거(학습기록 실측): """
    from conftest import gate_record
    gate_record("G2")

@needs()
def test_03_G3_변형_10종_표_매칭_인라이너_두_열():
    """[G3] 변형 10종 표(매칭·인라이너 **두 열**) | 근거(학습기록 실측): """
    from conftest import gate_record
    gate_record("G3")

