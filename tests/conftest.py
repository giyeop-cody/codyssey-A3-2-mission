import pathlib, sys
ROOT=pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import pytest

def needs():
    def deco(fn): return pytest.mark.skip(reason='implementation gate not yet recorded')(fn)
    return deco

def gate_record(name): return None
