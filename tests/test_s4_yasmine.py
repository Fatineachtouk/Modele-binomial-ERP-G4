"""Tests S4 (Yasmine) : balayage de N (src/pricing.py et version Odoo en Python pur)."""
import importlib.util
from pathlib import Path

import pytest

from src.pricing import black_scholes, crr_numpy, parse_n_list, sweep_N

S0, K, T, R, SIGMA = 100.0, 100.0, 1.0, 0.05, 0.2
PURE_PATH = Path(__file__).resolve().parents[1] / "odoo_addons" / "cours_derives" / "models" / "pricing_pure.py"


def _load_pure():
    spec = importlib.util.spec_from_file_location("pricing_pure", PURE_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_parse_n_list_accepts_several_separators_and_sorts():
    assert parse_n_list("100, 10;50 10") == [10, 50, 100]


@pytest.mark.parametrize("bad", ["", "   ", "abc", "10, -5", "0", "3.5"])
def test_parse_n_list_rejects_invalid_text(bad):
    with pytest.raises(ValueError):
        parse_n_list(bad)


def test_sweep_N_structure_and_decreasing_error():
    rows = sweep_N(S0, K, T, R, SIGMA, "put", False, [10, 100, 1000])
    assert [x["n_steps"] for x in rows] == [10, 100, 1000]
    assert all(set(x) == {"n_steps", "price", "error"} for x in rows)
    assert rows[-1]["error"] < rows[0]["error"]


def test_sweep_N_accepts_a_text_list():
    rows = sweep_N(S0, K, T, R, SIGMA, "call", False, "20, 50")
    assert [x["n_steps"] for x in rows] == [20, 50]


def test_sweep_N_american_put_is_above_european_put():
    eu = sweep_N(S0, K, T, R, SIGMA, "put", False, [100])[0]["price"]
    am = sweep_N(S0, K, T, R, SIGMA, "put", True, [100])[0]["price"]
    assert am > eu


def test_pure_python_tree_matches_numpy_version():
    pure = _load_pure()
    for kind in ("call", "put"):
        for american in (False, True):
            assert pure.crr_tree(S0, K, T, R, SIGMA, 120, kind, american) == pytest.approx(
                crr_numpy(S0, K, T, R, SIGMA, 120, kind, american), abs=1e-9)


def test_pure_python_black_scholes_matches_src_version():
    pure = _load_pure()
    for kind in ("call", "put"):
        assert pure.black_scholes(S0, K, T, R, SIGMA, kind) == pytest.approx(
            black_scholes(S0, K, T, R, SIGMA, kind), abs=1e-12)


def test_pure_python_sweep_matches_src_sweep():
    pure = _load_pure()
    a = pure.sweep_n(S0, K, T, R, SIGMA, "put", True, "10, 50, 100")
    b = sweep_N(S0, K, T, R, SIGMA, "put", True, [10, 50, 100])
    assert [x["n_steps"] for x in a] == [x["n_steps"] for x in b]
    for x, y in zip(a, b):
        assert x["price"] == pytest.approx(y["price"], abs=1e-9)
        assert x["error"] == pytest.approx(y["error"], abs=1e-9)


def test_pure_python_tree_rejects_bad_inputs():
    pure = _load_pure()
    with pytest.raises(ValueError):
        pure.crr_tree(S0, K, T, R, SIGMA, 0, "put", False)
    with pytest.raises(ValueError):
        pure.crr_tree(S0, K, T, R, SIGMA, 10, "straddle", False)


def test_sweep_wizard_python_file_compiles():
    import py_compile
    py_compile.compile(str(PURE_PATH.parent / "sweep_wizard.py"), doraise=True)


def test_sweep_wizard_view_is_valid_xml_with_the_button():
    import xml.etree.ElementTree as ET
    root = ET.parse(PURE_PATH.parents[1] / "views" / "sweep_wizard_views.xml").getroot()
    assert root.tag == "odoo"
    assert any(b.get("name") == "action_sweep" for b in root.iter("button"))
