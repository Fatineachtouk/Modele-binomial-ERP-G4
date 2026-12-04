"""Tests S3 (Yasmine) : Black-Scholes et table de convergence."""
import math

import pytest

from src.pricing import black_scholes, convergence_table, crr_numpy

S0, K, T, R, SIGMA = 100.0, 100.0, 1.0, 0.05, 0.2


def test_black_scholes_reference_values():
    assert black_scholes(S0, K, T, R, SIGMA, "call") == pytest.approx(10.4506, abs=1e-3)
    assert black_scholes(S0, K, T, R, SIGMA, "put") == pytest.approx(5.5735, abs=1e-3)


@pytest.mark.parametrize("strike", [80.0, 100.0, 120.0])
def test_black_scholes_put_call_parity(strike):
    c = black_scholes(S0, strike, T, R, SIGMA, "call")
    p = black_scholes(S0, strike, T, R, SIGMA, "put")
    assert c - p == pytest.approx(S0 - strike * math.exp(-R * T), abs=1e-9)


@pytest.mark.parametrize("args", [
    (S0, K, T, R, SIGMA, "straddle"),
    (S0, K, 0.0, R, SIGMA, "call"),
    (S0, K, T, R, 0.0, "call"),
    (-1.0, K, T, R, SIGMA, "put"),
])
def test_black_scholes_invalid_inputs_raise(args):
    with pytest.raises(ValueError):
        black_scholes(*args)


def test_convergence_table_structure():
    rows = convergence_table(S0, K, T, R, SIGMA, "put", Ns=(10, 100, 1000))
    assert [row["n_steps"] for row in rows] == [10, 100, 1000]
    assert all(set(row) == {"n_steps", "price", "error"} for row in rows)


def test_convergence_table_error_decreases():
    rows = convergence_table(S0, K, T, R, SIGMA, "put", Ns=(10, 1000))
    assert rows[-1]["error"] < rows[0]["error"]


@pytest.mark.parametrize("kind", ["call", "put"])
def test_convergence_table_close_to_black_scholes_for_large_n(kind):
    rows = convergence_table(S0, K, T, R, SIGMA, kind, Ns=(1000,))
    assert rows[0]["error"] < 0.01


def test_convergence_table_matches_crr_numpy():
    rows = convergence_table(S0, K, T, R, SIGMA, "call", Ns=(50,))
    assert rows[0]["price"] == pytest.approx(crr_numpy(S0, K, T, R, SIGMA, 50, "call", False))
