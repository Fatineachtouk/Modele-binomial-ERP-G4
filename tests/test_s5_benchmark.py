import csv

import pytest

from src.benchmark import bs_price_pure, crr_pure
from src.pricing import black_scholes, crr_numpy


S0 = 100.0
K = 100.0
T = 1.0
R = 0.05
SIGMA = 0.20


@pytest.mark.parametrize("kind", ["call", "put"])
def test_black_scholes_pure_matches_reference(kind):
    expected = black_scholes(S0, K, T, R, SIGMA, kind)
    actual = bs_price_pure(S0, K, T, R, SIGMA, kind)

    assert actual == pytest.approx(expected, abs=1e-10)


@pytest.mark.parametrize("kind", ["call", "put"])
@pytest.mark.parametrize("american", [False, True])
def test_crr_pure_matches_numpy(kind, american):
    expected = crr_numpy(
        S0, K, T, R, SIGMA,
        N=100,
        kind=kind,
        american=american,
    )

    actual = crr_pure(
        S0, K, T, R, SIGMA,
        N=100,
        kind=kind,
        american=american,
    )

    assert actual == pytest.approx(expected, abs=1e-8)


def test_european_crr_is_close_to_black_scholes():
    crr_price = crr_pure(
        S0, K, T, R, SIGMA,
        N=500,
        kind="call",
        american=False,
    )

    bs_price = bs_price_pure(
        S0, K, T, R, SIGMA,
        kind="call",
    )

    assert abs(crr_price - bs_price) < 0.02


def test_american_put_is_more_expensive_than_european_put():
    european = crr_pure(
        S0, K, T, R, SIGMA,
        N=300,
        kind="put",
        american=False,
    )

    american = crr_pure(
        S0, K, T, R, SIGMA,
        N=300,
        kind="put",
        american=True,
    )

    assert american >= european
    assert american > european


def test_benchmark_csv_has_expected_columns():
    path = "docs/benchmark_resultats_s5.csv"

    with open(path, newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    assert len(rows) == 9

    expected_columns = {
        "Régime",
        "Prix BS",
        "Prix CRR",
        "Prix IA",
        "Écart |IA-CRR|",
        "Temps CRR (ms)",
        "Temps IA (ms)",
        "Accélération",
    }

    assert set(rows[0]) == expected_columns


def test_benchmark_ia_difference_is_small():
    path = "docs/benchmark_resultats_s5.csv"

    with open(path, newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    for row in rows:
        difference = float(row["Écart |IA-CRR|"])
        assert difference <= 0.01