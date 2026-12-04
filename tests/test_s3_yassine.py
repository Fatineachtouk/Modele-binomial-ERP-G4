"""Tests S3 - Dataset synthetique et modeles de reference.
Auteur : Mohamed Yassine ELMAHTAL
"""

import numpy as np
import pytest

from src.baseline import (
    bs_reference,
    evaluate,
    fit_linear,
    mae,
    mse,
    predict_linear,
)

from src.dataset import (
    FEATURES,
    TARGET,
    generate_dataset,
    split_dataset,
)


@pytest.fixture(scope="module")
def small():
    return generate_dataset(
        n_samples=120,
        n_steps=60,
        seed=7,
    )


def test_dataset_columns_and_size(small):
    assert list(small.columns) == FEATURES + [TARGET]
    assert len(small) == 120


def test_dataset_has_no_missing_values(small):
    assert not small.isna().any().any()


def test_dataset_is_reproducible_with_the_same_seed():
    a = generate_dataset(n_samples=20, n_steps=40, seed=1)
    b = generate_dataset(n_samples=20, n_steps=40, seed=1)

    assert a.equals(b)


def test_dataset_changes_with_another_seed():
    a = generate_dataset(n_samples=20, n_steps=40, seed=1)
    b = generate_dataset(n_samples=20, n_steps=40, seed=2)

    assert not a.equals(b)


def test_dataset_parameter_ranges(small):
    assert small["moneyness"].between(0.7, 1.3).all()
    assert small["T"].between(0.1, 2.0).all()
    assert small["r"].between(0.0, 0.08).all()
    assert small["sigma"].between(0.1, 0.6).all()
    assert set(small["is_call"].unique()) <= {0, 1}


def test_prices_respect_no_arbitrage_bounds(small):
    assert (small[TARGET] >= 0).all()

    puts = small[small["is_call"] == 0]
    calls = small[small["is_call"] == 1]

    assert (puts[TARGET] <= 1.0 + 1e-9).all()
    assert (
        calls[TARGET] <= calls["moneyness"] + 1e-9
    ).all()


def test_american_price_is_at_least_black_scholes_for_puts(small):
    puts = small[small["is_call"] == 0]

    assert (
        puts[TARGET].values >= bs_reference(puts) - 0.01
    ).all()


def test_split_sizes_and_no_overlap():
    df = generate_dataset(
        n_samples=50,
        n_steps=30,
        seed=3,
    )

    df["row_id"] = np.arange(len(df))

    train, test = split_dataset(
        df,
        test_size=0.2,
        seed=0,
    )

    assert len(test) == 10
    assert len(train) == 40
    assert set(train["row_id"]).isdisjoint(test["row_id"])


def test_linear_fit_recovers_an_exact_linear_relation():
    rng = np.random.default_rng(0)

    X = rng.normal(size=(200, 3))
    y = 2.0 + X @ np.array([1.0, -3.0, 0.5])

    coef = fit_linear(X, y)

    assert coef == pytest.approx(
        [2.0, 1.0, -3.0, 0.5],
        abs=1e-9,
    )

    assert predict_linear(coef, X) == pytest.approx(
        y,
        abs=1e-9,
    )


def test_metrics_values():
    assert mse([1.0, 2.0], [1.0, 4.0]) == pytest.approx(2.0)
    assert mae([1.0, 2.0], [1.0, 4.0]) == pytest.approx(1.0)


def test_evaluate_returns_all_references():
    df = generate_dataset(
        n_samples=150,
        n_steps=40,
        seed=5,
    )

    train, test = split_dataset(df)
    res = evaluate(train, test)

    assert set(res) == {
        "Moyenne",
        "Regression lineaire",
        "Black-Scholes europeen",
    }

    assert all(
        np.isfinite(m["MSE"])
        and np.isfinite(m["MAE"])
        and m["MSE"] >= 0
        and m["MAE"] >= 0
        for m in res.values()
    )


def test_linear_reference_beats_the_mean_reference():
    df = generate_dataset(
        n_samples=300,
        n_steps=40,
        seed=11,
    )

    train, test = split_dataset(df)
    res = evaluate(train, test)

    assert (
        res["Regression lineaire"]["MSE"]
        < res["Moyenne"]["MSE"]
    )