"""Tests S4 (Yassine) : entrainement du MLP, export JSON et inference en Python pur."""
import json
import os

import numpy as np
import pytest

from src.dataset import FEATURES, TARGET, generate_dataset, split_dataset
from src.ml import (MODEL_PATH, export_weights, load_weights, predict_price,
                    predict_pure, predict_sklearn, train_mlp)
from src.pricing import crr_numpy


@pytest.fixture(scope="module")
def tiny_model(tmp_path_factory):
    df = generate_dataset(n_samples=300, n_steps=40, seed=21)
    train, _ = split_dataset(df)
    model, scaler = train_mlp(train, hidden=(8, 8), max_iter=60)
    path = export_weights(model, scaler, str(tmp_path_factory.mktemp("m") / "tiny.json"))
    return model, scaler, load_weights(path), train


def test_network_architecture_is_two_hidden_layers(tiny_model):
    model, _, weights, _ = tiny_model
    assert len(model.coefs_) == 3
    assert [len(layer["b"]) for layer in weights["layers"]] == [8, 8, 1]


def test_exported_json_has_expected_keys(tiny_model):
    _, _, weights, _ = tiny_model
    assert set(weights) == {"features", "k_ref", "mean", "scale", "layers"}
    assert weights["features"] == FEATURES


def test_pure_python_inference_matches_sklearn(tiny_model):
    model, scaler, weights, train = tiny_model
    X = train[FEATURES].values[:25]
    expected = predict_sklearn(model, scaler, X)
    got = np.array([predict_pure(weights, row) for row in X])
    assert got == pytest.approx(expected, abs=1e-9)


def test_predict_price_scales_with_strike(tiny_model):
    _, _, weights, _ = tiny_model
    a = predict_price(weights, 100.0, 100.0, 1.0, 0.05, 0.2, "put")
    b = predict_price(weights, 200.0, 200.0, 1.0, 0.05, 0.2, "put")
    assert b == pytest.approx(2 * a, rel=1e-9)


# ---- Tests sur le modele reellement entraine et commite (models/mlp_pricer.json) ----
@pytest.mark.skipif(not os.path.exists(MODEL_PATH), reason="modele non entraine")
def test_trained_model_is_accurate_on_fresh_options():
    weights = load_weights()
    fresh = generate_dataset(n_samples=150, n_steps=300, seed=123)
    pred = np.array([predict_pure(weights, row) for row in fresh[FEATURES].values])
    assert float(np.mean(np.abs(pred - fresh[TARGET].values))) < 0.01


@pytest.mark.skipif(not os.path.exists(MODEL_PATH), reason="modele non entraine")
def test_trained_model_close_to_tree_for_an_at_the_money_american_put():
    weights = load_weights()
    tree = crr_numpy(100.0, 100.0, 1.0, 0.05, 0.2, 500, "put", True)
    ia = predict_price(weights, 100.0, 100.0, 1.0, 0.05, 0.2, "put")
    assert abs(ia - tree) < 1.0


@pytest.mark.skipif(not os.path.exists(MODEL_PATH), reason="modele non entraine")
def test_trained_model_file_is_valid_json():
    with open(MODEL_PATH, encoding="utf-8") as f:
        assert "layers" in json.load(f)
