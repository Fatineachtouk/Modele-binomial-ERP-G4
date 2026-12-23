"""Tests S6 (Yassine) : inference mise en cache et resultats du rapport final."""
import csv
import os

import pytest

from src.ml import load_weights, predict_deep_price, predict_price
from src.pricing import crr_numpy

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_predict_deep_price_matches_predict_price():
    w = load_weights()
    for kind in ("call", "put"):
        assert predict_deep_price(100, 100, 1, 0.05, 0.2, kind) == pytest.approx(
            predict_price(w, 100, 100, 1, 0.05, 0.2, kind))


def test_predict_deep_price_refuses_european_put():
    with pytest.raises(ValueError):
        predict_deep_price(100, 100, 1, 0.05, 0.2, "put", american=False)


def test_retrained_mlp_close_to_tree_for_atm_american_put():
    tree = crr_numpy(100, 100, 1, 0.05, 0.2, 300, "put", True)
    assert abs(predict_deep_price(100, 100, 1, 0.05, 0.2, "put") - tree) < 0.1


def test_real_benchmark_uses_the_model():
    path = os.path.join(ROOT, "docs", "rapport", "final", "benchmark_reel.csv")
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 9
    for row in rows:
        if row["ia"]:
            assert float(row["ecart_ia_crr"]) < 0.2
        else:
            assert row["regime"].startswith("Put europeen")
