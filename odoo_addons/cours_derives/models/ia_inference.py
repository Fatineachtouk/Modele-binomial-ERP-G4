"""Inference du reseau de neurones en Python pur."""
import json
import os

MODEL_FILE = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "..", "data", "ia_model.json"
)

DOMAIN = {
    "moneyness": (0.7, 1.3),
    "T": (0.1, 2.0),
    "r": (0.0, 0.08),
    "sigma": (0.1, 0.6)
}

_CACHE = {}


def load_model(path=None):
    path = os.path.abspath(path or MODEL_FILE)

    if not os.path.isfile(path):
        raise FileNotFoundError(
            "Modele IA indisponible. Veuillez integrer le modele MLP entraine."
        )

    if path not in _CACHE:
        with open(path, encoding="utf-8") as f:
            _CACHE[path] = json.load(f)

    return _CACHE[path]


def predict_normalized(weights, x):
    a = [
        (float(v) - m) / s
        for v, m, s in zip(x, weights["mean"], weights["scale"])
    ]

    layers = weights["layers"]

    for idx, layer in enumerate(layers):
        W, b = layer["W"], layer["b"]

        out = [
            b[j] + sum(a[i] * W[i][j] for i in range(len(a)))
            for j in range(len(b))
        ]

        if idx < len(layers) - 1:
            out = [max(0.0, v) for v in out]

        a = out

    return a[0]


def predict_price(S0, K, T, r, sigma, kind, weights=None):
    weights = weights or load_model()
    x = [S0 / K, T, r, sigma, 1 if kind == "call" else 0]
    return K * predict_normalized(weights, x)


def domain_warnings(S0, K, T, r, sigma):
    values = {
        "moneyness": S0 / K,
        "T": T,
        "r": r,
        "sigma": sigma
    }

    out = []

    for key, (low, high) in DOMAIN.items():
        if not low <= values[key] <= high:
            out.append(
                "%s = %.4f hors du domaine d'apprentissage [%s, %s]"
                % (key, values[key], low, high)
            )

    return out
