"""Reseau de neurones (MLP) pour le Deep Pricing (S4, Yassine).

Entrees : (S/K, T, r, sigma, is_call). Sortie : prix americain / K.
Le modele est exporte en JSON pour etre utilise sans scikit-learn (par exemple dans Odoo).
"""
import json
import os
import shutil
import time

import numpy as np

from src.baseline import evaluate, mae, mse
from src.dataset import (DEFAULT_PATH, FEATURES, K_REF, TARGET, generate_dataset,
                         load_dataset, split_dataset)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(ROOT, "models", "mlp_pricer.json")
METRICS_PATH = os.path.join(ROOT, "models", "mlp_metrics.json")
# Fichier lu par le wizard "Prix IA" du module Odoo (ia_inference.MODEL_FILE)
ODOO_MODEL_PATH = os.path.join(ROOT, "odoo_addons", "cours_derives", "data", "ia_model.json")


def train_mlp(train_df, hidden=(64, 64), seed=42, max_iter=1500, tol=1e-7, patience=50):
    """Entraine un MLP (couches cachees ReLU). Renvoie (modele, scaler).

    S6 : tol et patience resserres. Avec les valeurs par defaut de scikit-learn
    (tol=1e-4, 10 a 20 iterations), l'arret anticipe coupait l'apprentissage trop tot
    (MAE de 0,22 sur K=100 au lieu d'environ 0,06).
    """
    from sklearn.neural_network import MLPRegressor
    from sklearn.preprocessing import StandardScaler

    X = train_df[FEATURES].values
    y = train_df[TARGET].values
    scaler = StandardScaler().fit(X)
    model = MLPRegressor(hidden_layer_sizes=tuple(hidden), activation="relu",
                         solver="adam", learning_rate_init=1e-3,
                         early_stopping=True, validation_fraction=0.1,
                         n_iter_no_change=patience, tol=tol, max_iter=max_iter,
                         random_state=seed)
    model.fit(scaler.transform(X), y)
    return model, scaler


def predict_sklearn(model, scaler, X):
    return model.predict(scaler.transform(np.asarray(X, dtype=float)))


def export_weights(model, scaler, path=MODEL_PATH):
    """Ecrit les poids du reseau et la normalisation dans un fichier JSON."""
    data = {
        "features": FEATURES,
        "k_ref": K_REF,
        "mean": [float(v) for v in scaler.mean_],
        "scale": [float(v) for v in scaler.scale_],
        "layers": [{"W": w.tolist(), "b": b.tolist()}
                   for w, b in zip(model.coefs_, model.intercepts_)],
    }
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f)
    return path


def copy_to_odoo(src=MODEL_PATH, dst=ODOO_MODEL_PATH):
    """Copie le modele exporte dans le module Odoo (wizard Prix IA)."""
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copyfile(src, dst)
    return dst


def load_weights(path=MODEL_PATH):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def predict_pure(weights, x):
    """Passe avant en Python pur pour une ligne x = [S/K, T, r, sigma, is_call]."""
    a = [(float(v) - m) / s for v, m, s in zip(x, weights["mean"], weights["scale"])]
    layers = weights["layers"]
    for idx, layer in enumerate(layers):
        W, b = layer["W"], layer["b"]
        out = [b[j] + sum(a[i] * W[i][j] for i in range(len(a))) for j in range(len(b))]
        if idx < len(layers) - 1:
            out = [v if v > 0.0 else 0.0 for v in out]
        a = out
    return a[0]


def predict_price(weights, S0, K, T, r, sigma, kind):
    """Prix americain d'une option predit par le reseau (en unites de prix)."""
    x = [S0 / K, T, r, sigma, 1 if kind == "call" else 0]
    return K * predict_pure(weights, x)


def full_evaluation(model, scaler, train_df, test_df):
    """Compare le MLP aux references simples. Renvoie un dictionnaire de resultats."""
    y = test_df[TARGET].values
    pred = predict_sklearn(model, scaler, test_df[FEATURES].values)
    results = evaluate(train_df, test_df)
    results["MLP"] = {"MSE": mse(y, pred), "MAE": mae(y, pred)}

    atm = (test_df["moneyness"] >= 0.95) & (test_df["moneyness"] <= 1.05) & (test_df["is_call"] == 0)
    results["MLP puts americains proches de la monnaie"] = {
        "MSE": mse(y[atm.values], pred[atm.values]),
        "MAE": mae(y[atm.values], pred[atm.values]),
    }
    return results


def timing_comparison(weights, n_calls=20, n_steps=500):
    """Temps moyen (ms) : arbre CRR N=n_steps contre inference du MLP."""
    from src.pricing import crr_numpy

    t0 = time.perf_counter()
    for _ in range(n_calls):
        crr_numpy(100.0, 100.0, 1.0, 0.05, 0.2, n_steps, "put", True)
    tree_ms = (time.perf_counter() - t0) / n_calls * 1000

    t0 = time.perf_counter()
    for _ in range(n_calls * 50):
        predict_price(weights, 100.0, 100.0, 1.0, 0.05, 0.2, "put")
    ia_ms = (time.perf_counter() - t0) / (n_calls * 50) * 1000
    return {"tree_ms": tree_ms, "ia_ms": ia_ms, "speedup": tree_ms / ia_ms, "n_steps": n_steps}


def save_metrics(results, timing, path=METRICS_PATH):
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"results": results, "timing": timing}, f, indent=2)
    return path


if __name__ == "__main__":
    df = load_dataset(DEFAULT_PATH) if os.path.exists(DEFAULT_PATH) else generate_dataset()
    train, test = split_dataset(df, test_size=0.2, seed=42)
    model, scaler = train_mlp(train)
    print("Modele exporte :", export_weights(model, scaler))
    print("Copie Odoo :", copy_to_odoo())
    res = full_evaluation(model, scaler, train, test)
    tim = timing_comparison(load_weights())
    print("Metriques :", save_metrics(res, tim))
    for name, m in res.items():
        print(f"{name:45s} MSE={m['MSE']:.7f} MAE={m['MAE']:.5f}")
    print(f"Arbre N={tim['n_steps']} : {tim['tree_ms']:.2f} ms | MLP : {tim['ia_ms']:.3f} ms | gain x{tim['speedup']:.0f}")


# --- S6 (Yassine) : inference mise en cache, utilisee par src/demo_quant.py ---
_MODEL_CACHE = {}


def predict_deep_price(S0, K, T, r, sigma, kind="call", american=True, path=MODEL_PATH):
    """Prix Deep Pricing avec le modele charge une seule fois en memoire.

    Le MLP est entraine sur des prix americains. Sans dividende, un call americain vaut
    le call europeen : la prediction sert donc aussi pour un call europeen. Pour un put
    europeen, le modele ne s'applique pas (il inclut la prime d'exercice anticipe).
    """
    if kind == "put" and not american:
        raise ValueError("Le MLP est entraine sur des puts americains, pas europeens.")
    if path not in _MODEL_CACHE:
        _MODEL_CACHE[path] = load_weights(path)
    return predict_price(_MODEL_CACHE[path], S0, K, T, r, sigma, kind)
