"""S3 - Modeles de reference pour le Deep Pricing.
Auteur : Mohamed Yassine ELMAHTAL
"""

import numpy as np

from src.dataset import FEATURES, K_REF, TARGET
from src.pricing import black_scholes


def fit_linear(X, y):
    """Entraine une regression lineaire."""

    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)

    A = np.column_stack([np.ones(len(X)), X])

    coef, *_ = np.linalg.lstsq(A, y, rcond=None)

    return coef


def predict_linear(coef, X):
    """Calcule les predictions lineaires."""

    X = np.asarray(X, dtype=float)

    return coef[0] + X @ coef[1:]


def mean_reference(y_train, n):
    """Predit la moyenne des prix d'entrainement."""

    return np.full(n, float(np.mean(y_train)))


def bs_reference(df):
    """Calcule les prix Black-Scholes europeens normalises."""

    out = np.empty(len(df))

    for i, row in enumerate(df.itertuples(index=False)):

        kind = "call" if row.is_call == 1 else "put"

        out[i] = black_scholes(
            row.moneyness * K_REF,
            K_REF,
            row.T,
            row.r,
            row.sigma,
            kind,
        ) / K_REF

    return out


def mse(y_true, y_pred):
    """Mean Squared Error."""

    return float(
        np.mean(
            (np.asarray(y_true) - np.asarray(y_pred)) ** 2
        )
    )


def mae(y_true, y_pred):
    """Mean Absolute Error."""

    return float(
        np.mean(
            np.abs(np.asarray(y_true) - np.asarray(y_pred))
        )
    )


def evaluate(df_train, df_test):
    """Compare les trois modeles sur le jeu de test."""

    coef = fit_linear(
        df_train[FEATURES].values,
        df_train[TARGET].values,
    )

    y = df_test[TARGET].values

    preds = {
        "Moyenne": mean_reference(
            df_train[TARGET].values,
            len(df_test),
        ),

        "Regression lineaire": predict_linear(
            coef,
            df_test[FEATURES].values,
        ),

        "Black-Scholes europeen": bs_reference(df_test),
    }

    return {
        name: {
            "MSE": mse(y, p),
            "MAE": mae(y, p),
        }
        for name, p in preds.items()
    }


if __name__ == "__main__":

    from src.dataset import load_dataset, split_dataset

    df = load_dataset()
    train, test = split_dataset(df)

    print("Entrainement :", len(train))
    print("Test :", len(test))

    results = evaluate(train, test)

    print()
    print(f"{'Modele':26s} {'MSE':>12s} {'MAE':>10s}")

    for name, metrics in results.items():

        print(
            f"{name:26s} "
            f"{metrics['MSE']:12.6f} "
            f"{metrics['MAE']:10.5f}"
        )