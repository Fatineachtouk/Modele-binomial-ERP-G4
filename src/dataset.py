"""S3 - Generation du dataset synthetique CRR.
Auteur : Mohamed Yassine ELMAHTAL
"""

from pathlib import Path

import numpy as np
import pandas as pd

from src.pricing import crr_numpy


FEATURES = ["moneyness", "T", "r", "sigma", "is_call"]
TARGET = "price_over_K"
K_REF = 100.0

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PATH = ROOT / "data" / "dataset_crr.csv"


def generate_dataset(
    n_samples=20000,
    n_steps=300,
    seed=42,
    american=True,
):
    """Genere des options et calcule leurs prix CRR."""

    rng = np.random.default_rng(seed)

    moneyness = rng.uniform(0.7, 1.3, n_samples)
    maturities = rng.uniform(0.1, 2.0, n_samples)
    rates = rng.uniform(0.0, 0.08, n_samples)
    volatilities = rng.uniform(0.1, 0.6, n_samples)
    is_call = rng.integers(0, 2, n_samples)

    prices = np.empty(n_samples)

    for i in range(n_samples):
        kind = "call" if is_call[i] else "put"

        prices[i] = crr_numpy(
            S0=moneyness[i] * K_REF,
            K=K_REF,
            T=maturities[i],
            r=rates[i],
            sigma=volatilities[i],
            N=n_steps,
            kind=kind,
            american=american,
        ) / K_REF

    return pd.DataFrame({
        "moneyness": moneyness,
        "T": maturities,
        "r": rates,
        "sigma": volatilities,
        "is_call": is_call,
        "price_over_K": prices,
    })


def save_dataset(df, path=DEFAULT_PATH):
    """Sauvegarde le dataset sans ecraser un fichier."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(path, index=False, mode="x")

    return path


def load_dataset(path=DEFAULT_PATH):
    """Charge le dataset CSV."""

    return pd.read_csv(path)


def split_dataset(df, test_size=0.2, seed=42):
    """Separe les donnees en train et test."""

    if not 0 < test_size < 1:
        raise ValueError("test_size doit etre entre 0 et 1")

    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(df))

    n_test = int(len(df) * test_size)

    test = df.iloc[indices[:n_test]]
    train = df.iloc[indices[n_test:]]

    return (
        train.reset_index(drop=True),
        test.reset_index(drop=True),
    )


if __name__ == "__main__":

    if DEFAULT_PATH.exists():
        print("Dataset deja existant :", DEFAULT_PATH)

    else:
        print("Generation de 20 000 observations...")

        df = generate_dataset()
        path = save_dataset(df)

        print("Dataset sauvegarde :", path)
        print("Dimensions :", df.shape)
        print(df.head())
        print("Valeurs manquantes :", df.isna().sum().sum())