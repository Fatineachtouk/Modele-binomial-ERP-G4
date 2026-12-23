import numpy as np

from src.pricing import crr_numpy, black_scholes


def test_prix_call_augmente_avec_la_volatilite():
    sigmas = [0.10, 0.20, 0.40, 0.80]

    prices = [
        crr_numpy(
            100.0,
            100.0,
            1.0,
            0.05,
            sigma,
            N=200,
            kind="call",
            american=False,
        )
        for sigma in sigmas
    ]

    assert prices == sorted(prices)


def test_prix_put_americain_superieur_au_put_europeen():
    european = crr_numpy(
        100.0,
        100.0,
        1.0,
        0.05,
        0.20,
        N=300,
        kind="put",
        american=False,
    )

    american = crr_numpy(
        100.0,
        100.0,
        1.0,
        0.05,
        0.20,
        N=300,
        kind="put",
        american=True,
    )

    assert american >= european


def test_robustesse_volatilite_extreme():
    for sigma in [0.01, 0.05, 0.20, 0.80, 1.50]:
        price_crr = crr_numpy(
            100.0,
            100.0,
            1.0,
            0.05,
            sigma,
            N=150,
            kind="call",
            american=False,
        )

        price_bs = black_scholes(
            100.0,
            100.0,
            1.0,
            0.05,
            sigma,
            kind="call",
        )

        assert np.isfinite(price_crr)
        assert np.isfinite(price_bs)
        assert price_crr >= 0
        assert price_bs >= 0


def test_prix_call_borne_par_le_prix_du_sous_jacent():
    price = crr_numpy(
        100.0,
        100.0,
        1.0,
        0.05,
        0.20,
        N=300,
        kind="call",
        american=False,
    )

    assert 0 <= price <= 100.0