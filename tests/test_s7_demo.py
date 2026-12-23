import pytest

from src.demo_quant import demo_live_soutenance
from src.pricing import black_scholes, crr_numpy


def test_demo_s7_s_execute_sans_exception(capsys):
    demo_live_soutenance()

    captured = capsys.readouterr()
    output = captured.out

    assert "SEMAINE 7" in output
    assert "Black-Scholes" in output
    assert "Arbre CRR" in output
    assert "Deep Pricing" in output
    assert "Prime d'exercice anticipé" in output


def test_call_crr_est_proche_de_black_scholes():
    bs = black_scholes(
        100.0,
        100.0,
        1.0,
        0.05,
        0.20,
        kind="call",
    )

    crr = crr_numpy(
        100.0,
        100.0,
        1.0,
        0.05,
        0.20,
        N=500,
        kind="call",
        american=False,
    )

    assert abs(crr - bs) < 0.02


def test_prime_exercice_put_americain():
    put_europeen = crr_numpy(
        100.0,
        100.0,
        1.0,
        0.05,
        0.20,
        N=500,
        kind="put",
        american=False,
    )

    put_americain = crr_numpy(
        100.0,
        100.0,
        1.0,
        0.05,
        0.20,
        N=500,
        kind="put",
        american=True,
    )

    prime = put_americain - put_europeen

    assert put_americain >= put_europeen
    assert prime >= 0