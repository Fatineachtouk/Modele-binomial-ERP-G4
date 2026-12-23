import pytest
from src.pricing import crr_numpy, black_scholes

def test_maturite_tres_courte():
    """Option proche de l'expiration (1 jour) : le prix tend vers la valeur intrinsèque."""
    S0, K, T, r, sigma = 105.0, 100.0, 1.0 / 252.0, 0.05, 0.20
    # À l'expiration, Call ~= max(S - K, 0) = 5.0
    prix_crr = crr_numpy(S0, K, T, r, sigma, N=100, kind="call", american=False)
    assert abs(prix_crr - 5.0) < 0.2

def test_volatilite_tres_faible():
    """Pour sigma très faible (1%), CRR et BS convergent parfaitement."""
    S0, K, T, r, sigma = 110.0, 100.0, 1.0, 0.05, 0.01
    prix_crr = crr_numpy(S0, K, T, r, sigma, N=200, kind="call", american=False)
    prix_bs = black_scholes(S0, K, T, r, sigma, kind="call")
    assert abs(prix_crr - prix_bs) < 0.05

def test_option_deep_out_of_the_money():
    """Option très hors de la monnaie (S=40, K=100) : le prix doit être quasi nul."""
    S0, K, T, r, sigma = 40.0, 100.0, 0.5, 0.05, 0.20
    prix_crr = crr_numpy(S0, K, T, r, sigma, N=100, kind="call", american=False)
    assert prix_crr < 1e-4

def test_non_arbitrage_condition_error():
    """Vérifie qu'une exception est bien levée si la condition de non-arbitrage est violée."""
    with pytest.raises(ValueError, match="non-arbitrage"):
        crr_numpy(100.0, 100.0, 5.0, 0.50, 0.01, N=2, kind="call", american=False)