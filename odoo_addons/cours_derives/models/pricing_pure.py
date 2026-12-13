"""Fonctions de pricing en Python pur (sans numpy), utilisables directement dans Odoo.

Version miroir de src/pricing.py : arbre CRR, Black-Scholes et balayage de N.
"""
import math
import re


def black_scholes(S0, K, T, r, sigma, kind="put"):
    """Prix Black-Scholes d'une option europeenne (sans dividende)."""
    if kind not in ("call", "put"):
        raise ValueError("kind doit etre call ou put")
    if S0 <= 0 or K <= 0 or T <= 0 or sigma <= 0:
        raise ValueError("S0, K, T et sigma doivent etre strictement positifs")

    def cdf(x):
        return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))

    d1 = (math.log(S0 / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    if kind == "call":
        return S0 * cdf(d1) - K * math.exp(-r * T) * cdf(d2)
    return K * math.exp(-r * T) * cdf(-d2) - S0 * cdf(-d1)


def crr_tree(S0, K, T, r, sigma, N, kind="put", american=False):
    """Arbre binomial de Cox-Ross-Rubinstein (europeen ou americain)."""
    if kind not in ("call", "put"):
        raise ValueError("kind doit etre call ou put")
    if int(N) < 1:
        raise ValueError("N doit etre un entier >= 1")
    N = int(N)
    dt = T / N
    u = math.exp(sigma * math.sqrt(dt))
    d = 1.0 / u
    growth = math.exp(r * dt)
    if not (d < growth < u):
        raise ValueError("Condition de non-arbitrage violee : d < e^(r dt) < u")
    p = (growth - d) / (u - d)
    disc = math.exp(-r * dt)
    sign = 1.0 if kind == "call" else -1.0

    values = [max(sign * (S0 * u ** j * d ** (N - j) - K), 0.0) for j in range(N + 1)]
    for i in range(N - 1, -1, -1):
        for j in range(i + 1):
            cont = disc * (p * values[j + 1] + (1.0 - p) * values[j])
            if american:
                cont = max(cont, sign * (S0 * u ** j * d ** (i - j) - K))
            values[j] = cont
    return values[0]


def parse_n_list(text):
    """Transforme '10, 50;100' en [10, 50, 100] (entiers >= 1, sans doublon, tries)."""
    parts = [p for p in re.split(r"[,\s;]+", str(text).strip()) if p]
    if not parts:
        raise ValueError("La liste de N est vide")
    values = []
    for p in parts:
        if not p.isdigit() or int(p) < 1:
            raise ValueError("N invalide : " + p)
        values.append(int(p))
    return sorted(set(values))


def sweep_n(S0, K, T, r, sigma, kind="put", american=False, ns=None):
    """Balaye une liste de N. Renvoie [{"n_steps", "price", "error"}, ...].

    "error" = ecart absolu avec Black-Scholes europeen.
    """
    if ns is None:
        ns = (10, 20, 50, 100, 200, 500)
    if isinstance(ns, str):
        ns = parse_n_list(ns)
    bs = black_scholes(S0, K, T, r, sigma, kind)
    rows = []
    for n in ns:
        price = crr_tree(S0, K, T, r, sigma, n, kind, american)
        rows.append({"n_steps": int(n), "price": price, "error": abs(price - bs)})
    return rows
