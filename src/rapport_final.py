"""Resultats du rapport final (S6-S7, Yassine - Chef de projet / Finance).

Recalcule avec le vrai modele (models/mlp_pricer.json) :
  - le benchmark CRR / Black-Scholes / Deep Pricing par regime ITM, ATM, OTM ;
  - la convergence de l'arbre CRR vers Black-Scholes ;
  - l'erreur du MLP selon S/K et selon sigma (y compris hors du domaine d'entrainement).
Sorties dans docs/rapport/final/. Lancer : python -m src.rapport_final
"""
import csv
import json
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.ml import METRICS_PATH, predict_deep_price
from src.pricing import black_scholes, crr_numpy

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "docs", "rapport", "final")
K, T, R, SIGMA = 100.0, 1.0, 0.05, 0.20
DOMAINE_SIGMA = (0.1, 0.6)

SCENARIOS = [
    ("Call europeen ITM", 120.0, "call", False),
    ("Call europeen ATM", 100.0, "call", False),
    ("Call europeen OTM", 80.0, "call", False),
    ("Put europeen ITM", 80.0, "put", False),
    ("Put europeen ATM", 100.0, "put", False),
    ("Put europeen OTM", 120.0, "put", False),
    ("Put americain ITM", 80.0, "put", True),
    ("Put americain ATM", 100.0, "put", True),
    ("Put americain OTM", 120.0, "put", True),
]


def _chrono_ms(fn, repetitions):
    """Temps median d'un appel (ms)."""
    temps = []
    for _ in range(repetitions):
        t0 = time.perf_counter()
        fn()
        temps.append((time.perf_counter() - t0) * 1000.0)
    return float(np.median(temps))


def benchmark(n_steps=500, repetitions=15):
    """Une ligne par regime. Le MLP n'est pas applique aux puts europeens."""
    predict_deep_price(K, K, T, R, SIGMA, "put", True)  # chargement du modele en cache
    lignes = []
    for nom, s0, kind, am in SCENARIOS:
        crr = crr_numpy(s0, K, T, R, SIGMA, n_steps, kind, am)
        t_crr = _chrono_ms(lambda: crr_numpy(s0, K, T, R, SIGMA, n_steps, kind, am), repetitions)
        bs = None if am else black_scholes(s0, K, T, R, SIGMA, kind)
        ia = t_ia = None
        if not (kind == "put" and not am):
            ia = predict_deep_price(s0, K, T, R, SIGMA, kind, am)
            t_ia = _chrono_ms(lambda: predict_deep_price(s0, K, T, R, SIGMA, kind, am), repetitions * 20)
        lignes.append({
            "regime": nom, "bs": bs, "crr": crr, "ia": ia,
            "ecart_ia_crr": None if ia is None else abs(ia - crr),
            "ecart_relatif_pct": None if ia is None else 100 * abs(ia - crr) / crr,
            "t_crr_ms": t_crr, "t_ia_ms": t_ia,
            "acceleration": None if t_ia is None else t_crr / t_ia,
        })
    return lignes


def ecrire_csv(lignes, path):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(lignes[0]))
        w.writeheader()
        for ligne in lignes:
            w.writerow({k: ("" if v is None else (round(v, 6) if isinstance(v, float) else v))
                        for k, v in ligne.items()})
    return path


def convergence(ns=(1, 2, 5, 10, 20, 50, 100, 200, 500)):
    bs = black_scholes(K, K, T, R, SIGMA, "call")
    call = [crr_numpy(K, K, T, R, SIGMA, n, "call", False) for n in ns]
    put_am = [crr_numpy(K, K, T, R, SIGMA, n, "put", True) for n in ns]
    put_eu_bs = black_scholes(K, K, T, R, SIGMA, "put")
    return {"N": list(ns), "call_crr": call, "call_bs": bs, "put_am_crr": put_am, "put_eu_bs": put_eu_bs}


def figure_convergence(conv, path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    ns = np.arange(1, 201)
    axes[0].plot(ns, [crr_numpy(K, K, T, R, SIGMA, int(n), "call", False) for n in ns], color="#1f4e79", lw=1)
    axes[0].axhline(conv["call_bs"], color="#c0392b", ls="--", label=f"Black-Scholes = {conv['call_bs']:.4f}")
    axes[0].set_title("Call europeen ATM : CRR vers Black-Scholes")
    axes[1].plot(ns, [crr_numpy(K, K, T, R, SIGMA, int(n), "put", True) for n in ns], color="#1f4e79", lw=1,
                 label="Put americain CRR")
    axes[1].axhline(conv["put_eu_bs"], color="#c0392b", ls="--", label=f"Put europeen BS = {conv['put_eu_bs']:.4f}")
    axes[1].set_title("Put americain ATM : prime d'exercice anticipe")
    for ax in axes:
        ax.set_xlabel("Nombre de pas N")
        ax.set_ylabel("Prix")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close(fig)
    return path


def figure_moneyness(path, n_steps=300):
    """Prix CRR et MLP selon S/K (call et put americain), puis erreur absolue."""
    m = np.linspace(0.7, 1.3, 31)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    erreurs = {}
    for kind, couleur, nom in (("call", "#1f4e79", "Call"), ("put", "#2e8b57", "Put americain")):
        crr = np.array([crr_numpy(x * K, K, T, R, SIGMA, n_steps, kind, True) for x in m])
        ia = np.array([predict_deep_price(x * K, K, T, R, SIGMA, kind, True) for x in m])
        axes[0].plot(m, crr, color=couleur, label=f"{nom} - CRR (N={n_steps})")
        axes[0].plot(m, ia, color=couleur, ls="--", label=f"{nom} - MLP")
        axes[1].plot(m, np.abs(ia - crr), color=couleur, marker="o", ms=3, label=nom)
        erreurs[kind] = float(np.max(np.abs(ia - crr)))
    axes[0].set_title("Prix selon la moneyness (T=1, r=5 %, sigma=20 %)")
    axes[1].set_title("Erreur absolue |MLP - CRR|")
    for ax in axes:
        ax.set_xlabel("Moneyness S/K")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("Prix")
    axes[1].set_ylabel("Erreur")
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close(fig)
    return erreurs


def figure_sigma(path, n_steps=300):
    """Robustesse : erreur du MLP pour un put americain ATM quand sigma sort du domaine."""
    sig = np.round(np.linspace(0.05, 0.8, 16), 3)
    crr = np.array([crr_numpy(K, K, T, R, s, n_steps, "put", True) for s in sig])
    ia = np.array([predict_deep_price(K, K, T, R, s, "put", True) for s in sig])
    err = np.abs(ia - crr)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax in axes:
        ax.axvspan(*DOMAINE_SIGMA, color="#e8f0f8", label="Domaine d'entrainement")
        ax.set_xlabel("Volatilite sigma")
        ax.grid(alpha=0.3)
    axes[0].plot(sig, crr, "o-", color="#1f4e79", ms=3, label=f"CRR (N={n_steps})")
    axes[0].plot(sig, ia, "s--", color="#c0392b", ms=3, label="MLP")
    axes[0].set_title("Put americain ATM selon sigma")
    axes[0].set_ylabel("Prix")
    axes[1].plot(sig, err, "o-", color="#c0392b", ms=3)
    axes[1].set_title("Erreur absolue |MLP - CRR|")
    axes[1].set_ylabel("Erreur")
    axes[0].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close(fig)
    dedans = (sig >= DOMAINE_SIGMA[0]) & (sig <= DOMAINE_SIGMA[1])
    return {"sigma": sig.tolist(), "crr": crr.tolist(), "mlp": ia.tolist(),
            "erreur_max_dans_domaine": float(err[dedans].max()),
            "erreur_max_hors_domaine": float(err[~dedans].max())}


def generer(out=OUT):
    os.makedirs(out, exist_ok=True)
    lignes = benchmark()
    ecrire_csv(lignes, os.path.join(out, "benchmark_reel.csv"))
    conv = convergence()
    figure_convergence(conv, os.path.join(out, "convergence.png"))
    err_m = figure_moneyness(os.path.join(out, "mlp_moneyness.png"))
    rob = figure_sigma(os.path.join(out, "robustesse_mlp_sigma.png"))
    with open(METRICS_PATH, encoding="utf-8") as f:
        metriques = json.load(f)
    resume = {"convergence": conv, "erreur_max_moneyness": err_m, "robustesse_sigma": rob,
              "metriques_mlp": metriques}
    with open(os.path.join(out, "resume.json"), "w", encoding="utf-8") as f:
        json.dump(resume, f, indent=2)
    return lignes, resume


if __name__ == "__main__":
    lignes, resume = generer()
    for l in lignes:
        print(l)
    print(json.dumps({k: v for k, v in resume.items() if k != "metriques_mlp"}, indent=1)[:2500])
