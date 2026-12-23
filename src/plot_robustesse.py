import os
import numpy as np
import matplotlib.pyplot as plt
from src.pricing import crr_numpy, black_scholes

sigmas = np.linspace(0.05, 0.80, 25)
prix_call = [crr_numpy(100.0, 100.0, 1.0, 0.05, float(s), N=150, kind="call", american=False) for s in sigmas]
prix_bs = [black_scholes(100.0, 100.0, 1.0, 0.05, float(s), kind="call") for s in sigmas]

plt.figure(figsize=(8, 4.5))
plt.plot(sigmas, prix_call, 'bo-', label='CRR NumPy (N=150)')
plt.plot(sigmas, prix_bs, 'k--', label='Black-Scholes')
plt.title("Robustesse S6 : Sensibilité à la volatilité extrême (Vega)", fontsize=11, fontweight='bold')
plt.xlabel("Volatilité σ")
plt.ylabel("Prix du Call (€)")
plt.grid(True, linestyle="--", alpha=0.5)
plt.legend()
plt.tight_layout()

os.makedirs("docs", exist_ok=True)
plt.savefig("docs/robustesse_volatilite_s6.png", dpi=300)
print(" Graphique de robustesse créé dans : docs/robustesse_volatilite_s6.png")

if __name__ == "__main__":
    pass