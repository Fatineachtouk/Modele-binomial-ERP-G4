"""Genere un brouillon de la section Resultats a partir des vrais resultats (S5, Yassine)."""
import json
import os

from src.ml import METRICS_PATH, MODEL_PATH, ROOT, load_weights, predict_price
from src.pricing import black_scholes, convergence_table, crr_numpy

OUT_PATH = os.path.join(ROOT, "docs", "rapport", "resultats_S5.md")


def atm_put_case(n_steps=500):
    """Put americain a la monnaie standard : arbre CRR, MLP et Black-Scholes europeen."""
    args = (100.0, 100.0, 1.0, 0.05, 0.2)
    tree = crr_numpy(*args, n_steps, "put", True)
    bs = black_scholes(*args, "put")
    ia = predict_price(load_weights(), *args, "put") if os.path.exists(MODEL_PATH) else None
    return {"tree": tree, "bs": bs, "ia": ia, "n_steps": n_steps}


def build_markdown(metrics_path=METRICS_PATH):
    with open(metrics_path, encoding="utf-8") as f:
        data = json.load(f)
    res, tim = data["results"], data["timing"]
    rows = convergence_table(100.0, 100.0, 1.0, 0.05, 0.2, "put", (10, 50, 100, 200, 500, 1000))
    atm = atm_put_case()
    mlp, bsr, lin = res["MLP"], res["Black-Scholes europeen"], res["Regression lineaire"]

    lines = [
        "# Resultats (brouillon genere automatiquement)",
        "",
        "## 1. Convergence de l'arbre CRR vers Black-Scholes",
        "",
        "Option : put europeen, S0 = K = 100, T = 1 an, r = 5 %, sigma = 20 %.",
        "",
        "| N | Prix CRR | Erreur absolue vs Black-Scholes |",
        "|---|---|---|",
    ]
    for row in rows:
        lines.append(f"| {row['n_steps']} | {row['price']:.5f} | {row['error']:.5f} |")
    lines += [
        "",
        "L'erreur diminue quand N augmente, avec un ordre de convergence proche de 1/N.",
        "",
        "## 2. Deep Pricing : reseau de neurones contre references simples",
        "",
        "Cible : prix americain de l'arbre CRR (N = 300) divise par K. Jeu de test : 20 % du jeu de donnees synthetique.",
        "",
        "| Modele | MSE | MAE |",
        "|---|---|---|",
    ]
    for name, m in res.items():
        lines.append(f"| {name} | {m['MSE']:.7f} | {m['MAE']:.5f} |")
    lines += [
        "",
        f"Cas particulier (put americain S0 = K = 100, T = 1, r = 5 %, sigma = 20 %) :",
        "",
        "| Methode | Prix |",
        "|---|---|",
        f"| Arbre CRR americain (N = {atm['n_steps']}) | {atm['tree']:.4f} |",
    ]
    if atm["ia"] is not None:
        lines.append(f"| MLP | {atm['ia']:.4f} |")
    lines += [
        f"| Black-Scholes europeen | {atm['bs']:.4f} |",
        "",
        "## 3. Gain de temps",
        "",
        f"- Arbre CRR americain (N = {tim['n_steps']}) : {tim['tree_ms']:.2f} ms par option.",
        f"- Reseau de neurones : {tim['ia_ms']:.3f} ms par option.",
        f"- Gain : environ x{tim['speedup']:.0f}.",
        "",
        "## 4. Analyse (proposition a reformuler)",
        "",
        f"- **MLP contre regression lineaire.** Le prix d'une option est une fonction non lineaire de S/K, T et sigma "
        f"(convexite, payoff en coude, frontiere d'exercice anticipe). Une regression lineaire ne peut pas representer "
        f"cette forme : sa MAE reste de {lin['MAE']:.4f} x K. Le MLP, grace a ses deux couches ReLU, approche cette "
        f"fonction par morceaux et descend a une MAE de {mlp['MAE']:.4f} x K, soit une erreur environ "
        f"{lin['MSE'] / mlp['MSE']:.0f} fois plus petite en MSE.",
        f"- **MLP contre Black-Scholes.** Black-Scholes est exact pour les options europeennes et pour les calls "
        f"americains sans dividende, mais il ignore la prime d'exercice anticipe des puts americains, d'ou une MSE "
        f"de {bsr['MSE']:.7f}. Le MLP, entraine sur des prix americains, apprend cette prime : sa MSE est environ "
        f"{bsr['MSE'] / mlp['MSE']:.0f} fois plus faible.",
    ]
    if atm["ia"] is not None:
        gap = abs(atm["ia"] - atm["tree"])
        lines.append(
            f"- **Erreur moyenne et erreur ponctuelle.** La MAE de {mlp['MAE']:.4f} x K est une moyenne sur tout le "
            f"domaine. Sur un cas precis elle peut etre plus grande : pour le put americain a la monnaie standard, "
            f"le MLP donne {atm['ia']:.4f} contre {atm['tree']:.4f} pour l'arbre, soit un ecart de {gap:.2f} "
            f"({100 * gap / atm['tree']:.1f} % du prix). Le reseau est donc adapte a une estimation rapide "
            f"(balayage, ordre de grandeur), l'arbre CRR restant la reference pour un prix precis.")
    lines += [
        f"- **Vitesse.** L'inference du MLP en Python pur coute {tim['ia_ms']:.3f} ms contre {tim['tree_ms']:.2f} ms "
        f"pour l'arbre N = {tim['n_steps']} (gain x{tim['speedup']:.0f}), ce qui permet de l'appeler directement dans "
        "Odoo (wizard Prix IA) sans scikit-learn.",
        "- **Limites.** Domaine d'apprentissage borne (S/K entre 0.7 et 1.3, T entre 0.1 et 2 ans, r entre 0 et 8 %, "
        "sigma entre 10 % et 60 %) : hors de ce domaine, la prediction n'est pas fiable (le wizard affiche un "
        "avertissement). Pas de dividendes. La cible est elle-meme un arbre a N = 300 pas, le MLP herite donc de "
        "son erreur de discretisation.",
        "",
    ]
    return "\n".join(lines)


def write_results(path=OUT_PATH):
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(build_markdown())
    return path


if __name__ == "__main__":
    print("Fichier cree :", write_results())
