"""Gantt realise du projet (S5, Yassine) : image PNG + source Excel editable.

Chronologie reelle reconstituee a partir de l'historique Git (commits sur main) et des
fichiers docs/suivi_S*.md. Les semaines sont celles du projet (S1 = 11/11/2026), numerotees
de 1 a 7 (debut et fin inclus). Mettre a jour la liste TASKS puis lancer :
    python -m src.gantt
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# (tache, phase, responsable, debut_prevu, fin_prevue, debut_reel, fin_reelle, statut)
# statut : "Fait", "En cours", "A faire" ou "Retard"
TASKS = [
    ("Depot GitHub + Docker/Odoo 17", "Cadrage", "Fatine / Omayma", 1, 1, 1, 1, "Fait"),
    ("Fiche de lecture (Phase 0)", "Cadrage", "Fatine", 1, 1, 1, 1, "Fait"),
    ("Schema BDD (modeles a etendre)", "Cadrage", "Omayma", 1, 1, 1, 1, "Fait"),
    ("Theorie + donnees", "Theorie", "Fatine / Yasmine", 1, 2, 1, 2, "Fait"),
    ("Prototype Python (crr_list, crr_numpy)", "Python", "Yasmine", 1, 2, 1, 2, "Fait"),
    ("Tests pytest", "Python", "Yassine", 1, 5, 1, 5, "Fait"),
    ("Black-Scholes + convergence", "Python", "Yasmine", 3, 3, 3, 3, "Fait"),
    ("Extension Odoo (cours_derives)", "Odoo", "Omayma", 2, 3, 2, 3, "Fait"),
    ("Vues et boutons Odoo", "Odoo", "Omayma", 4, 4, 4, 5, "Retard"),
    ("Balayage de N (sweep_N)", "Python", "Yasmine", 4, 4, 4, 4, "Fait"),
    ("Jeu de donnees synthetique + references", "IA", "Yassine", 3, 3, 3, 3, "Fait"),
    ("Entrainement du MLP + export JSON", "IA", "Yassine", 4, 4, 4, 5, "Fait"),
    ("Integration Odoo <-> IA (wizard Prix IA)", "Integration", "Yasmine", 5, 5, 5, 5, "Fait"),
    ("Evaluation du modele IA", "IA", "Omayma", 5, 5, 5, 5, "En cours"),
    ("Section Resultats + Gantt realise", "Rapport", "Yassine", 5, 5, 5, 5, "Fait"),
    ("Finalisation du module + tests", "Tests", "Yasmine / Fatine", 6, 6, 6, 6, "A faire"),
    ("Redaction du rapport (Gantt inclus)", "Rapport", "Fatine / Yassine", 1, 7, 1, 7, "En cours"),
    ("Preparation soutenance", "Soutenance", "Tous", 6, 7, 6, 7, "A faire"),
    ("Soutenance (15 min)", "Soutenance", "Tous", 7, 7, 7, 7, "A faire"),
]

MILESTONES = [(1, "Fiche de lecture (S1)"), (6, "Rapport a 80 % (S6)"), (7, "Soutenance (S7)")]
ROTATION_AFTER_WEEK = 4
STATUS_COLORS = {"Fait": "#2e8b57", "En cours": "#f0a030", "A faire": "#9aa5b1", "Retard": "#d64545"}
COLUMNS = ["Tache", "Phase", "Responsable", "Debut prevu", "Fin prevue",
           "Debut reel", "Fin reelle", "Duree reelle (semaines)", "Statut"]


def tasks_dataframe(tasks=TASKS):
    rows = [(t, p, r, dp, fp, dr, fr, fr - dr + 1, s) for t, p, r, dp, fp, dr, fr, s in tasks]
    return pd.DataFrame(rows, columns=COLUMNS)


def draw_gantt(tasks=TASKS, path=os.path.join(ROOT, "docs", "gantt_realise.png")):
    fig, ax = plt.subplots(figsize=(12, 0.45 * len(tasks) + 2.5))
    n = len(tasks)
    for i, (name, _, resp, dp, fp, dr, fr, status) in enumerate(tasks):
        y = n - 1 - i
        ax.barh(y + 0.18, fp - dp + 1, left=dp - 1, height=0.28, color="#cfd6de")
        ax.barh(y - 0.12, fr - dr + 1, left=dr - 1, height=0.36, color=STATUS_COLORS[status])
        ax.text(fr + 0.05, y - 0.12, resp, va="center", fontsize=7)
    ax.set_yticks(range(n))
    ax.set_yticklabels([t[0] for t in reversed(tasks)], fontsize=8)
    ax.set_xticks([w + 0.5 for w in range(7)])
    ax.set_xticklabels([f"S{w + 1}" for w in range(7)])
    ax.set_xlim(0, 7.9)
    for w in range(8):
        ax.axvline(w, color="#e5e9ee", lw=0.6, zorder=0)
    ax.axvline(ROTATION_AFTER_WEEK, color="black", ls="--", lw=1.2)
    ax.text(ROTATION_AFTER_WEEK + 0.05, n - 0.35, "Rotation des roles", fontsize=8)
    for week, label in MILESTONES:
        ax.plot(week, -0.9, marker="D", color="black")
        ax.text(week - 0.05, -1.5, label, fontsize=7, ha="right")
    ax.set_ylim(-2, n)
    handles = [plt.Rectangle((0, 0), 1, 1, color="#cfd6de")] + [plt.Rectangle((0, 0), 1, 1, color=c) for c in STATUS_COLORS.values()]
    ax.legend(handles, ["Prevu"] + list(STATUS_COLORS), ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.04), fontsize=8)
    ax.set_title("Diagramme de Gantt realise - Projet 4 (Groupe 4) : prevu (gris) et realise (couleur)")
    plt.tight_layout()
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    plt.savefig(path, dpi=150)
    plt.close(fig)
    return path


def write_excel(tasks=TASKS, path=os.path.join(ROOT, "docs", "gantt_source.xlsx")):
    tasks_dataframe(tasks).to_excel(path, index=False)
    return path


if __name__ == "__main__":
    print("Image :", draw_gantt())
    print("Source Excel :", write_excel())
