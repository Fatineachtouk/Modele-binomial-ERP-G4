# Modèle binomial et options américaines

Projet 4 - Groupe 4 - Finance des Marchés et ERP (ENSA Safi, 2026-2027)

Membres : ACHTOUK Fatine, ALAMI OURIAGLI Omayma, EDDOUS Yasmine, ELMAHTAL Mohamed Yassine.

Valorisation d'options européennes et américaines par l'arbre de Cox-Ross-Rubinstein,
convergence vers Black-Scholes, intégration dans le module Odoo `cours_derives` et
Deep Pricing (MLP qui approxime le prix américain sans reconstruire l'arbre).

## Installation et tests

```bash
pip install -r requirements.txt
python -m pytest -q
```

Odoo 17 : `docker compose up -d` puis http://localhost:8069 (module `cours_derives` dans `odoo_addons/`).

## Lancer les calculs

```bash
python -m src.ml              # entraîne le MLP, exporte models/mlp_pricer.json et le copie dans Odoo
python -m src.rapport_final   # benchmark réel, convergence, robustesse -> docs/rapport/final/
python -m src.gantt           # Gantt réalisé -> docs/gantt.png, docs/gantt_realise.png, docs/gantt_source.xlsx
python -m src.demo_quant      # démonstration de la soutenance
```

## Livrables

- Rapport final : `docs/rapport/Rapport_final_projet_ERP_Groupe_4.pdf`
- Mini-rapports S1 à S5 : `docs/rapport/`
- Gantt prévisionnel : `docs/gantt_previsionnel.png` ; Gantt réalisé : `docs/gantt.png` (source `docs/gantt_source.xlsx`)
