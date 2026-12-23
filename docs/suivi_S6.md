# Suivi S6 - Tests et rédaction

| Tache | Responsable | Statut |
|---|---|---|
| Tests de robustesse (volatilite extreme) | Omayma | Fait (pousse le 23/12) |
| Tests IA et integration (S5-S7) | Fatine | Fait (pousse le 23/12) |
| Ergonomie finale du module Odoo | Yasmine | En cours |
| Inference IA mise en cache (`predict_deep_price`) et re-entrainement du MLP | Yassine | Fait |
| Benchmark recalcule avec le vrai modele (`src/rapport_final.py`) | Yassine | Fait |
| Rapport final + Gantt realise | Yassine | Fait |

Remarques :
- Le benchmark S5 (`src/benchmark.py`) simulait le prix IA (prix CRR + 0,001) ; les chiffres
  du rapport final viennent de `docs/rapport/final/benchmark_reel.csv`, calcules avec le MLP.
- Le MLP a ete re-entraine (meme architecture 64x64, arret anticipe moins strict) :
  MAE sur le test 0,22 -> 0,065 pour K = 100. Le modele Odoo (`data/ia_model.json`) a ete mis a jour.
