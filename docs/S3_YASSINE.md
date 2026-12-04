# Semaine 3 - Deep Pricing : Dataset et Baselines

**Auteur : Mohamed Yassine ELMAHTAL**

**Projet 4 - Groupe 4 - ENSA Safi**

## Objectifs

- Generer un dataset synthetique de prix d'options americaines.
- Implementer des modeles de reference.
- Evaluer les performances avec MSE et MAE.
- Preparer les donnees pour le MLP de la S4.

## Dataset

- Nombre d'observations : 20 000
- Modele de pricing : CRR americain
- Nombre de pas : 300
- Strike de reference : 100
- Seed : 42
- Entrainement : 16 000 observations
- Test : 4 000 observations
- Valeurs manquantes : 0

### Variables

| Variable | Description |
|---|---|
| moneyness | Rapport S/K |
| T | Maturite |
| r | Taux sans risque |
| sigma | Volatilite |
| is_call | 1 = Call, 0 = Put |
| price_over_K | Prix CRR normalise |

## Resultats

| Modele | MSE | MAE |
|---|---:|---:|
| Moyenne | 0.012353 | 0.09245 |
| Regression lineaire | 0.008918 | 0.08052 |
| Black-Scholes europeen | 0.000086 | 0.00367 |

Black-Scholes constitue la reference la plus precise,
mais ne prend pas en compte l'exercice anticipe.

## Tests

- Tests existants : 75
- Nouveaux tests S3 : 12
- Total : 87 tests reussis

## Fichiers livres

- src/dataset.py
- src/baseline.py
- data/dataset_crr.csv
- tests/test_s3_yassine.py
- notebooks/03_ia.ipynb
- docs/baseline_reference.png

## Reproduction

Depuis la racine du projet :

    python -m src.dataset
    python -m src.baseline
    python -m pytest -q

## Prochaine etape - S4

Entrainement du reseau de neurones MLP et comparaison
avec les modeles de reference en termes de precision
et de temps de calcul.