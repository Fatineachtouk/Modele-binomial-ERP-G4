# S7 - Demonstration Odoo

Auteur : EDDOUS Yasmine

## Scenario

Creer un Put americain avec :

- S0 = 100
- K = 100
- T = 1
- r = 0.05
- sigma = 0.20
- N = 500

## Etape 1 - Pricing

Presenter les prix CRR et Black-Scholes.
Modifier sigma ou N pour montrer le recalcul automatique.

## Etape 2 - Balayage de N

- Ouvrir le wizard.
- Verifier le preremplissage.
- Saisir 10, 20, 50, 100, 200, 500.
- Presenter les resultats.
- Afficher le graphique.
- Tester la reinitialisation.

## Etape 3 - IA

Comparer CRR, Black-Scholes et prediction IA.

Presenter la prime d'exercice anticipe,
l'ecart relatif et les temps de calcul.

Black-Scholes est une reference europeenne.
Pour un Put americain, un ecart peut persister.

## Etape 4 - Validation

- Tester N = 0.
- Tester sigma = 0.9.
- Verifier les messages d'erreur.
- Realiser les captures d'ecran.
