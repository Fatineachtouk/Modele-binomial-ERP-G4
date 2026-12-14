# Resultats (brouillon genere automatiquement)

## 1. Convergence de l'arbre CRR vers Black-Scholes

Option : put europeen, S0 = K = 100, T = 1 an, r = 5 %, sigma = 20 %.

| N | Prix CRR | Erreur absolue vs Black-Scholes |
|---|---|---|
| 10 | 5.37635 | 0.19717 |
| 50 | 5.53363 | 0.03989 |
| 100 | 5.55355 | 0.01997 |
| 200 | 5.56353 | 0.00999 |
| 500 | 5.56953 | 0.00400 |
| 1000 | 5.57153 | 0.00200 |

L'erreur diminue quand N augmente, avec un ordre de convergence proche de 1/N.

## 2. Deep Pricing : reseau de neurones contre references simples

Cible : prix americain de l'arbre CRR (N = 300) divise par K. Jeu de test : 20 % du jeu de donnees synthetique.

| Modele | MSE | MAE |
|---|---|---|
| Moyenne | 0.0123531 | 0.09245 |
| Regression lineaire | 0.0089175 | 0.08052 |
| Black-Scholes europeen | 0.0000860 | 0.00367 |
| MLP | 0.0000078 | 0.00220 |
| MLP puts americains proches de la monnaie | 0.0000078 | 0.00216 |

Cas particulier (put americain S0 = K = 100, T = 1, r = 5 %, sigma = 20 %) :

| Methode | Prix |
|---|---|
| Arbre CRR americain (N = 500) | 6.0888 |
| MLP | 5.8431 |
| Black-Scholes europeen | 5.5735 |

## 3. Gain de temps

- Arbre CRR americain (N = 500) : 7.95 ms par option.
- Reseau de neurones : 0.243 ms par option.
- Gain : environ x33.

## 4. Analyse (proposition a reformuler)

- **MLP contre regression lineaire.** Le prix d'une option est une fonction non lineaire de S/K, T et sigma (convexite, payoff en coude, frontiere d'exercice anticipe). Une regression lineaire ne peut pas representer cette forme : sa MAE reste de 0.0805 x K. Le MLP, grace a ses deux couches ReLU, approche cette fonction par morceaux et descend a une MAE de 0.0022 x K, soit une erreur environ 1142 fois plus petite en MSE.
- **MLP contre Black-Scholes.** Black-Scholes est exact pour les options europeennes et pour les calls americains sans dividende, mais il ignore la prime d'exercice anticipe des puts americains, d'ou une MSE de 0.0000860. Le MLP, entraine sur des prix americains, apprend cette prime : sa MSE est environ 11 fois plus faible.
- **Erreur moyenne et erreur ponctuelle.** La MAE de 0.0022 x K est une moyenne sur tout le domaine. Sur un cas precis elle peut etre plus grande : pour le put americain a la monnaie standard, le MLP donne 5.8431 contre 6.0888 pour l'arbre, soit un ecart de 0.25 (4.0 % du prix). Le reseau est donc adapte a une estimation rapide (balayage, ordre de grandeur), l'arbre CRR restant la reference pour un prix precis.
- **Vitesse.** L'inference du MLP en Python pur coute 0.243 ms contre 7.95 ms pour l'arbre N = 500 (gain x33), ce qui permet de l'appeler directement dans Odoo (wizard Prix IA) sans scikit-learn.
- **Limites.** Domaine d'apprentissage borne (S/K entre 0.7 et 1.3, T entre 0.1 et 2 ans, r entre 0 et 8 %, sigma entre 10 % et 60 %) : hors de ce domaine, la prediction n'est pas fiable (le wizard affiche un avertissement). Pas de dividendes. La cible est elle-meme un arbre a N = 300 pas, le MLP herite donc de son erreur de discretisation.
