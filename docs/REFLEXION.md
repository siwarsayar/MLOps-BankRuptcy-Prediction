# Réflexion sur les essais

## Pourquoi ce sujet
Le risque de défaut d'une entreprise est au cœur du métier bancaire. La classe à prédire
est très rare (0,77 %), ce qui oblige à réfléchir aux métriques plutôt qu'à viser une
bonne exactitude.

## Deux pièges dans les données
1. **Virgules perdues.** `511.267` est écrit `511267` dans le fichier publié. Règle : une
   valeur sans point est divisée par 1000. Preuve : la part des lignes où *ventes = coût +
   marge* et *EBITDA = EBIT + amortissements* passe de 33,8 % à 99,99 %.
2. **Étiquette par entreprise.** Une entreprise en faillite est marquée `failed` sur toutes
   ses années, même dix ans avant. Je ne garde `defaut = 1` que sur sa dernière année
   connue. C'est une hypothèse : je suppose que la faillite suit cette dernière année,
   comme l'indique la documentation des auteurs.

## Pourquoi un découpage dans le temps
Un tirage aléatoire mettrait 2015 dans l'apprentissage et 2010 dans le test, et répartirait
les années d'une même entreprise des deux côtés. En production, on prédit toujours le futur.

## Pourquoi ces métriques
- **Exactitude : écartée.** Répondre toujours « non » donne plus de 99 %.
- **PR-AUC : critère de choix.** Elle mesure si les vraies faillites arrivent en tête du
  classement. Un tirage au hasard donnerait environ 0,008.
- **ROC-AUC : en complément.** Elle distingue mal les modèles ici (0,899 à 0,903).
- **Rappel à 10 % d'alertes : lecture métier.** Si l'analyste revoit 10 % des dossiers,
  combien de faillites voit-il passer ?

## Ce que disent les essais
- Tous les modèles battent nettement le Z-score d'Altman.
- `class_weight="balanced"` n'aide pas la régression et fausse les probabilités : écarté.
- Forêt et gradient boosting sont proches. Avec 87 faillites en validation, l'écart de
  PR-AUC (0,194 contre 0,172) n'est pas une certitude. Je suis la règle fixée avant.
- Le ratio valeur de marché / dettes est de loin le plus utile.

## Limites
- Précision de 6,7 % sur le test : environ 14 alertes sur 15 sont fausses. L'outil trie, il
  ne décide pas.
- Intervalle à 95 % du rappel sur le test : 71 % à 86 %.
- Il faut une valeur de marché, donc une entreprise cotée.
- Peu de faillites dans les premières années (moins de 0,3 % avant 2002) : les données
  y sont sans doute incomplètes.
- Les comptes sont publiés après la clôture : une partie du délai d'un an est déjà passée.
- Données arrêtées en 2018. En production, il faudrait suivre la dérive et réentraîner.
