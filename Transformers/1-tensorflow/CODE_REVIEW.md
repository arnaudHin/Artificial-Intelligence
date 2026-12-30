# Revue de code — TensorFlow Transformer

Ce document regroupe les points relevés lors d'une revue statique des fichiers TensorFlow. Il distingue les problèmes de correction potentiels des améliorations de performance et de maintenabilité.

**Important :** le code n'a pas été exécuté dans le cadre de cette revue. Les remarques ci-dessous doivent être vérifiées avec la version de TensorFlow/Keras utilisée et confirmées par des tests.

## Priorité haute — correction et stabilité

### 1. Learning-rate schedule : division par zéro au premier pas

Dans `run_train.py` et `run_partrain_TF.py`, le scheduler utilise :

```python
arg1 = tf.math.rsqrt(step)
arg2 = step * (self.warmup_steps ** -1.5)
return tf.math.rsqrt(self.d_model) * tf.math.minimum(arg1, arg2)
```

Si `step == 0`, `rsqrt(0)` vaut l'infini. Le minimum peut masquer cette valeur dans le résultat, mais le calcul intermédiaire est non fini et peut générer des gradients/valeurs problématiques selon le contexte d'exécution.

**À corriger :** utiliser un compteur de pas démarrant à 1, ou calculer le scheduler à partir de `step + 1`. Ajouter un test des premières valeurs du learning rate : elles doivent être finies, positives après le démarrage et suivre la phase de warmup attendue.

### 2. Entraînement distribué : normalisation de la loss et des gradients

Dans `run_partrain_TF.py`, la loss est normalisée localement sur chaque replica par le nombre de tokens non-PAD de ce replica, puis les résultats sont agrégés.

Cela revient à agréger des moyennes locales, et non nécessairement à calculer la moyenne globale pondérée par le nombre de tokens valides. Si les replicas traitent des séquences de longueurs différentes, leur contribution peut être incorrectement pondérée. L'échelle du gradient peut également dépendre du nombre de replicas et de la sémantique de réduction de l'optimizer sous `MirroredStrategy`.

**À corriger :**
- définir explicitement la loss globale comme somme des losses des tokens non-PAD divisée par le nombre global de tokens non-PAD ;
- utiliser une stratégie compatible avec `tf.distribute`, par exemple `tf.nn.compute_average_loss` avec une normalisation cohérente, ou une réduction explicite des sommes et dénominateurs ;
- vérifier précisément la réduction des gradients effectuée par l'optimizer ;
- comparer un pas d'entraînement sur un device et sur plusieurs replicas avec le même batch global.

La métrique d'accuracy et la métrique de loss doivent elles aussi être agrégées à partir de sommes et de comptes globaux, pas par moyenne non pondérée de moyennes locales.

### 3. Sérialisation Keras : `Transformer.get_config()`

Le `get_config()` de `Transformer` renvoie des noms de paramètres qui ne correspondent pas aux arguments attendus par son constructeur (par exemple `layers`, `nb_heads`, `dim_model`, etc. au lieu des noms réellement utilisés par `__init__`). Il ne fusionne pas non plus la configuration de base via `super().get_config()`.

**À corriger :**
- renvoyer les paramètres exacts du constructeur ;
- inclure `super().get_config()` ;
- enregistrer les classes personnalisées avec `@tf.keras.utils.register_keras_serializable` ;
- tester un cycle complet `save()` puis `load_model()` dans l'environnement Keras cible.

Le helper `load_saved_transformer_model()` charge le modèle sans fournir de `custom_objects`. Selon le format et la version de Keras, les classes subclassées personnalisées peuvent ne pas être restaurées correctement. Préférer l'enregistrement explicite des classes et tester la sauvegarde/restauration.

## Priorité moyenne — robustesse et maintenabilité

### 4. Effets de bord à l'import dans `preprocess_dataset.py`

Le module semble effectuer des opérations de préparation/sauvegarde et construire un dataset lors de son import.

Un simple `import preprocess_dataset` peut donc déclencher des traitements lourds ou modifier des fichiers. Cela rend les tests, la réutilisation et l'import depuis d'autres scripts plus risqués.

**À corriger :** déplacer les opérations d'exécution dans une fonction `main()` et les protéger par :

```python
if __name__ == "__main__":
    main()
```

Les fonctions de prétraitement doivent rester importables sans lancer de calcul ni écrire de fichiers.

### 5. Agrégation des métriques dans `run_train.py`

La loss renvoyée par `loss_function` est déjà normalisée par le nombre de tokens non-PAD du batch. Si `tf.keras.metrics.Mean` reçoit ensuite ces scalaires, chaque batch pèse autant, quelle que soit sa quantité de tokens valides.

La moyenne obtenue sur l'epoch n'est donc pas nécessairement la moyenne par token de l'ensemble de l'epoch. Le même type de problème peut concerner l'accuracy.

**À corriger :** accumuler la somme des losses (ou erreurs) et le nombre de tokens valides, puis effectuer la division à la fin de l'epoch. Pour l'accuracy, accumuler le nombre de prédictions correctes et le nombre d'éléments évalués.

### 6. Contrôle de fin de séquence dans `Translator`

La boucle d'inférence utilise `tf.range` et un test Python sur un tenseur, du type `if predicted_id == end`. En exécution eager avec une seule valeur, cela peut fonctionner, mais ce schéma est fragile lors du passage sous `tf.function` et avec des changements de forme.

**À corriger :** utiliser un test explicite avec `tf.reduce_all`/`tf.reduce_any` selon la forme du batch, ou une boucle TensorFlow (`tf.while_loop`) si l'inférence doit être graph-compatible. Tester avec batch size 1 et supérieur à 1 si ce dernier est supporté.

## Priorité performance — inférence

### 7. Recalcul de l'encodeur à chaque token

Dans `Translator.__call__`, chaque itération appelle le Transformer complet avec l'entrée source et la séquence cible générée jusque-là. L'encodeur est donc recalculé à chaque token, alors que l'entrée source ne change pas.

**Amélioration recommandée :** calculer une seule fois les représentations de l'encodeur, puis les réutiliser à chaque étape du décodeur.

### 8. Absence de KV cache dans le décodeur

À chaque token généré, l'attention causale du décodeur recalcule les projections clés/valeurs des tokens précédents. Pour des séquences longues, cela augmente fortement le coût de l'inférence autoregressive.

**Amélioration ultérieure :** implémenter un cache K/V par couche du décodeur, en ajoutant uniquement les projections du nouveau token à chaque étape. C'est une évolution plus importante qui nécessite de revoir l'API des couches d'attention et de valider soigneusement les masques et les dimensions.

## Points à valider par des tests

- Vérifier les dimensions et le broadcasting des masques source padding, target padding et look-ahead sur plusieurs batch sizes et longueurs.
- Confirmer que les masques utilisent bien la convention attendue par la fonction d'attention (positions autorisées/interdites) et que leur combinaison par `tf.maximum` est cohérente avec cette convention.
- Vérifier que les tokens PAD sont exclus correctement de la loss et des métriques.
- Tester la convergence et la stabilité numérique du scheduler dès les premiers pas.
- Comparer entraînement mono-device et multi-replica à batch global identique.
- Tester sauvegarde/chargement, puis une inférence de bout en bout sur un petit exemple connu.

## Ordre de correction proposé

1. Corriger le scheduler et écrire un test de valeurs finies.
2. Corriger la normalisation distribuée de la loss/gradients et les métriques.
3. Corriger la sérialisation Keras et valider save/load.
4. Supprimer les effets de bord à l'import du prétraitement.
5. Rendre l'arrêt de génération robuste et compatible avec le mode d'exécution visé.
6. Optimiser l'inférence : encoder calculé une seule fois, puis KV cache.

