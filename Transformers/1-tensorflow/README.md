# Transformer — TensorFlow

Cette partie contient une implémentation pédagogique d'un Transformer avec TensorFlow / Keras, inspirée de l'architecture décrite dans *Attention Is All You Need*.

## Fichiers

- `transformer_model.py` : briques du modèle (attention multi-têtes, encodeur, décodeur, masques, modèle Transformer et traduction autorégressive).
- `preprocess_dataset.py` : préparation des données et des tokenizers.
- `run_train.py` : entraînement sur un seul device.
- `run_partrain_TF.py` : entraînement distribué avec `tf.distribute.MirroredStrategy`.
- `run_inference.py` : chargement du modèle et génération de séquences.

## Organisation et exécution

Les scripts d'entraînement et de prétraitement sont des points d'entrée distincts. Vérifier les chemins de données, les vocabulaires et les paramètres de séquence avant exécution. Les dépendances principales sont TensorFlow et les bibliothèques utilisées par le pipeline de données/tokenization.

Cette version est conservée comme base d'étude. Les points identifiés lors de la revue statique sont consignés dans [CODE_REVIEW.md](CODE_REVIEW.md) ; ils doivent être traités et validés par des tests avant de considérer le pipeline comme robuste.

## Notes

La revue ayant été effectuée par lecture du code, les remarques ne constituent pas une validation par exécution. Aucun entraînement complet ni test de bout en bout n'a été lancé.
