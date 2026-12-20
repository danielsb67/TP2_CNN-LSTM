# TP2 CNN-LSTM 1D et 2D, détection de sons anormaux de moteur

Module *Diagnostic et maintenance par IA*, Master 2 MESI, Université de Strasbourg.
Encadrant : Dr. Dominique Knittel. Auteur : Daniel BAL.

Adaptation de l'exemple MathWorks
[Sequence Classification Using CNN-LSTM Network](https://fr.mathworks.com/help/deeplearning/ug/sequence-classification-using-cnn-lstm-network.html)
(`openExample("deeplearning_shared/SequenceClassificationUsingCNNLSTMNetworkExample")`)
aux données du hackathon MESI de septembre : enregistrements de moteur (WAV 16 kHz, 10 s,
5 tensions d'alimentation), à classer normal ou anormal.

![Spectrogrammes log-mel](figures/F1_spectrogrammes_logmel.png)

## Résultats

Test sur les deux challenges du hackathon (vérité terrain officielle), seuil de Youden fixé
par validation croisée, moyenne de 3 graines.

| Méthode | Challenge 1 (5 anomalies / 50) | Challenge 2 (12 anomalies / 44) |
|---|---|---|
| Groupe au hackathon | 46/50 | 42/44 |
| Application (auto-encodeur) | 43/50 | 40/44 |
| CNN-LSTM 1D | 46/50 | 43/44 |
| **CNN-LSTM 2D** | **47/50** (5/5 anomalies) | **43/44** (12/12 anomalies) |

Validation croisée 5 plis (541 normaux, 25 anormaux) : AUC hors pli 0,999 (1D) et 0,984 (2D).

![Comparaison des méthodes](figures/F6_comparaison_methodes.png)

## Points de méthode

- **Fuite de données évitée.** 58 des 94 fichiers des challenges sont des copies renommées de
  fichiers labellisés (empreinte MD5). Ils sont retirés de l'apprentissage.
- **Déséquilibre.** 25 anormaux pour 541 normaux, chaque anormal est augmenté 25 fois
  (décalage temporel, bruit, gain, hauteur), comme dans l'exemple MathWorks.
- **Entrée.** Spectrogramme log-mel 128 bandes × 309 trames (fenêtre 2048, pas 512).
- **2D** : architecture de l'exemple (4 blocs Conv2D, LSTM 256), 654 530 paramètres.
- **1D** : bandes mel en canaux, 3 blocs Conv1D, LSTM 128, 247 490 paramètres.

## Utilisation

MATLAB R2026a avec Deep Learning, Audio, Signal Processing et Statistics and Machine Learning
Toolbox. Un GPU est conseillé (environ 8 min sur RTX 5070 Ti).

1. Régler `P.dataDir` dans `tp2_config.m` vers le dossier des données du hackathon
   (`labeled/normal|abnormal/volt_X/`, `challenge1_test/`, `challenge2_test/`, `metadata.csv`).
   Les données ne sont pas incluses dans ce dépôt.
2. Lancer `main_tp2.m`.

| Fichier | Rôle |
|---|---|
| `tp2_config.m` | Paramètres (chemins, log-mel, protocole, entraînement) |
| `tp2_s1_preparer_donnees.m` | Index, dédoublonnage MD5, log-mel, augmentations |
| `tp2_s2_validation_croisee.m` | Validation croisée 5 plis, AUC hors pli, seuil Youden |
| `tp2_s3_test_challenges.m` | Modèles finaux (3 graines), challenges 1 et 2, comparaison |
| `tp2_s4_figures.m` | Figures F1 à F6, sensibilité au seuil |
| `fonctions/` | Architectures, entraînement, prédiction, log-mel, augmentation, métriques |
| `resultats/` | Prédictions par fichier et tableaux de comparaison (CSV) |
| `figures/` | Figures du rapport |
