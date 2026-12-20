%% TP2 — Diagnostic et maintenance par IA : CNN-LSTM 1D et 2D
%  Détection de sons anormaux de moteur (données du hackathon MESI).
%  Inspiré de l'exemple MathWorks :
%    openExample("deeplearning_shared/SequenceClassificationUsingCNNLSTMNetworkExample")
%  Exécution complète : environ 8 min sur GPU (RTX 5070 Ti).
tp2_s1_preparer_donnees;     % index, dédoublonnage MD5, log-mel, augmentations
tp2_s2_validation_croisee;   % 5 plis : AUC hors pli et seuil de décision
tp2_s3_test_challenges;      % modèles finaux, challenges 1 et 2, comparaison
tp2_s4_figures;              % figures et tableaux du rapport
