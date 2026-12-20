function P = tp2_config()
%TP2_CONFIG  Paramètres centralisés du TP2 CNN-LSTM (diagnostic acoustique).
%   Données : hackathon MESI de septembre (sons de moteur, WAV 16 kHz, 10 s,
%   5 tensions d'alimentation), format type DCASE Task 2 / MIMII.

P.root     = fileparts(mfilename('fullpath'));
P.dataDir  = 'C:\Users\Daniel\Documents\PROJETS\IA\Anomaly_detection\data';  % à adapter
P.cacheDir = fullfile(P.root,'cache');
P.resDir   = fullfile(P.root,'resultats');
P.figDir   = fullfile(P.root,'figures');

% --- Caractéristiques (identiques à l'exemple MathWorks) -----------------
P.fs       = 16000;
P.nSamples = 160000;     % 10 s
P.winLen   = 2048;       % fenêtre de Hamming périodique
P.hopLen   = 512;        % recouvrement 1536
P.numBands = 128;        % bandes mel

% --- Données --------------------------------------------------------------
P.exclureSignauxFaibles = true;  % signaux "faibles" repérés au hackathon
P.nAugAbn  = 25;                 % augmentations par signal anormal d'entraînement

% --- Protocole ------------------------------------------------------------
P.kFolds     = 5;
P.seedCV     = 1;
P.seedsFinal = [1 2 3];
P.archis     = ["cnn1d","cnn2d"];   % noms utilisables comme champs de structure

% --- Entraînement ---------------------------------------------------------
P.maxEpochs = 20;
P.miniBatch = 32;
P.lr        = 1e-3;
P.lrDropPer = 8;
P.lrDropFac = 0.3;
P.l2        = 5e-4;
P.classes   = ["normal","anormal"];

addpath(fullfile(P.root,'fonctions'));
for d = {P.cacheDir,P.resDir,P.figDir}
    if ~isfolder(d{1}), mkdir(d{1}); end
end
end
