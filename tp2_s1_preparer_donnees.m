%% TP2 CNN-LSTM — Étape 1 : préparation des données du hackathon
%  - indexe les signaux labellisés (normal / anormal, 5 tensions) et les
%    fichiers des challenges 1 et 2 avec leur vérité terrain officielle ;
%  - retire du jeu d'apprentissage les fichiers dont les challenges sont des
%    copies renommées (empreinte MD5), sinon le réseau "apprend les réponses" ;
%  - extrait les spectrogrammes log-mel et pré-calcule les augmentations des
%    signaux anormaux. Résultat : cache/donnees_tp2.mat
clear; clc;
P = tp2_config();
tic;

%% 1. Index des fichiers
f = dir(fullfile(P.dataDir,'**','*.wav'));
chemin = string(fullfile({f.folder},{f.name}))';
nom    = string({f.name})';
n = numel(nom);
jeu = strings(n,1); label = strings(n,1);
jeu(contains(chemin,filesep+"labeled"+filesep)) = "labeled";
jeu(contains(chemin,"challenge1_test")) = "challenge1";
jeu(contains(chemin,"challenge2_test")) = "challenge2";
label(contains(chemin,filesep+"abnormal"+filesep)) = "anormal";
label(jeu=="labeled" & label=="") = "normal";
tok  = regexp(nom,'volt_(\d\.\d)','tokens','once');
volt = nan(n,1);
for i = 1:n, if ~isempty(tok{i}), volt(i) = str2double(tok{i}{1}); end, end

% vérité terrain officielle des challenges
for c = ["challenge1","challenge2"]
    vt = readtable(fullfile(P.dataDir,c+"_test","verite_terrain.csv"),TextType="string",Delimiter=",");
    [tf,loc] = ismember(nom,vt.fichier);
    label(tf & jeu==c) = vt.label_reel(loc(tf & jeu==c));
end

% signaux faibles (metadata.csv)
opts = detectImportOptions(fullfile(P.dataDir,"metadata.csv"),Delimiter=",",TextType="string");
meta = readtable(fullfile(P.dataDir,"metadata.csv"),opts);
[tf,loc] = ismember(nom,meta.fichier);
faible = false(n,1); faible(tf) = meta.signal_faible(loc(tf))==1;

T = table(chemin,nom,jeu,label,volt,faible);
T = T(T.jeu~="",:);
n = height(T);

%% 2. Empreintes MD5 et dédoublonnage
T.md5 = strings(n,1);
for i = 1:n, T.md5(i) = tp2_md5(T.chemin(i)); end
md5Chal = T.md5(T.jeu~="labeled");
T.copieChallenge = T.jeu=="labeled" & ismember(T.md5,md5Chal);
% volt des fichiers challenge2 retrouvé via leur original labellisé
for i = find(T.jeu=="challenge2")'
    j = find(T.jeu=="labeled" & T.md5==T.md5(i),1);
    if ~isempty(j), T.volt(i) = T.volt(j); end
end
T.apprentissage = T.jeu=="labeled" & ~T.copieChallenge & ~(P.exclureSignauxFaibles & T.faible);

%% 3. Spectrogrammes log-mel
X = cell(n,1);
for i = 1:n
    [x,fs] = audioread(T.chemin(i));
    assert(fs==P.fs,"Fréquence inattendue : %s",T.nom(i));
    X{i} = tp2_logmel(x,P);
end

%% 4. Augmentations des anormaux d'apprentissage
rng(0);
idxAbn = find(T.apprentissage & T.label=="anormal");
Xaug = cell(n,1);
for i = idxAbn'
    x = audioread(T.chemin(i));
    Xaug{i} = cell(P.nAugAbn,1);
    for k = 1:P.nAugAbn
        Xaug{i}{k} = tp2_logmel(tp2_augmenter(x,P),P);
    end
end

save(fullfile(P.cacheDir,'donnees_tp2.mat'),'T','X','Xaug','P','-v7.3');
writetable(removevars(T,'chemin'),fullfile(P.resDir,'index_donnees.csv'));

%% 5. Bilan
fprintf('Fichiers indexés : %d (labellisés %d, challenge1 %d, challenge2 %d)\n', n, ...
    sum(T.jeu=="labeled"),sum(T.jeu=="challenge1"),sum(T.jeu=="challenge2"));
fprintf('Copies des challenges retirées : %d normaux, %d anormaux\n', ...
    sum(T.copieChallenge & T.label=="normal"),sum(T.copieChallenge & T.label=="anormal"));
fprintf('Signaux faibles exclus : %d\n',sum(T.jeu=="labeled" & ~T.copieChallenge & T.faible));
fprintf('Apprentissage : %d normaux, %d anormaux (+%d augmentés)\n', ...
    sum(T.apprentissage & T.label=="normal"),numel(idxAbn),numel(idxAbn)*P.nAugAbn);
fprintf('Challenge1 : %d anormaux / %d ; Challenge2 : %d anormaux / %d\n', ...
    sum(T.jeu=="challenge1" & T.label=="anormal"),sum(T.jeu=="challenge1"), ...
    sum(T.jeu=="challenge2" & T.label=="anormal"),sum(T.jeu=="challenge2"));
fprintf('Taille d''une entrée : %d bandes x %d trames\n',size(X{1},1),size(X{1},2));
fprintf('Durée : %.0f s\n',toc);
