%% TP2 CNN-LSTM — Étape 3 : modèles finaux et test sur les challenges
%  Entraînement sur les 566 signaux exploitables (+ augmentations), 3 graines
%  par architecture, prédiction des challenges 1 et 2 avec le seuil Youden
%  issu de la validation croisée. Comparaison avec la réponse du groupe au
%  hackathon et avec l'application (auto-encodeur log-mel).
clear; clc;
P = tp2_config();
load(fullfile(P.cacheDir,'donnees_tp2.mat'),'T','X','Xaug');
load(fullfile(P.resDir,'validation_croisee.mat'),'CV');

idx = find(T.apprentissage);
Xtr = X(idx); lab = T.label(idx);
for i = idx(T.label(idx)=="anormal")'
    Xtr = [Xtr; Xaug{i}]; lab = [lab; repmat("anormal",numel(Xaug{i}),1)]; %#ok<AGROW>
end
ytr = categorical(lab,P.classes);

chal = ["challenge1","challenge2"];
R = struct(); Pred = table();
for arch = P.archis
    seuil = CV.(arch).seuil;
    for s = P.seedsFinal
        t0 = tic;
        [net,info] = tp2_entrainer(Xtr,ytr,arch,P,s);
        R.(arch).temps(s) = toc(t0);
        if s == P.seedsFinal(1)
            R.(arch).historique = info.TrainingHistory;
            R.(arch).net = net;
        end
        for c = chal
            ic = find(T.jeu==c);
            p  = tp2_predire(net,X(ic),arch);
            R.(arch).(c).p(:,s) = p;
            R.(arch).(c).M(s)   = tp2_metriques(T.label(ic)=="anormal",p>=seuil);
        end
        fprintf('[%s] graine %d : C1 %d/50, C2 %d/44 (%.0f s)\n',arch,s, ...
            R.(arch).challenge1.M(s).bonnes,R.(arch).challenge2.M(s).bonnes,R.(arch).temps(s));
    end
    for c = chal
        ic = find(T.jeu==c);
        pm = mean(R.(arch).(c).p,2);                       % moyenne des 3 graines
        R.(arch).(c).pEns = pm;
        R.(arch).(c).Mens = tp2_metriques(T.label(ic)=="anormal",pm>=seuil);
        [~,~,~,R.(arch).(c).auc] = perfcurve(T.label(ic)=="anormal",pm,true);
        Pred = [Pred; table(T.nom(ic),repmat(c,numel(ic),1),repmat(arch,numel(ic),1), ...
            T.label(ic),pm,repmat(seuil,numel(ic),1),pm>=seuil, ...
            VariableNames=["fichier","challenge","modele","verite","p_anormal","seuil","predit_anormal"])]; %#ok<AGROW>
    end
end

%% Références : réponse du groupe au hackathon et application (auto-encodeur)
ref.groupe.challenge1 = ismember(T.nom(T.jeu=="challenge1"),compose("%02d_volt_1.0.wav",[10 16 17]'));
ref.groupe.challenge2 = ismember(T.nom(T.jeu=="challenge2"),compose("%02d_section_00.wav",[5 9 13 18 25 33 41 42 43 44]'));
for c = chal
    ic = find(T.jeu==c);
    a  = readtable(fullfile(P.dataDir,c+"_test","resultats_app.csv"),TextType="string",Delimiter=",");
    [~,loc] = ismember(T.nom(ic),a.fichier);
    ref.app.(c) = a.verdict(loc)=="ANORMAL";
    for r = ["groupe","app"]
        ref.(r).("M_"+c) = tp2_metriques(T.label(ic)=="anormal",ref.(r).(c));
    end
end

save(fullfile(P.resDir,'resultats_challenges.mat'),'R','ref','-v7.3');
writetable(Pred,fullfile(P.resDir,'predictions_challenges.csv'));

%% Tableau récapitulatif
lignes = ["Groupe au hackathon","Application (auto-encodeur)","CNN-LSTM 1D (3 graines)","CNN-LSTM 2D (3 graines)"];
Rec = table();
for c = chal
    Ms = {ref.groupe.("M_"+c),ref.app.("M_"+c),R.cnn1d.(c).Mens,R.cnn2d.(c).Mens};
    for m = 1:4
        M = Ms{m};
        Rec = [Rec; table(lignes(m),c,M.bonnes,M.N,M.VP,M.VP+M.FN,M.FP,M.rappel,M.F1, ...
            VariableNames=["methode","challenge","bonnes","total","anomalies_trouvees","anomalies","fausses_alertes","rappel","F1"])]; %#ok<AGROW>
    end
end
disp(Rec);
writetable(Rec,fullfile(P.resDir,'comparaison_methodes.csv'));
for arch = P.archis
    fprintf('[%s] AUC C1 = %.3f, AUC C2 = %.3f, seuil = %.3f\n',arch, ...
        R.(arch).challenge1.auc,R.(arch).challenge2.auc,CV.(arch).seuil);
    for c = chal
        b = arrayfun(@(m) m.bonnes,R.(arch).(c).M);
        fprintf('   %s par graine : %s\n',c,mat2str(b));
    end
end
