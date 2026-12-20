%% TP2 CNN-LSTM — Étape 2 : validation croisée stratifiée (5 plis)
%  Avec seulement 25 anormaux exploitables, un unique découpage 80/20 ne
%  laisserait que 5 anormaux en validation. La validation croisée fournit un
%  score "hors pli" pour chacun des 566 signaux : AUC fiable et seuil de
%  décision (indice de Youden) choisi SANS toucher aux challenges.
clear; clc;
P = tp2_config();
load(fullfile(P.cacheDir,'donnees_tp2.mat'),'T','X','Xaug');

idx = find(T.apprentissage);
y   = categorical(T.label(idx),P.classes);
rng(P.seedCV);
cvp = cvpartition(y,'KFold',P.kFolds,'Stratify',true);

CV = struct();
for arch = P.archis
    oof = nan(numel(idx),1); aucPli = nan(P.kFolds,1); tPli = nan(P.kFolds,1);
    for k = 1:P.kFolds
        tr = idx(training(cvp,k)); te = idx(test(cvp,k));
        [Xtr,ytr] = assembler(tr,T,X,Xaug,P);
        t0 = tic;
        net = tp2_entrainer(Xtr,ytr,arch,P,P.seedCV*100+k);
        tPli(k) = toc(t0);
        p = tp2_predire(net,X(te),arch);
        oof(test(cvp,k)) = p;
        [~,~,~,aucPli(k)] = perfcurve(T.label(te)=="anormal",p,true);
        fprintf('[%s] pli %d/%d : AUC = %.3f  (%d ex. d''apprentissage, %.0f s)\n', ...
            arch,k,P.kFolds,aucPli(k),numel(ytr),tPli(k));
    end
    yv = T.label(idx)=="anormal";
    [fpr,tpr,thr,auc] = perfcurve(yv,oof,true);
    [~,iJ] = max(tpr-fpr);
    seuil = thr(iJ);
    M = tp2_metriques(yv,oof>=seuil);
    M05 = tp2_metriques(yv,oof>=0.5);
    fprintf('[%s] AUC hors pli = %.3f | seuil Youden = %.3f -> rappel %.2f, FP %d/%d\n', ...
        arch,auc,seuil,M.rappel,M.FP,sum(~yv));
    CV.(arch) = struct('oof',oof,'idx',idx,'aucPli',aucPli,'auc',auc, ...
        'fpr',fpr,'tpr',tpr,'seuil',seuil,'M',M,'M05',M05,'tPli',tPli, ...
        'nParam',sum(cellfun(@numel,net.Learnables.Value)));
end
save(fullfile(P.resDir,'validation_croisee.mat'),'CV','cvp');

function [Xtr,ytr] = assembler(tr,T,X,Xaug,P)
% signaux d'origine + augmentations des seuls anormaux du pli d'apprentissage
Xtr = X(tr); lab = T.label(tr);
for i = tr(T.label(tr)=="anormal")'
    Xtr = [Xtr; Xaug{i}]; %#ok<AGROW>
    lab = [lab; repmat("anormal",numel(Xaug{i}),1)]; %#ok<AGROW>
end
ytr = categorical(lab,P.classes);
end
