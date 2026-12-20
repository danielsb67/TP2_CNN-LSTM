%% TP2 CNN-LSTM — Étape 4 : figures et tableaux du rapport
clear; clc; close all;
P = tp2_config();
load(fullfile(P.cacheDir,'donnees_tp2.mat'),'T','X');
load(fullfile(P.resDir,'validation_croisee.mat'),'CV');
load(fullfile(P.resDir,'resultats_challenges.mat'),'R','ref');
nomA = struct('cnn1d',"CNN-LSTM 1D",'cnn2d',"CNN-LSTM 2D");
coul = struct('cnn1d',[0.00 0.45 0.74],'cnn2d',[0.85 0.33 0.10]);
sauver = @(f,n) sauverFigure(f,n,P);
set(groot,'defaultAxesFontSize',10,'defaultFigureColor','w');

%% F1 — spectrogrammes log-mel normal / anormal (même tension)
v = [1.0 3.0]; f = figure(Position=[100 100 1000 560],Visible="off");
tl = tiledlayout(2,2,TileSpacing="compact"); k = 0;
t  = (0:size(X{1},2)-1)*P.hopLen/P.fs;
for vi = v
    for lb = ["normal","anormal"]
        k = k+1; i = find(T.jeu=="labeled" & T.label==lb & T.volt==vi,1);
        nexttile; imagesc(t,1:P.numBands,X{i}); axis xy; colormap turbo; clim([-12 2]);
        title(sprintf('%s, %.1f V',lb,vi)); xlabel('temps (s)'); ylabel('bande mel');
    end
end
cb = colorbar; cb.Layout.Tile = 'east'; cb.Label.String = 'log énergie mel';
title(tl,'Entrée des réseaux : spectrogrammes log-mel 128 bandes x 309 trames');
sauver(f,"F1_spectrogrammes_logmel");

%% F2 — courbes d'apprentissage (modèle final, graine 1)
f = figure(Position=[100 100 1000 380],Visible="off"); tiledlayout(1,2,TileSpacing="compact");
for m = ["Loss","Accuracy"]
    nexttile; hold on;
    for a = P.archis
        h = R.(a).historique; y = h.(m);
        plot(h.Iteration,y,Color=[coul.(a) 0.25]);
        plot(h.Iteration,movmean(y,15),Color=coul.(a),LineWidth=1.6,DisplayName=nomA.(a));
    end
    xlabel('itération'); grid on;
    if m=="Loss", ylabel('perte (entropie croisée)'); set(gca,'YScale','log');
    else, ylabel('exactitude mini-lot (%)'); ylim([50 100]); end
    legend(findobj(gca,'LineWidth',1.6),Location="best");
end
sauver(f,"F2_courbes_apprentissage");

%% F3 — ROC hors pli (validation croisée 5 plis)
f = figure(Position=[100 100 520 460],Visible="off"); hold on;
for a = P.archis
    plot(CV.(a).fpr,CV.(a).tpr,Color=coul.(a),LineWidth=1.8, ...
        DisplayName=sprintf('%s (AUC = %.3f)',nomA.(a),CV.(a).auc));
end
plot([0 1],[0 1],'k:',HandleVisibility="off");
xlabel('taux de fausses alertes'); ylabel('taux de détection (rappel)');
title('ROC hors pli, 541 normaux / 25 anormaux'); legend(Location="southeast"); grid on; axis square;
axes(Position=[0.42 0.3 0.3 0.3]); hold on; box on;
for a = P.archis, plot(CV.(a).fpr,CV.(a).tpr,Color=coul.(a),LineWidth=1.5); end
xlim([0 0.1]); ylim([0.8 1]); title('zoom','FontWeight','normal');
sauver(f,"F3_roc_validation_croisee");

%% F4 — scores par fichier sur les challenges
f = figure(Position=[100 100 1100 600],Visible="off"); tiledlayout(2,2,TileSpacing="compact");
for a = P.archis
    for c = ["challenge1","challenge2"]
        nexttile; ic = find(T.jeu==c); p = R.(a).(c).pEns; an = T.label(ic)=="anormal";
        semilogy(find(~an),max(p(~an),1e-6),'o',Color=[0.4 0.4 0.4],MarkerFaceColor=[0.8 0.8 0.8]); hold on;
        semilogy(find(an),max(p(an),1e-6),'s',Color=coul.(a),MarkerFaceColor=coul.(a),MarkerSize=7);
        yline(CV.(a).seuil,'k--','seuil Youden',LabelHorizontalAlignment="left");
        yline(0.5,':','0,5',Color=[0.5 0.5 0.5],LabelHorizontalAlignment="left",LabelVerticalAlignment="bottom");
        ylim([1e-6 2]); xlim([0 numel(ic)+1]); grid on;
        title(sprintf('%s, %s (AUC = %.3f)',nomA.(a),c,R.(a).(c).auc));
        xlabel('n° de fichier'); ylabel('P(anormal)');
        if a=="cnn1d" && c=="challenge1", legend(["normal (vérité)","anormal (vérité)"],Location="southeast"); end
    end
end
sauver(f,"F4_scores_challenges");

%% F5 — matrices de confusion (moyenne des 3 graines, seuil Youden)
f = figure(Position=[100 100 900 700],Visible="off"); tiledlayout(2,2,TileSpacing="compact");
for a = P.archis
    for c = ["challenge1","challenge2"]
        nexttile; ic = find(T.jeu==c);
        yt = categorical(T.label(ic),P.classes);
        yp = categorical(P.classes(1+(R.(a).(c).pEns>=CV.(a).seuil))',P.classes);
        cc = confusionchart(yt,yp); cc.Title = nomA.(a)+", "+c;
        cc.XLabel = 'prédit'; cc.YLabel = 'vérité';
    end
end
sauver(f,"F5_matrices_confusion");

%% F6 — comparaison des méthodes
Rec = readtable(fullfile(P.resDir,'comparaison_methodes.csv'),TextType="string");
meth = unique(Rec.methode,'stable');
f = figure(Position=[100 100 1000 400],Visible="off"); tiledlayout(1,2,TileSpacing="compact");
for c = ["challenge1","challenge2"]
    nexttile; r = Rec(Rec.challenge==c,:);
    b = bar(categorical(meth,meth),[r.anomalies_trouvees r.fausses_alertes],'grouped');
    b(1).FaceColor = [0.2 0.6 0.3]; b(2).FaceColor = [0.8 0.2 0.2];
    for j = 1:2, text(b(j).XEndPoints,b(j).YEndPoints,string(b(j).YData),HorizontalAlignment="center",VerticalAlignment="bottom"); end
    yline(r.anomalies(1),'--',sprintf('%d réelles',r.anomalies(1)),LabelHorizontalAlignment="left");
    title(sprintf('%s (%d fichiers)',c,r.total(1))); ylabel('nombre de fichiers');
    legend(["anomalies trouvées","fausses alertes"],Location="northwest"); grid on;
    ylim([0 r.anomalies(1)+5]);
end
sauver(f,"F6_comparaison_methodes");

%% Tableau : sensibilité au seuil
S = table();
for a = P.archis
    for c = ["challenge1","challenge2"]
        ic = find(T.jeu==c); yv = T.label(ic)=="anormal"; p = R.(a).(c).pEns;
        for s = [CV.(a).seuil 0.5]
            M = tp2_metriques(yv,p>=s);
            S = [S; table(nomA.(a),c,s,M.bonnes,M.VP,M.FP,M.FN,VariableNames=["modele","challenge","seuil","bonnes","VP","FP","FN"])]; %#ok<AGROW>
        end
    end
end
disp(S); writetable(S,fullfile(P.resDir,'sensibilite_seuil.csv'));
close all;
fprintf('Figures écrites dans %s\n',P.figDir);

function sauverFigure(f,n,P)
% thème clair forcé (indépendant du thème du bureau MATLAB) puis export PNG
try, theme(f,"light"); catch, end
exportgraphics(f,fullfile(P.figDir,n+".png"),Resolution=200,BackgroundColor="white");
end
