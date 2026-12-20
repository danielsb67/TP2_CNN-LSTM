function Xc = tp2_formater(Xc,arch)
%TP2_FORMATER  Mise en forme attendue par trainnet pour des cellules de séquences.
%   1D (séquence de vecteurs)   : [T x 128]      (temps x canaux)
%   2D (séquence d'images 1-D)  : [128 x 1 x T]  (fréquence x canal x temps), comme l'exemple
if arch == "cnn1d"
    Xc = cellfun(@(x) x.',Xc,UniformOutput=false);
else
    Xc = cellfun(@(x) reshape(x,size(x,1),1,size(x,2)),Xc,UniformOutput=false);
end
end
