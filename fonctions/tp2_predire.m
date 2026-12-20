function p = tp2_predire(net,X,arch)
%TP2_PREDIRE  Probabilité de la classe "anormal" (2e sortie).
X = tp2_formater(X,arch);
s = minibatchpredict(net,X,MiniBatchSize=64,SequencePaddingDirection="left");
p = double(gather(s(:,2)));
end
