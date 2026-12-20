function M = tp2_metriques(yVrai,pred)
%TP2_METRIQUES  yVrai, pred logiques (true = anormal).
yVrai = logical(yVrai(:)); pred = logical(pred(:));
M.VP = sum(pred & yVrai);  M.FN = sum(~pred & yVrai);
M.FP = sum(pred & ~yVrai); M.VN = sum(~pred & ~yVrai);
M.N  = numel(yVrai);
M.exactitude = (M.VP+M.VN)/M.N;
M.rappel     = M.VP/max(1,M.VP+M.FN);
M.precision  = M.VP/max(1,M.VP+M.FP);
M.F1         = 2*M.precision*M.rappel/max(eps,M.precision+M.rappel);
M.bonnes     = M.VP+M.VN;
end
