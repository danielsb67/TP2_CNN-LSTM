function X = tp2_logmel(x,P)
%TP2_LOGMEL  Spectrogramme log-mel [numBands x T] (paramètres de l'exemple MathWorks).
persistent afe
if isempty(afe)
    afe = audioFeatureExtractor(SampleRate=P.fs, ...
        Window=hamming(P.winLen,"periodic"), ...
        OverlapLength=P.winLen-P.hopLen, melSpectrum=true);
    setExtractorParameters(afe,"melSpectrum",NumBands=P.numBands,WindowNormalization=false);
end
x = x(:,1);
x = x(1:min(end,P.nSamples));
if numel(x) < P.nSamples, x(end+1:P.nSamples) = 0; end
X = single(log(extract(afe,x) + eps))';
end
