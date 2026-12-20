function y = tp2_augmenter(x,P)
%TP2_AUGMENTER  Augmentation audio inspirée de l'exemple MathWorks
%   (décalage temporel, bruit additif, gain, léger décalage de hauteur).
persistent aug
if isempty(aug)
    aug = audioDataAugmenter(NumAugmentations=1, ...
        TimeStretchProbability=0, ...
        PitchShiftProbability=0.5, SemitoneShiftRange=[-1 1], ...
        VolumeControlProbability=1, VolumeGainRange=[-3 3], ...
        AddNoiseProbability=1, SNRRange=[20 40], ...
        TimeShiftProbability=1, TimeShiftRange=[-0.3 0.3]);
end
d = augment(aug,x,P.fs);
y = d.Audio{1};
y = y(1:min(end,P.nSamples));
if numel(y) < P.nSamples, y(end+1:P.nSamples) = 0; end
end
