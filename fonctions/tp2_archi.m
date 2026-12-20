function layers = tp2_archi(arch,P,T)
%TP2_ARCHI  Architectures CNN-LSTM 1D et 2D.
%   2D : reprise directe de l'exemple MathWorks "Sequence Classification
%        Using CNN-LSTM Network" (4 blocs conv2D 3x3, filtres 64-64-128-128,
%        pooling 2x2 puis [4 2], flatten, LSTM 256), adaptée à 2 classes.
%   1D : les 128 bandes mel sont des canaux, la convolution glisse sur le
%        temps seul (convolution1dLayer), puis LSTM 128.
switch arch
    case "cnn1d"
        layers = [
            sequenceInputLayer(P.numBands,MinLength=T,Normalization="zscore",Name="entree")
            convolution1dLayer(5,64,Padding="same")
            batchNormalizationLayer
            reluLayer
            maxPooling1dLayer(2,Stride=2)
            convolution1dLayer(3,128,Padding="same")
            batchNormalizationLayer
            reluLayer
            maxPooling1dLayer(2,Stride=2)
            convolution1dLayer(3,128,Padding="same")
            batchNormalizationLayer
            reluLayer
            maxPooling1dLayer(2,Stride=2)
            lstmLayer(128,OutputMode="last")
            dropoutLayer(0.3)
            fullyConnectedLayer(numel(P.classes))
            softmaxLayer];
    case "cnn2d"
        layers = [
            sequenceInputLayer([P.numBands 1],MinLength=T,Normalization="zscore",Name="entree")
            convolution2dLayer(3,64,Padding="same")
            batchNormalizationLayer
            reluLayer
            maxPooling2dLayer(2,Stride=2)
            convolution2dLayer(3,64,Padding="same")
            batchNormalizationLayer
            reluLayer
            maxPooling2dLayer([4 2],Stride=[4 2])
            convolution2dLayer(3,128,Padding="same")
            batchNormalizationLayer
            reluLayer
            maxPooling2dLayer([4 2],Stride=[4 2])
            convolution2dLayer(3,128,Padding="same")
            batchNormalizationLayer
            reluLayer
            maxPooling2dLayer([4 2],Stride=[4 2])
            flattenLayer
            lstmLayer(256,OutputMode="last")
            dropoutLayer(0.3)
            fullyConnectedLayer(numel(P.classes))
            softmaxLayer];
    otherwise
        error("Architecture inconnue : %s",arch);
end
end
