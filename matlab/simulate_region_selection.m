%% simulate_region_selection.m
% False-positive rate of three comodulogram summary rules when there is NO
% true medication effect (thesis Section 3.12 / Table 4.7).
%
% Each simulated data set has 15 patients. For each patient, the OFF and ON
% recordings are represented by two independent halves of a 15 x 18
% comodulogram of Gaussian noise (no effect); the full-recording map is the
% mean of its two halves. The three rules are those of test_region_selection.m:
%   A  whole map        mean over the full grid
%   B  circular box     3 x 3 box where OFF - ON is largest, chosen and
%                       measured on the same (full) maps
%   C  cross-validated  box chosen in one half, measured in the other half
%                       (both directions, averaged)
% Each rule is tested with a paired Wilcoxon signed-rank test (OFF vs ON).
%
% Requires the Statistics and Machine Learning Toolbox (signrank).

clear; clc;
rng(20261129);
nSim = 500; nPat = 15; nA = 15; nP = 18; b = 3; alpha = 0.05;

boxmean = @(M) conv2(M, ones(b)/b^2, 'valid');
pA = nan(nSim,1); pB = pA; pC = pA;
for s = 1:nSim
    A = nan(nPat,2); B = A; C = A;
    for i = 1:nPat
        h1o = randn(nA,nP); h2o = randn(nA,nP);   % OFF halves
        h1n = randn(nA,nP); h2n = randn(nA,nP);   % ON halves
        Mo = (h1o + h2o)/2;  Mn = (h1n + h2n)/2;   % full recordings
        A(i,:) = [mean(Mo(:)) mean(Mn(:))];
        bo = boxmean(Mo); bn = boxmean(Mn); [~,k] = max(bo(:) - bn(:));
        B(i,:) = [bo(k) bn(k)];
        a1o = boxmean(h1o); a1n = boxmean(h1n); a2o = boxmean(h2o); a2n = boxmean(h2n);
        [~,k1] = max(a1o(:) - a1n(:)); [~,k2] = max(a2o(:) - a2n(:));
        C(i,:) = [mean([a2o(k1) a1o(k2)]) mean([a2n(k1) a1n(k2)])];
    end
    pA(s) = signrank(A(:,1), A(:,2));
    pB(s) = signrank(B(:,1), B(:,2));
    pC(s) = signrank(C(:,1), C(:,2));
end

fprintf('False-positive rate (p < %.2f) over %d null data sets of %d patients\n', alpha, nSim, nPat);
fprintf('  A whole map        %5.1f%%  (median p = %.2g)\n', 100*mean(pA < alpha), median(pA));
fprintf('  B circular box     %5.1f%%  (median p = %.2g)\n', 100*mean(pB < alpha), median(pB));
fprintf('  C cross-validated  %5.1f%%  (median p = %.2g)\n', 100*mean(pC < alpha), median(pC));
