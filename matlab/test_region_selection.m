%% test_region_selection.m
% Does choosing a comodulogram region separately for each patient (where
% OFF looks higher than ON) create a medication effect by itself?
% Uses the comodulograms already stored in features_cache.mat
% (from run_pac_controls.m). For each coupling pair and patient:
%   A  whole map           mean over the full predefined grid (unbiased)
%   B  circular box        b x b box where OFF - ON is largest, chosen and
%                          measured on the same data (as in the preliminary analysis)
%   C  cross-validated     box chosen where OFF - ON is largest in one half
%                          of each recording, measured in the other half
%                          (both directions, averaged)
% If B is strongly significant but A and C are not, the original effect
% came from region selection rather than from the data.

% Requires the features_cache.mat written by run_pac_controls.m with
% cfg.targetChan = 'F4' (the thesis reports this analysis at F4).

clear; clc;
repoRoot = fileparts(fileparts(mfilename('fullpath')));
resDir   = fullfile(repoRoot, 'results', 'F4');      % folder holding features_cache.mat
load(fullfile(resDir,'features_cache.mat'),'F');
chan = 'F4';  b = 3;                         % box size in grid points
pairs = {'deltabeta','betagamma'};

files = {F.file};
subj = regexp(files, 'pd\d+', 'match', 'once');
ses  = regexp(files, '(?<=ses-)(off|on)', 'match', 'once');
pd   = unique(subj(~cellfun(@isempty,subj) & ~cellfun(@isempty,ses)));
fprintf('%d patients with OFF and ON\n\n', numel(pd));

boxmean = @(M) conv2(M, ones(b)/b^2, 'valid');   % mean of every b x b box
for k = 1:numel(pairs)
    nm = pairs{k};
    A = nan(numel(pd),2); B = A; C = A;
    for s = 1:numel(pd)
        iOff = find(strcmp(subj,pd{s}) & strcmp(ses,'off'));
        iOn  = find(strcmp(subj,pd{s}) & strcmp(ses,'on'));
        Moff = F(iOff).pac.(chan).(nm).MVLz;  Mon = F(iOn).pac.(chan).(nm).MVLz;
        A(s,:) = [mean(Moff(:)) mean(Mon(:))];
        bo = boxmean(Moff); bn = boxmean(Mon); [~,i] = max(bo(:) - bn(:));
        B(s,:) = [bo(i) bn(i)];
        h1o = boxmean(F(iOff).pacHalf1.(nm).MVLz); h1n = boxmean(F(iOn).pacHalf1.(nm).MVLz);
        h2o = boxmean(F(iOff).pacHalf2.(nm).MVLz); h2n = boxmean(F(iOn).pacHalf2.(nm).MVLz);
        [~,i1] = max(h1o(:) - h1n(:));  [~,i2] = max(h2o(:) - h2n(:));
        C(s,:) = [mean([h2o(i1) h1o(i2)]) mean([h2n(i1) h1n(i2)])];
    end
    fprintf('== %s at %s (z-scored MVL, %dx%d box) ==\n', nm, chan, b, b);
    show('A whole map        ', A);
    show('B circular box     ', B);
    show('C cross-validated  ', C);
    fprintf('\n');
end

function show(label, X)
    d = X(:,1) - X(:,2);
    rk = tiedrank(abs(d)); r = (sum(rk(d>0)) - sum(rk(d<0))) / sum(rk);
    fprintf('%s OFF %6.2f  ON %6.2f (medians)  decreased in %2d/%d  p = %.2g  r = %5.2f\n', ...
        label, median(X(:,1)), median(X(:,2)), sum(d>0), numel(d), signrank(X(:,1),X(:,2)), r);
end
