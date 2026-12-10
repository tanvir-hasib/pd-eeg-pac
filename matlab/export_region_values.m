%% export_region_values.m
% Writes, for every recording at F4, the PAC values used in the thesis
% figure that recreates the BSPC boxplot / scatter figure from
% reproducible numbers:
%   A  whole map        mean z-scored MVL over the full predefined grid
%                       (all groups, HC included)
%   B  circular box     3x3 box where OFF - ON is largest, chosen and
%                       measured on the same data (the published,
%                       region-based approach; patients only)
%   C  cross-validated  box chosen where OFF - ON is largest in one half of
%                       each recording, measured in the other half
%                       (both directions, averaged; patients only)
% Same definitions as test_region_selection.m.
%
% Requires results/F4/features_cache.mat from run_pac_controls.m
% (cfg.targetChan = 'F4'). Output: results/F4/region_values_F4.csv
% Then run python/figures/fig_region_boxscatter.py.

clear; clc;
repoRoot = fileparts(fileparts(mfilename('fullpath')));
resDir   = fullfile(repoRoot, 'results', 'F4');
load(fullfile(resDir, 'features_cache.mat'), 'F');
chan = 'F4';  b = 3;
pairs = {'deltabeta', 'betagamma'};

files = {F.file};
subj  = regexp(files, '(pd|hc)\d+', 'match', 'once');
ses   = regexp(files, '(?<=ses-)(off|on)', 'match', 'once');
isHC  = startsWith(subj, 'hc');
pd    = unique(subj(~isHC & ~cellfun(@isempty, ses)));

boxmean = @(M) conv2(M, ones(b)/b^2, 'valid');
rows = {};
for k = 1:numel(pairs)
    nm = pairs{k};
    % A for every recording
    for i = 1:numel(F)
        c = 'HC';
        if ~isHC(i), c = upper(ses{i}); end
        M = F(i).pac.(chan).(nm).MVLz;
        rows(end+1, :) = {subj{i}, c, nm, 'A', mean(M(:))}; %#ok<SAGROW>
    end
    % B and C for patients
    for s = 1:numel(pd)
        iOff = find(strcmp(subj, pd{s}) & strcmp(ses, 'off'));
        iOn  = find(strcmp(subj, pd{s}) & strcmp(ses, 'on'));
        Moff = F(iOff).pac.(chan).(nm).MVLz;  Mon = F(iOn).pac.(chan).(nm).MVLz;
        bo = boxmean(Moff); bn = boxmean(Mon); [~, j] = max(bo(:) - bn(:));
        rows(end+1, :) = {pd{s}, 'OFF', nm, 'B', bo(j)};
        rows(end+1, :) = {pd{s}, 'ON',  nm, 'B', bn(j)};
        h1o = boxmean(F(iOff).pacHalf1.(nm).MVLz); h1n = boxmean(F(iOn).pacHalf1.(nm).MVLz);
        h2o = boxmean(F(iOff).pacHalf2.(nm).MVLz); h2n = boxmean(F(iOn).pacHalf2.(nm).MVLz);
        [~, j1] = max(h1o(:) - h1n(:));  [~, j2] = max(h2o(:) - h2n(:));
        rows(end+1, :) = {pd{s}, 'OFF', nm, 'C', mean([h2o(j1) h1o(j2)])};
        rows(end+1, :) = {pd{s}, 'ON',  nm, 'C', mean([h2n(j1) h1n(j2)])};
    end
end
T = cell2table(rows, 'VariableNames', {'subject','cond','pair','rule','value'});
out = fullfile(resDir, 'region_values_F4.csv');
writetable(T, out);
fprintf('Wrote %d rows to %s\n', height(T), out);

% quick check against the thesis table (Table 4.7)
for k = 1:numel(pairs)
    for r = 'BC'
        o = T.value(strcmp(T.pair,pairs{k}) & strcmp(T.rule,r) & strcmp(T.cond,'OFF'));
        n = T.value(strcmp(T.pair,pairs{k}) & strcmp(T.rule,r) & strcmp(T.cond,'ON'));
        fprintf('%-9s rule %s: OFF > ON in %d/%d, p = %.2g\n', pairs{k}, r, sum(o>n), numel(o), signrank(o,n));
    end
end
