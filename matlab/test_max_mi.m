%% test_max_mi.m
% Tests the "highest MI" analysis of the BSPC paper (Hasib et al., 2026) on F4.
%
% The paper took, for each recording, the MAXIMUM raw Tort MI over a
% 0.5-4 Hz (phase) x 13-30 Hz (amplitude) grid. This script:
%
%   Step 1  Reproduces that analysis exactly (same grid, filters, 20 bins),
%           for HC as well as PD OFF/ON, and also gives the grid AVERAGE.
%   Step 2  Surrogate-normalised maximum: every grid cell is z-scored against
%           time-shift surrogates before the maximum is taken, and the
%           observed maximum is tested against the surrogate maxima
%           (a max-statistic test that controls for the 72 cells).
%   Step 3  Cross-validated maximum: the peak cell is found in one half of the
%           recording and its MI is measured in the other half (both ways).
%   Step 4  Delta (and beta) power as covariates in mixed models.
%   Step 5  Split-half reliability (ICC(3,1)) of the maximum MI.
%
% How to read the results (see the summary written at the end):
%   - Genuine, frequency-variable coupling: the OFF > ON effect survives
%     steps 2 and 3, the peak replicates across halves, reliability is fair.
%   - Noise-floor / selection bias: the raw-max effect shrinks or vanishes
%     with surrogate z-scoring (step 2) and the peak does not replicate (3).
%   - Delta-power explanation: the effect shrinks when delta power is a
%     covariate (step 4) and dMI tracks dDeltaPower across patients.
%
% Requirements: EEGLAB on the path (pop_loadset, eegfilt), Signal
% Processing and Statistics toolboxes. Runtime: roughly 10-30 min for 46
% recordings with 200 surrogates (most of it filtering).
%
% Tanvir Hasib, MSc thesis, Multimedia University, 2026.

clear; clc;

%% ------------------------------ settings -------------------------------
repoRoot    = fileparts(fileparts(mfilename('fullpath')));
cfg.setDir  = fullfile(repoRoot, 'data', 'set');            % preprocessed .set files
cfg.outDir  = fullfile(repoRoot, 'results', 'F4', 'max_mi');
cfg.chan    = 'F4';

% Optional CSV overriding file-name parsing: columns file,group,subject,session
% (group = HC or PD; session = off / on / none). Use if parsing fails.
cfg.fileMapCsv = '';

% Grid exactly as in the paper's script
cfg.phaseF  = 0.5:0.5:4;  cfg.phaseBW = 1;   % phase band [f, f+1] Hz
cfg.ampF    = 13:2:30;    cfg.ampBW   = 5;   % amplitude band [f, f+5] Hz
cfg.nbins   = 20;

% Controls
cfg.nSurr       = 200;     % time-shift surrogates per recording
cfg.minShiftSec = 5;       % minimum circular shift
cfg.edgeSec     = 2;       % samples trimmed at each end (steps 2-5)
cfg.nBoot       = 2000;
rng(20261210);

%% ------------------------------ files ----------------------------------
if ~exist(cfg.outDir, 'dir'), mkdir(cfg.outDir); end
logFile = fullfile(cfg.outDir, 'max_mi_summary.txt');
fid = fopen(logFile, 'w');
say = @(varargin) logprint(fid, varargin{:});
say('Max-MI analysis (paper method + controls)  -  %s\n', datestr(now));
say('Data folder: %s\nChannel: %s\n\n', cfg.setDir, cfg.chan);

files = dir(fullfile(cfg.setDir, '*.set'));
if isempty(files), error('No .set files found in %s', cfg.setDir); end
FI = parse_file_names({files.name}, cfg.fileMapCsv);
writetable(FI, fullfile(cfg.outDir, 'file_inventory.csv'));
if any(FI.group == "?")
    error(['Could not parse some file names - see file_inventory.csv. ' ...
           'Fill in cfg.fileMapCsv (columns file,group,subject,session) and rerun.']);
end
FI.cond = repmat("HC", height(FI), 1);
FI.cond(FI.group=="PD" & FI.session=="off") = "OFF";
FI.cond(FI.group=="PD" & FI.session=="on")  = "ON";
say('Found %d recordings: %d HC, %d PD OFF, %d PD ON\n\n', height(FI), ...
    sum(FI.cond=="HC"), sum(FI.cond=="OFF"), sum(FI.cond=="ON"));

useTortCode = exist('ModIndex_v2', 'file') == 2;
nP = numel(cfg.phaseF); nA = numel(cfg.ampF); nR = height(FI);

% per-recording outputs
R = table();
R.file = FI.file; R.subject = FI.subject; R.cond = FI.cond;
vars = {'maxMI','meanMI','peakPhase','peakAmp','maxZ','meanZ','maxP', ...
        'cvMI','cvMI_AB','cvMI_BA','peakShift','maxMI_A','maxMI_B', ...
        'deltaPow','betaPow','durSec'};
for v = vars, R.(v{1}) = nan(nR,1); end
GRID = nan(nP, nA, nR); ZGRID = nan(nP, nA, nR);

%% --------------------------- main loop ----------------------------------
for r = 1:nR
    fprintf('[%2d/%d] %s\n', r, nR, FI.file{r});
    EEG = pop_loadset('filename', FI.file{r}, 'filepath', cfg.setDir, 'verbose', 'off');
    ch = find(strcmpi({EEG.chanlocs.labels}, cfg.chan), 1);
    if isempty(ch), warning('%s not found in %s', cfg.chan, FI.file{r}); continue; end
    x  = double(EEG.data(ch, :));
    if size(EEG.data, 3) > 1, x = reshape(double(EEG.data(ch,:,:)), 1, []); end
    fs = EEG.srate; N = numel(x);
    R.durSec(r) = N / fs;

    % --- filter once per band (paper: eegfilt, same bands) -----------------
    PH = zeros(nP, N); AM = zeros(nA, N);
    for p = 1:nP
        PH(p,:) = mod(angle(hilbert(eegfilt(x, fs, cfg.phaseF(p), cfg.phaseF(p)+cfg.phaseBW))), 2*pi);
    end
    for a = 1:nA
        AM(a,:) = abs(hilbert(eegfilt(x, fs, cfg.ampF(a), cfg.ampF(a)+cfg.ampBW)));
    end

    % --- Step 1: paper's statistic on the full recording -------------------
    G = mi_grid(PH, AM, cfg.nbins, 1:N);
    if r == 1 && useTortCode   % check our MI against the paper's function
        edges = linspace(0, 2*pi, cfg.nbins+1);
        [miRef, ~] = ModIndex_v2(PH(1,:), AM(1,:), edges(1:end-1));
        say('Check vs ModIndex_v2 (first cell, first file): %.6g vs %.6g\n\n', G(1,1), miRef);
    end
    GRID(:,:,r) = G;
    [R.maxMI(r), k] = max(G(:)); [ip, ia] = ind2sub(size(G), k);
    R.peakPhase(r) = cfg.phaseF(ip); R.peakAmp(r) = cfg.ampF(ia);
    R.meanMI(r) = mean(G(:));

    % --- trimmed index sets for steps 2-5 ----------------------------------
    e  = round(cfg.edgeSec * fs);
    idx = (1+e):(N-e); M = numel(idx);
    hA = idx(1:floor(M/2)); hB = idx(floor(M/2)+1:end);

    % --- Step 2: surrogate z-scored grid and max-statistic test ------------
    Gt = mi_grid(PH, AM, cfg.nbins, idx);
    minS = round(cfg.minShiftSec * fs);
    S = nan(nP, nA, cfg.nSurr);
    PHt = PH(:, idx); AMt = AM(:, idx);
    for s = 1:cfg.nSurr
        sh = randi([minS, M - minS]);
        S(:,:,s) = mi_grid(PHt, circshift(AMt, sh, 2), cfg.nbins, 1:M);
    end
    Z = (Gt - mean(S, 3)) ./ std(S, 0, 3);
    ZGRID(:,:,r) = Z;
    R.maxZ(r)  = max(Z(:));
    R.meanZ(r) = mean(Z(:));
    sMax = squeeze(max(max(S, [], 1), [], 2));       % surrogate grid maxima
    R.maxP(r) = (1 + sum(sMax >= max(Gt(:)))) / (1 + cfg.nSurr);

    % --- Step 3: cross-validated peak --------------------------------------
    GA = mi_grid(PH, AM, cfg.nbins, hA);
    GB = mi_grid(PH, AM, cfg.nbins, hB);
    [R.maxMI_A(r), kA] = max(GA(:)); [R.maxMI_B(r), kB] = max(GB(:));
    R.cvMI_AB(r) = GB(kA);       % peak chosen in A, measured in B
    R.cvMI_BA(r) = GA(kB);       % peak chosen in B, measured in A
    R.cvMI(r)    = mean([R.cvMI_AB(r), R.cvMI_BA(r)]);
    [pa, aa] = ind2sub(size(GA), kA); [pb, ab] = ind2sub(size(GB), kB);
    R.peakShift(r) = hypot((cfg.phaseF(pa)-cfg.phaseF(pb))/cfg.phaseBW, ...
                           (cfg.ampF(aa)-cfg.ampF(ab))/cfg.ampBW);

    % --- Step 4: band power at the same electrode --------------------------
    [Pxx, f] = pwelch(x(idx), round(2*fs), round(fs), [], fs);
    R.deltaPow(r) = 10*log10(mean(Pxx(f >= 0.5 & f <= 4)));
    R.betaPow(r)  = 10*log10(mean(Pxx(f >= 13 & f <= 30)));
end
writetable(R, fullfile(cfg.outDir, 'max_mi_per_recording.csv'));
save(fullfile(cfg.outDir, 'max_mi_grids.mat'), 'GRID', 'ZGRID', 'R', 'cfg');

%% ------------------------------ statistics ------------------------------
say('=== Step 1. Paper method: maximum raw MI over the grid (full recording) ===\n');
report(say, R, 'maxMI',  'Max raw MI (paper statistic)', cfg.nBoot);
report(say, R, 'meanMI', 'Grid-average raw MI',          cfg.nBoot);
say('Peak location (median phase / amplitude frequency):\n');
for c = ["HC","OFF","ON"]
    m = R.cond == c;
    say('  %-3s  phase %.1f Hz, amplitude %.0f Hz; peak on a grid edge in %d/%d\n', c, ...
        median(R.peakPhase(m),'omitnan'), median(R.peakAmp(m),'omitnan'), ...
        sum(ismember(R.peakPhase(m), cfg.phaseF([1 end])) | ismember(R.peakAmp(m), cfg.ampF([1 end]))), sum(m));
end

say('\n=== Step 2. Surrogate-normalised (%d time-shift surrogates) ===\n', cfg.nSurr);
report(say, R, 'maxZ',  'Max z-scored MI', cfg.nBoot);
report(say, R, 'meanZ', 'Grid-average z-scored MI', cfg.nBoot);
for c = ["HC","OFF","ON"]
    m = R.cond == c;
    say('  %-3s  grid maximum exceeds surrogate maxima (p<.05) in %d/%d recordings\n', ...
        c, sum(R.maxP(m) < 0.05), sum(m));
end

say('\n=== Step 3. Cross-validated peak (choose in one half, measure in the other) ===\n');
report(say, R, 'cvMI', 'Cross-validated MI at the peak', cfg.nBoot);
for c = ["HC","OFF","ON"]
    m = R.cond == c;
    say('  %-3s  peak moves by a median of %.2f grid steps between halves; same cell in %d/%d\n', ...
        c, median(R.peakShift(m),'omitnan'), sum(R.peakShift(m) == 0), sum(m));
end

say('\n=== Step 4. Band power as covariates (PD only, mixed models) ===\n');
report(say, R, 'deltaPow', 'Delta power at F4 (dB)', cfg.nBoot);
lmm(say, R, 'maxMI');
lmm(say, R, 'maxZ');
lmm(say, R, 'cvMI');
[o, n] = paired(R, 'maxMI'); [od, nd] = paired(R, 'deltaPow');
[rho, pr] = corr(o - n, od - nd, 'Type', 'Spearman', 'Rows', 'complete');
say('Across patients: change in max MI vs change in delta power: rho = %.2f, p = %.3f\n', rho, pr);

say('\n=== Step 5. Split-half reliability, ICC(3,1), all recordings ===\n');
[icc, lo, hi] = icc31([R.maxMI_A, R.maxMI_B]);
say('Max raw MI: ICC = %.2f (95%% CI %.2f to %.2f)\n', icc, lo, hi);
[icc, lo, hi] = icc31([log10(R.maxMI_A), log10(R.maxMI_B)]);
say('log10 max raw MI: ICC = %.2f (95%% CI %.2f to %.2f)\n', icc, lo, hi);

say('\nDone. Per-recording values: max_mi_per_recording.csv\n');
fclose(fid);
fprintf('\nSummary written to %s\n', logFile);

%% ============================ functions =================================
function G = mi_grid(PH, AM, nb, idx)
% Tort MI for every phase x amplitude pair, on the samples in idx.
    nP = size(PH,1); nA = size(AM,1); G = nan(nP, nA);
    A = AM(:, idx)'; n = numel(idx);
    for p = 1:nP
        b = min(floor(PH(p, idx) / (2*pi) * nb) + 1, nb);   % bins 1..nb
        S = sparse(b, 1:n, 1, nb, n);
        mAmp = (S * A) ./ full(sum(S, 2));                  % nb x nA
        P = mAmp ./ sum(mAmp, 1);
        H = -sum(P .* log(P), 1, 'omitnan');
        G(p, :) = (log(nb) - H) / log(nb);
    end
end

function report(say, R, var, label, nBoot)
    [o, n] = paired(R, var); hc = R.(var)(R.cond=="HC");
    p1 = signrank(o, n); d = o - n;
    p2 = ranksum(o, hc); p3 = ranksum(n, hc);
    say('%s\n', label);
    say('  medians  OFF %.4g | ON %.4g | HC %.4g\n', median(o,'omitnan'), median(n,'omitnan'), median(hc,'omitnan'));
    ci = boot_ci(@rb_paired, o, n, nBoot);
    say('  OFF vs ON: OFF > ON in %d/%d, p = %.2g, r = %.2f [%.2f, %.2f]\n', ...
        sum(d > 0), sum(~isnan(d)), p1, rb_paired(o, n), ci(1), ci(2));
    say('  OFF vs HC: p = %.2g, AUC = %.2f | ON vs HC: p = %.2g, AUC = %.2f\n', ...
        p2, auc(o, hc), p3, auc(n, hc));
end

function lmm(say, R, var)
    T = R(R.cond ~= "HC", :);
    T.condition = categorical(T.cond, ["ON","OFF"]);
    T.y = T.(var);
    T.zDelta = (T.deltaPow - mean(T.deltaPow,'omitnan')) / std(T.deltaPow,'omitnan');
    T.zBeta  = (T.betaPow  - mean(T.betaPow,'omitnan'))  / std(T.betaPow,'omitnan');
    F = {'y ~ condition + (1|subject)', 'none'; ...
         'y ~ condition + zDelta + (1|subject)', 'delta power'; ...
         'y ~ condition + zDelta + zBeta + (1|subject)', 'delta + beta power'};
    say('%s:\n', var);
    for i = 1:size(F,1)
        mdl = fitlme(T, F{i,1});
        cf = mdl.Coefficients; k = strcmp(cf.Name, 'condition_OFF');
        say('  covariates %-20s b(OFF-ON) = %.4g (SE %.2g), p = %.4f\n', F{i,2}, cf.Estimate(k), cf.SE(k), cf.pValue(k));
    end
end

function [o, n] = paired(R, var)
    subj = unique(R.subject(R.cond ~= "HC")); o = nan(numel(subj),1); n = o;
    for i = 1:numel(subj)
        a = find(R.subject == subj(i) & R.cond == "OFF", 1);
        b = find(R.subject == subj(i) & R.cond == "ON", 1);
        if ~isempty(a) && ~isempty(b), o(i) = R.(var)(a); n(i) = R.(var)(b); end
    end
end

function a = auc(x, y)
    x = x(~isnan(x)); y = y(~isnan(y));
    a = mean(x(:) > y(:)', 'all') + 0.5 * mean(x(:) == y(:)', 'all');
end

function r = rb_paired(a, b)
    d = a(:) - b(:); d = d(~isnan(d) & d ~= 0);
    rk = tiedrank(abs(d));
    r = (sum(rk(d>0)) - sum(rk(d<0))) / sum(rk);
end

function ci = boot_ci(fun, a, b, nBoot)
    v = nan(nBoot,1);
    for i = 1:nBoot, k = randi(numel(a), numel(a), 1); v(i) = fun(a(k), b(k)); end
    ci = prctile(v, [2.5 97.5]);
end

function [icc, lo, hi] = icc31(Y)
    Y = Y(all(~isnan(Y),2),:); [n,k] = size(Y);
    gm = mean(Y(:));
    SSR = k*sum((mean(Y,2)-gm).^2); SSC = n*sum((mean(Y,1)-gm).^2);
    SSE = sum((Y(:)-gm).^2) - SSR - SSC;
    MSR = SSR/(n-1); MSE = SSE/((n-1)*(k-1));
    icc = (MSR - MSE) / (MSR + (k-1)*MSE);
    F0 = MSR/MSE; df1 = n-1; df2 = (n-1)*(k-1);
    FL = F0 / finv(0.975, df1, df2); FU = F0 * finv(0.975, df2, df1);
    lo = (FL - 1)/(FL + k - 1); hi = (FU - 1)/(FU + k - 1);
end

function logprint(fid, varargin)
    fprintf(varargin{:}); fprintf(fid, varargin{:});
end

function T = parse_file_names(names, mapCsv)
    n = numel(names);
    group = repmat("?",n,1); subject = repmat("",n,1); session = repmat("none",n,1);
    for i = 1:n
        s = lower(regexprep(names{i}, '\.set$', ''));
        tokPD = regexp(s, 'pd[\-_ ]?0*(\d+)', 'tokens','once');
        tokHC = regexp(s, '(hc|control|ctrl|ctl)[\-_ ]?0*(\d+)', 'tokens','once');
        if ~isempty(tokPD)
            group(i) = "PD"; subject(i) = "pd" + tokPD{1};
            ses = regexp(s, '(^|[^a-z])(ses[\-_]?)?(off|on)([^a-z]|$)', 'tokens','once');
            if ~isempty(ses), session(i) = string(ses{3}); else, group(i) = "?"; end
        elseif ~isempty(tokHC)
            group(i) = "HC"; subject(i) = "hc" + tokHC{2};
        end
    end
    T = table(string(names(:)), group, subject, session, 'VariableNames',{'file','group','subject','session'});
    T.file = cellstr(T.file);
    if ~isempty(mapCsv)
        M = readtable(mapCsv,'TextType','string');
        [tf,loc] = ismember(string(T.file), M.file);
        T.group(tf) = upper(M.group(loc(tf))); T.subject(tf) = lower(M.subject(loc(tf)));
        T.session(tf) = lower(M.session(loc(tf)));
    end
end
