%% export_figure_data.m
% Exports the data needed by python/figures/make_thesis_figures.py.
%
% Run AFTER run_pac_controls.m has finished for C4 (results/C4) and,
% optionally, for F4 (results/F4). Uses:
%   results/C4/features_cache.mat              band power, spectra
%   results/C4/recording_level_features.csv    recording order and PAC values
%   data/set/*.set                             preprocessed recordings (C4)
% Writes plain CSV files to results/figure_data/:
%   recordings.csv          index, file, group, subject, session, cond
%   psd_target.csv          freq + one column per recording (C4, after line-noise removal)
%   bandpower.csv           recording index x channel x band power (dB), long format
%   nest_profile.csv        beta-gamma coupling in 6 delta-phase bins (C4)
%   beta_cycle.csv          trough-aligned average beta cycle (C4, 1-40 Hz signal)
%   example_info.csv        example recording, segment and PAC pair
%   example_signal.csv      2-s example segment: raw, beta, beta phase, gamma, gamma envelope, 1-40 Hz
%   example_pac.csv         observed MVL, surrogate MVLs and z for the example pair
%   example_phasebins.csv   mean gamma amplitude in 18 beta-phase bins (example)
%   example_vectors.csv     random subsample of (beta phase, gamma amplitude) pairs
%   region_sim_pvalues.csv  p-values of rules A, B, C in 500 null data sets
%
% Requires EEGLAB on the path (pop_loadset) and the Statistics and Machine
% Learning Toolbox (signrank).

clear; clc;
repoRoot = fileparts(fileparts(mfilename('fullpath')));
setDir   = fullfile(repoRoot, 'data', 'set');
resDir   = fullfile(repoRoot, 'results', 'C4');
outDir   = fullfile(repoRoot, 'results', 'figure_data');
chan     = 'C4';
if ~exist(outDir, 'dir'), mkdir(outDir); end
assert(exist('pop_loadset','file') == 2, 'EEGLAB is not on the path. Run eeglab once, then rerun.');
rng(20261129);

% Analysis settings (identical to run_pac_controls.m)
lineFreqs = [60 120 180 240]; lineHW = 1;
trimSec = 2; minShiftSec = 5; nSur = 200; nBins = 18;
examplePhaseF = 27; exampleAmpF = 90;      % beta phase / gamma amplitude pair for the example
exampleSegSec = 2;

%% ---------------------------------------------------------------- inputs
fprintf('Loading feature cache...\n');
S = load(fullfile(resDir, 'features_cache.mat'), 'F'); F = S.F;
R = readtable(fullfile(resDir, 'recording_level_features.csv'), 'TextType', 'string', 'Delimiter', ',');
nR = height(R);
assert(numel(F) == nR, 'Cache and recording_level_features.csv have different numbers of recordings.');
for r = 1:nR
    assert(strcmp(F(r).file, R.file(r)), 'Recording order differs at row %d (%s vs %s).', r, F(r).file, R.file(r));
end

% recordings.csv
T = table((1:nR)', R.file, R.group, R.subject, R.session, R.cond, ...
    'VariableNames', {'idx','file','group','subject','session','cond'});
writetable(T, fullfile(outDir, 'recordings.csv'));

%% ---------------------------------------------------------------- spectra
fprintf('Writing spectra and band power...\n');
if isfield(F, 'psdTgt'), psdField = 'psdTgt'; else, psdField = 'psdF4'; end   % older caches
freq = F(1).psdFreq(:);
P = nan(numel(freq), nR);
for r = 1:nR, P(:, r) = F(r).(psdField)(:); end
write_matrix(fullfile(outDir, 'psd_target.csv'), ...
    [{'freq'}, arrayfun(@(k) sprintf('r%d', k), 1:nR, 'UniformOutput', false)], [freq P]);

% bandpower.csv (long format)
bands = {'delta','theta','alpha','beta','lowgamma','highgamma'};
labels = F(1).labels; nC = numel(labels);
rows = cell(nR*nC*numel(bands), 4); k = 0;
for r = 1:nR
    for c = 1:nC
        for b = 1:numel(bands)
            k = k + 1;
            rows(k, :) = {r, labels{c}, bands{b}, F(r).bandPowerDb(c, b)};
        end
    end
end
writecell([{'idx','channel','band','power_db'}; rows], fullfile(outDir, 'bandpower.csv'));

%% ---------------------------------------------------------------- per-recording signals
% Example patient: the patient whose OFF-ON decrease in beta-gamma PAC is
% closest to the median decrease (a typical, not an extreme, patient).
isOff = R.cond == "OFF"; isOn = R.cond == "ON";
subj  = unique(R.subject(R.group == "PD"), 'stable');
dec   = nan(numel(subj), 1);
for i = 1:numel(subj)
    dec(i) = R.betagamma_MVLz(R.subject == subj(i) & isOff) - R.betagamma_MVLz(R.subject == subj(i) & isOn);
end
[~, iEx] = min(abs(dec - median(dec(dec > 0))) + 1e6*(dec <= 0));
exSubj = subj(iEx);
exIdx  = find(R.subject == exSubj & isOff, 1);
fprintf('Example recording: %s (OFF-ON decrease %.2f; median decrease %.2f)\n', R.file(exIdx), dec(iEx), median(dec(dec > 0)));

nest  = nan(nR, 6);
cycT  = [];                                % ms, set from the first recording
cycle = [];
for r = 1:nR
    fprintf('[%d/%d] %s\n', r, nR, R.file(r));
    EEG = pop_loadset('filename', char(R.file(r)), 'filepath', setDir, 'verbose', 'off');
    fs  = EEG.srate;
    lab = {EEG.chanlocs.labels};
    x   = double(EEG.data(find(strcmpi(lab, chan), 1), :));
    x   = line_interp(x, fs, lineFreqs, lineHW);
    x   = x - mean(x); n = numel(x); Xf = fft(x);
    trim = round(trimSec*fs);
    valid = false(1, n); valid(trim+1:n-trim) = true;

    % --- nesting profile: beta-gamma coupling within each delta-phase bin
    dph = angle(analytic_band(Xf, fs, n, 0.5, 4));
    bph = angle(analytic_band(Xf, fs, n, 13, 30));
    gam = abs(analytic_band(Xf, fs, n, 70, 110));
    v   = gam .* exp(1i*bph);
    edges = linspace(-pi, pi, 7);
    [~, ~, bin] = histcounts(dph, edges);
    for b = 1:6
        s = valid & bin == b;
        nest(r, b) = abs(sum(v(s))) / sum(gam(s));
    end

    % --- trough-aligned average beta cycle (high-amplitude cycles)
    bb = real(ifft(Xf .* bp_gain(n, fs, 1, 40)));
    nb = real(ifft(Xf .* bp_gain(n, fs, 13, 30)));
    am = abs(analytic_band(Xf, fs, n, 13, 30));
    rise = find(nb(1:end-1) < 0 & nb(2:end) >= 0);
    fall = find(nb(1:end-1) >= 0 & nb(2:end) < 0);
    thr = prctile(am, 75);
    half = round(0.040*fs);
    tr = [];
    for i = 1:numel(fall)
        j = rise(find(rise > fall(i), 1));
        if isempty(j), break; end
        [~, m] = min(bb(fall(i):j)); t0 = fall(i) + m - 1;
        if t0 > trim + half && t0 < n - trim - half && am(t0) >= thr, tr(end+1) = t0; end %#ok<AGROW>
    end
    W = zeros(numel(tr), 2*half + 1);
    for i = 1:numel(tr), W(i, :) = bb(tr(i)-half : tr(i)+half); end
    if isempty(cycle)
        cycT = ((-half:half)/fs*1000)';
        cycle = nan(nR, 2*half + 1);
    end
    cycle(r, :) = mean(W, 1);

    % --- example recording
    if r == exIdx
        % segment: the 2-s window (not near the edges) with the largest mean beta amplitude
        L = round(exampleSegSec*fs); step = round(0.25*fs);
        starts = trim + 1 : step : n - trim - L;
        mb = arrayfun(@(s) mean(am(s:s+L-1)), starts);
        [~, ks] = max(mb); s0 = starts(ks); seg = s0 : s0 + L - 1;
        bA  = analytic_band(Xf, fs, n, examplePhaseF - 1, examplePhaseF + 1);
        bwa = min(2*examplePhaseF + 2, 2*(exampleAmpF - 40));
        gA  = analytic_band(Xf, fs, n, exampleAmpF - bwa/2, exampleAmpF + bwa/2);
        ex  = [((seg - s0)/fs)', x(seg)', real(bA(seg))', angle(bA(seg))', ...
               real(gA(seg))', abs(gA(seg))', bb(seg)', nb(seg)'];
        write_matrix(fullfile(outDir, 'example_signal.csv'), ...
            {'t','raw','beta','beta_phase','gamma','gamma_env','broadband','beta_broad'}, ex);

        % MVL with time-shift surrogates for this pair (as in run_pac_controls.m)
        ph = angle(bA); amp = abs(gA);
        mf = double(valid);
        z  = exp(1i*ph);
        c  = ifft(fft(amp .* mf) .* conj(fft(conj(z) .* mf)));
        cnt = real(ifft(fft(mf) .* conj(fft(mf))));
        lags = randi([round(minShiftSec*fs), n - round(minShiftSec*fs)], nSur, 1);
        mvl = abs(c(1)) / sum(valid);
        sur = abs(c(lags + 1)) ./ cnt(lags + 1);
        mvlz = (mvl - mean(sur)) / std(sur);
        write_matrix(fullfile(outDir, 'example_pac.csv'), {'kind','mvl'}, ...
            [[1; zeros(nSur, 1)], [mvl; sur(:)]]);
        [~, ~, pb] = histcounts(ph, linspace(-pi, pi, nBins + 1));
        ma = accumarray(pb(valid)', amp(valid)', [nBins 1], @mean, 0);
        pe = linspace(-pi, pi, nBins + 1);
        write_matrix(fullfile(outDir, 'example_phasebins.csv'), {'bin_centre','mean_amp'}, ...
            [(pe(1:end-1) + pi/nBins)', ma]);
        vi = find(valid); vi = vi(randperm(numel(vi), 3000));
        write_matrix(fullfile(outDir, 'example_vectors.csv'), {'phase','amp'}, [ph(vi)', amp(vi)']);
        info = table(string(R.file(r)), exSubj, s0/fs, examplePhaseF, exampleAmpF, mvl, mvlz, fs, ...
            'VariableNames', {'file','subject','segment_start_s','phase_hz','amp_hz','mvl','mvlz','fs'});
        writetable(info, fullfile(outDir, 'example_info.csv'));
    end
end
write_matrix(fullfile(outDir, 'nest_profile.csv'), {'idx','b1','b2','b3','b4','b5','b6'}, [(1:nR)' nest]);
write_matrix(fullfile(outDir, 'beta_cycle.csv'), ...
    [{'idx'}, arrayfun(@(t) sprintf('t%+.2f', t), cycT', 'UniformOutput', false)], [(1:nR)' cycle]);
write_matrix(fullfile(outDir, 'beta_cycle_time_ms.csv'), {'t_ms'}, cycT);

%% ---------------------------------------------------------------- null simulation
fprintf('Running the region-selection null simulation...\n');
[pA, pB, pC] = region_null_simulation();
write_matrix(fullfile(outDir, 'region_sim_pvalues.csv'), {'A_whole_map','B_circular_box','C_cross_validated'}, [pA pB pC]);
fprintf('False-positive rates: A %.1f%%, B %.1f%%, C %.1f%%\n', 100*mean(pA < .05), 100*mean(pB < .05), 100*mean(pC < .05));
fprintf('\nDone. Files written to %s\n', outDir);

%% ================================================================ helpers
function write_matrix(fname, header, M)
    fid = fopen(fname, 'w');
    fprintf(fid, '%s\n', strjoin(header, ','));
    fmt = [repmat('%.10g,', 1, size(M, 2) - 1) '%.10g\n'];
    fprintf(fid, fmt, M');
    fclose(fid);
end

function [pA, pB, pC] = region_null_simulation()
% Identical to simulate_region_selection.m (same seed, same draws).
    rng(20261129);
    nSim = 500; nPat = 15; nA = 15; nP = 18; b = 3;
    boxmean = @(M) conv2(M, ones(b)/b^2, 'valid');
    pA = nan(nSim, 1); pB = pA; pC = pA;
    for s = 1:nSim
        A = nan(nPat, 2); B = A; C = A;
        for i = 1:nPat
            h1o = randn(nA, nP); h2o = randn(nA, nP);
            h1n = randn(nA, nP); h2n = randn(nA, nP);
            Mo = (h1o + h2o)/2;  Mn = (h1n + h2n)/2;
            A(i, :) = [mean(Mo(:)) mean(Mn(:))];
            bo = boxmean(Mo); bn = boxmean(Mn); [~, k] = max(bo(:) - bn(:));
            B(i, :) = [bo(k) bn(k)];
            a1o = boxmean(h1o); a1n = boxmean(h1n); a2o = boxmean(h2o); a2n = boxmean(h2n);
            [~, k1] = max(a1o(:) - a1n(:)); [~, k2] = max(a2o(:) - a2n(:));
            C(i, :) = [mean([a2o(k1) a1o(k2)]) mean([a2n(k1) a1n(k2)])];
        end
        pA(s) = signrank(A(:, 1), A(:, 2));
        pB(s) = signrank(B(:, 1), B(:, 2));
        pC(s) = signrank(C(:, 1), C(:, 2));
    end
end

function y = line_interp(x, fs, f0s, hw)
    x = x(:)'; n = numel(x);
    X = fft(x); fr = (0:n-1)*fs/n; fr(fr>fs/2) = fr(fr>fs/2) - fs;
    af = abs(fr);
    for f0 = f0s
        if f0 >= fs/2, continue; end
        in  = af >= f0-hw & af <= f0+hw;
        nb  = (af > f0-2*hw & af < f0-hw) | (af > f0+hw & af < f0+2*hw);
        if ~any(nb) || ~any(in), continue; end
        X(in) = mean(abs(X(nb))) .* exp(1i*angle(X(in)));
    end
    y = real(ifft(X));
end

function a = analytic_band(Xf, fs, n, lo, hi)
    fr  = (0:n-1)*fs/n;
    bw  = hi - lo; tw = min(1, bw/4);
    H   = zeros(1, n);
    pos = fr > 0 & fr < fs/2;
    f   = fr(pos);
    h   = zeros(size(f));
    h(f >= lo & f <= hi) = 1;
    e1  = f >= lo-tw & f < lo;  h(e1) = 0.5 - 0.5*cos(pi*(f(e1)-(lo-tw))/tw);
    e2  = f > hi & f <= hi+tw;  h(e2) = 0.5 + 0.5*cos(pi*(f(e2)-hi)/tw);
    H(pos) = 2*h;
    a = ifft(Xf .* H);
end

function H = bp_gain(n, fs, lo, hi)
    fr = abs(((0:n-1) - n*((0:n-1) > n/2))*fs/n);
    tw = min(1, (hi-lo)/4);
    H = double(fr >= lo & fr <= hi);
    e1 = fr >= lo-tw & fr < lo; H(e1) = 0.5 - 0.5*cos(pi*(fr(e1)-(lo-tw))/tw);
    e2 = fr > hi & fr <= hi+tw; H(e2) = 0.5 + 0.5*cos(pi*(fr(e2)-hi)/tw);
end
