%% run_pac_controls.m
% =========================================================================
% Control and extension analyses for the thesis
%   "Frequency-Specific EEG Markers of Dopaminergic Modulation in Parkinson's Disease"
%
% Runs the analyses marked in blue in Chapter 3 on the preprocessed
% (ICA-cleaned, Cz-referenced) EEGLAB .set files:
%   1  Data integrity check (duplicate / mislabelled recordings)
%   2  Data quality per recording (duration, removed ICs)
%   3  Band power at all channels + leave-one-subject-out channel selection
%   4  Aperiodic (1/f) fit and periodic beta power at the target electrode
%   5  PAC comodulograms (MVL, surrogate z-scored MVL, Tort MI) at the target
%      electrode (C4), F4 and its neighbours, C3 and T7/T8
%   6  Group comodulograms + cluster-based permutation tests
%   7  Power-, EMG-, ocular- and waveform-shape-controlled mixed models
%   8  Average-reference re-analysis, Tort MI, split-half reliability (ICC)
%   9  Nested-coupling test (beta-gamma PAC as a function of delta phase)
%  10  Spectral entropy and sample entropy
%  11  Statistics: Wilcoxon tests, rank-biserial r + bootstrap CI, Holm,
%      AUC, proportion decreasing, clinical correlations, sensitivity
%
% Requirements: MATLAB R2019b or later, EEGLAB on the path,
%               Statistics and Machine Learning Toolbox.
%               No Signal Processing Toolbox needed (filters/PSD are
%               implemented below).
%
% Outputs go to cfg.outDir: CSV tables, figures (PNG + FIG) and
% results_summary.txt with the numbers needed for Chapter 4.
% Per-recording features are cached in features_cache.mat, so a rerun
% after an error resumes where it stopped (delete the file to recompute).
% =========================================================================

clear; clc;

%% ------------------------------------------------------------------------
%  CONFIGURATION  (edit this block)
% -------------------------------------------------------------------------
% Note the doubled apostrophe in Parkinson''s (MATLAB char-array syntax).
% Paths default to the repository layout (see README.md); edit if your data
% are stored elsewhere.
repoRoot    = fileparts(fileparts(mfilename('fullpath')));
cfg.setDir  = fullfile(repoRoot, 'data', 'set');            % preprocessed .set files
cfg.outDir  = fullfile(repoRoot, 'results', 'C4');

% Optional inputs (leave '' if not available) ------------------------------
% Folder with the same recordings BEFORE ICA cleaning (same file names, same
% length). Used only for blink detection on Fp1/Fp2.
cfg.rawDir       = '';
% CSV with clinical data: columns subject,updrs_off,updrs_on,ledd,duration
% (subject like pd3). A template is written to outDir if this is empty.
cfg.clinicalCsv  = fullfile(repoRoot, 'data', 'clinical.csv');
% CSV with ICA removal counts: columns file,n_removed,n_eye,n_muscle
cfg.icaCountsCsv = '';
% CSV overriding automatic file-name parsing: columns file,group,subject,session
% (group = HC or PD, session = off/on/none). Use if parsing fails.
cfg.fileMapCsv   = '';

% Channels -------------------------------------------------------------------
cfg.targetChan   = 'C4';                % primary electrode (set 'F4' for the secondary analysis)
cfg.neighbours   = {'AF4','F8','FC2','FC6','Fz'};
cfg.priorChans   = {'C3','F4'};          % comparison electrodes (use {'C3','C4'} when targetChan = 'F4')
cfg.emgChans     = {'T7','T8'};          % muscle-dominated control sites
cfg.blinkChans   = {'Fp1','Fp2'};
cfg.excludeFromSelection = {'Fp1','Fp2','Cz'};

% Frequency bands for channel selection (Hz) ---------------------------------
cfg.bands = struct('name', {'delta','theta','alpha','beta','lowgamma','highgamma'}, ...
                   'lim',  {[0.5 4],[4 8],[8 12],[13 30],[30 50],[70 110]});
cfg.selectionCorrection = 'none';        % 'holm' | 'fdr' | 'none'
cfg.selectionAlpha      = 0.05;

% Spectral estimation --------------------------------------------------------
cfg.welchWin     = 1024;                 % samples (2 s at 512 Hz)
cfg.welchOverlap = 0.5;
cfg.lineFreqs    = [60 120 180 240];     % mains + harmonics (interpolated out)
cfg.lineHalfWidth = 1;                   % Hz either side

% PAC -------------------------------------------------------------------------
cfg.pac(1).name     = 'deltabeta';
cfg.pac(1).phaseF   = 0.5:0.25:4;        % phase centre frequencies (Hz)
cfg.pac(1).phaseBW  = @(f) max(0.5, 0.5*f);            % phase filter width
cfg.pac(1).ampF     = 13:1:30;           % amplitude centre frequencies
cfg.pac(1).ampMinLo = 6;                 % amp band lower edge never below this
cfg.pac(2).name     = 'betagamma';
cfg.pac(2).phaseF   = 13:1:30;
cfg.pac(2).phaseBW  = @(f) 2;
cfg.pac(2).ampF     = 70:2:110;
cfg.pac(2).ampMinLo = 40;                % keeps beta out of the gamma envelope
% Amplitude filter width = 2*f_phase + 2 Hz (keeps the modulation sidebands,
% Aru et al. 2015), shrunk if needed so its lower edge stays >= ampMinLo.
cfg.nSurrogates  = 200;
cfg.minShiftSec  = 5;                    % minimum surrogate time shift
cfg.edgeTrimSec  = 2;                    % samples ignored at each end
cfg.nPhaseBins   = 18;                   % Tort MI

% Control analyses ------------------------------------------------------------
cfg.blinkPadSec    = 0.5;                % samples excluded around each blink
cfg.nestBins       = 6;                  % delta-phase bins for nesting test
cfg.waveSharpMs    = 5;                  % sharpness distance (Cole & Voytek)
cfg.waveBurstPct   = 75;                 % use cycles above this beta-amp pct
cfg.sampEn_m       = 2;
cfg.sampEn_r       = 0.2;
cfg.sampEn_fs      = 128;                % decimate to this rate (after 45 Hz LP)
cfg.sampEn_segSec  = 10;
cfg.specEntRange   = [1 110];
cfg.specEntExclude = [55 65];
cfg.aperiodicRange = [1 45];

% Statistics -----------------------------------------------------------------
cfg.nBoot          = 5000;
cfg.nPermCluster   = 5000;
cfg.clusterAlpha   = 0.05;               % cluster-forming threshold
cfg.outlierPD      = {'pd11','pd14'};    % sensitivity analysis exclusion
cfg.rngSeed        = 20261129;

%% ------------------------------------------------------------------------
%  SETUP
% -------------------------------------------------------------------------
rng(cfg.rngSeed);
if ~exist(cfg.outDir,'dir'), mkdir(cfg.outDir); end
figDir = fullfile(cfg.outDir,'figures'); if ~exist(figDir,'dir'), mkdir(figDir); end
assert(exist('pop_loadset','file')==2, 'EEGLAB is not on the path. Run eeglab once, then rerun.');
assert(exist('ranksum','file')==2 && exist('fitlme','file')==2, ...
    'Statistics and Machine Learning Toolbox is required (ranksum, signrank, fitlme).');
logFile = fullfile(cfg.outDir,'results_summary.txt');
LOG = fopen(logFile,'w'); cleanupLog = onCleanup(@() fclose(LOG));
say = @(varargin) logprint(LOG, varargin{:});
say('PAC control analyses  -  %s\n', datestr(now));
say('Data folder: %s\n\n', cfg.setDir);

%% ------------------------------------------------------------------------
%  1. FILE INVENTORY
% -------------------------------------------------------------------------
files = dir(fullfile(cfg.setDir,'*.set'));
assert(~isempty(files), 'No .set files found in %s', cfg.setDir);
FI = parse_file_names({files.name}, cfg.fileMapCsv);
writetable(FI, fullfile(cfg.outDir,'file_inventory.csv'));
say('Found %d recordings: %d HC, %d PD OFF, %d PD ON\n', height(FI), ...
    sum(FI.group=="HC"), sum(FI.group=="PD" & FI.session=="off"), ...
    sum(FI.group=="PD" & FI.session=="on"));
disp(FI);
if any(FI.group=="?")
    error(['Could not parse some file names (group "?") - see file_inventory.csv. ' ...
           'Fill in cfg.fileMapCsv (columns file,group,subject,session) and rerun.']);
end

%% ------------------------------------------------------------------------
%  2. PER-RECORDING FEATURES (cached)
% -------------------------------------------------------------------------
cacheFile = fullfile(cfg.outDir,'features_cache.mat');
if exist(cacheFile,'file'), load(cacheFile,'F'); else, F = struct([]); end
pacChans = unique([{cfg.targetChan}, cfg.neighbours, cfg.priorChans, cfg.emgChans],'stable');

for r = 1:height(FI)
    if numel(F) >= r && isfield(F,'done') && ~isempty(F(r).done) && F(r).done ...
            && strcmp(F(r).file, FI.file{r}), continue; end
    fprintf('\n[%d/%d] %s\n', r, height(FI), FI.file{r});
    EEG = pop_loadset('filename', FI.file{r}, 'filepath', cfg.setDir, 'verbose','off');
    if EEG.trials > 1, error('%s is epoched; this script expects continuous data.', FI.file{r}); end
    fs     = EEG.srate;
    labels = {EEG.chanlocs.labels};
    X      = double(EEG.data);                               % chans x samples
    f = struct();
    f.file = FI.file{r}; f.fs = fs; f.durSec = size(X,2)/fs;
    f.labels = labels;

    % --- ICA bookkeeping ---------------------------------------------------
    hasCz  = any(strcmpi(labels,'Cz'));
    f.nICsRemaining = size(EEG.icaweights,1);
    f.nICsRemovedEst = NaN;
    if f.nICsRemaining > 0
        f.nICsRemovedEst = (EEG.nbchan - hasCz) - f.nICsRemaining;   % assumes full-rank ICA
    end

    % --- integrity fingerprint ---------------------------------------------
    f.md5 = md5_of(X);
    f.fingerprint = decimate_simple(X(chan_idx(labels,cfg.targetChan),:), 16);

    % --- line-noise removal by spectrum interpolation (all channels) -------
    Xc = zeros(size(X));
    for c = 1:size(X,1), Xc(c,:) = line_interp(X(c,:), fs, cfg.lineFreqs, cfg.lineHalfWidth); end

    % --- band power, all channels (Cz reference) ---------------------------
    [P, fr] = welch_psd(Xc, fs, cfg.welchWin, cfg.welchOverlap);
    f.psdTgt = P(chan_idx(labels,cfg.targetChan),:); f.psdFreq = fr;
    bp = nan(size(X,1), numel(cfg.bands));
    for b = 1:numel(cfg.bands)
        m = fr>=cfg.bands(b).lim(1) & fr<=cfg.bands(b).lim(2);
        bp(:,b) = 10*log10(mean(P(:,m),2));
    end
    f.bandPowerDb = bp;

    % --- EMG index ----------------------------------------------------------
    emgIdx = cellfun(@(c) chan_idx(labels,c), cfg.emgChans);
    m = fr>=70 & fr<=110;
    f.emgIndexDb = mean(10*log10(mean(P(emgIdx,m),2)));

    % --- aperiodic fit and periodic beta at the target electrode ------------------------------
    [f.apOffset, f.apExponent, f.periodicBetaDb] = aperiodic_fit(fr, f.psdTgt, cfg.aperiodicRange, [13 30]);

    % --- PAC at all PAC channels (Cz reference) -----------------------------
    for c = 1:numel(pacChans)
        x = Xc(chan_idx(labels,pacChans{c}),:);
        for k = 1:numel(cfg.pac)
            R = pac_comod(x, fs, cfg.pac(k), cfg, []);
            f.pac.(pacChans{c}).(cfg.pac(k).name) = R;
        end
    end

    % --- PAC at the target electrode, common average reference ---------------------------------
    Xavg = Xc;  if ~hasCz, Xavg = [Xavg; zeros(1,size(Xavg,2))]; end   % restore Cz (=0)
    Xavg = Xavg - mean(Xavg,1);
    xA = Xavg(chan_idx(labels,cfg.targetChan),:);
    for k = 1:numel(cfg.pac)
        f.pacAvgRef.(cfg.pac(k).name) = pac_comod(xA, fs, cfg.pac(k), cfg, []);
    end

    % --- split-half PAC at the target electrode -----------------------------------------------
    x = Xc(chan_idx(labels,cfg.targetChan),:);
    n = numel(x); h = floor(n/2);
    for k = 1:numel(cfg.pac)
        f.pacHalf1.(cfg.pac(k).name) = pac_comod(x(1:h),   fs, cfg.pac(k), cfg, []);
        f.pacHalf2.(cfg.pac(k).name) = pac_comod(x(h+1:end),fs, cfg.pac(k), cfg, []);
    end

    % --- blink-excluded delta-beta PAC (needs raw data) ---------------------
    f.blinkRatePerMin = NaN; f.pacNoBlink = [];
    if ~isempty(cfg.rawDir) && exist(fullfile(cfg.rawDir,FI.file{r}),'file')
        RAW = pop_loadset('filename', FI.file{r}, 'filepath', cfg.rawDir, 'verbose','off');
        if RAW.pnts == EEG.pnts
            bi = cellfun(@(c) chan_idx({RAW.chanlocs.labels},c), cfg.blinkChans);
            blinks = detect_blinks(mean(double(RAW.data(bi,:)),1), fs);
            f.blinkRatePerMin = numel(blinks)/(f.durSec/60);
            mask = true(1,n); pad = round(cfg.blinkPadSec*fs);
            for b = blinks(:)', mask(max(1,b-pad):min(n,b+pad)) = false; end
            f.blinkFractionExcluded = 1-mean(mask);
            f.pacNoBlink = pac_comod(x, fs, cfg.pac(1), cfg, mask);
        else
            warning('%s: raw and cleaned lengths differ; blink analysis skipped.', FI.file{r});
        end
    end

    % --- waveform shape of beta at the target electrode ---------------------------------------
    f.wave = waveform_shape(x, fs, [13 30], cfg.waveSharpMs, cfg.waveBurstPct);

    % --- nesting test at the target electrode -------------------------------------------------
    f.nest = nesting_test(x, fs, cfg);

    % --- complexity ---------------------------------------------------------
    f.specEnt = spectral_entropy(fr, f.psdTgt, cfg.specEntRange, cfg.specEntExclude);
    f.sampEn  = sample_entropy_segments(x, fs, cfg);

    f.done = true;
    if isempty(F), F = f; else, F = assign_struct(F, r, f); end
    save(cacheFile,'F','-v7.3');
end
fprintf('\nAll recordings processed.\n');

%% ------------------------------------------------------------------------
%  3. DATA INTEGRITY
% -------------------------------------------------------------------------
say('=== 1. Data integrity ===\n');
nR = numel(F); dupRows = {};
for i = 1:nR-1
    for j = i+1:nR
        same = strcmp(F(i).md5, F(j).md5);
        a = F(i).fingerprint; b = F(j).fingerprint; L = min(numel(a),numel(b));
        cc = corr(a(1:L)', b(1:L)');
        if same || abs(cc) > 0.99
            dupRows(end+1,:) = {F(i).file, F(j).file, same, cc}; %#ok<SAGROW>
        end
    end
end
if isempty(dupRows)
    say('No duplicated or near-identical recordings found (MD5 and target-electrode correlation).\n\n');
else
    T = cell2table(dupRows,'VariableNames',{'file1','file2','identicalMD5','corrTarget'});
    writetable(T, fullfile(cfg.outDir,'integrity_duplicates.csv'));
    say('WARNING: %d suspicious pair(s) - see integrity_duplicates.csv:\n', size(dupRows,1));
    for i = 1:size(dupRows,1), say('   %s  <->  %s   (MD5 identical=%d, r=%.4f)\n', dupRows{i,:}); end
    say('Resolve these before interpreting any result below.\n\n');
end

%% ------------------------------------------------------------------------
%  4. ASSEMBLE RECORDING-LEVEL TABLE
% -------------------------------------------------------------------------
D = FI(:, {'file','group','subject','session'});
D.cond = strings(height(D),1);
D.cond(D.group=="HC") = "HC";
D.cond(D.group=="PD" & D.session=="off") = "OFF";
D.cond(D.group=="PD" & D.session=="on")  = "ON";
tgt = cfg.targetChan;
pw = @(f,band) f.bandPowerDb(chan_idx(f.labels,tgt), strcmp({cfg.bands.name},band));
V = struct();                      % one column per feature, filled below
put = @(V,name,r,val) setfield_nan(V, name, r, val, nR);
for r = 1:nR
    f = F(r);
    V = put(V,'durSec',r,f.durSec);
    V = put(V,'nICsRemovedEst',r,f.nICsRemovedEst);
    V = put(V,'deltaPowTgt',r,pw(f,'delta'));
    V = put(V,'betaPowTgt',r,pw(f,'beta'));
    V = put(V,'hgammaPowTgt',r,pw(f,'highgamma'));
    V = put(V,'periodicBeta',r,f.periodicBetaDb);
    V = put(V,'apExponent',r,f.apExponent);
    V = put(V,'apOffset',r,f.apOffset);
    V = put(V,'emgIndex',r,f.emgIndexDb);
    V = put(V,'blinkRate',r,f.blinkRatePerMin);
    for k = 1:numel(cfg.pac)
        nm = cfg.pac(k).name; R = f.pac.(tgt).(nm);
        V = put(V,[nm '_MVLz'],r,R.sumMVLz);
        V = put(V,[nm '_MVLraw'],r,R.sumMVL);
        V = put(V,[nm '_MVLnorm'],r,R.sumMVLnorm);
        V = put(V,[nm '_TortMI'],r,R.sumMI);
        V = put(V,[nm '_avgRef'],r,f.pacAvgRef.(nm).sumMVLz);
        V = put(V,[nm '_half1'],r,f.pacHalf1.(nm).sumMVLz);
        V = put(V,[nm '_half2'],r,f.pacHalf2.(nm).sumMVLz);
        for c = setdiff(pacChans, {tgt}, 'stable')
            V = put(V,[nm '_' c{1}],r,f.pac.(c{1}).(nm).sumMVLz);
        end
    end
    if ~isempty(f.pacNoBlink), V = put(V,'deltabeta_noBlink',r,f.pacNoBlink.sumMVLz);
    else, V = put(V,'deltabeta_noBlink',r,NaN); end
    V = put(V,'waveSharpLogRatio',r,f.wave.sharpLogRatio);
    V = put(V,'waveSharpAbs',r,abs(f.wave.sharpLogRatio));
    V = put(V,'waveRiseDecay',r,f.wave.riseDecay);
    V = put(V,'waveRDAbs',r,abs(f.wave.riseDecay - 0.5));
    V = put(V,'waveNCycles',r,f.wave.nCycles);
    V = put(V,'nestZ',r,f.nest.z);
    V = put(V,'nestP',r,f.nest.p);
    V = put(V,'specEnt',r,f.specEnt);
    V = put(V,'sampEn',r,f.sampEn);
end
D = [D struct2table(V)];
% optional ICA counts
if ~isempty(cfg.icaCountsCsv)
    IC = readtable(cfg.icaCountsCsv,'TextType','string');
    [tf,loc] = ismember(string(D.file), IC.file);
    D.nICsRemoved = nan(height(D),1); D.nEyeICs = D.nICsRemoved; D.nMuscleICs = D.nICsRemoved;
    D.nICsRemoved(tf) = IC.n_removed(loc(tf)); D.nEyeICs(tf) = IC.n_eye(loc(tf)); D.nMuscleICs(tf) = IC.n_muscle(loc(tf));
end
writetable(D, fullfile(cfg.outDir,'recording_level_features.csv'));

%% ------------------------------------------------------------------------
%  5. GROUP COMPARISONS FOR EVERY METRIC
% -------------------------------------------------------------------------
say('=== 2. Group comparisons (Wilcoxon; r = rank-biserial, 95%% bootstrap CI) ===\n');
metrics = setdiff(D.Properties.VariableNames, ...
    {'file','group','subject','session','cond'}, 'stable');
S = compare_all(D, metrics, cfg.nBoot);
% Holm correction over the 6 primary tests
prim = ismember(S.metric, {'deltabeta_MVLz','betagamma_MVLz'});
S.pHolmPrimary = nan(height(S),1);
S.pHolmPrimary(prim) = holm(S.p(prim));
writetable(S, fullfile(cfg.outDir,'group_comparisons_all_metrics.csv'));
print_comparisons(say, S, {'deltabeta_MVLz','betagamma_MVLz'}, ['PRIMARY OUTCOMES (' tgt ', z-scored MVL)'], true);
print_comparisons(say, S, {'durSec','nICsRemovedEst','nICsRemoved','nEyeICs','nMuscleICs'}, 'Data quality', false);
print_comparisons(say, S, {'deltaPowTgt','betaPowTgt','hgammaPowTgt','periodicBeta','apExponent','apOffset'}, ['Band power and aperiodic parameters at ' tgt ''], false);
print_comparisons(say, S, {'emgIndex','blinkRate','waveSharpLogRatio','waveSharpAbs','waveRiseDecay','waveRDAbs'}, 'Artifact and waveform-shape indices', false);
print_comparisons(say, S, {'deltabeta_avgRef','betagamma_avgRef','deltabeta_TortMI','betagamma_TortMI','deltabeta_MVLnorm','betagamma_MVLnorm','deltabeta_noBlink'}, 'Robustness: reference, estimator, blink exclusion', false);
chanMetrics = {};
for k = 1:numel(cfg.pac)
    for c = setdiff(pacChans, {tgt}, 'stable'), chanMetrics{end+1} = [cfg.pac(k).name '_' c{1}]; end %#ok<SAGROW>
end
print_comparisons(say, S, chanMetrics, 'Spatial specificity (neighbours, C3/C4, T7/T8)', false);
print_comparisons(say, S, {'nestZ','specEnt','sampEn'}, 'Nesting and complexity', false);

%% ------------------------------------------------------------------------
%  6. DISCRIMINATION
% -------------------------------------------------------------------------
say('=== 3. Discrimination (descriptive, no independent test set) ===\n');
for k = 1:numel(cfg.pac)
    nm = [cfg.pac(k).name '_MVLz'];
    hc = D.(nm)(D.cond=="HC"); off = D.(nm)(D.cond=="OFF");
    auc = mean(off(:) > hc(:)', 'all') + 0.5*mean(off(:) == hc(:)', 'all');
    [o,n] = paired_vectors(D, nm);
    dec = sum(o > n); [ph, pci] = binofit(dec, numel(o));
    say('%-12s AUC HC vs OFF = %.2f;  decreased OFF->ON in %d/%d patients (%.0f%%, 95%% CI %.0f-%.0f%%)\n', ...
        cfg.pac(k).name, auc, dec, numel(o), 100*ph, 100*pci(1), 100*pci(2));
end
say('\n');

%% ------------------------------------------------------------------------
%  7. MIXED MODELS: IS THE MEDICATION EFFECT EXPLAINED BY COVARIATES?
% -------------------------------------------------------------------------
say('=== 4. Linear mixed models in PD (PAC ~ condition + covariates + (1|subject)) ===\n');
PD = D(D.group=="PD",:);
PD.condition = categorical(PD.cond, ["ON","OFF"]);   % ON = reference level
PD.subject   = categorical(PD.subject);
zs = @(v) (v - mean(v,'omitnan'))./std(v,'omitnan');
for v = {'deltaPowTgt','betaPowTgt','hgammaPowTgt','periodicBeta','emgIndex','blinkRate', ...
         'waveSharpAbs','waveRDAbs','nICsRemovedEst'}
    PD.(['z_' v{1}]) = zs(PD.(v{1}));
end
if ismember('nMuscleICs', PD.Properties.VariableNames)
    PD.z_nMuscleICs = zs(PD.nMuscleICs); PD.z_nEyeICs = zs(PD.nEyeICs);
end
models = {
 'deltabeta_MVLz', '',                                          'no covariates'
 'deltabeta_MVLz', '+ z_deltaPowTgt + z_betaPowTgt',              'band power'
 'deltabeta_MVLz', '+ z_deltaPowTgt + z_periodicBeta',           'delta + periodic beta power'
 'deltabeta_MVLz', '+ z_deltaPowTgt + z_betaPowTgt + z_blinkRate','band power + blink rate'
 'betagamma_MVLz', '',                                          'no covariates'
 'betagamma_MVLz', '+ z_betaPowTgt + z_hgammaPowTgt',             'band power'
 'betagamma_MVLz', '+ z_periodicBeta + z_hgammaPowTgt',          'periodic beta + gamma power'
 'betagamma_MVLz', '+ z_betaPowTgt + z_hgammaPowTgt + z_emgIndex','band power + EMG index'
 'betagamma_MVLz', '+ z_waveSharpAbs + z_waveRDAbs',            'beta waveform shape'
 'betagamma_MVLz', '+ z_betaPowTgt + z_hgammaPowTgt + z_emgIndex + z_waveSharpAbs + z_waveRDAbs','all'
 };
if ismember('z_nMuscleICs', PD.Properties.VariableNames)
    models(end+1,:) = {'betagamma_MVLz','+ z_hgammaPowTgt + z_nMuscleICs','gamma power + muscle ICs'};
    models(end+1,:) = {'deltabeta_MVLz','+ z_deltaPowTgt + z_nEyeICs','delta power + eye ICs'};
end
LM = table();
for i = 1:size(models,1)
    frm = sprintf('%s ~ 1 + condition %s + (1|subject)', models{i,1}, models{i,2});
    vars = regexp(frm,'z_\w+','match');
    rows = all(~isnan(PD{:, [{models{i,1}} vars]}), 2);
    if sum(rows) < 20, say('   skipped (%s): too few complete rows\n', models{i,3}); continue; end
    try
        mdl = fitlme(PD(rows,:), frm, 'FitMethod','REML');
        cf = mdl.Coefficients; idx = strcmp(cf.Name,'condition_OFF');
        % Satterthwaite DF for the condition effect
        [~,~,st] = fixedEffects(mdl,'DFMethod','satterthwaite');
        LM = [LM; table(string(models{i,1}), string(models{i,3}), cf.Estimate(idx), cf.SE(idx), ...
              st.DF(idx), st.pValue(idx), sum(rows), ...
              'VariableNames',{'outcome','covariates','beta_OFFvsON','SE','df','p','nObs'})]; %#ok<AGROW>
        say('%-15s %-45s  b(OFF-ON) = %6.3f (SE %.3f), p = %.4f\n', models{i,1}, models{i,3}, ...
            cf.Estimate(idx), cf.SE(idx), st.pValue(idx));
    catch ME
        say('   model failed (%s): %s\n', models{i,3}, ME.message);
    end
end
writetable(LM, fullfile(cfg.outDir,'mixed_models.csv'));
say('\n');

%% ------------------------------------------------------------------------
%  8. RELIABILITY
% -------------------------------------------------------------------------
say('=== 5. Split-half reliability (ICC(3,1), all recordings) ===\n');
for k = 1:numel(cfg.pac)
    nm = cfg.pac(k).name;
    [icc, lo, hi] = icc31([D.([nm '_half1']) D.([nm '_half2'])]);
    say('%-12s ICC = %.2f (95%% CI %.2f to %.2f)\n', nm, icc, lo, hi);
end
say('\n');

%% ------------------------------------------------------------------------
%  9. NESTING
% -------------------------------------------------------------------------
say('=== 6. Nested coupling ===\n');
for c = ["HC","OFF","ON"]
    v = D.nestZ(D.cond==c);
    say('%-4s  nesting z: median %.2f; significant (p<.05) in %d/%d recordings; group test vs 0: p = %.4f\n', ...
        c, median(v), sum(D.nestP(D.cond==c) < 0.05), numel(v), signrank(v));
end
[o1,n1] = paired_vectors(D,'deltabeta_MVLz'); [o2,n2] = paired_vectors(D,'betagamma_MVLz');
[rho, p] = corr(o1-n1, o2-n2, 'type','Spearman');
ci = boot_ci(@(a,b) corr(a,b,'type','Spearman'), o1-n1, o2-n2, cfg.nBoot);
say('Correlation of medication effects (delta-beta vs beta-gamma, OFF-ON): rho = %.2f, p = %.3f, 95%% CI %.2f to %.2f\n', rho, p, ci);
say(['Caveat: if delta phase modulates beta AMPLITUDE (delta-beta PAC), beta phase is estimated more\n' ...
     'reliably at some delta phases, which alone can raise the nesting z. Interpret a positive nesting\n' ...
     'test together with the delta-beta result, not as independent proof of a three-level hierarchy.\n\n']);

%% ------------------------------------------------------------------------
%  10. CLINICAL CORRELATIONS
% -------------------------------------------------------------------------
say('=== 7. Clinical correlations (exploratory) ===\n');
if isempty(cfg.clinicalCsv)
    subj = unique(D.subject(D.group=="PD"));
    tmpl = table(subj, nan(size(subj)), nan(size(subj)), nan(size(subj)), nan(size(subj)), ...
        'VariableNames',{'subject','updrs_off','updrs_on','ledd','duration'});
    writetable(tmpl, fullfile(cfg.outDir,'clinical_TEMPLATE.csv'));
    say('No clinical file given. Fill in clinical_TEMPLATE.csv, set cfg.clinicalCsv and rerun.\n\n');
else
    CL = readtable(cfg.clinicalCsv,'TextType','string');
    CL.dUPDRS = CL.updrs_off - CL.updrs_on;
    CR = table();
    for k = 1:numel(cfg.pac)
        nm = [cfg.pac(k).name '_MVLz'];
        [o,n,subj] = paired_vectors(D, nm);
        [tf,loc] = ismember(subj, CL.subject);
        if ~all(tf), warning('Clinical data missing for: %s', strjoin(subj(~tf),', ')); end
        dP = o(tf)-n(tf);
        for v = {'dUPDRS','ledd','duration'}
            y = CL.(v{1})(loc(tf)); ok = ~isnan(y);
            [rho,p] = corr(dP(ok), y(ok), 'type','Spearman');
            ci = boot_ci(@(a,b) corr(a,b,'type','Spearman'), dP(ok), y(ok), cfg.nBoot);
            CR = [CR; table(string(cfg.pac(k).name), string(v{1}), rho, p, ci(1), ci(2), sum(ok), ...
                'VariableNames',{'pac','clinical','rho','p','ciLo','ciHi','n'})]; %#ok<AGROW>
            say('Delta %-10s vs %-9s rho = %5.2f, p = %.3f, 95%% CI %.2f to %.2f (n = %d)\n', ...
                cfg.pac(k).name, v{1}, rho, p, ci(1), ci(2), sum(ok));
        end
    end
    writetable(CR, fullfile(cfg.outDir,'clinical_correlations.csv'));
    say('\n');
end

%% ------------------------------------------------------------------------
%  11. SENSITIVITY TO INDIVIDUAL PATIENTS
% -------------------------------------------------------------------------
say('=== 8. Sensitivity analyses ===\n');
for k = 1:numel(cfg.pac)
    nm = [cfg.pac(k).name '_MVLz'];
    [o,n,subj] = paired_vectors(D, nm);
    keep = ~ismember(lower(subj), lower(string(cfg.outlierPD)));
    say('%-12s OFF vs ON without %s: p = %.4f, r = %.2f (n = %d)\n', cfg.pac(k).name, ...
        strjoin(cfg.outlierPD,'/'), signrank(o(keep),n(keep)), rb_paired(o(keep),n(keep)), sum(keep));
    hc = D.(nm)(D.cond=="HC"); offAll = D.(nm)(D.cond=="OFF"); offSubj = D.subject(D.cond=="OFF");
    k2 = ~ismember(lower(offSubj), lower(string(cfg.outlierPD)));
    say('%-12s HC vs OFF without them:   p = %.4f, r = %.2f\n', cfg.pac(k).name, ...
        ranksum(offAll(k2),hc), rb_indep(offAll(k2),hc));
    pl = zeros(numel(o),1); rl = pl;
    for i = 1:numel(o)
        kk = true(numel(o),1); kk(i) = false;
        pl(i) = signrank(o(kk),n(kk)); rl(i) = rb_paired(o(kk),n(kk));
    end
    say('%-12s leave-one-patient-out OFF vs ON: p range %.4f-%.4f, r range %.2f-%.2f\n', ...
        cfg.pac(k).name, min(pl), max(pl), min(rl), max(rl));
end
say('\n');

%% ------------------------------------------------------------------------
%  12. CHANNEL SELECTION: FULL SAMPLE AND LEAVE-ONE-SUBJECT-OUT
% -------------------------------------------------------------------------
say('=== 9. Channel selection stability ===\n');
labels = F(1).labels;
for r = 2:nR
    assert(isequal(lower(F(r).labels), lower(labels)), 'Channel order differs in %s', F(r).file);
end
BP = cat(3, F.bandPowerDb);                        % chans x bands x recordings
selMask = ~ismember(lower(labels), lower(cfg.excludeFromSelection));
[counts, winner] = channel_selection(BP, D, selMask, cfg);
CS = table(labels(:), counts(:), 'VariableNames',{'channel','nSignificant'});
CS = sortrows(CS,'nSignificant','descend');
writetable(CS, fullfile(cfg.outDir,'channel_selection_counts.csv'));
say('Full sample (%s correction): selected %s. Top channels:\n', cfg.selectionCorrection, strjoin(labels(winner),'/'));
for i = 1:min(6,height(CS)), say('   %-4s %d significant contrast x band combinations\n', CS.channel{i}, CS.nSignificant(i)); end
units = unique(D.subject,'stable');
hit = false(numel(units),1); winners = strings(numel(units),1);
for u = 1:numel(units)
    keep = D.subject ~= units(u);
    [~, w] = channel_selection(BP(:,:,keep), D(keep,:), selMask, cfg);
    hit(u) = any(strcmpi(labels(w), tgt));
    winners(u) = strjoin(labels(w),'/');
end
say('Leave-one-subject-out: %s selected (alone or tied) in %d/%d repetitions (%.0f%%).\n', ...
    tgt, sum(hit), numel(hit), 100*mean(hit));
[uw,~,ic] = unique(winners); cnt = accumarray(ic,1);
for i = 1:numel(uw), say('   %-12s %d\n', uw(i), cnt(i)); end
say('\n');

%% ------------------------------------------------------------------------
%  13. GROUP COMODULOGRAMS + CLUSTER PERMUTATION
% -------------------------------------------------------------------------
say('=== 10. Comodulogram cluster-based permutation tests (%s, z-scored MVL) ===\n', tgt);
for k = 1:numel(cfg.pac)
    nm = cfg.pac(k).name;
    Mc = arrayfun(@(f) f.pac.(tgt).(nm).MVLz, F, 'UniformOutput', false);
    M  = cat(3, Mc{:});                                  % amp x phase x recordings
    G.HC = M(:,:,D.cond=="HC");
    [~, iOff, iOn] = paired_index(D);
    G.OFF = M(:,:,iOff); G.ON = M(:,:,iOn);
    resP = cluster_perm(G.OFF, G.ON, 'paired', cfg.nPermCluster, cfg.clusterAlpha);
    resI = cluster_perm(G.OFF, G.HC, 'indep',  cfg.nPermCluster, cfg.clusterAlpha);
    say('%-12s OFF vs ON: %s\n', nm, cluster_text(resP));
    say('%-12s OFF vs HC: %s\n', nm, cluster_text(resI));
    plot_comodulograms(G, resP, resI, cfg.pac(k), figDir, tgt);
end
say('\n');

%% ------------------------------------------------------------------------
%  14. SUMMARY FIGURES
% -------------------------------------------------------------------------
plot_paired_summary(D, {'deltabeta_MVLz','betagamma_MVLz','betaPowTgt','hgammaPowTgt', ...
    'emgIndex','waveSharpAbs'}, figDir, tgt);
say('Figures written to %s\n', figDir);
say('Done.\n');
fprintf('\nFinished. Summary: %s\n', logFile);

% =========================================================================
% =========================================================================
%                          LOCAL FUNCTIONS
% =========================================================================
% =========================================================================

function logprint(fid, varargin)
    fprintf(varargin{:}); fprintf(fid, varargin{:});
end

function V = setfield_nan(V, name, r, val, n)
    if ~isfield(V, name), V.(name) = nan(n,1); end
    if isempty(val), val = NaN; end
    V.(name)(r) = val;
end

function idx = chan_idx(labels, name)
    idx = find(strcmpi(labels, name), 1);
    if isempty(idx), error('Channel %s not found. Labels: %s', name, strjoin(labels, ', ')); end
end

function F = assign_struct(F, r, f)
% Assign struct f into array F at index r, adding missing fields as needed.
    fn = setdiff(fieldnames(f), fieldnames(F));
    for i = 1:numel(fn), [F.(fn{i})] = deal([]); end
    fn = setdiff(fieldnames(F), fieldnames(f));
    for i = 1:numel(fn), f.(fn{i}) = []; end
    F(r) = orderfields(f, F(1));
end

% ---------------------------- file parsing -------------------------------
function T = parse_file_names(names, mapCsv)
    n = numel(names);
    group = repmat("?",n,1); subject = repmat("",n,1); session = repmat("none",n,1);
    for i = 1:n
        s = lower(names{i});
        s = regexprep(s, '\.set$', '');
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
    % sanity checks
    pd = unique(T.subject(T.group=="PD"));
    for i = 1:numel(pd)
        ss = sort(T.session(T.subject==pd(i)));
        if ~isequal(ss, ["off";"on"])
            warning('Patient %s does not have exactly one OFF and one ON file.', pd(i));
        end
    end
end

% ------------------------------ integrity -------------------------------
function h = md5_of(X)
    md = java.security.MessageDigest.getInstance('MD5');
    md.update(typecast(single(X(:)),'uint8'));
    h = sprintf('%02x', typecast(md.digest(),'uint8'));
end

function y = decimate_simple(x, q)
    n = floor(numel(x)/q)*q;
    y = mean(reshape(x(1:n), q, []), 1);
end

% ---------------------------- spectral tools ----------------------------
function y = line_interp(x, fs, f0s, hw)
% Spectrum interpolation (Leske & Dalal, 2019): replace the amplitude of the
% FFT bins within +/-hw Hz of each line frequency by the mean amplitude of
% the neighbouring hw-wide bands, keeping the phase.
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

function [P, f] = welch_psd(X, fs, win, ovl)
% One-sided Welch PSD with a Hann window. X: chans x samples.
    if isvector(X), X = X(:)'; end
    step = round(win*(1-ovl));
    w = 0.5 - 0.5*cos(2*pi*(0:win-1)/(win-1));
    U = sum(w.^2);
    starts = 1:step:(size(X,2)-win+1);
    nf = floor(win/2)+1;
    P = zeros(size(X,1), nf);
    for s = starts
        seg = X(:, s:s+win-1);
        seg = seg - mean(seg,2);
        S = fft(seg .* w, [], 2);
        P = P + abs(S(:,1:nf)).^2;
    end
    P = P / (numel(starts) * fs * U);
    P(:,2:end-1) = 2*P(:,2:end-1);
    f = (0:nf-1)*fs/win;
end

function [offset, expo, perBetaDb] = aperiodic_fit(f, p, frange, betaRange)
% Simplified FOOOF-style fit in 'fixed' mode: log10 P = offset - expo*log10 f,
% fitted robustly by excluding peaks (points above the 40th percentile of the
% residual after an initial fit). Returns periodic beta = maximum height of
% the spectrum above the aperiodic fit in betaRange, in dB.
    m  = f >= frange(1) & f <= frange(2);
    lf = log10(f(m)); lp = log10(p(m));
    c  = polyfit(lf, lp, 1);
    res = lp - polyval(c, lf);
    srt = sort(res); thr = srt(max(1,round(0.4*numel(srt))));
    keep = res <= thr;
    c  = polyfit(lf(keep), lp(keep), 1);
    offset = c(2); expo = -c(1);
    mb = f >= betaRange(1) & f <= betaRange(2);
    perBetaDb = 10*max(log10(p(mb)) - polyval(c, log10(f(mb))));
end

function a = analytic_band(Xf, fs, n, lo, hi)
% Analytic signal of the band [lo hi] from the FFT Xf of a real signal of
% length n. Flat pass-band with raised-cosine edges (zero phase).
    fr  = (0:n-1)*fs/n;
    bw  = hi - lo; tw = min(1, bw/4);                   % transition width
    H   = zeros(1,n);
    pos = fr > 0 & fr < fs/2;
    f   = fr(pos);
    h   = zeros(size(f));
    h(f >= lo & f <= hi) = 1;
    e1  = f >= lo-tw & f < lo;  h(e1) = 0.5 - 0.5*cos(pi*(f(e1)-(lo-tw))/tw);
    e2  = f > hi & f <= hi+tw;  h(e2) = 0.5 + 0.5*cos(pi*(f(e2)-hi)/tw);
    H(pos) = 2*h;
    a = ifft(Xf .* H);
end

function R = pac_comod(x, fs, P, cfg, mask)
% Phase-amplitude comodulogram for one signal.
%   MVL      raw mean vector length (Canolty et al., 2006)
%   MVLz     z-score of MVL against time-shift surrogates
%   MVLnorm  MVL divided by the mean amplitude
%   MI       Tort et al. (2010) modulation index
% Surrogates: circular time shifts of the amplitude envelope relative to
% the phase series (>= cfg.minShiftSec), computed for all lags at once by
% FFT cross-correlation. Excluded samples (mask) are removed from BOTH
% series at every lag, and each lag is normalised by its own number of
% valid sample pairs, so masking does not bias the surrogate distribution.
    x = x(:)' - mean(x); n = numel(x);
    if nargin < 5 || isempty(mask), mask = true(1,n); end
    trim = round(cfg.edgeTrimSec*fs);
    mask(1:trim) = false; mask(end-trim+1:end) = false;
    nm = sum(mask);
    mf = double(mask);
    cnt = real(ifft(fft(mf) .* conj(fft(mf))));   % valid pairs per lag
    Xf = fft(x);
    minShift = round(cfg.minShiftSec*fs);
    lags = randi([minShift, n-minShift], cfg.nSurrogates, 1);
    nP = numel(P.phaseF); nA = numel(P.ampF);
    R.MVL = nan(nA,nP); R.MVLz = R.MVL; R.MVLnorm = R.MVL; R.MI = R.MVL; R.prefPhase = R.MVL;
    edges = linspace(-pi, pi, cfg.nPhaseBins+1);
    for ip = 1:nP
        fp = P.phaseF(ip); bwp = P.phaseBW(fp);
        ph = angle(analytic_band(Xf, fs, n, max(0.1, fp-bwp/2), fp+bwp/2));
        z  = exp(1i*ph);
        w  = conj(z) .* mask;                    % masked phase vectors
        Wf = conj(fft(w));
        [~,~,bin] = histcounts(ph, edges);
        for ia = 1:nA
            fa  = P.ampF(ia);
            bwa = min(2*fp + 2, 2*(fa - P.ampMinLo));
            amp = abs(analytic_band(Xf, fs, n, fa-bwa/2, fa+bwa/2));
            c   = ifft(fft(amp .* mf) .* Wf);    % c(s+1) = sum_t amp(t+s)m(t+s) z(t)m(t)
            mvl = abs(c(1)) / nm;
            sur = abs(c(lags+1)) ./ cnt(lags+1);
            R.MVL(ia,ip)       = mvl;
            R.MVLz(ia,ip)      = (mvl - mean(sur)) / std(sur);
            R.MVLnorm(ia,ip)   = mvl / mean(amp(mask));
            R.prefPhase(ia,ip) = angle(c(1));
            ma = accumarray(bin(mask)', amp(mask)', [cfg.nPhaseBins 1], @mean, 0);
            pd = ma / sum(ma); pd(pd==0) = eps;
            R.MI(ia,ip) = (log(cfg.nPhaseBins) + sum(pd.*log(pd))) / log(cfg.nPhaseBins);
        end
    end
    R.phaseF = P.phaseF; R.ampF = P.ampF;
    R.sumMVLz = mean(R.MVLz(:)); R.sumMVL = mean(R.MVL(:));
    R.sumMVLnorm = mean(R.MVLnorm(:)); R.sumMI = mean(R.MI(:));
end

function blinks = detect_blinks(v, fs)
% Blink peaks in the (uncleaned) frontopolar signal: 1-10 Hz band,
% threshold = median + 5*MAD, peaks at least 300 ms apart.
    v = v(:)' - mean(v); n = numel(v);
    y = real(ifft(fft(v) .* bp_gain(n, fs, 1, 10)));
    thr = median(y) + 5*median(abs(y - median(y)));
    above = y > thr;
    on = find(diff([false above]) == 1); off = find(diff([above false]) == -1);
    blinks = zeros(1, numel(on));
    for i = 1:numel(on), [~,k] = max(y(on(i):off(i))); blinks(i) = on(i)+k-1; end
    keep = [true diff(blinks) > round(0.3*fs)];
    blinks = blinks(keep);
end

function H = bp_gain(n, fs, lo, hi)
% Real, symmetric band-pass gain (raised-cosine edges) for real filtering.
    fr = abs(((0:n-1) - n*((0:n-1) > n/2))*fs/n);
    tw = min(1,(hi-lo)/4);
    H = double(fr >= lo & fr <= hi);
    e1 = fr >= lo-tw & fr < lo; H(e1) = 0.5 - 0.5*cos(pi*(fr(e1)-(lo-tw))/tw);
    e2 = fr > hi & fr <= hi+tw; H(e2) = 0.5 + 0.5*cos(pi*(fr(e2)-hi)/tw);
end

function W = waveform_shape(x, fs, band, sharpMs, burstPct)
% Cycle-by-cycle waveform shape (Cole & Voytek, 2017; Jackson et al., 2019).
% Extrema are located in the broadband (1-40 Hz) signal between zero
% crossings of the beta-filtered signal; only cycles whose beta amplitude
% exceeds the burstPct percentile are used.
    x = x(:)' - mean(x); n = numel(x);
    Xf = fft(x);
    bb = real(ifft(Xf .* bp_gain(n, fs, 1, 40)));
    nb = real(ifft(Xf .* bp_gain(n, fs, band(1), band(2))));
    am = abs(analytic_band(Xf, fs, n, band(1), band(2)));
    rise = find(nb(1:end-1) < 0 & nb(2:end) >= 0);
    fall = find(nb(1:end-1) >= 0 & nb(2:end) < 0);
    k = max(1, round(sharpMs/1000*fs));
    pk = []; tr = [];
    for i = 1:numel(rise)                      % peak between rise and next fall
        j = fall(find(fall > rise(i), 1));
        if isempty(j), break; end
        [~,m] = max(bb(rise(i):j)); pk(end+1) = rise(i)+m-1; %#ok<AGROW>
    end
    for i = 1:numel(fall)                      % trough between fall and next rise
        j = rise(find(rise > fall(i), 1));
        if isempty(j), break; end
        [~,m] = min(bb(fall(i):j)); tr(end+1) = fall(i)+m-1; %#ok<AGROW>
    end
    pk = pk(pk > k & pk <= n-k); tr = tr(tr > k & tr <= n-k);
    srt = sort(am); thr = srt(max(1, round(burstPct/100*n)));
    pk = pk(am(pk) >= thr); tr = tr(am(tr) >= thr);
    sp = mean([bb(pk)-bb(pk-k); bb(pk)-bb(pk+k)], 1);
    st = mean([bb(tr-k)-bb(tr); bb(tr+k)-bb(tr)], 1);
    W.peakSharp = mean(sp); W.troughSharp = mean(st);
    W.sharpLogRatio = log10(W.peakSharp / W.troughSharp);
    % rise-decay: trough -> next peak -> next trough, within high-amplitude cycles
    rd = [];
    for i = 1:numel(tr)-1
        p = pk(pk > tr(i) & pk < tr(i+1));
        if numel(p) == 1 && (tr(i+1)-tr(i)) < fs/band(1)
            rd(end+1) = (p - tr(i)) / (tr(i+1) - tr(i)); %#ok<AGROW>
        end
    end
    W.riseDecay = mean(rd); W.nCycles = numel(rd);
end

function N = nesting_test(x, fs, cfg)
% Is beta-gamma PAC modulated by delta phase?  Delta phase (0.5-4 Hz) is
% divided into cfg.nestBins bins; amplitude-normalised beta(13-30 Hz)-
% gamma(70-110 Hz) MVL is computed within each bin; the non-uniformity of
% these values across bins (Tort-type MI) is compared with surrogates in
% which the delta phase series is circularly shifted.
    x = x(:)' - mean(x); n = numel(x);
    Xf = fft(x);
    trim = round(cfg.edgeTrimSec*fs);
    valid = false(1,n); valid(trim+1:n-trim) = true;
    dph = angle(analytic_band(Xf, fs, n, 0.5, 4));
    bph = angle(analytic_band(Xf, fs, n, 13, 30));
    gam = abs(analytic_band(Xf, fs, n, 70, 110));
    v   = gam .* exp(1i*bph);
    obs = nest_mi(dph, v, gam, valid, cfg.nestBins);
    minShift = round(cfg.minShiftSec*fs);
    sur = zeros(cfg.nSurrogates,1);
    for s = 1:cfg.nSurrogates
        sh = randi([minShift, n-minShift]);
        sur(s) = nest_mi(circshift(dph, sh, 2), v, gam, valid, cfg.nestBins);
    end
    N.mi = obs; N.z = (obs - mean(sur))/std(sur);
    N.p  = (sum(sur >= obs) + 1) / (cfg.nSurrogates + 1);
end

function mi = nest_mi(dph, v, gam, valid, nb)
    edges = linspace(-pi, pi, nb+1);
    [~,~,b] = histcounts(dph, edges);
    pac = zeros(nb,1);
    for k = 1:nb
        s = valid & b == k;
        pac(k) = abs(sum(v(s))) / sum(gam(s));
    end
    p = pac / sum(pac); p(p==0) = eps;
    mi = (log(nb) + sum(p.*log(p))) / log(nb);
end

function se = spectral_entropy(f, p, rng_, excl)
    m = f >= rng_(1) & f <= rng_(2) & ~(f >= excl(1) & f <= excl(2));
    q = p(m) / sum(p(m));
    se = -sum(q .* log(q)) / log(numel(q));
end

function s = sample_entropy_segments(x, fs, cfg)
% Sample entropy (Richman & Moorman, 2000) of the 1-45 Hz signal decimated
% to cfg.sampEn_fs, averaged over non-overlapping segments.
    x = x(:)' - mean(x); n = numel(x);
    y = real(ifft(fft(x) .* bp_gain(n, fs, 1, 45)));
    q = round(fs / cfg.sampEn_fs);
    y = y(1:q:end);
    L = round(cfg.sampEn_segSec * fs / q);
    nseg = floor(numel(y)/L);
    v = nan(nseg,1);
    for k = 1:nseg
        seg = y((k-1)*L+1 : k*L);
        v(k) = sampen(seg, cfg.sampEn_m, cfg.sampEn_r*std(seg));
    end
    s = mean(v, 'omitnan');
end

function e = sampen(y, m, r)
% Templates i = 1..N-m (Richman & Moorman, 2000), Chebyshev distance,
% self-matches excluded. B = matches of length m, A = matches of length m+1.
    y = y(:); N = numel(y);
    B = 0; A = 0;
    for i = 1:N-m-1
        js = (i+1:N-m)';
        d = zeros(numel(js), 1);
        for k = 0:m-1
            d = max(d, abs(y(js+k) - y(i+k)));
        end
        mB = d <= r;
        B = B + sum(mB);
        A = A + sum(abs(y(js(mB)+m) - y(i+m)) <= r);
    end
    if A == 0 || B == 0, e = NaN; else, e = -log(A/B); end
end

% ------------------------------ statistics ------------------------------
function [o, n, subj] = paired_vectors(D, var)
    [subj, iOff, iOn] = paired_index(D);
    o = D.(var)(iOff); n = D.(var)(iOn);
end

function [subj, iOff, iOn] = paired_index(D)
    subj = unique(D.subject(D.group=="PD"),'stable');
    iOff = zeros(numel(subj),1); iOn = iOff;
    for i = 1:numel(subj)
        iOff(i) = find(D.subject==subj(i) & D.cond=="OFF", 1);
        iOn(i)  = find(D.subject==subj(i) & D.cond=="ON", 1);
    end
end

function r = rb_indep(a, b)
% Rank-biserial correlation for two independent samples; positive if a > b.
    a = a(~isnan(a)); b = b(~isnan(b));
    r = mean(a(:) > b(:)', 'all') - mean(a(:) < b(:)', 'all');
end

function r = rb_paired(a, b)
% Matched-pairs rank-biserial correlation; positive if a > b.
    d = a(:) - b(:); d = d(~isnan(d) & d ~= 0);
    rk = tiedrank(abs(d));
    r = (sum(rk(d>0)) - sum(rk(d<0))) / sum(rk);
end

function ci = boot_ci(fun, a, b, nBoot, paired)
% Percentile bootstrap CI. If paired (default when numel(a)==numel(b) and
% called from correlation), resample pairs; otherwise resample each group.
    if nargin < 5, paired = numel(a) == numel(b); end
    v = nan(nBoot,1);
    for i = 1:nBoot
        if paired
            k = randi(numel(a), numel(a), 1); v(i) = fun(a(k), b(k));
        else
            v(i) = fun(a(randi(numel(a),numel(a),1)), b(randi(numel(b),numel(b),1)));
        end
    end
    ci = prctile(v, [2.5 97.5]);
end

function S = compare_all(D, metrics, nBoot)
    rows = {};
    for m = 1:numel(metrics)
        v = D.(metrics{m});
        if ~isnumeric(v) || all(isnan(v)), continue; end
        hc = v(D.cond=="HC"); off = v(D.cond=="OFF"); on = v(D.cond=="ON");
        [o, n] = paired_vectors(D, metrics{m});
        % HC vs OFF, HC vs ON (independent), OFF vs ON (paired)
        C = {'OFF vs HC', off, hc, false; 'ON vs HC', on, hc, false; 'OFF vs ON', o, n, true};
        for c = 1:3
            a = C{c,2}; b = C{c,3};
            if C{c,4}
                ok = ~isnan(a) & ~isnan(b); a = a(ok); b = b(ok);
                if numel(a) < 5, continue; end
                p = signrank(a, b); r = rb_paired(a, b);
                ci = boot_ci(@rb_paired, a, b, nBoot, true);
            else
                a = a(~isnan(a)); b = b(~isnan(b));
                if numel(a) < 5 || numel(b) < 5, continue; end
                p = ranksum(a, b); r = rb_indep(a, b);
                ci = boot_ci(@rb_indep, a, b, nBoot, false);
            end
            rows(end+1,:) = {metrics{m}, C{c,1}, median(a), iqr(a), median(b), iqr(b), ...
                numel(a), numel(b), p, r, ci(1), ci(2)}; %#ok<AGROW>
        end
    end
    S = cell2table(rows, 'VariableNames', {'metric','contrast','medianA','iqrA', ...
        'medianB','iqrB','nA','nB','p','r_rb','r_ciLo','r_ciHi'});
end

function print_comparisons(say, S, metrics, title, showHolm)
    say('-- %s --\n', title);
    for m = 1:numel(metrics)
        R = S(strcmp(S.metric, metrics{m}),:);
        for i = 1:height(R)
            extra = '';
            if showHolm, extra = sprintf(', Holm p = %.4f', R.pHolmPrimary(i)); end
            say('%-22s %-10s median %8.3f vs %8.3f  p = %.4f%s  r = %5.2f [%5.2f, %5.2f]\n', ...
                metrics{m}, R.contrast{i}, R.medianA(i), R.medianB(i), R.p(i), extra, ...
                R.r_rb(i), R.r_ciLo(i), R.r_ciHi(i));
        end
    end
    say('\n');
end

function q = holm(p)
    [ps, ix] = sort(p(:)); m = numel(ps);
    adj = min(1, cummax((m - (1:m)' + 1) .* ps));
    q = zeros(size(p)); q(ix) = adj;
end

function q = fdr_bh(p)
    [ps, ix] = sort(p(:)); m = numel(ps);
    adj = flipud(cummin(flipud(ps .* m ./ (1:m)'))); adj = min(adj, 1);
    q = zeros(size(p)); q(ix) = adj;
end

function [icc, lo, hi] = icc31(Y)
% ICC(3,1): two-way mixed, consistency, single measures (Shrout & Fleiss),
% with F-based 95% CI (McGraw & Wong, 1996).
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

function [counts, winner] = channel_selection(BP, D, selMask, cfg)
% Count, per channel, the number of (contrast x band) tests significant
% after correction across channels x bands within each contrast.
    nC = size(BP,1); nB = size(BP,2);
    [~, iOff, iOn] = paired_index(D);
    iHC = find(D.cond=="HC");
    sig = false(nC, nB, 3);
    for con = 1:3
        p = nan(nC, nB);
        for c = 1:nC
            if ~selMask(c), continue; end
            for b = 1:nB
                v = squeeze(BP(c,b,:));
                switch con
                    case 1, p(c,b) = ranksum(v(iOff), v(iHC));
                    case 2, p(c,b) = ranksum(v(iOn),  v(iHC));
                    case 3, p(c,b) = signrank(v(iOff), v(iOn));
                end
            end
        end
        pv = p(selMask,:);
        switch cfg.selectionCorrection
            case 'holm', pv = reshape(holm(pv(:)), size(pv));
            case 'fdr',  pv = reshape(fdr_bh(pv(:)), size(pv));
        end
        tmp = false(nC,nB); tmp(selMask,:) = pv < cfg.selectionAlpha;
        sig(:,:,con) = tmp;
    end
    counts = sum(sum(sig,3),2);
    if max(counts) == 0, winner = []; else, winner = find(counts == max(counts))'; end
end

% ------------------------- cluster permutation --------------------------
function res = cluster_perm(A, B, type, nPerm, alpha)
% Cluster-based permutation test (Maris & Oostenveld, 2007) on maps
% A, B (amp x phase x subjects). type = 'paired' (sign flips) or 'indep'
% (label shuffles). Cluster statistic = sum of t within a cluster.
    switch type
        case 'paired'
            Dm = A - B; n = size(Dm,3); tcrit = tinv(1-alpha/2, n-1);
            tobs = tmap_one(Dm);
        case 'indep'
            n1 = size(A,3); n2 = size(B,3); tcrit = tinv(1-alpha/2, n1+n2-2);
            tobs = tmap_two(A, B); AB = cat(3, A, B);
    end
    [lab, mass] = clusters(tobs, tcrit);
    nullMax = zeros(nPerm,1);
    for p = 1:nPerm
        switch type
            case 'paired'
                s = reshape(sign(rand(1,1,n) - 0.5), 1, 1, n);
                t = tmap_one(Dm .* s);
            case 'indep'
                k = randperm(n1+n2);
                t = tmap_two(AB(:,:,k(1:n1)), AB(:,:,k(n1+1:end)));
        end
        [~, m] = clusters(t, tcrit);
        if isempty(m), nullMax(p) = 0; else, nullMax(p) = max(abs(m)); end
    end
    res.t = tobs; res.labels = lab; res.mass = mass;
    res.p = arrayfun(@(m) (sum(nullMax >= abs(m)) + 1)/(nPerm + 1), mass);
end

function t = tmap_one(Dm)
    n = size(Dm,3);
    t = mean(Dm,3) ./ (std(Dm,0,3) / sqrt(n));
end

function t = tmap_two(A, B)
    n1 = size(A,3); n2 = size(B,3);
    sp = sqrt(((n1-1)*var(A,0,3) + (n2-1)*var(B,0,3)) / (n1+n2-2));
    t = (mean(A,3) - mean(B,3)) ./ (sp * sqrt(1/n1 + 1/n2));
end

function [lab, mass] = clusters(t, thr)
% 4-connected clusters of supra-threshold pixels, positive and negative
% separately. lab: label map (0 = none); mass: summed t per cluster.
    lab = zeros(size(t)); mass = [];
    nl = 0;
    for sgn = [1 -1]
        M = (sgn * t) > thr;
        while any(M(:))
            [i0, j0] = find(M, 1);
            nl = nl + 1; stack = [i0 j0]; M(i0,j0) = false; s = 0;
            while ~isempty(stack)
                i = stack(end,1); j = stack(end,2); stack(end,:) = [];
                lab(i,j) = nl; s = s + t(i,j);
                nbrs = [i-1 j; i+1 j; i j-1; i j+1];
                for q = 1:4
                    a = nbrs(q,1); b = nbrs(q,2);
                    if a>=1 && b>=1 && a<=size(M,1) && b<=size(M,2) && M(a,b)
                        M(a,b) = false; stack(end+1,:) = [a b]; %#ok<AGROW>
                    end
                end
            end
            mass(nl) = s; %#ok<AGROW>
        end
    end
end

function s = cluster_text(res)
    if isempty(res.mass), s = 'no supra-threshold clusters'; return; end
    [~, k] = max(abs(res.mass));
    s = sprintf('%d cluster(s); largest: sum(t) = %.1f, p = %.4f; %d cluster(s) with p < .05', ...
        numel(res.mass), res.mass(k), res.p(k), sum(res.p < 0.05));
end

% -------------------------------- figures --------------------------------
function plot_comodulograms(G, resP, resI, P, figDir, chan)
    m = {mean(G.HC,3), mean(G.OFF,3), mean(G.ON,3)};
    lim = max(abs(cellfun(@(x) max(abs(x(:))), m)));
    fig = figure('Color','w','Position',[100 100 1400 750]);
    ttl = {'HC','PD OFF','PD ON'};
    for i = 1:3
        subplot(2,3,i);
        imagesc(P.phaseF, P.ampF, m{i}); axis xy; caxis([-lim lim]); colorbar;
        title(sprintf('%s: mean z-scored MVL', ttl{i}));
        xlabel('Phase frequency (Hz)'); ylabel('Amplitude frequency (Hz)');
    end
    R = {resP, resI}; ttl2 = {'OFF vs ON (paired t)','OFF vs HC (t)'};
    for i = 1:2
        subplot(2,3,3+i);
        imagesc(P.phaseF, P.ampF, R{i}.t); axis xy; colorbar;
        tl = max(abs(R{i}.t(:))); caxis([-tl tl]);
        hold on;
        sigL = find(R{i}.p < 0.05);
        if ~isempty(sigL)
            contour(P.phaseF, P.ampF, double(ismember(R{i}.labels, sigL)), [0.5 0.5], 'k', 'LineWidth', 2);
        end
        title([ttl2{i} '; black = cluster p < .05']);
        xlabel('Phase frequency (Hz)'); ylabel('Amplitude frequency (Hz)');
    end
    colormap(fig, parula);
    sgtitle(sprintf('%s PAC at %s (common colour scale for group means)', P.name, chan));
    saveas(fig, fullfile(figDir, ['comodulogram_' P.name '.png']));
    savefig(fig, fullfile(figDir, ['comodulogram_' P.name '.fig']));
    close(fig);
end

function plot_paired_summary(D, vars, figDir, chan)
    fig = figure('Color','w','Position',[100 100 1500 800]);
    [~, iOff, iOn] = paired_index(D);
    for k = 1:numel(vars)
        subplot(2, ceil(numel(vars)/2), k); hold on;
        hc = D.(vars{k})(D.cond=="HC");
        scatter(ones(size(hc)) + 0.08*randn(size(hc)), hc, 25, [0.5 0.5 0.5], 'filled');
        o = D.(vars{k})(iOff); n = D.(vars{k})(iOn);
        plot([2 3], [o n]', '-', 'Color', [0.7 0.7 0.9]);
        scatter(2*ones(size(o)), o, 25, [0.85 0.3 0.2], 'filled');
        scatter(3*ones(size(n)), n, 25, [0.2 0.4 0.8], 'filled');
        plot([0.8 1.2], median(hc,'omitnan')*[1 1], 'k', 'LineWidth', 2);
        plot([1.8 2.2], median(o,'omitnan')*[1 1], 'k', 'LineWidth', 2);
        plot([2.8 3.2], median(n,'omitnan')*[1 1], 'k', 'LineWidth', 2);
        set(gca,'XTick',1:3,'XTickLabel',{'HC','PD OFF','PD ON'}); xlim([0.5 3.5]);
        ttl = strrep(vars{k}, 'Tgt', ['@' chan]);         % *Tgt columns hold the target electrode
        if any(strcmp(vars{k}, {'deltabeta_MVLz','betagamma_MVLz'})), ttl = [vars{k} ' @' chan]; end
        title(strrep(ttl,'_','\_'));
    end
    saveas(fig, fullfile(figDir,'paired_summary.png'));
    savefig(fig, fullfile(figDir,'paired_summary.fig'));
    close(fig);
end
