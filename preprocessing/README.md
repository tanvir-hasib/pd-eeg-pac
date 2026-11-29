# Preprocessing

Preprocessing was done in MATLAB with EEGLAB, separately for each recording. The analysis scripts in `../matlab/` start from the cleaned `.set` files.

| Step | Setting |
|---|---|
| Software | MATLAB [version], EEGLAB [version]; plugins: ICLabel, Picard, icablinkmetrics |
| Import | BioSemi BDF/BIDS files; 32 scalp channels kept; external (EXG) channels: [state what was done] |
| Filtering | zero-phase FIR band-pass 0.1–249 Hz (`pop_eegfiltnew`); [filter order / transition bandwidth] |
| Reference | Cz |
| ICA | Picard; [number of components; whether a 1 Hz high-passed copy was used for ICA estimation] |
| Component rejection | ICLabel probability of eye or muscle > [threshold], confirmed by inspecting topography, time course and spectrum; ocular components cross-checked with `icablinkmetrics` |
| Inspection | full visual inspection of each recording; no segments rejected, no channels interpolated |
| Line noise | removed later, inside `run_pac_controls.m`, by spectrum interpolation (60 Hz and harmonics) |

## Adding the exact preprocessing commands

EEGLAB records every operation applied to a dataset in `EEG.history`. Exporting this history for each file is the simplest way to document the preprocessing exactly:

```matlab
files = dir(fullfile('data','set','*.set'));
outDir = fullfile('preprocessing','history'); if ~exist(outDir,'dir'), mkdir(outDir); end
for k = 1:numel(files)
    EEG = pop_loadset('filename', files(k).name, 'filepath', files(k).folder, 'loadmode', 'info');
    fid = fopen(fullfile(outDir, strrep(files(k).name, '.set', '_history.m')), 'w');
    fprintf(fid, '%s', EEG.history);
    fclose(fid);
end
```

Commit the resulting `preprocessing/history/*.m` files. If you used a batch script rather than the GUI, add that script here instead.
