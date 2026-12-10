# Frequency-Specific EEG Markers of Dopaminergic Modulation in Parkinson's Disease

Analysis code for the MSc thesis of **Tanvir Hasib** (Faculty of Computing and Informatics, Multimedia University, Malaysia, 2026).

The thesis reanalyses the UC San Diego resting-state EEG dataset (OpenNeuro [ds002778](https://openneuro.org/datasets/ds002778)): 15 patients with Parkinson's disease (PD) recorded OFF and ON dopaminergic medication, and 16 healthy controls. It asks:

1. Which scalp channels show resting-state spectral differences between patients, controls and medication states? A data-driven, all-channel selection is used, with a leave-one-subject-out stability check.
2. Is delta–beta and beta–gamma phase–amplitude coupling (PAC) altered in PD, and is it modulated by medication?
3. Are the medication effects robust to band power, muscle activity, beta waveform shape, referencing, choice of estimator, reliability and the way comodulograms are summarized?

The answers in brief:
- **Beta–gamma PAC.** Medication reduced it over right sensorimotor cortex (C4).
- **Delta–beta PAC.** No medication effect was found, and it could not be measured reliably in three-minute recordings.
- **Region selection.** Choosing comodulogram regions separately for each patient creates spurious effects (circular analysis), whereas cross-validated selection does not.

---

## Repository structure

```
.
├── README.md
├── LICENSE                        MIT licence
├── CITATION.cff                   citation metadata
├── matlab/
│   ├── run_pac_controls.m         main analysis: spectra, channel selection, PAC,
│   │                              control analyses, statistics, figures
│   ├── test_region_selection.m    whole-map vs circular vs cross-validated
│   │                              comodulogram region selection (real data)
│   ├── simulate_region_selection.m  false-positive rate of each rule
│   │                                (500 simulated null data sets)
│   ├── export_region_values.m     per-recording values for the region-selection
│   │                              boxplot / scatter figure
│   ├── test_max_mi.m              highest-MI (grid maximum) analysis at F4 with
│   │                              surrogate, cross-validation, covariate and
│   │                              reliability checks
│   └── export_figure_data.m       data for the thesis figures (CSV)
├── python/
│   ├── requirements.txt
│   └── figures/
│       ├── fig_pipeline_illustrated.py   Figure 3.1 (analysis pipeline)
│       ├── fig_montage.py                Figure 3.2 (electrode montage)
│       ├── make_thesis_figures.py        Chapter 1-6 figures from the CSVs
│       ├── fig_region_boxscatter.py      region-selection boxplot / scatter figure
│       └── thesis_figures_latex.tex      LaTeX blocks for the figures
├── data/
│   ├── README.md                  how to obtain and arrange the EEG data
│   ├── clinical.csv               UPDRS-III OFF/ON, LEDD, disease duration
│   └── clinical_sources.csv       how each clinical value was derived
├── preprocessing/
│   └── README.md                  EEGLAB preprocessing steps
└── results/
    └── README.md                  what the scripts write and where it appears in the thesis
```

## Requirements

**MATLAB analysis**
- MATLAB R2019b or later
- [EEGLAB](https://sccn.ucsd.edu/eeglab/) on the MATLAB path (only `pop_loadset` is used by the analysis scripts)
- Statistics and Machine Learning Toolbox (`ranksum`, `signrank`, `fitlme`)
- `run_pac_controls.m` needs no Signal Processing Toolbox: filtering, Welch spectra and the analytic signal are implemented in the script. `test_max_mi.m` reproduces the original highest-MI method and uses EEGLAB's `eegfilt`, `hilbert` and `pwelch`, so it needs the Signal Processing Toolbox.

**Figures**
- Python 3.9 or later with `numpy`, `pandas`, `scipy` and `matplotlib` (`pip install -r python/requirements.txt`)

## Reproducing the analysis

1. **Get the data.** Download ds002778 (version 1.0.5) from OpenNeuro, then preprocess it as described in [`preprocessing/README.md`](preprocessing/README.md). Save the cleaned, continuous recordings as EEGLAB `.set` files in `data/set/`. File names must contain the subject (e.g. `sub-pd3`) and, for patients, the session (`ses-off` / `ses-on`); see [`data/README.md`](data/README.md).

2. **Primary analysis (C4).** Run `matlab/run_pac_controls.m` with the default configuration (`cfg.targetChan = 'C4'`). It writes its results to `results/C4/`. Per-recording features are cached in `features_cache.mat`, so a rerun after an interruption resumes where it stopped.

3. **Secondary analysis (F4).** In the configuration block, set
   ```matlab
   cfg.targetChan = 'F4';
   cfg.priorChans = {'C3','C4'};
   cfg.outDir     = fullfile(repoRoot, 'results', 'F4');
   ```
   and run the script again.

4. **Region-selection analysis.** Run `matlab/test_region_selection.m`. It reads `results/F4/features_cache.mat` and compares the three summary rules on the real data.

5. **Null simulation.** Run `matlab/simulate_region_selection.m` to estimate the false-positive rate of each rule (no data needed).

6. **Highest-MI analysis (F4).** Run `matlab/test_max_mi.m`. It computes the maximum Tort MI over the delta–beta grid for each recording and tests it with time-shift surrogates, cross-validated peak selection, band-power covariates and split-half reliability. Results go to `results/F4/max_mi/`.

7. **Figures 3.1 and 3.2.**
   ```bash
   cd python/figures
   python fig_pipeline_illustrated.py
   python fig_montage.py
   ```

8. **Other thesis figures.** Run `matlab/export_figure_data.m` (writes `results/figure_data/`), then `python python/figures/make_thesis_figures.py`. For the region-selection boxplot / scatter figure, run `matlab/export_region_values.m`, then `python python/figures/fig_region_boxscatter.py`. Figures are written to `figures/thesis/`.

Random seeds are fixed in every script. Bootstrap confidence intervals and cluster permutation p-values can differ in the third decimal place between a first run and a run that reuses the feature cache, because the cache skips the random draws used for the surrogates.

## Method summary

| Step | Implementation |
|---|---|
| Line noise | spectrum interpolation at 60, 120, 180 and 240 Hz (±1 Hz) |
| Spectra | Welch, 2 s Hann windows, 50 % overlap; six bands; simplified aperiodic (1/f) fit |
| Channel selection | Wilcoxon tests at 31 channels × 6 bands × 3 contrasts; leave-one-subject-out stability |
| PAC | frequency-domain analytic signal; mean vector length z-scored against 200 circular time-shift surrogates (≥ 5 s); averaged over the full predefined grid (δ–β: 0.5–4 Hz × 13–30 Hz; β–γ: 13–30 Hz × 70–110 Hz) |
| Statistics | Wilcoxon rank-sum / signed-rank tests, rank-biserial r with bootstrap CIs, Holm correction, cluster-based permutation tests on comodulograms |
| Controls | linear mixed models with band power and an EMG index (T7/T8, 70–110 Hz); beta waveform shape; common average reference; Tort MI and amplitude-normalized MVL; split-half ICC(3,1); leave-one-patient-out and exclusion analyses; nesting test; spectral and sample entropy; clinical correlations |

Full details are given in Chapter 3 of the thesis.

## Data and ethics

The EEG data are not redistributed here. They are openly available from OpenNeuro (ds002778). The original study was approved by the institutional review board of the University of California, San Diego, and all participants gave informed consent. `data/clinical.csv` contains only de-identified values: UPDRS-III scores and medication regimens transcribed from the published clinical table of George et al. (2013), matched to the dataset's participant file by age, sex and disease duration.

## Citation

If you use this code, please cite the thesis (see `CITATION.cff`) and the dataset:

## Licence

Code: MIT (see `LICENSE`). The dataset is subject to its own OpenNeuro licence.
