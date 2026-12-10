# Data

## EEG recordings (not included)

The EEG data come from the **UC San Diego resting-state EEG dataset from patients with Parkinson's disease**, OpenNeuro **ds002778, version 1.0.5**. You can download it from <https://openneuro.org/datasets/ds002778>, or from the command line:

```bash
# Option 1: openneuro-py
pip install openneuro-py
openneuro-py download --dataset ds002778

# Option 2: DataLad
datalad install https://github.com/OpenNeuroDatasets/ds002778.git
cd ds002778 && datalad get .
```

The recordings are 32-channel BioSemi ActiveTwo data sampled at 512 Hz, with about three minutes of eyes-open rest per recording. There are 15 patients (each recorded OFF and ON medication) and 16 healthy controls, so 46 recordings in total.

After preprocessing (see `../preprocessing/README.md`), save one continuous EEGLAB `.set` file per recording in `data/set/`. This folder is ignored by git. The analysis script works out group, subject and session from each file name:

| Recording | Example file name |
|---|---|
| Healthy control | `sub-hc1_ses-hc_task-rest_eeg.set` |
| Patient OFF | `sub-pd3_ses-off_task-rest_eeg.set` |
| Patient ON | `sub-pd3_ses-on_task-rest_eeg.set` |

If your file names differ, create a CSV with columns `file,group,subject,session` and set `cfg.fileMapCsv` in `run_pac_controls.m`.

Two ON recordings (pd6 and pd16) were released in preprocessed rather than raw form; see the dataset's `participants.tsv`. The thesis reports all primary results with and without these two patients.

## Clinical data

| File | Content |
|---|---|
| `clinical.csv` | Input for `run_pac_controls.m`: `subject, updrs_off, updrs_on, ledd, duration` |
| `clinical_sources.csv` | For each patient: the matching row of the published clinical table, age, sex, disease duration, UPDRS-III scores, LEDD and how the LEDD was calculated |

UPDRS-III scores and medication regimens come from Table 1 of George et al. (2013), *NeuroImage: Clinical* 3, 261–270. That table lists 16 patients. The 15 patients in the released dataset were matched to it uniquely on age, sex and disease duration from the dataset's `participants.tsv`; one patient in the published table is not in the dataset.

LEDD was calculated with the conversion factors of Tomlinson et al. (2010). Where a regimen was given as a range, the midpoint was used.

For pd12, the published regimen lists ropinirole 8 mg four times daily, i.e. 32 mg/day. This exceeds the maximum recommended dose of 24 mg/day, but it was kept as published. If the intended dose was 8 mg/day, the LEDD would be 760 rather than 1240 mg/day. pd12 would still rank second in the cohort, so the rank-based correlations are unaffected.
