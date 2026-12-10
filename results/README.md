# Results

`run_pac_controls.m` writes its output to `results/C4/` (primary analysis) and `results/F4/` (secondary analysis). The feature cache (`features_cache.mat`) is large and is ignored by git. The CSV and text outputs are small, and committing them lets readers check every number in the thesis without rerunning the analysis.

| Output | Thesis |
|---|---|
| `results_summary.txt` | all numbers reported in Chapter 4 |
| `file_inventory.csv`, `recording_level_features.csv` | Section 4.1; Appendix C |
| `channel_selection_counts.csv` | Table 4.1 |
| `group_comparisons_all_metrics.csv` | Tables 4.2, 4.3, 4.4 and 4.6 |
| `mixed_models.csv` | Table 4.5 |
| `clinical_correlations.csv` | Table 4.8 |
| `figures/paired_summary.png` | Figure 4.3 |
| `figures/comodulogram_betagamma.png`, `figures/comodulogram_deltabeta.png` | Figures 4.4 and 4.5 |
| output of `test_region_selection.m` and `simulate_region_selection.m` (console) | Table 4.7 |

To keep the console output of the two region-selection scripts, run them with `diary`:

```matlab
diary(fullfile('results','region_selection.txt')); test_region_selection; diary off
diary(fullfile('results','region_simulation.txt')); simulate_region_selection; diary off
```
