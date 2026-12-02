# Archived results from the pre-rerun cached experiment

This folder preserves the 85-day saved trajectories and figures that `ewms_comparison.py` was reading before its simulation block was enabled. Each case has its original `mg_data.pkl`, `crop_data.pkl`, and `soil_data.pkl` under `trajectories/`; `reported_metrics.csv`, `.json`, and `.txt` record the metrics produced by the existing formula. `plots/existing_ewms_comparison_outputs/` contains the plots the script had already written, while `plots/` also contains trajectory plots generated from the archived pickle data.

The cached files are dated 2026-10-29 and contain 85 samples/days per case. The current script had `run = False`, so they were not fresh runs. The active script's seed is 42, but the cached files contain no seed metadata, so their seed provenance cannot be confirmed.

Important model limitations: the aquifer model records drawdown but does not model a finite aquifer storage capacity. The current `Energy Purchased` calculation is the signed sum of negative energy residuals (`mg_obs[:, 5]`); that residual is not a grid-purchase measurement, because the simulator has no grid-import variable. See `metadata.json` for the diagnostic interpretation.
