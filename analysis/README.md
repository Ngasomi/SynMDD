# SynMDD analysis code

Scripts used for the evaluation reported in the SynMDD article. Each script
explains its usage at the top of the file. Packages and versions are listed in
`requirements.txt` of the record.

| Script | Purpose | Results |
|---|---|---|
| `calibrate_treatment_effects.py` | Joint calibration of the six treatment and deterioration parameters to the six published targets on seeds 9001 to 9006. `check` evaluates the frozen values; `fit` calibrates from any starting point. | `results/calibration/` |
| `multi_seed_audit.py` | Reruns the generator (Cells 1 to 30) with seeds 42 and 101 to 119, then embeds per-seed metrics and their Monte Carlo standard errors in Cell 30. | `results/multi_seed_audit/` |
| `sensitivity/run_sensitivity.py` | Runs one scenario from `sensitivity_scenarios.json` with the release seed. | |
| `sensitivity/analyse_sensitivity.py` | Summarises all scenarios. | `results/sensitivity_results.csv`, `results/sensitivity_passive_results.csv` |
| `brighten_comparison.py` | Aggregate comparison with the Brighten study (data from Synapse, not included). | `results/brighten_comparison_results.txt` |
| `responder_prediction.py` | Example task: week-12 response from the first four weeks; observed versus complete training labels. | `results/responder_prediction_results.csv` |
| `figures/` | Figures 2 and 3 of the article. | PNG files |

Scenario names in the sensitivity results: `halflife` (symptom persistence),
`fluct_sd` (daily variability), `volatility` (between-person volatility),
`event_impact` and `event_duration` (life events), `resp_delay` (timing of
response), `pacing` (treatment time course), `phq9_error` (PHQ-9 measurement
error), `ema_offsets` (EMA person-level response styles),
`missing_informative` (symptom-dependent missingness), `calls_null` (no
call-symptom link) and `rmssd_nomed` (no medication effect on RMSSD).
