# SynMDD-3K

Version: 1.0.0  
Participants: 3000  
Follow-up: 12 weeks  
Synthetic observations: yes  
Real patient records: no

SynMDD-3K is a literature- and guideline-informed rule-based longitudinal
synthetic dataset for methodological research involving confirmed MDD
treatment monitoring. Qualitative expert consultation (open-ended
questionnaires completed by psychiatrists and psychologists) informed the
choice of mechanisms and review rules; no parameter value was obtained by
formal quantitative elicitation. Every generated participant is retained; no
outcome-based class balancing, duplication or oversampling was applied.

The realised outcome distribution is generated under documented assumptions and
does not estimate clinical prevalence. The dataset has not been clinically
validated and must not be used for individual diagnosis, treatment decisions,
causal claims or calibrated clinical risk prediction.

The `analysis` directory contains observable synthetic tables. The
`documentation` directory contains schemas, assumptions, calibration summaries
and diagnostic figures. Blank CSV fields mean missing or inapplicable values,
not zero. Hidden generator variables (traits, sensitivities, the daily latent
symptom) are not included.

The `benchmark_truth` directory contains complete-data outcome labels for
all participants: what each outcome would have been without missingness. The
column `hidden_course_unstable` states whether the error-free hidden symptom
course meets the instability rule, so that genuine instability can be
separated from instability created by PHQ-9 measurement error. Use these
labels only to evaluate methods, for example how well a model recovers
outcomes that are missing in the observed data. Never use them as model
inputs.

Observation scenario: `informative_symptom_dependent`. The base case has
no direct symptom effect on missingness; the companion release
`informative_symptom_dependent` lets availability fall and dropout rise with
the hidden symptom state. Evaluate missing-data methods on both.

Treatment effects are proportional to each participant's baseline PHQ-9.
Six parameters were calibrated on separate seeds and frozen: targets were
the 12-week response (31%) and remission (13%) proportions of routine
psychiatric care (Katzelnick et al., 2011, Table 2; with-review outcomes)
and the combined-versus-monotherapy response (1.26) and remission (1.225)
RRs of Cuijpers et al. (2020; trial-comparable outcomes). External checks,
never calibrated: the Lewis et al. (2022) mean reduction (4.71) and endpoint
SD (5.9), the psychotherapy-versus-medication RR, the SMDs, and the
Katzelnick between-practice ranges (response 8-55%, remission 0-32%). A
conservative companion parameter set anchored to the Lewis mean reduction is
documented in Cell 15. Treatment comparisons must be adjusted for the
allocation stratum (`treatment_assignment_stratum`), because allocation is
severity-guided; crude comparisons are confounded by indication.

Clinical-course mechanisms, each with its source in the notebook: sustained
deterioration episodes calibrated to reliable-deterioration rates of about 5%
in treated and 12-13% in control groups (Cuijpers et al., 2021); medication
adherence calibrated to 58% of patients adherent at the 80% threshold
(Halkjaer-Lassen et al., 2025); adherence support after a medication
execution concern (odds ratio 1.62 at 3 months; Gonzalez de Leon et al.,
2022); lower RMSSD on medication days at the SSRI level (Kemp et al., 2014);
individual enrolment dates across a 52-week window.

EMA ratings include person-level response styles (one shared and one
per-item offset per participant), so the between-person correlation of mean
EMA with the hidden symptom is about 0.80 rather than near 1 (design choice,
with Bauer et al., 2018, as plausibility context). Delayed response uses the
relaxed rule; the strict rule is reported in
`trajectory_rule_sensitivity_summary`. The `master_provenance_register` lists
52 key parameters with their category (M mathematically derived, L
literature, C calibrated, E expert-informed, D design choice) and source.

Known limitations: "adjust" and "refer" review actions have no numeric
effect, and augmentation adds only a partial effect before week 12 (see
`review_effect_summary`); the deterioration episode has an operational shape
(only its rates are literature-based); medication does not affect heart rate
because the direction differs by drug class and class is not modelled; sleep
timing has no symptom-linked phase shift because the available evidence is
cross-sectional (Yin et al., 2023); outcome-rate anchors come from mixed
depressive-disorder samples, not pure MDD samples; the dataset has not been
compared with individual-level data from a pure MDD cohort.

Use `file_manifest.csv` to identify authoritative files and verify SHA-256
checksums.

Licence: CC BY 4.0 (data and documentation). Authors: Elsie Kaaya, Jorge Marx
Gomez, Antje Wulff (Carl von Ossietzky Universitat Oldenburg). Cite the
SynMDD article and the Zenodo record of this release.
