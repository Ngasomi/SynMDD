"""Example use of SynMDD-3K: predicting week-12 response from the first four weeks.

Usage
    python responder_prediction.py RELEASE_DIR [OUT_CSV]

RELEASE_DIR is the SynMDD-3K base-case folder that contains analysis/ and
benchmark_truth/. Results are written to OUT_CSV (default:
responder_prediction_results.csv next to RELEASE_DIR).

Features use only information available by the week-4 review (study days 0 to 27,
plus the PHQ-9 at weeks 0, 2 and 4). Missing values stay missing; the models handle
them with missingness indicators (logistic regression) or natively (gradient boosting).

Targets:
  complete : complete-data response label (benchmark_truth), all 3000 participants
  observed : response derived from observed PHQ-9 only (participants with week-12 score)

Experiments:
  E1  5-fold CV on the complete label, three feature sets x two models.
  E2  Label-missingness check: train on participants with an observed label only,
      test on all held-out participants against the complete label, compared with
      training on the complete label (same folds).
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
A, T = ROOT / "analysis", ROOT / "benchmark_truth"
EARLY = 28  # days 0..27

p = pd.read_csv(A / "participants.csv")
truth = pd.read_csv(T / "outcome_labels_complete.csv")
phq = pd.read_csv(A / "phq9_assessments.csv")

df = p[["participant_id", "baseline_phq9_score", "initial_treatment_type", "response_group"]].merge(
    truth[["participant_id", "complete_response_group"]], on="participant_id")
df["y_complete"] = (df.complete_response_group == "responder").astype(int)
df["y_observed"] = np.where(df.response_group == "not_observed", np.nan,
                            (df.response_group == "responder").astype(float))

# Clinical features
w = phq[phq.assessment_week.isin([2, 4])].pivot(index="participant_id", columns="assessment_week", values="phq9_score")
w.columns = [f"phq9_w{c}" for c in w.columns]
df = df.merge(w, left_on="participant_id", right_index=True, how="left")
for c in ["phq9_w2", "phq9_w4"]:
    df[c.replace("phq9", "red")] = (df.baseline_phq9_score - df[c]) / df.baseline_phq9_score
for t in ["medication", "psychotherapy", "combined_medication_psychotherapy"]:
    df[f"tx_{t[:4]}"] = (df.initial_treatment_type == t).astype(int)

ex = pd.read_csv(A / "treatment_execution_daily.csv.gz",
                 usecols=["participant_id", "study_day", "medication_dose_scheduled",
                          "medication_correct_dose_taken", "psychotherapy_permanently_discontinued",
                          "treatment_execution_record_observed"])
ex = ex[(ex.study_day < EARLY) & ex.treatment_execution_record_observed]
med = ex[ex.medication_dose_scheduled == True].groupby("participant_id").medication_correct_dose_taken.mean()
df["med_adherence_d0_27"] = df.participant_id.map(med)


def early_summary(fname, cols, flag, prefix):
    d = pd.read_csv(A / fname, usecols=["participant_id", "study_day", flag] + cols)
    d = d[(d.study_day < EARLY) & d[flag]]
    out = d.groupby("participant_id")[cols].mean().add_prefix(f"{prefix}mean_")
    wk1 = d[d.study_day < 7].groupby("participant_id")[cols].mean()
    wk4 = d[d.study_day >= 21].groupby("participant_id")[cols].mean()
    out = out.join((wk4 - wk1).add_prefix(f"{prefix}chg_"), how="left")
    return out


ema_cols = ["ema_depressed_mood", "ema_loss_of_interest", "ema_low_energy", "ema_perceived_stress"]
ema = early_summary("ema_daily.csv.gz", ema_cols, "ema_observed", "")
pas = [early_summary("sleep_daily.csv.gz", ["total_sleep_min", "sleep_efficiency", "WASO_min"], "sleep_observed", ""),
       early_summary("activity_daily.csv.gz", ["daily_step_count", "sedentary_min"], "activity_observed", ""),
       early_summary("mobility_daily.csv.gz", ["time_at_home_min", "normalized_location_entropy"], "mobility_observed", ""),
       early_summary("social_behavior_daily.csv.gz", ["incoming_call_count", "outgoing_call_count"], "social_behavior_observed", ""),
       early_summary("physiology_daily.csv.gz", ["resting_heart_rate_bpm", "heart_rate_variability_rmssd_ms"], "physiology_observed", "")]
df = df.merge(ema, left_on="participant_id", right_index=True, how="left")
for x in pas:
    df = df.merge(x, left_on="participant_id", right_index=True, how="left")

CLIN = ["baseline_phq9_score", "phq9_w2", "phq9_w4", "red_w2", "red_w4", "tx_medi", "tx_psyc", "tx_comb", "med_adherence_d0_27"]
EMA = list(ema.columns)
PAS = [c for x in pas for c in x.columns]
SETS = {"Clinical (PHQ-9, treatment, adherence)": CLIN,
        "Clinical + EMA": CLIN + EMA,
        "Clinical + passive": CLIN + PAS,
        "Clinical + EMA + passive": CLIN + EMA + PAS,
        "EMA + passive only (no PHQ-9 after baseline)": ["baseline_phq9_score", "tx_medi", "tx_psyc", "tx_comb"] + EMA + PAS}


def models():
    return {
        "Logistic regression": make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                                             LogisticRegression(max_iter=2000, C=1.0)),
        "Gradient boosting": HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_depth=3, random_state=0),
    }


skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
folds = list(skf.split(df, df.y_complete))
rows = []
for sname, cols in SETS.items():
    X = df[cols].to_numpy(float)
    for mname in models():
        auc, ap, br = [], [], []
        for tr, te in folds:
            m = models()[mname].fit(X[tr], df.y_complete.values[tr])
            pr = m.predict_proba(X[te])[:, 1]
            yt = df.y_complete.values[te]
            auc.append(roc_auc_score(yt, pr)); ap.append(average_precision_score(yt, pr)); br.append(brier_score_loss(yt, pr))
        rows.append(dict(experiment="E1", features=sname, model=mname, n_features=len(cols),
                         auroc=np.mean(auc), auroc_sd=np.std(auc, ddof=1), auprc=np.mean(ap), brier=np.mean(br)))

# E2: observed-label training vs complete-label training, evaluated on complete labels
X = df[SETS["Clinical + EMA + passive"]].to_numpy(float)
for mname in models():
    for lab in ["complete", "observed"]:
        auc, n_tr = [], []
        for tr, te in folds:
            if lab == "observed":
                tr = tr[~np.isnan(df.y_observed.values[tr])]
                y = df.y_observed.values[tr].astype(int)
            else:
                y = df.y_complete.values[tr]
            m = models()[mname].fit(X[tr], y)
            auc.append(roc_auc_score(df.y_complete.values[te], m.predict_proba(X[te])[:, 1])); n_tr.append(len(tr))
        rows.append(dict(experiment="E2", features="Clinical + EMA + passive", model=mname, train_labels=lab,
                         mean_train_n=np.mean(n_tr), auroc=np.mean(auc), auroc_sd=np.std(auc, ddof=1)))

res = pd.DataFrame(rows)
out = ROOT.parent / "responder_prediction_results.csv" if len(sys.argv) < 3 else Path(sys.argv[2])
res.to_csv(out, index=False)
pd.set_option("display.width", 200)
print(f"n = {len(df)}; complete response prevalence = {df.y_complete.mean():.3f}; "
      f"observed labels = {df.y_observed.notna().sum()} (response {np.nanmean(df.y_observed):.3f})")
print(res.round(3).to_string(index=False))
