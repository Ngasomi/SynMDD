"""Summarise the SynMDD-3K sensitivity scenarios.

Reads the scenario files written by run_sensitivity.py and writes two tables:
  sensitivity_results.csv          base case and the 19 one-at-a-time scenarios
                                   (nine parameters at low and high values, and
                                   informative missingness)
  sensitivity_passive_results.csv  base case and the two passive-sensing
                                   scenarios (no call-symptom link; no
                                   medication effect on RMSSD)

Usage
    python analyse_sensitivity.py RESULTS_DIR
"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ALL = list(json.load(open(HERE / "sensitivity_scenarios.json")))
PASSIVE = ["base", "calls_null", "rmssd_nomed"]
MAIN = [s for s in ALL if s not in PASSIVE[1:]]
COMMON = [0, 2, 4, 6, 8, 10, 12]


def mood_vs_phq9(ema, phq):
    dd = ema.set_index(["id", "day"])["mood"].sort_index()
    ids = set(dd.index.get_level_values(0))
    rows = []
    for r in phq.itertuples():
        if r.id not in ids:
            continue
        w = dd.loc[r.id]
        w = w[(w.index > r.day - 14) & (w.index <= r.day)].dropna()
        if len(w) >= 4:
            rows.append((r.id, w.mean(), r.phq9))
    m = pd.DataFrame(rows, columns=["id", "m", "p"])
    m = m[m.groupby("id")["p"].transform("count") >= 2]
    dc = m[["m", "p"]] - m.groupby("id")[["m", "p"]].transform("mean")
    return dc["m"].corr(dc["p"])


def within_r(df, x, y):
    d = df[["id", x, y]].dropna()
    d = d[d.groupby("id")[x].transform("count") >= 14]
    dc = d[[x, y]] - d.groupby("id")[[x, y]].transform("mean")
    return dc[x].corr(dc[y])


def summarise(results_dir, label):
    """Main summary: outcomes, trajectories, PHQ-9 variability, EMA and passive links."""
    D = pickle.load(open(Path(results_dir) / f"{label}.pkl", "rb"))
    m, T = D["metrics"], D["tables"]
    out = {"scenario": label}
    for k in ["response", "remission", "reliable_deterioration",
              "reliable_deterioration_without_care", "mean_reduction",
              "week12_sd", "endpoint_observed", "study_dropout",
              "unstable_share_with_error"]:
        out[k] = m.get(k)
    obs = T["participant_phq9_outcome_observed_table"]["trajectory_group"].value_counts(normalize=True)
    com = T["participant_phq9_outcome_complete_truth_table"]["trajectory_group"].value_counts(normalize=True)
    for g in ["early_response", "delayed_response", "partial_response",
              "non_response", "unstable_trajectory"]:
        out[f"complete_{g}"] = com.get(g, 0.0)
    out["observed_indeterminate"] = obs.get("indeterminate", 0.0)
    p = T["participant_phq9_observed_table"]
    p = p[p["phq9_observed"]].rename(columns={"participant_id": "id", "assessment_week": "week",
                                               "phq9_score": "phq9", "study_day": "day"})
    sub = p[p["week"].isin(COMMON[1:])]
    cnt = sub.groupby("id")["phq9"].count()
    out["within_person_sd_w2_12"] = sub[sub["id"].isin(cnt[cnt >= 3].index)].groupby("id")["phq9"].std().mean()
    wide = p.pivot(index="id", columns="week", values="phq9")
    out["change_sd_0_12"] = (wide[12] - wide[0]).dropna().std()
    ev = T["ema_between_person_validity_summary"]
    out["ema_between_person_r"] = float(ev["value"].iloc[0])
    e = T["participant_daily_ema_observed_table"]
    e = e[e["ema_observed"]].copy()
    e["id"], e["day"] = e["participant_id"], e["study_day"]
    e["mood"] = e["ema_depressed_mood"] + e["ema_loss_of_interest"]
    out["ema_phq9_within_r"] = mood_vs_phq9(e, p[p["day"] > 0])
    mob = T["participant_daily_mobility_observed_table"]
    soc = T["participant_daily_social_behavior_observed_table"].copy()
    soc["calls"] = soc["incoming_call_count"] + soc["outgoing_call_count"]
    j = (e.merge(mob[mob["mobility_observed"]], on=["participant_id", "study_day"])
          .merge(soc[["participant_id", "study_day", "calls"]], on=["participant_id", "study_day"], how="left"))
    out["mood_time_away_within_r"] = within_r(j, "mood", "time_away_from_home_min")
    out["mood_calls_within_r"] = within_r(j, "mood", "calls")
    if label == "base":
        s = T["participant_phq9_outcome_observed_strict_rule_table"]["trajectory_group"].value_counts(normalize=True)
        out["strict_rule_observed_indeterminate"] = s.get("indeterminate", 0.0)
        o = T["participant_phq9_outcome_observed_table"]
        for t in (5, 6, 7):
            col = f"instability_{t}_points_observed"
            if col in o:
                out[f"instability_{t}_observed_share"] = o[col].astype(bool).mean()
    return out




def summarise_passive(results_dir, label):
    """Passive-sensing summary: call and RMSSD links with the hidden symptom and mood."""
    D = pickle.load(open(Path(results_dir) / f"{label}.pkl", "rb")); T = D["tables"]; m = D["metrics"]
    out={"scenario":label,"response":m["response"],"remission":m["remission"]}
    soc=T["participant_daily_social_behavior_complete_table"].copy(); soc["calls"]=soc.incoming_call_count+soc.outgoing_call_count
    phy=T["participant_daily_physiology_complete_truth_table"]
    j=soc.merge(phy[["participant_id","study_day","latent_symptom_burden","heart_rate_variability_rmssd_ms","medication_component_prescribed"]],on=["participant_id","study_day"]).rename(columns={"participant_id":"id"})
    out["calls_hidden_within_r"]=within_r(j,"calls","latent_symptom_burden")
    e=T["participant_daily_ema_observed_table"]; e=e[e.ema_observed].copy(); e["mood"]=e.ema_depressed_mood+e.ema_loss_of_interest
    so=T["participant_daily_social_behavior_observed_table"]; so=so[so.social_behavior_observed].copy(); so["calls"]=so.incoming_call_count+so.outgoing_call_count
    k=e.merge(so[["participant_id","study_day","calls"]],on=["participant_id","study_day"]).rename(columns={"participant_id":"id"})
    out["calls_mood_within_r"]=within_r(k,"mood","calls")
    out["rmssd_mean"]=phy.heart_rate_variability_rmssd_ms.mean()
    med=phy.medication_component_prescribed.astype(bool)
    out["rmssd_med"]=phy.loc[med,"heart_rate_variability_rmssd_ms"].mean(); out["rmssd_nomed"]=phy.loc[~med,"heart_rate_variability_rmssd_ms"].mean()
    out["rmssd_hidden_within_r"]=within_r(j,"heart_rate_variability_rmssd_ms","latent_symptom_burden")
    return out


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    rd = sys.argv[1]
    main = pd.DataFrame([summarise(rd, s) for s in MAIN])
    main.to_csv("sensitivity_results.csv", index=False)
    passive = pd.DataFrame([summarise_passive(rd, s) for s in PASSIVE])
    passive.to_csv("sensitivity_passive_results.csv", index=False)
    print(main.T.to_string())
    print(passive.T.to_string())
