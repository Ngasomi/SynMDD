"""brighten_comparison.py

External comparison of SynMDD-3K with the Brighten study (Pratap et al.,
2018). Brighten data are available to registered Synapse users under the
Brighten data-use conditions and are not redistributed here.

The script prints and saves aggregate numbers only (counts, means, SDs and
correlations). No participant rows are written, and any result based on
fewer than 10 people is suppressed.

What it does
  Part 1  PHQ-9 course: baseline, weeks 2-12, completion, change and
          within-person variability. Brighten is restricted to baseline
          PHQ-9 >= 10, the SynMDD eligibility rule.
  Part 2  Daily mood: completion, and the link between the 14-day mean of
          daily mood and the PHQ-9, between and within people. SynMDD mood
          is also rescaled to the PHQ-2 range (0-6) as a check.
  Part 3  Passive sensing: within-person correlation between daily mood
          and mobility and communication features.

Both datasets pass through the same functions.

Usage
  1. Download the four Brighten tables listed below from Synapse.
  2. Set the file paths below, or pass them on the command line:
     python brighten_comparison.py BASELINE_PHQ9 FOLLOWUP_PHQ9 DAILY_PHQ2 PASSIVE SYNMDD_ANALYSIS_DIR
  3. Results are written to brighten_comparison_results.txt.

Requirements: Python 3 with pandas, numpy and scipy.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

# =====================================================================
# File paths
# =====================================================================

# Brighten tables downloaded from Synapse
BRIGHTEN_BASELINE_PHQ9 = "brighten_baseline_phq9.csv"   # one row per person: phq9_1..9, study, baselinePHQ9date
BRIGHTEN_FOLLOWUP_PHQ9 = "brighten_phq9.csv"            # week, sum_phq9, phq9Date, phq9_1..9
BRIGHTEN_DAILY_PHQ2 = "brighten_phq2.csv"               # dt_yesterday, phq2_sum
BRIGHTEN_PASSIVE = "brighten_passive_features.csv"      # dt_passive, mobility, call_count, ...

# SynMDD-3K base-case release, "analysis" folder
SYNMDD_DIR = "SynMDD-3K_base_case/analysis"

if len(sys.argv) == 6:
    (BRIGHTEN_BASELINE_PHQ9, BRIGHTEN_FOLLOWUP_PHQ9, BRIGHTEN_DAILY_PHQ2,
     BRIGHTEN_PASSIVE, SYNMDD_DIR) = sys.argv[1:6]

OUTPUT_FILE = "brighten_comparison_results.txt"

# =====================================================================
# Fixed settings (match SynMDD-3K; do not change)
# =====================================================================

ELIGIBLE_MIN = 10
COMMON_WEEKS = [0, 2, 4, 6, 8, 10, 12]
MIN_CELL = 10
MIN_DAYS = 14
ITEMS = [f"phq9_{i}" for i in range(1, 10)]

LOG = []


def out(*args):
    text = " ".join(str(a) for a in args)
    print(text)
    LOG.append(text)


# ---------------------------------------------------------------------
# Part 1: PHQ-9 course
# ---------------------------------------------------------------------

def phq9_course(df, label):
    """df columns: id, week, phq9. Week 0 = baseline."""
    df = df.dropna(subset=["phq9"])
    df = df[df["phq9"].between(0, 27)].drop_duplicates(["id", "week"])
    base = df[df["week"] == 0]
    ids = set(base.loc[base["phq9"] >= ELIGIBLE_MIN, "id"])
    df = df[df["id"].isin(ids)]
    n = len(ids)
    out(f"\n--- {label}: {base['id'].nunique()} with baseline, {n} with baseline >= {ELIGIBLE_MIN} ---")
    if n < MIN_CELL:
        out("suppressed (n < 10)")
        return
    b = df[df["week"] == 0]["phq9"]
    out(f"Baseline: mean {b.mean():.2f}, SD {b.std():.2f}, median {b.median():.0f} "
        f"(IQR {b.quantile(.25):.0f} to {b.quantile(.75):.0f}); "
        f"10-14 {100*b.between(10,14).mean():.1f}%, 15-19 {100*b.between(15,19).mean():.1f}%, "
        f"20-27 {100*b.between(20,27).mean():.1f}%")
    out("Week | n | % completed | mean | SD")
    for w in COMMON_WEEKS:
        s = df[df["week"] == w]["phq9"]
        if len(s) >= MIN_CELL:
            out(f"{w:>4} | {len(s)} | {100*len(s)/n:.1f} | {s.mean():.2f} | {s.std():.2f}")
        else:
            out(f"{w:>4} | {len(s)} | {100*len(s)/n:.1f} | suppressed")
    wide = df.pivot(index="id", columns="week", values="phq9")
    out("Change from -> to | n | mean | SD | mean absolute")
    for a, c in list(zip(COMMON_WEEKS[:-1], COMMON_WEEKS[1:])) + [(0, 12)]:
        if a in wide and c in wide:
            d = (wide[c] - wide[a]).dropna()
            if len(d) >= MIN_CELL:
                out(f"{a:>2} -> {c:>2} | {len(d)} | {d.mean():.2f} | {d.std():.2f} | {d.abs().mean():.2f}")
    sub = df[df["week"].isin(COMMON_WEEKS[1:])]
    cnt = sub.groupby("id")["phq9"].count()
    sds = sub[sub["id"].isin(cnt[cnt >= 3].index)].groupby("id")["phq9"].std()
    if len(sds) >= MIN_CELL:
        out(f"Within-person SD, weeks 2-12 (people with >= 3 scores, n = {len(sds)}): "
            f"mean {sds.mean():.2f}, median {sds.median():.2f}")


# ---------------------------------------------------------------------
# Parts 2 and 3: daily mood
# ---------------------------------------------------------------------

def mood_vs_phq9(daily, phq, mood, label):
    """Correlation between 14-day mean daily mood and the PHQ-9."""
    dd = daily.set_index(["id", "day"])[mood].sort_index()
    rows = []
    for r in phq.itertuples():
        if r.id not in dd.index.get_level_values(0):
            continue
        w = dd.loc[r.id]
        w = w[(w.index > r.day - 14) & (w.index <= r.day)].dropna()
        if len(w) >= 4:
            rows.append((r.id, w.mean(), r.phq9))
    m = pd.DataFrame(rows, columns=["id", "mood14", "phq9"])
    m = m[m.groupby("id")["phq9"].transform("count") >= 2]
    if m["id"].nunique() < MIN_CELL:
        out(f"{label}: suppressed")
        return
    dc = m[["mood14", "phq9"]] - m.groupby("id")[["mood14", "phq9"]].transform("mean")
    between = m.groupby("id")[["mood14", "phq9"]].mean().corr().iloc[0, 1]
    out(f"{label}: people {m['id'].nunique()}, pairs {len(m)}, "
        f"between-person r {between:.3f}, within-person r {dc['mood14'].corr(dc['phq9']):.3f}")


def within_r(df, x, y, label):
    """Within-person correlation between daily mood and a passive feature."""
    d = df[["id", x, y]].dropna()
    d = d[d.groupby("id")[x].transform("count") >= MIN_DAYS]
    if d["id"].nunique() < MIN_CELL:
        out(f"{label}: suppressed")
        return
    dc = d[[x, y]] - d.groupby("id")[[x, y]].transform("mean")
    indiv, sig = [], 0
    for _, g in d.groupby("id"):
        if g[x].std() > 0 and g[y].std() > 0:
            r, p = stats.pearsonr(g[x], g[y])
            indiv.append(r)
            sig += p < 0.05
    out(f"{label}: people {len(indiv)}, days {len(d)}, pooled within-person r "
        f"{dc[x].corr(dc[y]):.3f}, median individual r {np.median(indiv):.3f}, "
        f"individuals with p < 0.05: {100*sig/len(indiv):.1f}%")


def completion(daily, label):
    per = daily[daily["day"].between(0, 83)].groupby("id")["day"].nunique()
    out(f"{label}: people {len(per)}, median days rated {per.median():.0f} of 84, "
        f"mean {100*per.mean()/84:.1f}% of days")


# ---------------------------------------------------------------------
# Brighten
# ---------------------------------------------------------------------

def run_brighten():
    out("\n================ BRIGHTEN ================")
    base = pd.read_csv(BRIGHTEN_BASELINE_PHQ9)
    base["phq9"] = base[ITEMS].sum(axis=1, min_count=9)
    base["id"], base["week"] = base["participant_id"], 0
    bdate = pd.to_datetime(base.set_index("id")["baselinePHQ9date"])
    elig = set(base.loc[base["phq9"] >= ELIGIBLE_MIN, "id"])

    fu = pd.read_csv(BRIGHTEN_FOLLOWUP_PHQ9)
    mismatch = (fu["sum_phq9"] - fu[ITEMS].sum(axis=1, min_count=9)).abs() > 0
    out(f"Note: sum_phq9 differs from the item sum in {100*mismatch.mean():.1f}% of follow-up rows; "
        "item sums are used.")
    fu["phq9"] = fu[ITEMS].sum(axis=1, min_count=9)
    fu["id"] = fu["participant_id"]
    no_base = ~fu["id"].isin(base["id"])
    out(f"Note: {fu.loc[no_base, 'id'].nunique()} participants have follow-up but no baseline; excluded.")
    fu = fu[~no_base]

    out("\nPART 1: PHQ-9 course")
    allp = pd.concat([base[["id", "week", "phq9"]], fu[["id", "week", "phq9"]]])
    study = base.set_index("id")["study"]
    phq9_course(allp, "Brighten pooled")
    for s in sorted(study.unique()):
        phq9_course(allp[allp["id"].map(study) == s], s)

    out("\nPART 2: daily mood (PHQ-2, 0-6)")
    p2 = pd.read_csv(BRIGHTEN_DAILY_PHQ2)
    p2 = p2[p2["participant_id"].isin(elig)].dropna(subset=["phq2_sum"]).copy()
    p2["id"] = p2["participant_id"]
    p2["date"] = pd.to_datetime(p2["dt_yesterday"])
    p2 = p2.drop_duplicates(["id", "date"])
    p2["day"] = (p2["date"] - p2["id"].map(bdate)).dt.days
    completion(p2, "Daily PHQ-2 completion")
    fu2 = fu[fu["id"].isin(elig)].copy()
    fu2["day"] = (pd.to_datetime(fu2["phq9Date"]) - fu2["id"].map(bdate)).dt.days
    mood_vs_phq9(p2, fu2, "phq2_sum", "14-day mean PHQ-2 vs PHQ-9")

    out("\nPART 3: passive sensing vs daily mood")
    pas = pd.read_csv(BRIGHTEN_PASSIVE, low_memory=False)
    pas["date"] = pd.to_datetime(pas["dt_passive"])
    pas = pas.drop_duplicates(["participant_id", "date"])
    j = p2.merge(pas, left_on=["id", "date"], right_on=["participant_id", "date"])
    for f in ["mobility", "mobility_radius", "call_count", "sms_count",
              "aggregate_communication"]:
        within_r(j, "phq2_sum", f, f"PHQ-2 vs {f}")


# ---------------------------------------------------------------------
# SynMDD-3K
# ---------------------------------------------------------------------

def run_synmdd():
    out("\n================ SynMDD-3K ================")
    d = Path(SYNMDD_DIR)
    p = pd.read_csv(d / "phq9_assessments.csv")
    p = p[p["phq9_observed"]].copy()
    p["id"], p["week"], p["phq9"], p["day"] = (p["participant_id"], p["assessment_week"],
                                               p["phq9_score"], p["study_day"])
    out("\nPART 1: PHQ-9 course")
    phq9_course(p, "SynMDD-3K")

    out("\nPART 2: daily mood (EMA depressed mood + loss of interest)")
    ema = pd.read_csv(d / "ema_daily.csv.gz")
    ema = ema[ema["ema_observed"]].copy()
    ema["id"], ema["day"] = ema["participant_id"], ema["study_day"]
    ema["mood"] = ema["ema_depressed_mood"] + ema["ema_loss_of_interest"]
    sq = lambda x: np.clip(np.floor(x / 2.75), 0, 3)
    ema["mood_0_6"] = sq(ema["ema_depressed_mood"]) + sq(ema["ema_loss_of_interest"])
    completion(ema, "Daily EMA completion")
    pf = p[p["day"] > 0]
    mood_vs_phq9(ema, pf, "mood", "14-day mean EMA mood vs PHQ-9")
    mood_vs_phq9(ema, pf, "mood_0_6", "Check, EMA mood on the PHQ-2 scale (0-6)")

    out("\nPART 3: passive sensing vs daily mood")
    mob = pd.read_csv(d / "mobility_daily.csv.gz")
    soc = pd.read_csv(d / "social_behavior_daily.csv.gz")
    soc["call_count"] = soc["incoming_call_count"] + soc["outgoing_call_count"]
    j = (ema.merge(mob, on=["participant_id", "study_day"])
            .merge(soc, on=["participant_id", "study_day"]))
    for f in ["time_away_from_home_min", "normalized_location_entropy", "call_count"]:
        within_r(j, "mood", f, f"EMA mood vs {f}")


if __name__ == "__main__":
    run_brighten()
    run_synmdd()
    Path(OUTPUT_FILE).write_text("\n".join(LOG), encoding="utf-8")
    print(f"\nSaved: {Path(OUTPUT_FILE).resolve()}")
