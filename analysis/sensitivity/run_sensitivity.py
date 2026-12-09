"""Run one SynMDD-3K sensitivity scenario.

Each scenario changes one documented setting of the generator notebook
(see sensitivity_scenarios.json) and reruns Cells 1 to 30 with the release
seed (42). The scenario's audit metrics and the tables needed for the
summaries are saved to OUT_DIR/<scenario>.pkl.

Usage
    python run_sensitivity.py NOTEBOOK SCENARIO OUT_DIR

Scenarios are independent and can run in parallel, for example:
    python -c "import json; print('\\n'.join(json.load(open('sensitivity_scenarios.json'))))" \
      | xargs -P 2 -I{} python run_sensitivity.py SynMDD-3K_generator.ipynb {} results
Then summarise with analyse_sensitivity.py.
"""
import json
import math
import pickle
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from multi_seed_audit import build_source  # noqa: E402

TABLES_KEPT = {
    "participant_phq9_observed_table",
    "participant_phq9_outcome_observed_table",
    "participant_phq9_outcome_complete_truth_table",
    "participant_phq9_outcome_observed_strict_rule_table",
    "ema_between_person_validity_summary",
    "participant_daily_ema_observed_table",
    "participant_daily_mobility_observed_table",
    "participant_daily_social_behavior_observed_table",
    "participant_daily_social_behavior_complete_table",
    "participant_daily_physiology_complete_truth_table",
}


def run(notebook, label, out_dir):
    replacements = json.load(open(HERE / "sensitivity_scenarios.json"))[label]
    src = build_source(notebook, 42)
    for old, new in replacements:
        n = src.count(old)
        assert n == 1, f"{label}: setting '{old}' found {n} times"
        src = src.replace(old, new)
    ns = {"__name__": "__synmdd_sensitivity__", "display": lambda *a, **k: None}
    start = time.time()
    exec(compile(src, f"sensitivity_{label}", "exec"), ns)
    tables = {k: v for k, v in ns.items() if isinstance(v, pd.DataFrame) and k in TABLES_KEPT}
    metrics = {k: (None if isinstance(v, float) and math.isnan(v) else v)
               for k, v in ns["synmdd_audit_metrics"].items()}
    out = Path(out_dir) / f"{label}.pkl"
    out.parent.mkdir(parents=True, exist_ok=True)
    pickle.dump({"label": label, "metrics": metrics, "tables": tables}, open(out, "wb"))
    print(label, "done in", round(time.time() - start), "s ->", out)


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    run(sys.argv[1], sys.argv[2], sys.argv[3])
