"""Joint calibration of the six SynMDD-3K treatment and deterioration parameters.

Six parameters are fitted jointly to six published targets. Every evaluation
runs the generator notebook's own code (Cells 1 to 19) on six calibration seeds
(9001 to 9006, never the release seed 42) and averages the results.

Parameters (notebook cell)                                  Frozen value
  CALIBRATED_MONOTHERAPY_PROPORTIONAL_EFFECT (15)                 0.4078
  CALIBRATED_COMBINED_TO_MONOTHERAPY_EFFECT_RATIO (15)            1.1475
  CALIBRATED_TREATMENT_SENSITIVITY_LOG_SD (16)                    0.6360
  CALIBRATED_TREATMENT_SENSITIVITY_COMPONENT_CORRELATION (16)     0.4479
  CALIBRATED_DETERIORATION_EPISODE_PROBABILITY (16)               0.1431
  CALIBRATED_DETERIORATION_EPISODE_PEAK_POINTS (16)              12.5706

Targets (all computed in Cell 19 on complete data)
  12-week response proportion, with reviews        0.31   Katzelnick et al., 2011
  12-week remission proportion, with reviews       0.13   Katzelnick et al., 2011
  Combined vs monotherapy response RR              1.26   Cuijpers et al., 2020
  Combined vs monotherapy remission RR             1.225  Cuijpers et al., 2020
  Reliable deterioration, generated cohort         0.05   Cuijpers et al., 2021
  Reliable deterioration, without care             0.125  Cuijpers et al., 2021
The two RRs are the mean of the combined-versus-psychotherapy and
combined-versus-medication contrasts, standardised over the allocation strata
on trial-comparable outcomes.

Method
  Damped Newton iteration on the six residuals (generated minus target).
  The Jacobian is estimated by forward differences with fixed steps. The same
  six seeds are used in every evaluation (common random numbers), so the
  objective is deterministic. Iteration stops when every residual is within
  its tolerance. Parameters are rounded to four decimals when frozen.

Usage
  Check the frozen values (one evaluation):
      python calibrate_treatment_effects.py check NOTEBOOK
  Calibrate from a starting point (defaults to the frozen values):
      python calibrate_treatment_effects.py fit NOTEBOOK [p1 p2 p3 p4 p5 p6]
  Results are written to calibration_log.json.

Runtime: one evaluation is six notebook runs of Cells 1 to 19 (about 30 s each
on one core); seeds run in parallel on the available cores.
"""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

CALIBRATION_SEEDS = (9001, 9002, 9003, 9004, 9005, 9006)

PARAMETERS = (
    # name, frozen value, finite-difference step, lower bound, upper bound
    ("CALIBRATED_MONOTHERAPY_PROPORTIONAL_EFFECT", 0.4078, 0.02, 0.05, 1.0),
    ("CALIBRATED_COMBINED_TO_MONOTHERAPY_EFFECT_RATIO", 1.1475, 0.04, 1.0, 2.0),
    ("CALIBRATED_TREATMENT_SENSITIVITY_LOG_SD", 0.6360, 0.06, 0.05, 2.0),
    ("CALIBRATED_TREATMENT_SENSITIVITY_COMPONENT_CORRELATION", 0.4479, 0.08, 0.0, 0.95),
    ("CALIBRATED_DETERIORATION_EPISODE_PROBABILITY", 0.1431, 0.02, 0.005, 0.6),
    ("CALIBRATED_DETERIORATION_EPISODE_PEAK_POINTS", 12.5706, 1.0, 2.0, 27.0),
)

TARGETS = (
    # name, target, tolerance
    ("response", 0.31, 0.003),
    ("remission", 0.13, 0.003),
    ("response_rr", 1.26, 0.01),
    ("remission_rr", 1.225, 0.01),
    ("deterioration", 0.05, 0.003),
    ("deterioration_without_care", 0.125, 0.003),
)


def build_source(notebook_path, seed, values):
    """Cells 1 to 19 of the notebook with the given seed and parameter values."""
    notebook = json.load(open(notebook_path, encoding="utf-8"))
    cells = ["".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"]
    assert len(cells) == 31, "Expected the 31 code cells of the generator notebook."
    source = "\n\n".join(cells[:19])
    assert source.count("\nSEED = 42\n") == 1
    source = source.replace("\nSEED = 42\n", f"\nSEED = {int(seed)}\n", 1)
    for (name, frozen, *_), value in zip(PARAMETERS, values):
        line = next(l for l in source.split("\n") if l.startswith(f"{name} = "))
        assert source.count(f"\n{line}\n") == 1, name
        source = source.replace(f"\n{line}\n", f"\n{name} = {float(value)!r}\n", 1)
    return source


def run_seed(args):
    notebook_path, seed, values = args
    import matplotlib

    matplotlib.use("Agg")
    ns = {"__name__": "__synmdd_calibration__", "display": lambda *a, **k: None}
    import contextlib
    import io

    with contextlib.redirect_stdout(io.StringIO()):
        exec(compile(build_source(notebook_path, seed, values), f"seed_{seed}", "exec"), ns)
    comp = ns["treatment_response_comparison_summary"].set_index(["outcome", "comparison"])
    std = comp["generated_stratum_standardised"]
    return {
        "response": float(ns["realized_response_proportion"]),
        "remission": float(ns["realized_remission_proportion"]),
        "response_rr": float(np.mean([std["response_rr", "combined_vs_psychotherapy"],
                                      std["response_rr", "combined_vs_medication"]])),
        "remission_rr": float(np.mean([std["remission_rr", "combined_vs_psychotherapy"],
                                       std["remission_rr", "combined_vs_medication"]])),
        "deterioration": float(ns["realized_reliable_deterioration_proportion"]),
        "deterioration_without_care": float(
            ns["realized_reliable_deterioration_without_care_proportion"]),
    }


def evaluate(notebook_path, values, pool):
    jobs = [(notebook_path, seed, list(values)) for seed in CALIBRATION_SEEDS]
    per_seed = list(pool.map(run_seed, jobs))
    return {name: float(np.mean([r[name] for r in per_seed])) for name, *_ in TARGETS}


def residuals(metrics):
    return np.array([metrics[name] - target for name, target, _ in TARGETS])


def within_tolerance(res):
    return all(abs(r) <= tol for r, (_, _, tol) in zip(res, TARGETS))


def report(values, metrics):
    for (name, *_), v in zip(PARAMETERS, values):
        print(f"  {name:58s} {v:9.4f}")
    for name, target, tol in TARGETS:
        diff = metrics[name] - target
        flag = "ok" if abs(diff) <= tol else "outside tolerance"
        print(f"  {name:28s} generated {metrics[name]:.4f}  target {target:.4f}  "
              f"difference {diff:+.4f}  {flag}")


def fit(notebook_path, start, pool, max_iterations=8):
    log = []
    x = np.array(start, dtype=float)
    lower = np.array([p[3] for p in PARAMETERS])
    upper = np.array([p[4] for p in PARAMETERS])
    steps = np.array([p[2] for p in PARAMETERS])
    for iteration in range(max_iterations + 1):
        metrics = evaluate(notebook_path, x, pool)
        r = residuals(metrics)
        log.append({"iteration": iteration, "parameters": x.round(6).tolist(), "metrics": metrics})
        print(f"\nIteration {iteration}")
        report(x, metrics)
        if within_tolerance(r) or iteration == max_iterations:
            break
        jacobian = np.zeros((len(TARGETS), len(PARAMETERS)))
        for j in range(len(PARAMETERS)):
            xj = x.copy()
            xj[j] = min(xj[j] + steps[j], upper[j])
            if xj[j] == x[j]:
                xj[j] = x[j] - steps[j]
            jacobian[:, j] = (residuals(evaluate(notebook_path, xj, pool)) - r) / (xj[j] - x[j])
        scale = np.array([tol for *_, tol in TARGETS])
        delta = np.linalg.lstsq(jacobian / scale[:, None], -r / scale, rcond=None)[0]
        for damping in (1.0, 0.5, 0.25):
            candidate = np.clip(x + damping * delta, lower, upper)
            if damping == 0.25:
                break
            trial = residuals(evaluate(notebook_path, candidate, pool))
            if np.sum((trial / scale) ** 2) < np.sum((r / scale) ** 2):
                break
        x = candidate
    frozen = x.round(4)
    return frozen, log


def main():
    if len(sys.argv) < 3 or sys.argv[1] not in {"check", "fit"}:
        sys.exit(__doc__)
    mode, notebook_path = sys.argv[1], sys.argv[2]
    frozen_values = [p[1] for p in PARAMETERS]
    start = [float(v) for v in sys.argv[3:9]] if len(sys.argv) >= 9 else frozen_values
    began = time.time()
    with ProcessPoolExecutor(max_workers=min(len(CALIBRATION_SEEDS), os.cpu_count() or 1)) as pool:
        if mode == "check":
            metrics = evaluate(notebook_path, frozen_values, pool)
            print("Frozen values on calibration seeds", CALIBRATION_SEEDS)
            report(frozen_values, metrics)
            result = {"mode": "check", "parameters": dict(zip([p[0] for p in PARAMETERS], frozen_values)),
                      "metrics": metrics,
                      "all_within_tolerance": within_tolerance(residuals(metrics))}
        else:
            frozen, log = fit(notebook_path, start, pool)
            print("\nFrozen values:")
            for (name, *_), v in zip(PARAMETERS, frozen):
                print(f"  {name} = {v}")
            result = {"mode": "fit", "start": start, "frozen": dict(zip([p[0] for p in PARAMETERS], frozen.tolist())),
                      "iterations": log}
    result.update({"calibration_seeds": CALIBRATION_SEEDS,
                   "targets": {n: t for n, t, _ in TARGETS},
                   "runtime_seconds": round(time.time() - began)})
    json.dump(result, open("calibration_log.json", "w"), indent=1)
    print("\nWritten calibration_log.json")


if __name__ == "__main__":
    main()
