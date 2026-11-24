"""Train the solver selector and compare three policies on two held-out suites."""

import argparse
import csv
import json
import os
import platform
from collections import Counter, defaultdict
from pathlib import Path
from random import Random
from statistics import median
from time import perf_counter

import matplotlib
import numpy as np
import scipy
import sklearn
from sklearn.tree import DecisionTreeClassifier, export_text

from benchmark import (
    CONFIGURATIONS,
    FEATURE_NAMES,
    MAX_CYCLES,
    ORDER_SEED,
    TOLERANCE,
    Case,
    case_matrix,
    directional_couplings,
    matrix_features,
    measure_configuration,
    write_csv,
)
from multigrid import build_hierarchy, solve
from poisson import poisson_matrix
from variable_conductivity import variable_diffusion_matrix


CONFIG_BY_NAME = {f"{smoother}_{axis}": (smoother, axis) for smoother, axis in CONFIGURATIONS}
POLICIES = ("tree", "fixed", "rule")
POLICY_LABELS = {"tree": "Baum", "fixed": "Feste Wahl", "rule": "Faustregel"}


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def fit_policies(training: Path) -> tuple[DecisionTreeClassifier, str, str]:
    labels = read_csv(training / "training_labels.csv")
    usable = [row for row in labels if row["winning_configuration"]]
    features = [[float(row[name]) for name in FEATURE_NAMES] for row in usable]
    target = [row["winning_configuration"] for row in usable]
    tree = DecisionTreeClassifier(max_depth=2, min_samples_leaf=2, random_state=ORDER_SEED)
    tree.fit(features, target)

    groups = defaultdict(list)
    for row in read_csv(training / "training_runs.csv"):
        groups[row["case_id"], row["configuration"]].append(row)

    # Prefer reliability, then minimize the median over the successful training cases.
    scores = []
    for name in CONFIG_BY_NAME:
        times = []
        for label in labels:
            case_runs = groups[label["case_id"], name]
            if case_runs and all(row["success"] == "True" for row in case_runs):
                times.append(median(float(row["total_s"]) for row in case_runs))
        scores.append((-len(times), median(times) if times else float("inf"), name))
    fixed = min(scores)[2]
    rule_smoother = Counter(CONFIG_BY_NAME[name][0] for name in target).most_common(1)[0][0]
    return tree, fixed, rule_smoother


def select_configuration(policy, matrix, n, tree, fixed, rule_smoother) -> str:
    if policy == "fixed":
        return fixed
    if policy == "tree":
        features = {"n": n, **matrix_features(matrix, n)}
        return str(tree.predict([[features[name] for name in FEATURE_NAMES]])[0])

    x, y = directional_couplings(matrix, n)
    mean_x, mean_y = np.mean(x), np.mean(y)
    if np.isclose(mean_x, mean_y, rtol=1e-12, atol=0):
        axis = "xy"
    else:
        axis = "x" if mean_x > mean_y else "y"
    return f"{rule_smoother}_{axis}"


def held_out_cases() -> dict[str, list[Case]]:
    larger = [Case(127, "uniform", "none", 1.0)]
    larger.extend(
        Case(127, "constant_anisotropy", axis, contrast)
        for axis in ("x", "y") for contrast in (8.0, 100.0)
    )
    larger.extend((Case(127, "layers", "x", 25.0), Case(127, "rotated_zones", "x", 25.0)))
    unseen = [
        Case(n, "square_inclusion", axis, contrast)
        for n in (31, 63) for axis in ("none", "x", "y") for contrast in (4.0, 25.0)
    ]
    return {"larger_grid": larger, "unseen_material": unseen}


def held_out_matrix(case: Case):
    if case.family != "square_inclusion":
        return case_matrix(case)

    coordinates = np.linspace(0, 1, case.n + 2)
    central = (coordinates >= 0.25) & (coordinates <= 0.75)
    inclusion = np.where(central[:, None] & central[None, :], case.contrast, 1.0)
    background = np.ones_like(inclusion)
    kx = inclusion if case.axis in ("x", "none") else background
    ky = inclusion if case.axis in ("y", "none") else background
    return variable_diffusion_matrix(kx, ky)


def evaluate_case(split, case, repeats, rng, tree, fixed, rule_smoother):
    matrix = held_out_matrix(case)
    rhs = np.ones(case.n**2)
    initial = np.zeros_like(rhs)
    trials = []
    for repetition in range(1, repeats + 1):
        order = list(POLICIES)
        rng.shuffle(order)
        for run_order, policy in enumerate(order, start=1):
            start = perf_counter()
            name = select_configuration(policy, matrix, case.n, tree, fixed, rule_smoother)
            selection_s = perf_counter() - start
            smoother, coarsening = CONFIG_BY_NAME[name]
            measurement = measure_configuration(matrix, case.n, rhs, initial, smoother, coarsening)
            measurement["total_s"] += selection_s
            trials.append({
                "split": split, "case_id": case.identifier, "n": case.n,
                "family": case.family, "axis": case.axis, "contrast": case.contrast,
                "policy": policy, "repetition": repetition, "run_order": run_order,
                "selection_s": selection_s, **measurement,
            })

    summaries = []
    for policy in POLICIES:
        rows = [row for row in trials if row["policy"] == policy]
        summaries.append({
            "split": split, "case_id": case.identifier, "policy": policy,
            "configuration": rows[0]["configuration"],
            "success": all(row["success"] for row in rows),
            "cycles": rows[0]["cycles"],
            "final_residual": rows[0]["final_residual"],
            "median_total_s": median(row["total_s"] for row in rows),
        })
    return trials, summaries


def summarize(rows: list[dict]) -> list[dict]:
    comparison = []
    for split in ("larger_grid", "unseen_material"):
        split_rows = [row for row in rows if row["split"] == split]
        tree = {row["case_id"]: row for row in split_rows if row["policy"] == "tree"}
        for policy in POLICIES:
            method = [row for row in split_rows if row["policy"] == policy]
            successes = [row for row in method if row["success"]]
            paired = [row for row in successes if tree[row["case_id"]]["success"]]
            speedups = [row["median_total_s"] / tree[row["case_id"]]["median_total_s"] for row in paired]
            comparison.append({
                "split": split, "policy": policy, "cases": len(method),
                "successes": len(successes), "paired_successes_with_tree": len(paired),
                "median_tree_speedup_on_pairs": median(speedups) if speedups else "",
                "same_configuration_as_tree": sum(
                    row["configuration"] == tree[row["case_id"]]["configuration"] for row in method
                ),
            })
    return comparison


def audit_configurations(repeats: int) -> list[dict]:
    """Remeasure all configurations in two cases after the policy comparison."""
    rng = Random(ORDER_SEED)
    selected_cases = (
        Case(127, "constant_anisotropy", "x", 8.0),
        Case(63, "square_inclusion", "x", 25.0),
    )
    summaries = []
    for case in selected_cases:
        matrix = held_out_matrix(case)
        rhs = np.ones(case.n**2)
        initial = np.zeros_like(rhs)
        trials = defaultdict(list)
        for _ in range(repeats):
            order = list(CONFIGURATIONS)
            rng.shuffle(order)
            for smoother, coarsening in order:
                row = measure_configuration(matrix, case.n, rhs, initial, smoother, coarsening)
                trials[row["configuration"]].append(row)
        for name, rows in sorted(trials.items()):
            summaries.append({
                "case_id": case.identifier, "configuration": name,
                "success": all(row["success"] for row in rows),
                "median_setup_and_solve_s": median(row["total_s"] for row in rows),
                "cycles": rows[0]["cycles"], "final_residual": rows[0]["final_residual"],
            })
        print(f"Audited all six configurations for {case.identifier}.", flush=True)
    return summaries


def plot_residuals(output: Path, cases: dict[str, list[Case]], summaries: list[dict]) -> None:
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True, layout="constrained")
    examples = (
        (cases["larger_grid"][2], "127 × 127 · gleiche Materialfamilie"),
        (cases["unseen_material"][9], "63 × 63 · Einschluss, starke x-Kopplung"),
    )
    colors = ("#007C83", "#B34B25", "#5E4E9D")
    for axis, (case, title) in zip(axes, examples, strict=True):
        matrix = held_out_matrix(case)
        grouped = defaultdict(list)
        for row in summaries:
            if row["case_id"] == case.identifier:
                grouped[row["configuration"]].append(POLICY_LABELS[row["policy"]])
        for (name, policies), color in zip(grouped.items(), colors):
            smoother, coarsening = CONFIG_BY_NAME[name]
            levels = build_hierarchy(matrix, case.n, case.n, smoother=smoother, coarsening=coarsening)
            rhs = np.ones(case.n**2)
            _, residuals = solve(levels, rhs, np.zeros_like(rhs), tolerance=TOLERANCE, max_cycles=MAX_CYCLES)
            axis.semilogy(residuals, label=f"{', '.join(policies)} · {name}", color=color, linewidth=1.8)
        axis.axhline(TOLERANCE, color="#606872", linestyle=":", linewidth=1.1, label="Toleranz")
        axis.set(title=title, xlabel="V-Zyklen")
        axis.grid(axis="y", alpha=0.24)
        axis.legend(fontsize=8, loc="upper right", frameon=False)
    axes[0].set_ylabel("Relatives Residuum")
    figure.savefig(output / "residuals.png", dpi=180)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training", type=Path, default=Path("results/train"))
    parser.add_argument("--output", type=Path, default=Path("results/evaluation"))
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--audit-only", action="store_true", help="Time all six configurations in two test cases.")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be at least 1")

    if args.audit_only:
        audit = audit_configurations(args.repeats)
        args.output.mkdir(parents=True, exist_ok=True)
        write_csv(args.output / "configuration_audit.csv", audit)
        return

    tree, fixed, rule_smoother = fit_policies(args.training)
    rules = export_text(tree, feature_names=list(FEATURE_NAMES), decimals=6)
    print(rules, end="")
    print(f"Fixed baseline = {fixed}\nHeuristic smoother = {rule_smoother}", flush=True)

    warmup = poisson_matrix(7, 7)
    for policy in POLICIES:
        name = select_configuration(policy, warmup, 7, tree, fixed, rule_smoother)
        measure_configuration(warmup, 7, np.ones(49), np.zeros(49), *CONFIG_BY_NAME[name], max_cycles=1)

    cases = held_out_cases()
    rng = Random(ORDER_SEED)
    trials, summaries = [], []
    for split, group in cases.items():
        for case in group:
            case_trials, case_summaries = evaluate_case(split, case, args.repeats, rng, tree, fixed, rule_smoother)
            trials.extend(case_trials)
            summaries.extend(case_summaries)
            descriptions = [f"{row['policy']}={row['configuration']} ({row['cycles']})" for row in case_summaries]
            print(f"{split} / {case.identifier}: {', '.join(descriptions)}", flush=True)

    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "test_runs.csv", trials)
    write_csv(args.output / "test_cases.csv", summaries)
    write_csv(args.output / "test_summary.csv", summarize(summaries))
    (args.output / "tree.txt").write_text(rules, encoding="utf-8")
    info = {
        "platform": platform.platform(), "python": platform.python_version(),
        "numpy": np.__version__, "scipy": scipy.__version__, "scikit_learn": sklearn.__version__,
        "thread_settings": {name: os.environ.get(name) for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS")},
        "repeats": args.repeats, "order_seed": ORDER_SEED, "tolerance": TOLERANCE, "max_cycles": MAX_CYCLES,
        "fixed_configuration": fixed, "rule_smoother": rule_smoother,
        "fixed_rule": "Maximize successful training cases, then minimize the median time",
        "heuristic_rule": "Coarsen the axis with larger mean coupling, or both axes on a tie",
        "tree_depth": int(tree.get_depth()), "tree_leaves": int(tree.get_n_leaves()),
        "timed_stages": ["policy selection", "hierarchy setup", "solve"],
    }
    (args.output / "evaluation_info.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    plot_residuals(args.output, cases, summaries)
    print(f"Saved {len(trials)} policy runs to {args.output}.")


if __name__ == "__main__":
    main()
