"""Measure time to tolerance and create one training label per system."""

import argparse
import csv
import json
import os
import platform
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path
from random import Random
from statistics import median
from time import perf_counter

import numpy as np
import scipy
from scipy.sparse import csr_matrix

from multigrid import Coarsening, Smoother, build_hierarchy, solve
from poisson import poisson_matrix
from variable_conductivity import variable_diffusion_matrix


TOLERANCE = 1e-8
MAX_CYCLES = 500
ORDER_SEED = 42
SMOOTHERS: tuple[Smoother, ...] = ("jacobi", "gauss_seidel")
COARSENINGS: tuple[Coarsening, ...] = ("xy", "x", "y")
CONFIGURATIONS = [(smoother, direction) for smoother in SMOOTHERS for direction in COARSENINGS]
FEATURE_NAMES = ("n", "log_mean_ratio_xy", "cv_x", "cv_y")


@dataclass(frozen=True)
class Case:
    n: int
    family: str
    axis: str
    contrast: float

    @property
    def identifier(self) -> str:
        return f"{self.n}_{self.family}_{self.axis}_{self.contrast:g}"


def training_cases() -> Iterator[Case]:
    """Yield 17 material cases at each of the two training grid sizes."""
    for n in (31, 63):
        yield Case(n, "uniform", "none", 1.0)
        for axis in ("x", "y"):
            for contrast in (2.0, 8.0, 32.0, 100.0):
                yield Case(n, "constant_anisotropy", axis, contrast)
            for contrast in (4.0, 25.0):
                yield Case(n, "layers", axis, contrast)
                yield Case(n, "rotated_zones", axis, contrast)


def case_matrix(case: Case) -> csr_matrix:
    n = case.n
    if case.family == "uniform":
        return poisson_matrix(n, n)
    if case.family == "constant_anisotropy":
        kx, ky = (case.contrast, 1.0) if case.axis == "x" else (1.0, case.contrast)
        return poisson_matrix(n, n, kx=kx, ky=ky)

    coordinates = np.linspace(0, 1, n + 2)
    coordinate = coordinates[None, :] if case.axis == "x" else coordinates[:, None]
    first_half = np.broadcast_to(coordinate < 0.5, (n + 2, n + 2))
    low_to_high = np.where(first_half, 1.0, case.contrast)
    if case.family == "layers":
        return variable_diffusion_matrix(low_to_high, low_to_high)
    if case.family == "rotated_zones":
        high_to_low = np.where(first_half, case.contrast, 1.0)
        kx, ky = (high_to_low, low_to_high) if case.axis == "x" else (low_to_high, high_to_low)
        return variable_diffusion_matrix(kx, ky)
    raise ValueError(f"Unknown material family: {case.family}")


def directional_couplings(matrix: csr_matrix, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Extract the magnitudes of the interior edges in both directions."""
    x_edge_mask = (np.arange(1, n * n) % n) != 0
    x = np.abs(matrix.diagonal(1)[x_edge_mask])
    y = np.abs(matrix.diagonal(n))
    return x, y


def matrix_features(matrix: csr_matrix, n: int) -> dict[str, float]:
    """Use actual interior x and y edges, with grid spacing removed by ratios."""
    x, y = directional_couplings(matrix, n)
    mean_x, mean_y = np.mean(x), np.mean(y)
    return {
        "log_mean_ratio_xy": float(np.log(mean_x / mean_y)),
        "cv_x": float(np.std(x) / mean_x),
        "cv_y": float(np.std(y) / mean_y),
    }


def measure_configuration(
    matrix: csr_matrix,
    n: int,
    rhs: np.ndarray,
    initial: np.ndarray,
    smoother: Smoother,
    coarsening: Coarsening,
    *,
    max_cycles: int = MAX_CYCLES,
) -> dict:
    start = perf_counter()
    levels = build_hierarchy(matrix, n, n, smoother=smoother, coarsening=coarsening)
    solve_start = perf_counter()
    _, history = solve(levels, rhs, initial, tolerance=TOLERANCE, max_cycles=max_cycles)
    end = perf_counter()
    residual = history[-1]
    return {
        "configuration": f"{smoother}_{coarsening}",
        "smoother": smoother,
        "coarsening": coarsening,
        "setup_s": solve_start - start,
        "solve_s": end - solve_start,
        "total_s": end - start,
        "cycles": len(history) - 1,
        "final_residual": residual,
        "success": bool(np.isfinite(residual) and residual <= TOLERANCE),
    }


def benchmark_case(case: Case, repeats: int, rng: Random) -> tuple[list[dict], dict]:
    matrix = case_matrix(case)
    rhs = np.ones(case.n**2)
    initial = np.zeros_like(rhs)
    features = matrix_features(matrix, case.n)
    case_fields = {"case_id": case.identifier, **asdict(case)}
    trials = []
    for repetition in range(1, repeats + 1):
        order = list(CONFIGURATIONS)
        rng.shuffle(order)
        for run_order, (smoother, coarsening) in enumerate(order, start=1):
            measurement = measure_configuration(matrix, case.n, rhs, initial, smoother, coarsening)
            trials.append({
                **case_fields,
                "repetition": repetition,
                "run_order": run_order,
                **measurement,
            })

    successful = []
    for smoother, coarsening in CONFIGURATIONS:
        name = f"{smoother}_{coarsening}"
        rows = [row for row in trials if row["configuration"] == name]
        if all(row["success"] for row in rows):
            successful.append((median(row["total_s"] for row in rows), name))
    successful.sort()
    winner_time, winner = successful[0] if successful else ("", "")
    gap_percent = 100 * (successful[1][0] / winner_time - 1) if len(successful) > 1 else ""
    label = {
        **case_fields,
        **features,
        "winning_configuration": winner,
        "winner_median_total_s": winner_time,
        "runner_up_gap_percent": gap_percent,
        "successful_configurations": len(successful),
    }
    return trials, label


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path, default=Path("results/train"))
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be at least 1")

    warmup_matrix = poisson_matrix(7, 7)
    warmup_rhs = np.ones(49)
    warmup_initial = np.zeros_like(warmup_rhs)
    for smoother, coarsening in CONFIGURATIONS:
        measure_configuration(
            warmup_matrix, 7, warmup_rhs, warmup_initial, smoother, coarsening, max_cycles=1
        )

    rng = Random(ORDER_SEED)
    all_trials, labels = [], []
    for case in training_cases():
        trials, label = benchmark_case(case, args.repeats, rng)
        all_trials.extend(trials)
        labels.append(label)
        winner = label["winning_configuration"] or "no successful configuration"
        print(f"{case.identifier}: {winner}", flush=True)

    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "training_runs.csv", all_trials)
    write_csv(args.output / "training_labels.csv", labels)
    metadata = {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "thread_settings": {
            name: os.environ.get(name) for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS")
        },
        "repeats": args.repeats,
        "order_seed": ORDER_SEED,
        "tolerance": TOLERANCE,
        "max_cycles": MAX_CYCLES,
        "jacobi_weight": 2 / 3,
        "pre_sweeps": 1,
        "post_sweeps": 1,
        "rhs": "all ones",
        "initial_guess": "all zeros",
        "features": FEATURE_NAMES,
        "timed_stages": ["hierarchy setup", "solve"],
        "label_rule": "Minimum median total time among configurations converged in all repeats",
    }
    (args.output / "benchmark_info.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {len(all_trials)} trials and {len(labels)} training cases to {args.output}.")


if __name__ == "__main__":
    main()
