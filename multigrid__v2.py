"""A geometric V-cycle with weighted Jacobi or forward Gauss–Seidel smoothing."""

from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.sparse import csr_matrix, tril
from scipy.sparse.linalg import spsolve, spsolve_triangular

from coarse_grid import bilinear_prolongation
from jacobi import jacobi_step


Smoother = Literal["jacobi", "gauss_seidel"]


@dataclass(frozen=True)
class GridLevel:
    nx: int
    ny: int
    matrix: csr_matrix
    prolongation: csr_matrix | None = None
    restriction: csr_matrix | None = None
    gauss_seidel_lower: csr_matrix | None = None


def build_hierarchy(
    matrix: csr_matrix, nx: int, ny: int, *, smoother: Smoother = "jacobi"
) -> list[GridLevel]:
    """Build Galerkin operators once, halving the number of intervals in both axes.

    End the hierarchy when either axis cannot be halved into nested grids.
    """
    if nx < 1 or ny < 1 or matrix.shape != (nx * ny, nx * ny):
        raise ValueError("Matrix shape must match the given interior grid.")
    if smoother not in ("jacobi", "gauss_seidel"):
        raise ValueError(f"Unknown smoother: {smoother}")

    levels = []
    while nx >= 3 and ny >= 3 and nx % 2 == 1 and ny % 2 == 1:
        prolongation = bilinear_prolongation(nx, ny)
        restriction = prolongation.T.tocsr()
        lower = tril(matrix, format="csr") if smoother == "gauss_seidel" else None
        levels.append(GridLevel(nx, ny, matrix, prolongation, restriction, lower))
        matrix = restriction @ matrix @ prolongation
        nx = (nx - 1) // 2
        ny = (ny - 1) // 2

    levels.append(GridLevel(nx, ny, matrix))
    return levels


def _smooth(level: GridLevel, rhs: np.ndarray, estimate: np.ndarray, omega: float) -> np.ndarray:
    if level.gauss_seidel_lower is None:
        return jacobi_step(level.matrix, rhs, estimate, omega=omega)

    residual = rhs - level.matrix @ estimate
    # A forward sweep solves (D + L) correction = residual.
    correction = spsolve_triangular(level.gauss_seidel_lower, residual, lower=True)
    return estimate + correction


def v_cycle(
    levels: list[GridLevel], rhs: np.ndarray, initial: np.ndarray, *, omega: float = 2 / 3
) -> np.ndarray:
    """Perform one sweep before and after correction with the hierarchy's smoother.

    Omega is the weight for Jacobi. Gauss–Seidel sweeps follow increasing indices.
    """

    def visit(level_index: int, level_rhs: np.ndarray, estimate: np.ndarray) -> np.ndarray:
        level = levels[level_index]
        matrix = level.matrix
        if level.prolongation is None or level.restriction is None:
            return spsolve(matrix, level_rhs)

        pre_smoothed = _smooth(level, level_rhs, estimate, omega)
        residual = level_rhs - matrix @ pre_smoothed
        coarse_rhs = level.restriction @ residual
        coarse_error = visit(level_index + 1, coarse_rhs, np.zeros_like(coarse_rhs))
        corrected = pre_smoothed + level.prolongation @ coarse_error
        return _smooth(level, level_rhs, corrected, omega)

    return visit(0, rhs, initial)


def solve(
    levels: list[GridLevel],
    rhs: np.ndarray,
    initial: np.ndarray,
    *,
    tolerance: float = 1e-8,
    max_cycles: int = 100,
    omega: float = 2 / 3,
) -> tuple[np.ndarray, list[float]]:
    """Return the estimate and residual history, including the initial residual.

    Measure the relative residual for nonzero rhs and the absolute residual for rhs = 0.
    """
    matrix = levels[0].matrix
    rhs_norm = np.linalg.norm(rhs)
    residual_scale = rhs_norm if rhs_norm > 0 else 1.0
    estimate = initial
    history = [float(np.linalg.norm(rhs - matrix @ estimate) / residual_scale)]

    for _ in range(max_cycles):
        if history[-1] <= tolerance or not np.isfinite(history[-1]):
            break
        estimate = v_cycle(levels, rhs, estimate, omega=omega)
        history.append(float(np.linalg.norm(rhs - matrix @ estimate) / residual_scale))

    return estimate, history


if __name__ == "__main__":
    from poisson import poisson_matrix

    small_matrix = poisson_matrix(3, 3)
    first_level = build_hierarchy(small_matrix, 3, 3, smoother="gauss_seidel")[0]
    first_sweep = _smooth(first_level, np.full(9, 16.0), np.zeros(9), omega=1.0)
    expected = [
        [1 / 4, 5 / 16, 21 / 64],
        [5 / 16, 13 / 32, 111 / 256],
        [21 / 64, 111 / 256, 239 / 512],
    ]
    np.testing.assert_allclose(first_sweep.reshape(3, 3), expected, rtol=0, atol=1e-14)
    print("Gauss–Seidel sweep on 3 x 3 matches the hand calculation:")
    print(first_sweep.reshape(3, 3))

    smoothers: tuple[Smoother, ...] = ("jacobi", "gauss_seidel")
    for n in (31, 63):
        matrix = poisson_matrix(n, n)
        rhs = np.ones(n * n)
        reference = spsolve(matrix, rhs)
        print(f"\n{n} x {n} interior points, full coarsening")
        for smoother in smoothers:
            levels = build_hierarchy(matrix, n, n, smoother=smoother)
            numerical, history = solve(levels, rhs, np.zeros_like(rhs))
            np.testing.assert_array_less(history[-1], 1e-8)
            np.testing.assert_allclose(numerical, reference, rtol=0, atol=1e-9)

            print(f"  {smoother}: {len(history) - 1} cycles")
            print(f"    Relative residual after one V-cycle: {history[1]:.6e}")
            print(f"    Final relative residual: {history[-1]:.6e}")
            print(f"    Max difference from spsolve: {np.max(np.abs(numerical - reference)):.6e}")

    print("\nV-cycle checks passed.")
