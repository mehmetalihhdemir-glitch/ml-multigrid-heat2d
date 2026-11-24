"""A geometric V-cycle for full coarsening and weighted Jacobi smoothing."""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import spsolve

from coarse_grid import bilinear_prolongation
from jacobi import jacobi_step


@dataclass(frozen=True)
class GridLevel:
    nx: int
    ny: int
    matrix: csr_matrix
    prolongation: csr_matrix | None = None
    restriction: csr_matrix | None = None


def build_hierarchy(matrix: csr_matrix, nx: int, ny: int) -> list[GridLevel]:
    """Build Galerkin operators once, halving the number of intervals in both axes.

    End the hierarchy when either axis cannot be halved into nested grids.
    """
    if nx < 1 or ny < 1 or matrix.shape != (nx * ny, nx * ny):
        raise ValueError("Matrix shape must match the given interior grid.")

    levels = []
    while nx >= 3 and ny >= 3 and nx % 2 == 1 and ny % 2 == 1:
        prolongation = bilinear_prolongation(nx, ny)
        restriction = prolongation.T.tocsr()
        levels.append(GridLevel(nx, ny, matrix, prolongation, restriction))
        matrix = restriction @ matrix @ prolongation
        nx = (nx - 1) // 2
        ny = (ny - 1) // 2

    levels.append(GridLevel(nx, ny, matrix))
    return levels


def v_cycle(
    levels: list[GridLevel], rhs: np.ndarray, initial: np.ndarray, *, omega: float = 2 / 3
) -> np.ndarray:
    """Perform one V-cycle with one weighted Jacobi sweep before and after correction."""

    def visit(level_index: int, level_rhs: np.ndarray, estimate: np.ndarray) -> np.ndarray:
        level = levels[level_index]
        matrix = level.matrix
        if level.prolongation is None or level.restriction is None:
            return spsolve(matrix, level_rhs)

        pre_smoothed = jacobi_step(matrix, level_rhs, estimate, omega=omega)
        residual = level_rhs - matrix @ pre_smoothed
        coarse_rhs = level.restriction @ residual
        coarse_error = visit(level_index + 1, coarse_rhs, np.zeros_like(coarse_rhs))
        corrected = pre_smoothed + level.prolongation @ coarse_error
        return jacobi_step(matrix, level_rhs, corrected, omega=omega)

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

    for n in (31, 63):
        matrix = poisson_matrix(n, n)
        rhs = np.ones(n * n)
        levels = build_hierarchy(matrix, n, n)
        numerical, history = solve(levels, rhs, np.zeros_like(rhs))
        reference = spsolve(matrix, rhs)
        np.testing.assert_array_less(history[-1], 1e-8)
        np.testing.assert_allclose(numerical, reference, rtol=0, atol=1e-9)

        grid_sequence = " -> ".join(f"{level.nx}x{level.ny}" for level in levels)
        print(f"\nGrid hierarchy: {grid_sequence}")
        print(f"Relative residual after one V-cycle: {history[1]:.6e}")
        print(f"Cycles to tolerance: {len(history) - 1}")
        print(f"Final relative residual: {history[-1]:.6e}")
        print(f"Max difference from spsolve: {np.max(np.abs(numerical - reference)):.6e}")

    print("\nV-cycle checks passed.")
