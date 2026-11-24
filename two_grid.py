"""Run `python two_grid.py` to inspect one two-grid cycle on the heat problem."""

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import spsolve

from jacobi import jacobi_step


def two_grid_cycle(
    matrix: csr_matrix,
    rhs: np.ndarray,
    initial: np.ndarray,
    prolongation: csr_matrix,
    *,
    omega_pre: float = 2 / 3,
    omega_post: float = 2 / 3,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the estimates after pre-smoothing, correction and post-smoothing."""
    pre_smoothed = jacobi_step(matrix, rhs, initial, omega=omega_pre)

    restriction = prolongation.T.tocsr()
    coarse_matrix = restriction @ matrix @ prolongation
    residual = rhs - matrix @ pre_smoothed
    coarse_rhs = restriction @ residual
    coarse_error = spsolve(coarse_matrix, coarse_rhs)
    corrected = pre_smoothed + prolongation @ coarse_error

    post_smoothed = jacobi_step(matrix, rhs, corrected, omega=omega_post)
    return pre_smoothed, corrected, post_smoothed


if __name__ == "__main__":
    from coarse_grid import bilinear_prolongation
    from poisson import poisson_matrix

    n = 3
    matrix = poisson_matrix(n, n)
    rhs = np.full(n * n, 16.0)
    initial = np.zeros_like(rhs)
    prolongation = bilinear_prolongation(n, n)
    # Keep the same ordinary Jacobi pre-sweep as in coarse_grid.py.
    pre_smoothed, corrected, post_smoothed = two_grid_cycle(
        matrix, rhs, initial, prolongation, omega_pre=1.0, omega_post=2 / 3
    )

    rhs_norm = np.linalg.norm(rhs)
    phases = (
        ("Initial estimate", initial),
        ("After pre-smoothing", pre_smoothed),
        ("After coarse correction", corrected),
        ("After post-smoothing", post_smoothed),
    )
    relative_residuals = [np.linalg.norm(rhs - matrix @ value) / rhs_norm for _, value in phases]
    np.testing.assert_allclose(
        relative_residuals, [1, np.sqrt(17) / 6, 1 / 2, np.sqrt(11) / 18], rtol=0, atol=1e-12
    )
    corner, edge, center = 7 / 12, 19 / 24, 13 / 12
    expected = np.array([
        [corner, edge, corner],
        [edge, center, edge],
        [corner, edge, corner],
    ])
    np.testing.assert_allclose(post_smoothed.reshape(n, n), expected, rtol=0, atol=1e-12)

    print("3 x 3 interior points, one two-grid cycle")
    for (label, _), relative_residual in zip(phases, relative_residuals):
        print(f"{label:24s} relative residual = {relative_residual:.6f}")
    print("\nFine-grid estimate after the cycle:")
    print(post_smoothed.reshape(n, n))
    print("\nTwo-grid checks passed.")
