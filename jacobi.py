"""Run `python jacobi.py` to see two Jacobi steps on the 3 x 3 heat problem."""

import numpy as np
from scipy.sparse import csr_matrix


def jacobi_step(
    matrix: csr_matrix, rhs: np.ndarray, estimate: np.ndarray, *, omega: float = 1.0
) -> np.ndarray:
    """Return one Jacobi update without changing the input estimate.

    Use one-dimensional vectors and a square matrix with nonzero diagonal.
    Omega is 1 for ordinary Jacobi and between 0 and 1 for a damped update.
    """
    residual = rhs - matrix @ estimate
    correction = residual / matrix.diagonal()
    return estimate + omega * correction


if __name__ == "__main__":
    from poisson import poisson_matrix

    n = 3
    matrix = poisson_matrix(n, n)
    rhs = np.full(n * n, 16.0)
    initial = np.zeros_like(rhs)
    first = jacobi_step(matrix, rhs, initial)
    second = jacobi_step(matrix, rhs, first)

    np.testing.assert_array_equal(first, np.full(n * n, 0.25))
    np.testing.assert_array_equal(second.reshape(n, n), [
        [0.3750, 0.4375, 0.3750],
        [0.4375, 0.5000, 0.4375],
        [0.3750, 0.4375, 0.3750],
    ])
    damped_first = jacobi_step(matrix, rhs, initial, omega=2 / 3)
    np.testing.assert_allclose(damped_first, np.full(n * n, 1 / 6))

    rhs_norm = np.linalg.norm(rhs)
    for iteration, estimate in enumerate((initial, first, second)):
        relative_residual = np.linalg.norm(rhs - matrix @ estimate) / rhs_norm
        print(f"Jacobi step {iteration}: relative residual = {relative_residual:.6f}")
        print(estimate.reshape(n, n))

    print("\nJacobi checks passed.")
