"""Run `python coarse_grid.py` for a 3 x 3 to 1 x 1 coarse-grid correction."""

import numpy as np
from scipy.sparse import csr_matrix, kron
from scipy.sparse.linalg import spsolve


def linear_prolongation(n_fine: int) -> csr_matrix:
    """Interpolate coarse values with zero boundary values in one direction."""
    if n_fine < 3 or n_fine % 2 == 0:
        raise ValueError("Coarsening requires an odd number of at least three interior points.")

    n_coarse = (n_fine - 1) // 2
    coarse_indices = np.arange(n_coarse)
    # The coarse interior points coincide with fine indices 1, 3, 5, ... .
    fine_centers = 2 * coarse_indices + 1
    rows = np.concatenate((fine_centers - 1, fine_centers, fine_centers + 1))
    columns = np.tile(coarse_indices, 3)
    weights = np.repeat((0.5, 1.0, 0.5), n_coarse)
    return csr_matrix((weights, (rows, columns)), shape=(n_fine, n_coarse))


def bilinear_prolongation(nx: int, ny: int) -> csr_matrix:
    """Interpolate in both directions, with the x index varying fastest."""
    px = linear_prolongation(nx)
    py = linear_prolongation(ny)
    return kron(py, px, format="csr")


if __name__ == "__main__":
    from jacobi import jacobi_step
    from poisson import poisson_matrix

    n = 3
    matrix = poisson_matrix(n, n)
    rhs = np.full(n * n, 16.0)
    estimate = jacobi_step(matrix, rhs, np.zeros_like(rhs))

    prolongation = bilinear_prolongation(n, n)
    restriction = prolongation.T.tocsr()
    residual_before = rhs - matrix @ estimate
    coarse_matrix = restriction @ matrix @ prolongation
    coarse_rhs = restriction @ residual_before
    coarse_error = spsolve(coarse_matrix, coarse_rhs)

    corrected = estimate + prolongation @ coarse_error
    residual_after = rhs - matrix @ corrected

    np.testing.assert_array_equal(prolongation.toarray().reshape(n, n), [
        [0.25, 0.5, 0.25],
        [0.5, 1.0, 0.5],
        [0.25, 0.5, 0.25],
    ])
    np.testing.assert_array_equal(coarse_matrix.toarray(), [[48.0]])
    np.testing.assert_array_equal(coarse_rhs, [48.0])
    np.testing.assert_allclose(corrected.reshape(n, n), [
        [0.5, 0.75, 0.5],
        [0.75, 1.25, 0.75],
        [0.5, 0.75, 0.5],
    ], rtol=0, atol=1e-12)
    np.testing.assert_allclose(restriction @ residual_after, [0.0], rtol=0, atol=1e-12)

    rhs_norm = np.linalg.norm(rhs)
    print("3 x 3 to 1 x 1, starting after one ordinary Jacobi step")
    print(f"Coarse equation: {coarse_matrix[0, 0]:g} * e_c = {coarse_rhs[0]:g}")
    print(f"Coarse correction: {coarse_error[0]:g}")
    print("Fine-grid estimate after interpolation and correction:")
    print(corrected.reshape(n, n))
    print(f"Relative residual before: {np.linalg.norm(residual_before) / rhs_norm:.6f}")
    print(f"Relative residual after:  {np.linalg.norm(residual_after) / rhs_norm:.6f}")
    print("\nCoarse-grid checks passed.")
