"""Run `python anisotropy.py` to compare six V-cycle configurations."""

import numpy as np
from scipy.sparse.linalg import spsolve

from multigrid import Coarsening, Smoother, build_hierarchy, solve
from poisson import poisson_matrix


if __name__ == "__main__":
    # With h = 1/4, kx = 4 and ky = 1, the couplings are -64 and -16.
    small_matrix = poisson_matrix(3, 3, kx=4, ky=1)
    np.testing.assert_array_equal(
        small_matrix.getrow(4).toarray().ravel(), [0, -16, 0, -64, 160, -64, 0, -16, 0]
    )
    print("Directional stencil matches the hand calculation.")

    n = 31
    rhs = np.ones(n * n)
    initial = np.zeros_like(rhs)
    tolerance = 1e-8
    max_cycles = 500
    smoothers: tuple[Smoother, ...] = ("jacobi", "gauss_seidel")
    coarsenings: tuple[Coarsening, ...] = ("xy", "x", "y")

    print(f"{n} x {n} interior points, tolerance {tolerance:g}, limit {max_cycles} cycles")
    for kx, ky in ((1, 1), (100, 1), (1, 100)):
        matrix = poisson_matrix(n, n, kx=kx, ky=ky)
        reference = spsolve(matrix, rhs)
        print(f"\nkx = {kx}, ky = {ky}")
        print(f"{'coarsening':12s} {'smoother':12s} {'cycles':>6s} {'residual':>13s}   status")
        for coarsening in coarsenings:
            for smoother in smoothers:
                levels = build_hierarchy(matrix, n, n, smoother=smoother, coarsening=coarsening)
                numerical, history = solve(
                    levels, rhs, initial, tolerance=tolerance, max_cycles=max_cycles
                )
                residual = history[-1]
                if residual <= tolerance:
                    np.testing.assert_allclose(numerical, reference, rtol=0, atol=1e-9)
                    status = "converged"
                elif not np.isfinite(residual):
                    status = "nonfinite residual"
                else:
                    status = "cycle limit reached"
                print(
                    f"{coarsening:12s} {smoother:12s} {len(history) - 1:6d} "
                    f"{residual:13.6e}   {status}"
                )
