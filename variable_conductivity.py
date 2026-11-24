"""Discretize variable heat conduction and compare the V-cycle configurations."""

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import spsolve


def _harmonic_mean(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    smaller = np.minimum(left, right)
    larger = np.maximum(left, right)
    return smaller / (0.5 + 0.5 * (smaller / larger))


def variable_diffusion_matrix(kx: np.ndarray, ky: np.ndarray) -> csr_matrix:
    """Discretize -div(diag(kx, ky) grad u) with zero Dirichlet boundary values.

    Sample both coefficients at all grid nodes on the unit square, including
    the boundary. The arrays have shape (ny + 2, nx + 2). Interior unknowns
    are numbered with the x coordinate varying fastest.
    """
    kx = np.asarray(kx, dtype=float)
    ky = np.asarray(ky, dtype=float)
    if kx.ndim != 2 or kx.shape != ky.shape or min(kx.shape) < 3:
        raise ValueError("Use matching 2D coefficient grids with at least one interior point.")
    if any(np.any(~np.isfinite(values) | (values <= 0)) for values in (kx, ky)):
        raise ValueError("Conductivities must be positive and finite.")

    ny, nx = (size - 2 for size in kx.shape)
    with np.errstate(over="ignore"):
        # Each face coefficient is shared by its two nodes, including boundary faces.
        x_faces = _harmonic_mean(kx[1:-1, :-1], kx[1:-1, 1:]) * (nx + 1)**2
        y_faces = _harmonic_mean(ky[:-1, 1:-1], ky[1:, 1:-1]) * (ny + 1)**2
        diagonal = x_faces[:, :-1] + x_faces[:, 1:] + y_faces[:-1, :] + y_faces[1:, :]
    if not np.all(np.isfinite(diagonal)):
        raise ValueError("Conductivities are too large for this grid in float64.")

    nodes = np.arange(nx * ny).reshape(ny, nx)
    left, right = nodes[:, :-1].ravel(), nodes[:, 1:].ravel()
    bottom, top = nodes[:-1, :].ravel(), nodes[1:, :].ravel()
    x_entries = -x_faces[:, 1:-1].ravel()
    y_entries = -y_faces[1:-1, :].ravel()
    rows = np.concatenate((nodes.ravel(), left, right, bottom, top))
    cols = np.concatenate((nodes.ravel(), right, left, top, bottom))
    values = np.concatenate((diagonal.ravel(), x_entries, x_entries, y_entries, y_entries))
    return csr_matrix((values, (rows, cols)), shape=(nx * ny, nx * ny))


if __name__ == "__main__":
    from multigrid import Coarsening, Smoother, build_hierarchy, solve
    from poisson import poisson_matrix

    # A shared face between kx = 1 and kx = 9 has harmonic conductivity 1.8.
    small_kx = np.tile([1.0, 1.0, 9.0, 9.0], (3, 1))
    small_ky = np.ones_like(small_kx)
    small_matrix = variable_diffusion_matrix(small_kx, small_ky)
    np.testing.assert_allclose(small_matrix.toarray(), [[33.2, -16.2], [-16.2, 105.2]])

    constant_matrix = variable_diffusion_matrix(np.full((4, 5), 4.0), np.ones((4, 5)))
    np.testing.assert_allclose(constant_matrix.toarray(), poisson_matrix(3, 2, kx=4).toarray())
    print("Material interface and constant-coefficient checks passed.")

    n = 31
    contrast = 25.0
    x = np.linspace(0, 1, n + 2)
    left_half = np.broadcast_to(x < 0.5, (n + 2, n + 2))
    layers = np.where(left_half, 1.0, contrast)
    rotated_kx = np.where(left_half, contrast, 1.0)
    rotated_ky = np.where(left_half, 1.0, contrast)

    rhs = np.ones(n * n)
    initial = np.zeros_like(rhs)
    tolerance = 1e-8
    max_cycles = 500
    smoothers: tuple[Smoother, ...] = ("jacobi", "gauss_seidel")
    coarsenings: tuple[Coarsening, ...] = ("xy", "x", "y")
    cases = (("isotropic layers", layers, layers), ("rotated anisotropy", rotated_kx, rotated_ky))
    x_neighbor_mask = (np.arange(1, n * n) % n) != 0

    print(f"{n} x {n} interior points, contrast {contrast:g}, limit {max_cycles} cycles")
    for label, kx, ky in cases:
        matrix = variable_diffusion_matrix(kx, ky)
        reference = spsolve(matrix, rhs)
        mean_x = np.mean(-matrix.diagonal(1)[x_neighbor_mask])
        mean_y = np.mean(-matrix.diagonal(n))
        print(f"\n{label}, mean horizontal / vertical coupling = {mean_x / mean_y:.3f}")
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
