"""Discretize steady heat conduction with constant directional coefficients."""

from math import isfinite

from scipy.sparse import csr_matrix, diags, eye, kron


def poisson_matrix(nx: int, ny: int, *, kx: float = 1.0, ky: float = 1.0) -> csr_matrix:
    """Return the CSR operator for nx by ny interior points, with x varying fastest.

    The zero-based indices (ix, iy) map to the vector index iy * nx + ix.
    The operator is -kx * u_xx - ky * u_yy on the unit square, with u = 0 on the boundary.
    """
    if nx < 1 or ny < 1:
        raise ValueError("Each direction needs at least one interior point.")
    if not all(isfinite(value) and value > 0 for value in (kx, ky)):
        raise ValueError("Directional conductivities must be positive and finite.")

    hx = 1.0 / (nx + 1)
    hy = 1.0 / (ny + 1)
    stencil = [-1.0, 2.0, -1.0]
    offsets = [-1, 0, 1]
    tx = diags(stencil, offsets, shape=(nx, nx), format="csr")
    ty = diags(stencil, offsets, shape=(ny, ny), format="csr")
    ix = eye(nx, format="csr")
    iy = eye(ny, format="csr")

    x_term = (kx / hx**2) * kron(iy, tx, format="csr")
    y_term = (ky / hy**2) * kron(ty, ix, format="csr")
    return x_term + y_term
