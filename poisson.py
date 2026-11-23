"""Discretization of -Δu = f on the unit square with u = 0 on the boundary."""

from scipy.sparse import csr_matrix, diags, eye, kron


def poisson_matrix(nx: int, ny: int) -> csr_matrix:
    """Return the CSR operator for nx by ny interior points, with x varying fastest.

    The zero-based indices (ix, iy) map to the vector index iy * nx + ix.
    Only interior values are unknown. Boundary values are zero.
    """
    if nx < 1 or ny < 1:
        raise ValueError("Each direction needs at least one interior point.")

    hx = 1.0 / (nx + 1)
    hy = 1.0 / (ny + 1)
    stencil = [-1.0, 2.0, -1.0]
    offsets = [-1, 0, 1]
    tx = diags(stencil, offsets, shape=(nx, nx), format="csr")
    ty = diags(stencil, offsets, shape=(ny, ny), format="csr")
    ix = eye(nx, format="csr")
    iy = eye(ny, format="csr")

    x_term = kron(iy, tx, format="csr") / hx**2
    y_term = kron(ty, ix, format="csr") / hy**2
    return x_term + y_term
