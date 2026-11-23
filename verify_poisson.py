"""Run matrix and reference-solution checks with `python verify_poisson.py`."""

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal, assert_array_less
from scipy.sparse.linalg import spsolve

from poisson import poisson_matrix


def verify_square_matrix() -> None:
    matrix = poisson_matrix(3, 3)
    # h = 1/4. Compare every entry, including the zeros between grid rows.
    expected = 16.0 * np.array([
        [ 4, -1,  0, -1,  0,  0,  0,  0,  0],
        [-1,  4, -1,  0, -1,  0,  0,  0,  0],
        [ 0, -1,  4,  0,  0, -1,  0,  0,  0],
        [-1,  0,  0,  4, -1,  0, -1,  0,  0],
        [ 0, -1,  0, -1,  4, -1,  0, -1,  0],
        [ 0,  0, -1,  0, -1,  4,  0,  0, -1],
        [ 0,  0,  0, -1,  0,  0,  4, -1,  0],
        [ 0,  0,  0,  0, -1,  0, -1,  4, -1],
        [ 0,  0,  0,  0,  0, -1,  0, -1,  4],
    ])
    assert_array_equal(matrix.toarray(), expected)
    assert_array_equal(matrix.nnz, 33)
    print("3 x 3 interior points: all 81 matrix entries match, including 33 nonzeros.")


def verify_rectangular_matrix() -> None:
    # hx = 1/3 and hy = 1/4 give horizontal and vertical weights of -9 and -16.
    expected = np.array([
        [ 50,  -9, -16,   0,   0,   0],
        [ -9,  50,   0, -16,   0,   0],
        [-16,   0,  50,  -9, -16,   0],
        [  0, -16,  -9,  50,   0, -16],
        [  0,   0, -16,   0,  50,  -9],
        [  0,   0,   0, -16,  -9,  50],
    ])
    assert_allclose(poisson_matrix(2, 3).toarray(), expected, rtol=0, atol=1e-13)
    assert_array_equal(poisson_matrix(1, 1).toarray(), [[16.0]])
    print("2 x 3: x and y weights match. 1 x 1: the sole entry is 16.")


def verify_uniform_source() -> None:
    n = 3
    matrix = poisson_matrix(n, n)
    # The matrix includes 1/h², so the right-hand side contains f itself.
    rhs = np.full(n * n, 16.0)
    numerical = spsolve(matrix, rhs).reshape(n, n)

    corner, edge, center = 11 / 16, 7 / 8, 9 / 8
    expected = np.array([
        [corner, edge, corner],
        [edge, center, edge],
        [corner, edge, corner],
    ])
    assert_allclose(numerical, expected, rtol=0, atol=1e-12)
    max_difference = np.max(np.abs(numerical - expected))
    print("\n3 x 3, uniform source f = 16:")
    print(numerical)
    print(f"Maximum difference from the hand calculation: {max_difference:.3e}")


def verify_manufactured_solution() -> None:
    print("\n  n         h       rel. residual     max. error    order")
    previous_error = None
    for n in (7, 15, 31, 63):
        h = 1.0 / (n + 1)
        coordinates = h * np.arange(1, n + 1)
        sin_values = np.sin(np.pi * coordinates)
        exact = np.outer(sin_values, sin_values).ravel(order="C")
        # Sample the continuous forcing f = -Δu_exact at the interior points.
        rhs = 2.0 * np.pi**2 * exact
        matrix = poisson_matrix(n, n)
        numerical = spsolve(matrix, rhs)

        relative_residual = np.linalg.norm(rhs - matrix @ numerical) / np.linalg.norm(rhs)
        max_error = np.linalg.norm(numerical - exact, ord=np.inf)
        assert_array_less(relative_residual, 1e-12)
        order_text = "  -"
        if previous_error is not None:
            order = np.log2(previous_error / max_error)
            assert_allclose(order, 2.0, rtol=0, atol=0.03)
            order_text = f"{order:6.3f}"
        print(f"{n:3d}  {h:8.6f}   {relative_residual:13.6e}  {max_error:13.6e}  {order_text}")
        previous_error = max_error


if __name__ == "__main__":
    verify_square_matrix()
    verify_rectangular_matrix()
    verify_uniform_source()
    verify_manufactured_solution()
    print("\nAll checks passed.")
