"""Compare one Jacobi sweep on a smooth and an oscillatory error mode."""

import numpy as np

from jacobi import jacobi_step
from poisson import poisson_matrix


if __name__ == "__main__":
    n = 15
    matrix = poisson_matrix(n, n)
    rhs = np.zeros(n * n)
    angle = np.pi / (n + 1)
    indices = np.arange(1, n + 1)

    print("15 x 15 interior points, one Jacobi sweep from each error mode")
    print(f"{'mode':16s} {'omega':>8s} {'error remaining':>16s}")
    for mode_name, frequency in (("smooth", 1), ("oscillatory", n)):
        wave = np.sin(frequency * angle * indices)
        # The exact solution for rhs = 0 and zero boundary values is zero.
        error_before = np.outer(wave, wave).ravel()
        norm_before = np.linalg.norm(error_before)

        for omega in (1.0, 2 / 3):
            error_after = jacobi_step(matrix, rhs, error_before, omega=omega)
            fraction_remaining = np.linalg.norm(error_after) / norm_before

            # Both axes use the same sine mode of the five-point stencil.
            predicted_multiplier = 1 - omega + omega * np.cos(frequency * angle)
            np.testing.assert_allclose(
                error_after, predicted_multiplier * error_before, rtol=0, atol=1e-13
            )
            print(f"{mode_name:16s} {omega:8.5f} {fraction_remaining:16.2%}")

    print("\nAll four sweeps match the predicted sine-mode factors.")
