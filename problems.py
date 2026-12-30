"""Test problems for the optimization-method harness."""

from dataclasses import dataclass
from typing import Callable

import numpy as np


Array = np.ndarray


@dataclass(frozen=True)
class Problem:
    name: str
    objective: Callable[[Array], float]
    gradient: Callable[[Array], Array]
    dimension: int
    optimum: Array | None = None
    smoothness: float | None = None


def quadratic_problem(condition_number: float) -> Problem:
    """A shifted, strongly convex quadratic with known condition number."""
    if condition_number < 1:
        raise ValueError("condition_number must be at least 1")
    matrix = np.diag([1.0, float(condition_number)])
    optimum = np.array([1.0, -2.0])

    def objective(x: Array) -> float:
        delta = x - optimum
        return float(0.5 * delta @ matrix @ delta)

    def gradient(x: Array) -> Array:
        return matrix @ (x - optimum)

    return Problem(
        name=f"quadratic_kappa_{condition_number:g}",
        objective=objective,
        gradient=gradient,
        dimension=2,
        optimum=optimum,
        smoothness=float(condition_number),
    )


def rosenbrock_problem() -> Problem:
    """The two-dimensional Rosenbrock function, a nonconvex test problem."""

    def objective(x: Array) -> float:
        a, b = x
        return float((1.0 - a) ** 2 + 100.0 * (b - a * a) ** 2)

    def gradient(x: Array) -> Array:
        a, b = x
        return np.array([
            -2.0 * (1.0 - a) - 400.0 * a * (b - a * a),
            200.0 * (b - a * a),
        ])

    return Problem(
        name="rosenbrock",
        objective=objective,
        gradient=gradient,
        dimension=2,
        optimum=np.array([1.0, 1.0]),
        smoothness=None,
    )
