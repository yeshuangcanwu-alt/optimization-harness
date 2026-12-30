"""Gradient-based methods evaluated by the harness."""

from dataclasses import asdict, dataclass
from typing import Callable

import numpy as np

from problems import Array, Problem


@dataclass
class RunResult:
    method: str
    x: Array
    f: float
    grad_norm: float
    iterations: int
    function_evals: int
    gradient_evals: int
    status: str
    objective_history: list[float]
    step_history: list[float]

    def as_dict(self) -> dict:
        result = asdict(self)
        result["x"] = self.x.tolist()
        return result


def _run(
    problem: Problem,
    x0: Array,
    method: str,
    choose_step: Callable[[int, float, float, Array], tuple[float, float]],
    tol: float,
    max_iter: int,
) -> RunResult:
    x = np.asarray(x0, dtype=float).copy()
    if x.shape != (problem.dimension,):
        raise ValueError("x0 dimension does not match problem")

    function_evals = 0
    gradient_evals = 0
    objective_history: list[float] = []
    step_history: list[float] = []

    def evaluate_f(point: Array) -> float:
        nonlocal function_evals
        function_evals += 1
        return problem.objective(point)

    def evaluate_g(point: Array) -> Array:
        nonlocal gradient_evals
        gradient_evals += 1
        return np.asarray(problem.gradient(point), dtype=float)

    f = evaluate_f(x)
    g = evaluate_g(x)
    objective_history.append(f)
    status = "max_iter"
    iterations = 0

    for k in range(max_iter + 1):
        grad_norm = float(np.linalg.norm(g))
        if not np.isfinite(f) or not np.isfinite(grad_norm) or not np.all(np.isfinite(x)):
            status = "numerical_error"
            break
        if grad_norm <= tol:
            status = "converged"
            break
        if k == max_iter:
            break

        trial_step, next_step = choose_step(k, f, grad_norm, g)
        if not np.isfinite(trial_step) or trial_step <= 0:
            status = "invalid_step"
            break
        x_next = x - trial_step * g
        f_next = evaluate_f(x_next)
        g_next = evaluate_g(x_next)
        if not np.isfinite(f_next) or not np.all(np.isfinite(g_next)):
            status = "numerical_error"
            break

        x, f, g = x_next, f_next, g_next
        iterations += 1
        objective_history.append(f)
        step_history.append(trial_step)

    return RunResult(
        method=method,
        x=x,
        f=float(f),
        grad_norm=float(np.linalg.norm(g)),
        iterations=iterations,
        function_evals=function_evals,
        gradient_evals=gradient_evals,
        status=status,
        objective_history=objective_history,
        step_history=step_history,
    )


def fixed_gradient_descent(
    problem: Problem,
    x0: Array,
    step: float,
    tol: float = 1e-6,
    max_iter: int = 100000,
) -> RunResult:
    def choose(_k: int, _f: float, _norm: float, _g: Array) -> tuple[float, float]:
        return step, step

    return _run(problem, x0, "fixed_gd", choose, tol, max_iter)


def armijo_gradient_descent(
    problem: Problem,
    x0: Array,
    initial_step: float = 1.0,
    beta: float = 0.5,
    c: float = 1e-4,
    tol: float = 1e-6,
    max_iter: int = 100000,
) -> RunResult:
    return _line_search_run(
        problem, x0, "armijo_gd", initial_step, beta, c, tol, max_iter,
        feedback=False,
    )


def feedback_armijo_gradient_descent(
    problem: Problem,
    x0: Array,
    initial_step: float = 1.0,
    beta: float = 0.5,
    c: float = 1e-4,
    tol: float = 1e-6,
    max_iter: int = 100000,
) -> RunResult:
    """Armijo GD seeded by bounded feedback from consecutive gradient norms."""
    return _line_search_run(
        problem, x0, "feedback_armijo_gd", initial_step, beta, c, tol, max_iter,
        feedback=True,
    )


def _line_search_run(
    problem: Problem,
    x0: Array,
    method: str,
    initial_step: float,
    beta: float,
    c: float,
    tol: float,
    max_iter: int,
    feedback: bool,
) -> RunResult:
    x = np.asarray(x0, dtype=float).copy()
    if x.shape != (problem.dimension,):
        raise ValueError("x0 dimension does not match problem")
    if not 0 < beta < 1 or not 0 < c < 1 or initial_step <= 0:
        raise ValueError("invalid Armijo parameters")

    nf = ng = iterations = 0
    f = problem.objective(x)
    nf += 1
    g = np.asarray(problem.gradient(x), dtype=float)
    ng += 1
    history = [float(f)]
    steps: list[float] = []
    previous_norm: float | None = None
    last_accepted = initial_step
    status = "max_iter"

    for k in range(max_iter + 1):
        norm = float(np.linalg.norm(g))
        if not np.isfinite(f) or not np.isfinite(norm) or not np.all(np.isfinite(x)):
            status = "numerical_error"
            break
        if norm <= tol:
            status = "converged"
            break
        if k == max_iter:
            break

        if feedback and previous_norm is not None:
            ratio = previous_norm / max(norm, np.finfo(float).tiny)
            factor = float(np.clip(ratio, 0.5, 2.0))
            trial = float(np.clip(last_accepted * factor, 1e-12, 10.0))
        else:
            trial = initial_step

        accepted = False
        while trial >= 1e-14:
            f_trial = problem.objective(x - trial * g)
            nf += 1
            if np.isfinite(f_trial) and f_trial <= f - c * trial * norm * norm:
                accepted = True
                break
            trial *= beta
        if not accepted:
            status = "line_search_failed"
            break

        x = x - trial * g
        f = float(f_trial)
        g = np.asarray(problem.gradient(x), dtype=float)
        ng += 1
        previous_norm = norm
        last_accepted = trial
        iterations += 1
        history.append(f)
        steps.append(trial)

    return RunResult(
        method, x, float(f), float(np.linalg.norm(g)), iterations, nf, ng,
        status, history, steps,
    )
