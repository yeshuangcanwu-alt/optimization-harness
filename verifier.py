"""Independent result checks; candidate methods do not control these rules."""

import math

import numpy as np

from algorithms import RunResult
from problems import Problem


def verify_result(
    problem: Problem, result: RunResult, tolerance: float = 1e-6
) -> dict[str, bool | str]:
    if result.status not in {
        "converged", "max_iter", "numerical_error", "invalid_step", "line_search_failed"
    }:
        return {"valid": False, "message": "unknown run status"}
    if result.x.shape != (problem.dimension,):
        return {"valid": False, "message": "wrong result dimension"}
    numeric_values = [result.f, result.grad_norm, *result.x.tolist()]
    if not all(math.isfinite(float(value)) for value in numeric_values):
        return {"valid": False, "message": "non-finite result"}
    if result.iterations < 0 or result.function_evals < 1 or result.gradient_evals < 1:
        return {"valid": False, "message": "invalid evaluation counts"}
    if len(result.objective_history) != result.iterations + 1:
        return {"valid": False, "message": "history length does not match iterations"}
    if len(result.step_history) != result.iterations:
        return {"valid": False, "message": "step history length does not match iterations"}
    if not all(math.isfinite(float(value)) for value in result.objective_history):
        return {"valid": False, "message": "non-finite objective history"}
    if any(b > a + 1e-10 * max(1.0, abs(a)) for a, b in zip(
        result.objective_history, result.objective_history[1:]
    )):
        return {"valid": False, "message": "objective increased"}
    recomputed_f = problem.objective(result.x)
    recomputed_grad_norm = float(np.linalg.norm(problem.gradient(result.x)))
    if not math.isclose(result.f, recomputed_f, rel_tol=1e-9, abs_tol=1e-12):
        return {"valid": False, "message": "reported objective does not match"}
    if not math.isclose(result.objective_history[-1], result.f, rel_tol=1e-9, abs_tol=1e-12):
        return {"valid": False, "message": "objective history endpoint does not match"}
    if not math.isclose(result.grad_norm, recomputed_grad_norm, rel_tol=1e-9, abs_tol=1e-12):
        return {"valid": False, "message": "reported gradient norm does not match"}
    if result.status == "converged" and result.grad_norm > tolerance:
        return {"valid": False, "message": "converged status violates tolerance"}
    if result.status == "converged" and problem.optimum is not None:
        reference_value = problem.objective(problem.optimum)
        if result.f < reference_value - 1e-10:
            return {"valid": False, "message": "objective is below the known reference value"}
        if result.f - reference_value > 1e-8:
            return {"valid": False, "message": "converged result is far above the known optimum"}
    return {"valid": True, "message": "ok"}
