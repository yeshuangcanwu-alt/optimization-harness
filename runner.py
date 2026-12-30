"""Reproducible experiment definitions and execution."""

import csv
import json
from pathlib import Path

import numpy as np

from algorithms import (
    armijo_gradient_descent,
    feedback_armijo_gradient_descent,
    fixed_gradient_descent,
)
from problems import Problem, quadratic_problem, rosenbrock_problem
from verifier import verify_result

TOLERANCE = 1e-6
MAX_ITER = 100000


def experiment_cases() -> list[tuple[Problem, np.ndarray, float]]:
    return [
        (quadratic_problem(10), np.array([-3.0, 4.0]), 0.1),
        (quadratic_problem(10), np.array([5.0, 5.0]), 0.1),
        (quadratic_problem(1000), np.array([-3.0, 4.0]), 0.001),
        (quadratic_problem(1000), np.array([0.0, 0.0]), 0.001),
        (rosenbrock_problem(), np.array([-1.2, 1.0]), 0.001),
        (rosenbrock_problem(), np.array([2.0, 2.0]), 0.0005),
        (rosenbrock_problem(), np.array([0.0, 0.0]), 0.001),
        (rosenbrock_problem(), np.array([-2.0, 2.0]), 0.0005),
    ]


def confirmation_cases() -> list[tuple[Problem, np.ndarray, float]]:
    """Additional starts not used to choose the feedback rule or its parameters."""
    return [
        (quadratic_problem(10), np.array([-5.0, 3.0]), 0.1),
        (quadratic_problem(1000), np.array([4.0, -3.0]), 0.001),
        (rosenbrock_problem(), np.array([0.5, 0.25]), 0.001),
        (rosenbrock_problem(), np.array([-1.5, 2.5]), 0.0005),
    ]


def run_experiments(output_path: Path | None = None) -> list[dict]:
    rows: list[dict] = []
    for problem, x0, fixed_step in experiment_cases():
        runs = [
            fixed_gradient_descent(
                problem, x0, fixed_step, tol=TOLERANCE, max_iter=MAX_ITER
            ),
            armijo_gradient_descent(
                problem, x0, initial_step=1.0, tol=TOLERANCE, max_iter=MAX_ITER
            ),
            feedback_armijo_gradient_descent(
                problem, x0, initial_step=1.0, tol=TOLERANCE, max_iter=MAX_ITER
            ),
        ]
        for result in runs:
            verification = verify_result(problem, result)
            row = {
                "problem": problem.name,
                "initial_point": x0.tolist(),
                "method": result.method,
                "parameters": {
                    "fixed_step": fixed_step if result.method == "fixed_gd" else None,
                    "initial_step": 1.0 if result.method != "fixed_gd" else None,
                    "armijo_beta": 0.5 if result.method != "fixed_gd" else None,
                    "armijo_c": 1e-4 if result.method != "fixed_gd" else None,
                    "tolerance": TOLERANCE,
                    "max_iter": MAX_ITER,
                    "random_seed": None,
                },
                "f": result.f,
                "grad_norm": result.grad_norm,
                "iterations": result.iterations,
                "function_evals": result.function_evals,
                "gradient_evals": result.gradient_evals,
                "status": result.status,
                "verified": verification["valid"],
                "verification_message": verification["message"],
            }
            rows.append(row)

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
        csv_path = output_path.with_name("results.csv")
        fields = [
            "problem", "initial_point", "method", "parameters", "f", "grad_norm",
            "iterations", "function_evals", "gradient_evals", "status", "verified",
            "verification_message",
        ]
        with csv_path.open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for row in rows:
                csv_row = {key: row[key] for key in fields if key in row}
                csv_row["initial_point"] = json.dumps(row["initial_point"])
                csv_row["parameters"] = json.dumps(row["parameters"], sort_keys=True)
                writer.writerow(csv_row)
    return rows


def run_confirmation(output_path: Path) -> list[dict]:
    """Run a separate confirmatory set with the already-fixed algorithms."""
    rows: list[dict] = []
    for problem, x0, fixed_step in confirmation_cases():
        runs = [
            fixed_gradient_descent(
                problem, x0, fixed_step, tol=TOLERANCE, max_iter=MAX_ITER
            ),
            armijo_gradient_descent(
                problem, x0, initial_step=1.0, tol=TOLERANCE, max_iter=MAX_ITER
            ),
            feedback_armijo_gradient_descent(
                problem, x0, initial_step=1.0, tol=TOLERANCE, max_iter=MAX_ITER
            ),
        ]
        for result in runs:
            verification = verify_result(problem, result, tolerance=TOLERANCE)
            rows.append({
                "problem": problem.name,
                "initial_point": x0.tolist(),
                "method": result.method,
                "fixed_step": fixed_step if result.method == "fixed_gd" else None,
                "tolerance": TOLERANCE,
                "max_iter": MAX_ITER,
                "f": result.f,
                "grad_norm": result.grad_norm,
                "iterations": result.iterations,
                "function_evals": result.function_evals,
                "gradient_evals": result.gradient_evals,
                "status": result.status,
                "verified": verification["valid"],
                "verification_message": verification["message"],
            })

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return rows
