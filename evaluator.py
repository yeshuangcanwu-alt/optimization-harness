"""Aggregate experiment results with fixed, interpretable metrics."""

from collections import defaultdict
from statistics import median


def summarize(rows: list[dict]) -> list[dict]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        grouped[row["method"]].append(row)

    summary = []
    for method, results in sorted(grouped.items()):
        successes = [row for row in results if row["status"] == "converged"]
        summary.append({
            "method": method,
            "runs": len(results),
            "verified_runs": sum(bool(row["verified"]) for row in results),
            "converged_runs": len(successes),
            "median_iterations_success": median(
                [row["iterations"] for row in successes]
            ) if successes else None,
            "median_function_evals": median(row["function_evals"] for row in results),
            "median_gradient_evals": median(row["gradient_evals"] for row in results),
            "median_final_grad_norm": median(row["grad_norm"] for row in results),
        })
    return summary
