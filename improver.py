"""Simple evidence-based next-step suggestion for the experiment loop."""


def suggest_next_step(rows: list[dict], confirmation: list[dict] | None = None) -> str:
    candidate = [row for row in rows if row["method"] == "feedback_armijo_gd"]
    baseline = [row for row in rows if row["method"] == "armijo_gd"]
    if not candidate or not baseline:
        return "Run both Armijo variants on the same problem configurations first."
    if any(not row["verified"] for row in candidate):
        return "Investigate the failed verification before changing the method."
    candidate_success = sum(row["status"] == "converged" for row in candidate)
    baseline_success = sum(row["status"] == "converged" for row in baseline)
    if candidate_success < baseline_success:
        return "The candidate loses convergence cases; inspect its feedback step bounds and failure traces."
    candidate_cost = sum(row["function_evals"] for row in candidate)
    baseline_cost = sum(row["function_evals"] for row in baseline)
    if candidate_cost < baseline_cost:
        if confirmation:
            confirm_candidate = [
                row for row in confirmation if row["method"] == "feedback_armijo_gd"
            ]
            confirm_baseline = [
                row for row in confirmation if row["method"] == "armijo_gd"
            ]
            if (
                confirm_candidate
                and confirm_baseline
                and all(row["verified"] and row["status"] == "converged" for row in confirm_candidate)
                and sum(row["function_evals"] for row in confirm_candidate)
                < sum(row["function_evals"] for row in confirm_baseline)
            ):
                return "Function-evaluation advantage also appeared on the separate confirmation starts; report the extra gradient iterations and retain the stated scope limits."
        return "Candidate used fewer function evaluations in aggregate; test previously unused starts before making a broad performance claim."
    return "No aggregate cost advantage is established; test more initial points or revise the feedback hypothesis."
