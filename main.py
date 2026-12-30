"""Run the complete, deterministic experiment suite."""

import json
from pathlib import Path

from evaluator import summarize
from improver import suggest_next_step
from runner import MAX_ITER, TOLERANCE, run_confirmation, run_experiments


def main() -> None:
    root = Path(__file__).resolve().parent
    rows = run_experiments(root / "experiments" / "results.json")
    confirmation = run_confirmation(root / "experiments" / "confirmation.json")
    summary = summarize(rows)
    confirmation_summary = summarize(confirmation)
    (root / "experiments" / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    (root / "experiments" / "confirmation_summary.json").write_text(
        json.dumps(confirmation_summary, indent=2), encoding="utf-8"
    )

    (root / "experiments" / "metadata.json").write_text(
        json.dumps({
            "tolerance": TOLERANCE,
            "max_iterations": MAX_ITER,
            "development_problem_start_pairs": 8,
            "development_runs": len(rows),
            "confirmation_problem_start_pairs": 4,
            "confirmation_runs": len(confirmation),
            "methods": ["fixed_gd", "armijo_gd", "feedback_armijo_gd"],
        }, indent=2),
        encoding="utf-8",
    )

    print("method | verified | converged | median iterations | median f evals | median grad evals")
    for row in summary:
        print(
            f"{row['method']} | {row['verified_runs']}/{row['runs']} | "
            f"{row['converged_runs']}/{row['runs']} | "
            f"{row['median_iterations_success']} | {row['median_function_evals']} | "
            f"{row['median_gradient_evals']}"
        )
    print("Confirmatory set:")
    for row in confirmation_summary:
        print(
            f"{row['method']} | {row['verified_runs']}/{row['runs']} | "
            f"{row['converged_runs']}/{row['runs']} | "
            f"{row['median_iterations_success']} | {row['median_function_evals']} | "
            f"{row['median_gradient_evals']}"
        )
    print("Next step:", suggest_next_step(rows, confirmation))
    print("Detailed records: experiments/results.json and experiments/confirmation.json")


if __name__ == "__main__":
    main()
