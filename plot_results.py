"""Rebuild README figures from benchmark records and one deterministic replay."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from algorithms import (fixed_gradient_descent, armijo_gradient_descent,
                        feedback_armijo_gradient_descent)
from runner import experiment_cases, TOLERANCE, MAX_ITER

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "figures"
METHODS = ["fixed_gd", "armijo_gd", "feedback_armijo_gd"]
LABELS = ["Fixed step", "Armijo", "Feedback"]
COLORS = ["#536883", "#bd531d", "#00796d"]
INK = "#172f49"


def read(name):
    return json.loads((ROOT / "experiments" / name).read_text(encoding="utf-8"))


def canvas(title, height):
    fig, axes = plt.subplots(1, 2, figsize=(11, height))
    fig.text(.045, .89, title, fontsize=18, weight="bold", color=INK)
    for ax in axes:
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6, colors=INK)
        ax.set_axisbelow(True)
    return fig, axes


def benchmark():
    fig, axes = canvas("Function evaluations and iterations", 3.7)
    fig.subplots_adjust(left=.14, right=.965, top=.68, bottom=.13, wspace=.44)
    for ax, filename, title in zip(axes, ["summary.json", "confirmation_summary.json"],
                                   ["Development", "Confirmation"]):
        rows = {r["method"]: r for r in read(filename)}
        n = rows[METHODS[0]]["runs"]
        ax.set_title(f"{title}  /  median of {n} cases", loc="left", pad=13, color=INK)
        for i, method in enumerate(METHODS):
            row = rows[method]
            if row["converged_runs"] != n or row["verified_runs"] != n:
                raise ValueError("Review incomplete runs before comparing medians")
            for offset, key, color in [(.18, "median_function_evals", COLORS[i]),
                                       (-.18, "median_iterations_success", "#bbcad7")]:
                value = row[key]
                ax.barh(2-i+offset, value, height=.28, color=color)
                label = f"{value:,.1f}".removesuffix(".0")
                ax.text(value+3000, 2-i+offset, label, va="center", color=INK, fontsize=10)
        ax.set_yticks([2, 1, 0], LABELS)
        ax.set_xlim(0, 144000)
        ax.set_xticks([0, 50000, 100000], ["0", "50k", "100k"])
        ax.grid(axis="x", color="#e3e9ef")
    fig.text(.046, .795, "Upper bar: function evaluations      /      Lower bar: iterations",
             color="#465e74", fontsize=11)
    fig.savefig(OUT / "cost.png", dpi=160)
    plt.close(fig)


def example():
    problem, start, step = experiment_cases()[0]
    kwargs = dict(tol=TOLERANCE, max_iter=MAX_ITER)
    runs = [fixed_gradient_descent(problem, start, step, **kwargs),
            armijo_gradient_descent(problem, start, **kwargs),
            feedback_armijo_gradient_descent(problem, start, **kwargs)]
    records = {r["method"]: r for r in read("results.json")
               if r["problem"] == problem.name and r["initial_point"] == start.tolist()}
    fig, (path, curve) = canvas("One quadratic, three routes to the minimum", 4.8)
    fig.subplots_adjust(left=.08, right=.965, bottom=.15, top=.69, wspace=.3)
    x, y = np.meshgrid(np.linspace(-3.6, 1.8, 300), np.linspace(-4.4, 4.8, 300))
    u, v = problem.optimum
    z = ((x-u)**2 + problem.smoothness*(y-v)**2)/2
    path.contour(x, y, z, levels=[.2, 1, 3, 7, 13, 25, 50, 90, 140, 188],
                 colors="#cad6e2", linewidths=.9)
    for run, color, label, style in zip(runs, COLORS, LABELS, ["-", "--", "-."]):
        record = records[run.method]
        if run.status != "converged" or run.iterations != record["iterations"]:
            raise ValueError("Replay differs from saved experiment")
        # Replay only accepted steps, excluding rejected line-search trials.
        points = [start]
        for alpha in run.step_history:
            points.append(points[-1] - alpha * problem.gradient(points[-1]))
        np.testing.assert_allclose(points[-1], run.x)
        np.testing.assert_allclose([problem.objective(p) for p in points], run.objective_history)
        path.plot(*np.array(points).T, style, lw=2, color=color)
        curve.semilogy(run.objective_history, style, lw=2.2, color=color,
                       label=f"{label} ({run.iterations} steps)")
    path.scatter(*start, color=INK, s=40, zorder=5)
    path.text(-2.76, 3.85, "Start", color=INK)
    path.scatter(u, v, marker="*", s=180, color=INK, zorder=6)
    path.text(u-.1, v-1.15, "Minimum", ha="center", color=INK)
    path.set(xlabel="x", ylabel="y")
    curve.set(xlabel="Iteration", ylabel="Objective value (log scale)")
    curve.grid(color="#e3e9ef")
    for ax, title in [(path, "Accepted steps"), (curve, "Convergence")]:
        ax.set_title(title, loc="left", pad=10, color=INK, weight="bold")
    fig.legend(loc="upper left", bbox_to_anchor=(.035, .855), ncol=3, frameon=False,
               handlelength=3, fontsize=11)
    fig.savefig(OUT / "paths.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    benchmark()
    example()
