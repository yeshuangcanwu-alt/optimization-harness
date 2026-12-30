import unittest
from dataclasses import replace

import numpy as np

from algorithms import armijo_gradient_descent, feedback_armijo_gradient_descent
from problems import quadratic_problem, rosenbrock_problem
from verifier import verify_result


class HarnessTests(unittest.TestCase):
    def test_quadratic_gradient_matches_finite_difference(self):
        problem = quadratic_problem(17)
        x = np.array([0.3, -0.7])
        eps = 1e-6
        numerical = np.array([
            (problem.objective(x + eps * np.eye(2)[i])
             - problem.objective(x - eps * np.eye(2)[i])) / (2 * eps)
            for i in range(2)
        ])
        np.testing.assert_allclose(problem.gradient(x), numerical, rtol=1e-6, atol=1e-7)

    def test_feedback_armijo_converges_and_is_verified(self):
        problem = quadratic_problem(50)
        result = feedback_armijo_gradient_descent(problem, np.array([-3.0, 4.0]))
        self.assertEqual(result.status, "converged")
        self.assertTrue(verify_result(problem, result)["valid"])
        self.assertLess(result.grad_norm, 1e-6)

    def test_standard_armijo_decreases_rosenbrock_objective(self):
        problem = rosenbrock_problem()
        result = armijo_gradient_descent(problem, np.array([-1.2, 1.0]))
        self.assertTrue(all(
            later <= earlier + 1e-12
            for earlier, later in zip(result.objective_history, result.objective_history[1:])
        ))
        self.assertTrue(verify_result(problem, result)["valid"])

    def test_verifier_rejects_inconsistent_reported_objective(self):
        problem = quadratic_problem(4)
        result = armijo_gradient_descent(problem, np.array([0.0, 0.0]))
        tampered = replace(result, f=result.f + 1.0)
        self.assertFalse(verify_result(problem, tampered)["valid"])


if __name__ == "__main__":
    unittest.main()
