"""Numerical regression checks for degree-n Lagrange interpolation."""

import unittest

import numpy as np
from scipy.interpolate import BarycentricInterpolator

from lagrange_interp import lagrange_interpolate


class LagrangeTests(unittest.TestCase):
    def test_reproduces_polynomial_between_nodes(self):
        nodes = np.array([0.0, 0.3, 1.0, 2.1, 3.0])
        polynomial = lambda t: 2 * t**4 - 3 * t**2 + 0.7 * t - 8
        query = np.linspace(0, 3, 101)
        np.testing.assert_allclose(
            lagrange_interpolate(nodes, polynomial(nodes), query),
            polynomial(query), rtol=1e-12, atol=1e-12,
        )

    def test_agrees_with_scipy_on_well_conditioned_nodes(self):
        nodes = np.linspace(-1, 1, 12)
        values = np.exp(nodes) * np.cos(4 * nodes)
        query = np.linspace(-1, 1, 301)
        reference = BarycentricInterpolator(nodes, values)(query)
        np.testing.assert_allclose(
            lagrange_interpolate(nodes, values, query), reference,
            rtol=1e-12, atol=1e-12,
        )

    def test_agrees_with_independent_direct_basis_formula(self):
        nodes = np.array([0.0, 0.7, 1.5, 2.8, 4.4, 5.1, 6.0])
        values = np.random.default_rng(12).normal(size=len(nodes))
        query = np.linspace(nodes[0], nodes[-1], 121)
        expected = np.zeros_like(query)
        # Directly evaluate P(t) = sum_k L_{n,k}(t) f(t_k), without the
        # shared-product factorization or interval scaling used in production.
        n = len(nodes) - 1
        for k in range(n + 1):
            L_nk = np.ones_like(query)
            for i in range(n + 1):
                if i != k:
                    L_nk *= (query - nodes[i]) / (nodes[k] - nodes[i])
            expected += L_nk * values[k]
        np.testing.assert_allclose(
            lagrange_interpolate(nodes, values, query), expected,
            rtol=1e-12, atol=1e-12,
        )

    def test_returns_exact_values_at_nodes(self):
        nodes = np.linspace(0, 200, 80)
        values = np.random.default_rng(3).normal(size=len(nodes))
        np.testing.assert_array_equal(lagrange_interpolate(nodes, values, nodes), values)

    def test_preserves_high_degree_oscillations(self):
        nodes = np.linspace(-1, 1, 25)
        values = 1 / (1 + 25 * nodes**2)
        query = np.linspace(-1, 1, 1001)
        result = lagrange_interpolate(nodes, values, query)
        # Runge's phenomenon is a property of this polynomial, not a failed run.
        self.assertGreater(np.max(np.abs(result)), 100)
        self.assertTrue(np.all(np.isfinite(result)))

    def test_rejects_duplicate_nodes(self):
        with self.assertRaises(ValueError):
            lagrange_interpolate([0, 0, 1], [1, 2, 3], [0.5])


if __name__ == "__main__":
    unittest.main()
