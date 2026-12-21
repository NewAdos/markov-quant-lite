import math
import unittest

from quant_sim.engine import (
    MarkovChain,
    expected_value,
    fractional_kelly,
    normalize_probabilities,
)


class TestQuantSimEngine(unittest.TestCase):
    def test_normalize_probabilities(self) -> None:
        fair_probs, overround = normalize_probabilities([2.0, 2.0])
        self.assertAlmostEqual(sum(fair_probs), 1.0, places=6)
        self.assertAlmostEqual(fair_probs[0], 0.5, places=6)
        self.assertAlmostEqual(overround, 0.0, places=6)

        fair_3way, margin = normalize_probabilities([2.10, 3.40, 3.60])
        self.assertAlmostEqual(sum(fair_3way), 1.0, places=6)
        self.assertGreater(margin, 0.0)

    def test_invalid_odds_raise(self) -> None:
        with self.assertRaises(ValueError):
            normalize_probabilities([1.0, 2.5])

    def test_markov_chain_deterministic_monte_carlo(self) -> None:
        chain = MarkovChain(
            states=["A", "B"],
            transition_matrix=[
                [0.8, 0.2],
                [0.4, 0.6],
            ],
        )
        dist_1 = chain.run_monte_carlo("A", steps=5, n_simulations=1000, seed=123)
        dist_2 = chain.run_monte_carlo("A", steps=5, n_simulations=1000, seed=123)
        self.assertEqual(dist_1, dist_2)
        self.assertTrue(math.isclose(sum(dist_1.values()), 1.0, abs_tol=1e-6))

    def test_invalid_transition_matrix_raises(self) -> None:
        with self.assertRaises(ValueError):
            MarkovChain(states=["A", "B"], transition_matrix=[[0.5, 0.1], [0.5, 0.5]])

    def test_expected_value_and_kelly(self) -> None:
        self.assertGreater(expected_value(0.55, 2.0), 0.0)
        self.assertGreater(fractional_kelly(0.55, 2.0, fraction=0.25), 0.0)
        self.assertEqual(fractional_kelly(0.30, 2.0, fraction=0.25), 0.0)


if __name__ == "__main__":
    unittest.main()
