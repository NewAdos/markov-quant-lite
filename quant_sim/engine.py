from __future__ import annotations

import math
import random
from dataclasses import dataclass


def normalize_probabilities(decimal_odds: list[float]) -> tuple[list[float], float]:
    """Convert decimal odds to fair probabilities using proportional de-vigging.

    Args:
        decimal_odds: Sequence of decimal odds (each must be strictly greater than 1.0).

    Returns:
        A tuple of (fair_probabilities, overround_margin).
    """
    if not decimal_odds:
        raise ValueError("decimal_odds must not be empty.")
    if any(not math.isfinite(o) or o <= 1.0 for o in decimal_odds):
        raise ValueError("All decimal odds must be finite numbers greater than 1.0.")

    raw_implied = [1.0 / o for o in decimal_odds]
    total_implied = sum(raw_implied)
    overround = total_implied - 1.0
    fair_probs = [p / total_implied for p in raw_implied]
    return fair_probs, overround


def expected_value(fair_prob: float, decimal_odds: float) -> float:
    """Compute expected value (EV) for a single outcome."""
    if not (0.0 <= fair_prob <= 1.0):
        raise ValueError("fair_prob must be between 0.0 and 1.0.")
    if decimal_odds <= 1.0:
        raise ValueError("decimal_odds must be greater than 1.0.")
    return (fair_prob * decimal_odds) - 1.0


def fractional_kelly(
    fair_prob: float,
    decimal_odds: float,
    fraction: float = 0.25,
) -> float:
    """Compute non-negative fractional Kelly position size."""
    if not (0.0 <= fair_prob <= 1.0):
        raise ValueError("fair_prob must be between 0.0 and 1.0.")
    if decimal_odds <= 1.0:
        raise ValueError("decimal_odds must be greater than 1.0.")
    if not (0.0 < fraction <= 1.0):
        raise ValueError("fraction must be in (0.0, 1.0].")

    net_odds = decimal_odds - 1.0
    lose_prob = 1.0 - fair_prob
    full_kelly = ((net_odds * fair_prob) - lose_prob) / net_odds
    return max(0.0, full_kelly * fraction)


@dataclass(frozen=True)
class MarkovChain:
    """Discrete-time Markov chain with strict row-stochastic validation."""

    states: list[str]
    transition_matrix: list[list[float]]

    def __post_init__(self) -> None:
        n = len(self.states)
        if n == 0:
            raise ValueError("states must not be empty.")
        if len(set(self.states)) != n:
            raise ValueError("states must contain unique identifiers.")
        if len(self.transition_matrix) != n:
            raise ValueError("transition_matrix row count must match number of states.")

        for idx, row in enumerate(self.transition_matrix):
            if len(row) != n:
                raise ValueError(f"Row {idx} length must match number of states ({n}).")
            if any(p < 0.0 or not math.isfinite(p) for p in row):
                raise ValueError(f"Row {idx} contains negative or non-finite values.")
            if not math.isclose(sum(row), 1.0, abs_tol=1e-6):
                raise ValueError(f"Row {idx} probabilities must sum to 1.0 (got {sum(row):.6f}).")

    def _state_index(self, state: str) -> int:
        try:
            return self.states.index(state)
        except ValueError as exc:
            raise ValueError(f"Unknown state: {state!r}") from exc

    def simulate_path(
        self,
        initial_state: str,
        steps: int,
        rng: random.Random | None = None,
    ) -> list[str]:
        """Sample a single discrete-time state trajectory."""
        if steps < 0:
            raise ValueError("steps must be non-negative.")

        generator = rng or random.Random()
        current_idx = self._state_index(initial_state)
        path = [self.states[current_idx]]

        for _ in range(steps):
            weights = self.transition_matrix[current_idx]
            current_idx = generator.choices(range(len(self.states)), weights=weights, k=1)[0]
            path.append(self.states[current_idx])

        return path

    def run_monte_carlo(
        self,
        initial_state: str,
        steps: int,
        n_simulations: int = 10_000,
        seed: int | None = None,
    ) -> dict[str, float]:
        """Estimate terminal state probabilities via Monte Carlo rollouts."""
        if n_simulations <= 0:
            raise ValueError("n_simulations must be positive.")

        rng = random.Random(seed)
        counts = {state: 0 for state in self.states}

        for _ in range(n_simulations):
            terminal_state = self.simulate_path(initial_state, steps, rng=rng)[-1]
            counts[terminal_state] += 1

        return {state: count / n_simulations for state, count in counts.items()}
