# markov-quant-lite

A lightweight, zero-dependency Python toolkit for probabilistic modeling, discrete-time Markov chain simulations, Monte Carlo terminal-state estimation, and implied-probability calibration (de-vigging).

## Why This Exists
Many quantitative modeling workflows rely on heavy scientific stacks just to validate transition matrices, remove overround margins from decimal odds, or run reproducible Monte Carlo rollouts. `markov-quant-lite` provides clean, deterministic, standard-library-only primitives that solo researchers and developers can audit, fork, and integrate directly.

## Features
- **Implied Probability Calibration:** Proportional de-vigging and overround (margin) extraction from decimal odds.
- **Discrete-Time Markov Engine:** Strict row-stochastic validation and reproducible path sampling via seeded RNGs.
- **Monte Carlo Estimator:** Fast terminal-state distribution estimation across configurable simulation counts.
- **Risk & Expectancy Primitives:** Expected Value (+EV) calculation and Fractional Kelly sizing with non-negative clamping.

## Quick Start

```python
from quant_sim.engine import (
    MarkovChain,
    expected_value,
    fractional_kelly,
    normalize_probabilities,
)

# 1. Remove bookmaker margin (de-vig)
fair_probs, overround = normalize_probabilities([2.10, 3.40, 3.60])
print(f"Fair probabilities: {[round(p, 4) for p in fair_probs]} (Margin: {overround:.2%})")

# 2. Run a seeded Monte Carlo simulation over a 3-state Markov chain
chain = MarkovChain(
    states=["State_A", "State_B", "State_C"],
    transition_matrix=[
        [0.65, 0.25, 0.10],
        [0.20, 0.55, 0.25],
        [0.15, 0.30, 0.55],
    ],
)

distribution = chain.run_monte_carlo(
    initial_state="State_A",
    steps=10,
    n_simulations=10_000,
    seed=42,
)
print("Terminal distribution:", distribution)

# 3. Evaluate EV and Fractional Kelly stake
ev = expected_value(fair_prob=0.52, decimal_odds=2.05)
stake = fractional_kelly(fair_prob=0.52, decimal_odds=2.05, fraction=0.25)
print(f"EV: {ev:.2%}, 1/4 Kelly Stake: {stake:.2%}")
```

## Running Tests

```bash
python -m unittest discover -s tests
```

## Roadmap
- Shin and power-method de-vigging estimators
- Structured JSON/CSV schema validation adapters for odds ingestion
- CLI runner for batch simulation exports
- Expanded property-based test coverage

## License
MIT
