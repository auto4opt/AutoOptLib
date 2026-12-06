"""Discrete resetting with one larger or smaller pulse after a fitness plateau."""

import numpy as np

from ._utils import _fitness_values
from .search_reset_n import _minimum_mutable_dimension, search_reset_n


def search_reset_adaptive(*args):
    mode = args[-1]
    if mode == "parameter":
        maximum = _minimum_mutable_dimension(args[0])
        return np.array([[1, maximum], [1, 100], [1, maximum]], dtype=float), None
    if mode == "parameter_type":
        return ["integer"] * 3, None
    if mode == "behavior":
        return ["", ""], None
    if mode != "execute":
        raise ValueError(f"Unsupported mode: {mode}")

    parents, problem, parameters, state, generation = args[:5]
    normal, patience, pulse = (1, 10, 4) if parameters is None else parameters
    state = {} if state is None else state
    # Event execution may call this stage repeatedly in the same generation.
    if state.get("reset_generation") != generation:
        population = state.get("_population_context", parents)
        scores, violations = _fitness_values(population)
        if violations is None:
            violations = np.zeros_like(scores)
        key = min(
            (bool(v > 0), float(v if v > 0 else f)) for f, v in zip(scores, violations)
        )
        previous = (
            state.get("reset_infeasible", True),
            state.get("reset_best", np.inf),
        )
        improved = "reset_best" not in state or key < previous
        if improved:
            state["reset_infeasible"], state["reset_best"] = key
        stale = 0 if improved else state["reset_stale"] + 1
        state["reset_pulse"] = stale >= patience
        state["reset_stale"] = 0 if state["reset_pulse"] else stale
        state["reset_generation"] = generation
    count = pulse if state["reset_pulse"] else normal
    return search_reset_n(parents, problem, [count], state, *args[4:])
