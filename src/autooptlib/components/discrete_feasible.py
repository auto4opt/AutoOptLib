"""Reusable proposal operators for finite per-variable feasible domains.

Operators consume ``problem.feasible_values`` and never evaluate or accept
solutions. Group reassignment additionally requires shared category labels.
Registration is explicit so existing experiment catalogues stay unchanged.
"""
from __future__ import annotations

import numpy as np

from .contracts import ComponentContract, ParameterSpec
from .extensions import ComponentResult, register_operator


def _domains(request):
    values = getattr(request.problem, "feasible_values", None)
    if values is None:
        raise ValueError("Finite-domain proposals require problem.feasible_values")
    if len(values) != request.decisions.shape[1]:
        raise ValueError("One feasible domain is required per decision variable")
    return values


def _reset_values(request, domains, row, indices):
    upper = getattr(request.problem, "zero_based_feasible_upper", None)
    if upper is not None:
        # Draw from [0, upper] excluding the current value, in index order.
        draws = request.rng.integers(upper[indices])
        row[indices] = draws + (draws >= row[indices])
    else:
        for i in indices:
            values = domains[i]
            row[i] = request.rng.choice(values[values != row[i]])


def feasible_reset_n(request):
    domains = _domains(request)
    rows = np.array(request.decisions, dtype=np.int64, copy=True)
    mutable = np.array([i for i, v in enumerate(domains) if len(v) > 1], dtype=int)
    count = min(len(mutable), max(1, int(round(request.parameters[0]))))
    for row in rows:
        indices = request.rng.choice(mutable, size=count, replace=False)
        _reset_values(request, domains, row, indices)
    return ComponentResult(rows, request.state)


def feasible_reset_rand(request):
    domains = _domains(request)
    rows = np.array(request.decisions, dtype=np.int64, copy=True)
    probability = request.parameters[0]
    mutable = np.fromiter((len(v) > 1 for v in domains), dtype=bool)
    for row in rows:
        indices = np.flatnonzero((request.rng.random(len(row)) < probability) & mutable)
        _reset_values(request, domains, row, indices)
    return ComponentResult(rows, request.state)


def feasible_enumerate(request):
    """Emit one queued neighbor per source row; all evaluations stay external.

    A cycle freezes a supplied parent and visits distinct alternatives of a
    bounded set of variables. The queue survives calls and FE interruptions.
    Thus even a one-offspring graph can enumerate more than one alternative.
    """
    domains = _domains(request)
    rows = np.array(request.decisions, dtype=np.int64, copy=True)
    state = request.state
    variable_count, value_limit, random_order = map(lambda x: int(round(x)), request.parameters)
    mutable = np.array([i for i, v in enumerate(domains) if len(v) > 1], dtype=int)
    if not len(mutable):
        return ComponentResult(rows, state)
    for row in rows:
        queue = state.get("moves", ())
        cursor = state.get("move_cursor", 0)
        if cursor >= len(queue):
            count = min(variable_count, len(mutable))
            if random_order:
                variables = request.rng.choice(mutable, count, replace=False)
            else:
                start = state.get("variable_cursor", 0)
                variables = mutable[(start + np.arange(count)) % len(mutable)]
                state["variable_cursor"] = (start + count) % len(mutable)
            state["anchor"] = row.copy()
            queue = []
            for i in variables:
                alternatives = domains[i][domains[i] != row[i]]
                if len(alternatives) > value_limit:
                    alternatives = request.rng.choice(alternatives, value_limit, replace=False)
                elif random_order:
                    alternatives = request.rng.permutation(alternatives)
                queue.extend((int(i), int(value)) for value in alternatives)
            state["moves"] = queue
            cursor = 0
        row[:] = state["anchor"]
        i, value = queue[cursor]
        row[i] = value
        state["move_cursor"] = cursor + 1
    return ComponentResult(rows, state)


def group_reassign(request):
    if not getattr(request.problem, "shared_categories", False):
        raise ValueError("Group reassignment requires shared category labels")
    domains = _domains(request)
    rows = np.array(request.decisions, dtype=np.int64, copy=True)
    fraction, existing_probability = request.parameters
    for row in rows:
        occupied = np.unique(row)
        source = request.rng.choice(occupied)
        members = np.flatnonzero(row == source)
        count = max(1, int(np.ceil(len(members) * fraction)))
        selected = request.rng.choice(members, count, replace=False)
        targets = domains[selected[0]]
        for i in selected[1:]:
            targets = np.intersect1d(targets, domains[i], assume_unique=True)
        targets = targets[targets != source]
        if request.rng.random() < existing_probability:
            targets = np.intersect1d(targets, occupied, assume_unique=True)
        if len(targets):
            row[selected] = request.rng.choice(targets)
    return ComponentResult(rows, request.state)


def register_feasible_operators(max_dimension=1024, max_domain_size=1024):
    """Register searchable controls, scaled to the declared training domain."""
    specs = (
        ("search_feasible_reset_n", feasible_reset_n,
         (ParameterSpec("count", 1, max_dimension, "integer", 1),)),
        ("search_feasible_reset_rand", feasible_reset_rand,
         (ParameterSpec("probability", 1 / max_dimension, 1, default=max(1 / max_dimension, 0.1)),)),
        ("search_feasible_enumerate", feasible_enumerate,
         (ParameterSpec("variable_count", 1, min(8, max_dimension), "integer", 1),
          ParameterSpec("value_limit", 1, max_domain_size, "integer", max_domain_size),
          ParameterSpec("random_order", 0, 1, "integer", 0))),
        ("search_group_reassign", group_reassign,
         (ParameterSpec("group_fraction", 1 / max_dimension, 1, default=1),
          ParameterSpec("existing_probability", 0, 1, default=0.5))),
    )
    for name, function, parameters in specs:
        register_operator(
            name, function,
            contract=ComponentContract(name, "search", parameters=parameters,
                                       problem_types=("discrete",)),
            search_bounds=tuple((p.lower, p.upper) for p in parameters),
            population_batch=True, replace_existing=True,
        )
    return tuple(name for name, _, _ in specs)
