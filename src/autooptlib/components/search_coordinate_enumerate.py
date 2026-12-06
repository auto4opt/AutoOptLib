"""Enumerate other integer values of one coordinate of a frozen parent."""

import numpy as np

from ._utils import decision_matrix, flex_get


def search_coordinate_enumerate(*args):
    mode = args[-1]
    if mode == "parameter":
        return None, None
    if mode == "behavior":
        return ["LS", ""], None
    if mode != "execute":
        raise ValueError(f"Unsupported mode: {mode}")

    parents, problem, _, state = args[:4]
    rows = decision_matrix(parents, dtype=np.int64).copy()
    lower, upper = np.asarray(flex_get(problem, "bound"), dtype=np.int64)
    mutable = np.flatnonzero(lower < upper)
    state = {} if state is None else state
    if not len(mutable):
        return rows, state

    # One output per input slot. Continue an unfinished coordinate even if
    # selection supplies different parents on the next call.
    position = state.get("enum_position", 0)
    anchor = state.get("enum_anchor")
    value = state.get("enum_value")
    for row in rows:
        column = mutable[position]
        if anchor is None:
            anchor = row.copy()
            value = int(lower[column])
        if value is None:
            raise ValueError("Coordinate enumeration anchor has no saved value")
        if value == anchor[column]:
            value += 1
        row[:] = anchor
        row[column] = value
        if value == int(upper[column]) or (
            value + 1 == int(upper[column]) == anchor[column]
        ):
            position = (position + 1) % len(mutable)
            anchor = value = None
        else:
            value += 1
    state.update(enum_position=position, enum_anchor=anchor, enum_value=value)
    return rows, state
