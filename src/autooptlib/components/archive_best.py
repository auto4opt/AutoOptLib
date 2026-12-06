"""Python translation of archive_best."""

from __future__ import annotations

from itertools import chain

from ..utils._constraint_order import solution_key


def archive_best(*args):
    mode = args[-1]
    if mode == "execute":
        previous = args[1] if len(args) > 2 and args[1] is not None else ()
        try:
            candidates = iter(args[0])
        except TypeError as exc:
            raise ValueError("Population must contain iterable fitness information") from exc
        best = min(chain(previous, candidates), key=solution_key, default=None)
        return ([] if best is None else [best]), None

    if mode == "parameter":
        return None, None

    if mode == "behavior":
        return ["", ""], None

    raise ValueError(f"Unsupported mode: {mode}")
