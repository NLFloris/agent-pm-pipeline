"""Event-log construction (pipeline layer L3).

Turns canonical traces into a tabular event log. A dependency-free path returns a
list of row dicts using XES-style column names. A pm4py path (XES export,
alignment-based conformance) is available when pm4py and pandas are installed.

The flat log keeps the steps the way the object-centric log in ``ocel.py`` does:
events issued together share ``time:timestamp``, and both logs give an event the
same time (``ocel.event_datetime``). Each row also carries ``step``, the label of
its step ("4a" and "4b" were issued together), and ``position``, its place in
the listing. The rows of a case are written in the listing order, so a tool that
breaks ties by file order reads the listing, while a tool that respects ties can
see the steps. Tools for flat logs read a case as one sequence either way, which
``experiments/partial_order.py`` measures for pm4py.
"""
from __future__ import annotations

from typing import Any

from ..model import Trace
from .ocel import event_datetime

CASE = "case:concept:name"
ACTIVITY = "concept:name"
TIMESTAMP = "time:timestamp"
RESOURCE = "org:resource"
STEP = "step"
POSITION = "position"


def to_rows(traces: list[Trace]) -> list[dict[str, Any]]:
    """Flatten traces into XES-style event rows, in the listing order of each case,
    with the time of the step, the step label and the position."""
    rows: list[dict[str, Any]] = []
    for t in traces:
        labels = t.step_labels()
        for pos, e in enumerate(t.ordered()):
            rows.append({
                CASE: t.case_id,
                ACTIVITY: e.activity,
                TIMESTAMP: event_datetime(e.timestamp),
                RESOURCE: e.resource,
                STEP: labels[pos],
                POSITION: pos,
            })
    return rows


def to_pm4py_eventlog(traces: list[Trace]):
    """Build a pm4py event log. Requires the optional pm4py and pandas extras."""
    try:
        import pandas as pd
        import pm4py
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "pm4py and pandas are required for the pm4py path. "
            "Install with 'pip install agent-pm-pipeline[pm]'."
        ) from exc
    return pm4py.format_dataframe(
        pd.DataFrame(to_rows(traces)), case_id=CASE, activity_key=ACTIVITY, timestamp_key=TIMESTAMP
    )
