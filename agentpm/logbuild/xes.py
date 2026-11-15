"""Event-log construction (pipeline layer L3): the flat log, in XES.

Turns canonical traces into a flat event log with one trace per run. ``write_xes``
writes it as an XES file (IEEE 1849) with the standard library only, and
``to_rows`` returns the same events as row dicts for tabular tools; a pm4py
dataframe is available through ``to_pm4py_eventlog`` when pm4py and pandas are
installed.

The flat log keeps the steps the way the object-centric log in ``ocel.py`` does:
events issued together share ``time:timestamp``, and both logs give an event the
same time (``ocel.event_datetime``). Each event also carries ``step``, the label
of its step ("4a" and "4b" were issued together), and ``position``, its place in
the listing. The events of a trace are written in the listing order, so a tool
that breaks ties by file order reads the listing, while a tool that respects
ties can see the steps. Tools for flat logs read a trace as one sequence either
way, which ``experiments/partial_order.py`` measures for pm4py.

The XES file follows the XML Schema of IEEE 1849-2016 (xes-standard.org, version
of 15 April 2020): the attribute types string, date, int, float and boolean,
``xes.version`` as a decimal (1.0, as OpenXES writes it) and the namespace
http://www.xes-standard.org/. A trace holds the run's outcome as attributes and an
event its attributes (arguments, result, reasoning, ...). Like the OCEL log, the
trace leaves out what a benchmark prescribes for the task (``ocel.PRESCRIBED``,
the solution list), since that describes how the task should be solved and not
how the run went. XES has no null and no
nested value type, so a missing value (None) is left out and a list or dict is
written as JSON text, as in the OCEL log. A source attribute whose key the log
uses itself (``step``, ``position``, ``concept:name``, ...) is written with a
leading underscore, and ``agentpm.ingest.eventlog`` reads it back without one.
Newlines, tabs and the characters XML 1.0 cannot hold survive as character
references or as \\uXXXX text. Output is deterministic: the same traces give the
same bytes.
"""
from __future__ import annotations

import math
import re
from datetime import datetime
from typing import Any, Iterator

from ..model import Trace
from .ocel import _val, event_datetime, run_attributes

CASE = "case:concept:name"
ACTIVITY = "concept:name"
TIMESTAMP = "time:timestamp"
RESOURCE = "org:resource"
STEP = "step"
POSITION = "position"

#: keys the flat log uses itself, on events and on traces
RESERVED = frozenset({ACTIVITY, TIMESTAMP, RESOURCE, STEP, POSITION, "lifecycle:transition"})

XES_NAMESPACE = "http://www.xes-standard.org/"
_EXTENSIONS = [("Concept", "concept"), ("Time", "time"), ("Organizational", "org")]
_LONG = (-(2 ** 63), 2 ** 63 - 1)
_NOT_XML = re.compile("[\x00-\x08\x0b\x0c\x0e-\x1f\ud800-\udfff￾￿]")
_ESCAPES = {"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;",
            "\n": "&#10;", "\r": "&#13;", "\t": "&#9;"}
_ESCAPE = re.compile('[&<>"\n\r\t]')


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
    """Build a pm4py dataframe of the same rows. Requires the optional pm4py and pandas extras."""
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


# ------------------------------------------------------------------ XES file

def _text(value: str) -> str:
    value = _NOT_XML.sub(lambda m: "\\u%04x" % ord(m.group()), value)
    return _ESCAPE.sub(lambda m: _ESCAPES[m.group()], value)


def escape_key(key: str) -> str:
    """The key under which a source attribute is written: reserved keys get a leading underscore."""
    return "_" + key if key in RESERVED else key


def _attribute(key: str, value: Any) -> str | None:
    """One XES attribute element, or None for a value XES cannot hold (None)."""
    if value is None:
        return None
    if isinstance(value, bool):
        tag, text = "boolean", "true" if value else "false"
    elif isinstance(value, int) and _LONG[0] <= value <= _LONG[1]:
        tag, text = "int", str(value)
    elif isinstance(value, float):
        tag = "float"
        text = "NaN" if math.isnan(value) else ("INF" if value > 0 else "-INF") if math.isinf(value) else repr(value)
    elif isinstance(value, datetime):
        tag, text = "date", value.isoformat()
    else:
        v = _val(value)                       # JSON text for lists and dicts, as in the OCEL log
        tag, text = "string", v if isinstance(v, str) else str(v)
    return f'<{tag} key="{_text(key)}" value="{_text(text)}"/>'


def _attributes(items: dict[str, Any], indent: str) -> Iterator[str]:
    for key in sorted(items):
        element = _attribute(escape_key(key), items[key])
        if element is not None:
            yield indent + element


def xes_lines(traces: list[Trace]) -> Iterator[str]:
    """The XES document, line by line."""
    yield '<?xml version="1.0" encoding="UTF-8"?>'
    yield f'<log xes.version="1.0" xes.features="nested-attributes" xmlns="{XES_NAMESPACE}">'
    for name, prefix in _EXTENSIONS:
        yield f'\t<extension name="{name}" prefix="{prefix}" uri="{XES_NAMESPACE}{prefix}.xesext"/>'
    yield '\t<classifier name="Activity" keys="concept:name"/>'
    for t in traces:
        yield "\t<trace>"
        yield "\t\t" + _attribute(ACTIVITY, str(t.case_id))
        yield from _attributes(run_attributes(t.outcome), "\t\t")
        labels = t.step_labels()
        for pos, e in enumerate(t.ordered()):
            yield "\t\t<event>"
            yield "\t\t\t" + _attribute(ACTIVITY, str(e.activity))
            yield "\t\t\t" + _attribute(TIMESTAMP, event_datetime(e.timestamp))
            yield "\t\t\t" + _attribute(RESOURCE, str(e.resource))
            yield "\t\t\t" + _attribute(STEP, labels[pos])
            yield "\t\t\t" + _attribute(POSITION, pos)
            yield from _attributes(e.attributes or {}, "\t\t\t")
            yield "\t\t</event>"
        yield "\t</trace>"
    yield "</log>"


def write_xes(traces: list[Trace], path: str) -> int:
    """Write the flat log as an XES file; returns the number of events."""
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for line in xes_lines(traces):
            f.write(line + "\n")
    return sum(len(t.events) for t in traces)
