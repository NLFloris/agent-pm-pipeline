"""Event logs as a source (pipeline layer L1): XES and OCEL 2.0 back to canonical traces.

The pipeline writes both logs from its canonical traces (``agentpm.logbuild``).
This ingester reads them, and logs from other tools, back into canonical traces,
so that the engine, the report and the Judges run on a log exactly as on any
other source. Standard library only.

XES (IEEE 1849). One trace is one run, named by ``concept:name``. The trace's
other attributes become the outcome, and text that holds a JSON list or object is
decoded there. The pipeline's own logs hold no solution list
(``logbuild.ocel.PRESCRIBED``), so a check against it, or against a task type
read from it, runs on the source the log came from. An event's activity
is ``concept:name`` and its agent ``org:resource``. Events keep the order of the
file, which is the order of a trace in XES. The steps come from:

  1. ``time:timestamp``, when every event has one and the times never decrease
     in file order: events with an identical time form one step. The canonical
     timestamp is the time in epoch milliseconds, so writing the trace again
     gives the same times. If a ``step`` attribute is present and groups the
     events differently, the ``step`` attribute wins.
  2. otherwise the ``step`` attribute that the pipeline writes ("4a", "4b"),
  3. otherwise none: every event is its own step.

A log written by the pipeline carries both, and they agree. For a log from
another tool, reading a shared time as "issued together" is an assumption, and
the ingester says so in its notes. When events carry ``lifecycle:transition``,
only ``complete`` events (and events without a transition) are kept, so that an
activity is not counted once per transition. Globals give their default to an
event or trace that lacks the attribute. Event attributes keep their XES type,
and a key written with a leading underscore because the log uses it itself
(``_step``) is read back without it.

OCEL 2.0 (JSON). One case is one object of the case type, ``run`` by default,
which is the object the pipeline relates every event to. An event belongs to
every case object it relates to, its agent is the ``name`` of the object it
relates to with the qualifier ``executed_by``, and the attributes of the run
object become the outcome (the latest value of each, with JSON text decoded as
for XES). Events are ordered by time and then by the position in their
identifier, and an identical time is one step, as the pipeline writes them. An
OCEL log keeps no order of the runs themselves, so the cases come in the order
of their identifiers.

In both logs a nested value written as JSON text stays text on an event, since
neither format can say that it was JSON; the object rules decode it when they read
it. XES has no null, so an attribute that was None is absent after the round trip.
"""
from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

from ..logbuild.xes import RESERVED
from ..model import Event, Trace

_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
_ATTRIBUTE_TAGS = {"string", "date", "int", "float", "boolean", "id", "list", "container"}
_FRACTION = re.compile(r"(\.\d{6})\d+")
_STEP_NUMBER = re.compile(r"\d+")
_POSITION = re.compile(r":(\d+)$")


# ------------------------------------------------------------------ values

def parse_time(text: str) -> datetime:
    """An xs:dateTime as an aware datetime; a time without a zone is read as UTC."""
    s = text.strip().replace("Z", "+00:00").replace("z", "+00:00")
    s = _FRACTION.sub(r"\1", s)                    # Python reads at most microseconds
    dt = datetime.fromisoformat(s)
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def epoch_ms(dt: datetime) -> int:
    return (dt - _EPOCH) // timedelta(milliseconds=1)


def _decode(value: Any) -> Any:
    """Text that holds a JSON list or object, as that list or object (outcomes only)."""
    if isinstance(value, str) and value[:1] in ("[", "{"):
        try:
            parsed = json.loads(value)
        except ValueError:
            return value
        if isinstance(parsed, (list, dict)):
            return parsed
    return value


def _plain(value: Any) -> Any:
    """A value as the canonical trace holds it: dates as ISO text."""
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, list):
        return [_plain(v) for v in value]
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    return value


def _unescape(key: str) -> str:
    return key[1:] if key.startswith("_") and key[1:] in RESERVED else key


# ------------------------------------------------------------------ XES

def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _xes_value(el: ET.Element) -> Any:
    tag, text = _local(el.tag), el.get("value")
    if tag in ("string", "id"):
        return text
    if tag == "int":
        return int(text)
    if tag == "float":
        return float(text)
    if tag == "boolean":
        return text.strip().lower() in ("true", "1")
    if tag == "date":
        return parse_time(text)
    if tag == "list":
        values = next((c for c in el if _local(c.tag) == "values"), el)
        return [_xes_value(c) for c in values if _local(c.tag) in _ATTRIBUTE_TAGS]
    if tag == "container":
        return {c.get("key"): _xes_value(c) for c in el if _local(c.tag) in _ATTRIBUTE_TAGS}
    return text


def _xes_attributes(el: ET.Element, defaults: dict[str, Any]) -> dict[str, Any]:
    attrs = dict(defaults)
    for c in el:
        if _local(c.tag) in _ATTRIBUTE_TAGS and c.get("key") is not None:
            attrs[c.get("key")] = _xes_value(c)
    return attrs


def _groups(keys: list) -> list[int]:
    """Step index per event: a new step whenever the key differs from the previous one."""
    out, k = [], -1
    for i, key in enumerate(keys):
        if i == 0 or key != keys[i - 1]:
            k += 1
        out.append(k)
    return out


def _step_number(label: Any) -> Optional[int]:
    m = _STEP_NUMBER.match(str(label)) if label is not None else None
    return int(m.group()) if m else None


def ingest_xes(path: str, notes: Optional[list[str]] = None) -> list[Trace]:
    """Read an XES file into canonical traces, one per trace."""
    notes = notes if notes is not None else []
    defaults: dict[str, dict[str, Any]] = {"trace": {}, "event": {}}
    traces: list[Trace] = []
    dropped = assumed = from_step = without = disagree = non_monotone = 0
    root, depth = None, 0
    for kind, el in ET.iterparse(path, events=("start", "end")):   # one trace in memory at a time
        if kind == "start":
            depth += 1
            if depth == 1:
                root = el
                if _local(el.tag) != "log":
                    raise ValueError(f"{path}: not an XES log (root element <{_local(el.tag)}>)")
            continue
        depth -= 1
        if depth != 1:
            continue
        tag = _local(el.tag)
        if tag == "global":
            defaults.setdefault(el.get("scope", "event"), {}).update(_xes_attributes(el, {}))
        if tag != "trace":
            continue
        tr, n = el, len(traces)
        tattrs = _xes_attributes(tr, defaults["trace"])
        case_id = str(tattrs.pop("concept:name", f"trace_{n}"))
        outcome = {_unescape(k): _plain(_decode(v)) for k, v in tattrs.items()}

        raw = []
        for ev in (el for el in tr if _local(el.tag) == "event"):
            a = _xes_attributes(ev, defaults["event"])
            transition = a.get("lifecycle:transition")
            if transition is not None and str(transition).lower() != "complete":
                dropped += 1
                continue
            raw.append(a)

        times = [a.get("time:timestamp") for a in raw]
        labels = [a.get("step") for a in raw]
        timed = bool(raw) and all(isinstance(t, datetime) for t in times)
        monotone = timed and all(a <= b for a, b in zip(times, times[1:]))
        labelled = bool(raw) and all(_step_number(s) is not None for s in labels)
        if timed and not monotone:
            non_monotone += 1
        if monotone:
            stamps = [epoch_ms(t) for t in times]
            if labelled and _groups(stamps) != _groups([_step_number(s) for s in labels]):
                stamps, disagree = _groups([_step_number(s) for s in labels]), disagree + 1
                from_step += 1
            elif not labelled and len(set(stamps)) < len(stamps):
                assumed += 1
        elif labelled:
            stamps = _groups([_step_number(s) for s in labels])
            from_step += 1
        else:
            stamps = list(range(len(raw)))
            without += 1 if raw else 0

        events = []
        for i, a in enumerate(raw):
            position = a.get("position")
            attributes = {_unescape(k): _plain(v) for k, v in a.items()
                          if k not in RESERVED and not k.startswith("@@")}
            events.append(Event(activity=str(a.get("concept:name", "unknown")), timestamp=stamps[i],
                                resource=str(a.get("org:resource", "unknown")), attributes=attributes,
                                sequence=position if isinstance(position, int) else i))
        traces.append(Trace(case_id=case_id, events=events, outcome=outcome))
        root.clear()                                               # free the trace just read

    if root is None:
        raise ValueError(f"{path}: empty file")
    if dropped:
        notes.append(f"XES: {dropped} events with a lifecycle transition other than complete were left out, "
                     "so that an activity counts once")
    if assumed:
        notes.append(f"XES: in {assumed} runs without a step attribute, events with an identical time were "
                     "taken as issued together, which is an assumption for a log the pipeline did not write")
    if disagree:
        notes.append(f"XES: in {disagree} runs the step attribute and the timestamps group the events "
                     "differently; the step attribute was used")
    if non_monotone:
        notes.append(f"XES: in {non_monotone} runs the times decrease in file order; the file order was kept"
                     + (" and the steps came from the step attribute" if from_step else ""))
    if without:
        notes.append(f"XES: {without} runs have neither usable times nor a step attribute, "
                     "so every event is its own step")
    return traces


# ------------------------------------------------------------------ OCEL 2.0

def _latest(attributes: list[dict[str, Any]]) -> dict[str, Any]:
    """Object attributes in OCEL 2.0 carry a time; keep the latest value of each."""
    out: dict[str, tuple[str, Any]] = {}
    for a in attributes or []:
        t = str(a.get("time") or "")
        if a.get("name") not in out or t >= out[a["name"]][0]:
            out[a["name"]] = (t, a.get("value"))
    return {k: v for k, (_, v) in out.items()}


def ingest_ocel(path: str, case_type: str = "run", notes: Optional[list[str]] = None) -> list[Trace]:
    """Read an OCEL 2.0 JSON log into canonical traces, one per object of ``case_type``."""
    notes = notes if notes is not None else []
    with open(path, encoding="utf-8") as f:
        log = json.load(f)
    objects = {o["id"]: o for o in log.get("objects", [])}
    cases = sorted(oid for oid, o in objects.items() if o.get("type") == case_type)
    if not cases:
        types = sorted({o.get("type") for o in objects.values()})
        raise ValueError(f"{path}: no objects of type {case_type!r} to use as cases; object types: {types}")

    def agent_name(oid: str) -> str:
        name = _latest(objects.get(oid, {}).get("attributes", [])).get("name")
        return str(name) if name is not None else oid.split(":", 1)[-1]

    per_case: dict[str, list[tuple[datetime, int, int, dict[str, Any]]]] = {c: [] for c in cases}
    for i, e in enumerate(log.get("events", [])):
        rels = e.get("relationships", [])
        owners = [r["objectId"] for r in rels if objects.get(r["objectId"], {}).get("type") == case_type]
        if not owners:
            continue
        m = _POSITION.search(str(e.get("id", "")))
        for c in owners:
            per_case[c].append((parse_time(e["time"]), int(m.group(1)) if m else i, i, e))

    traces: list[Trace] = []
    for c in cases:
        rows = sorted(per_case[c], key=lambda r: (r[0], r[1], r[2]))
        events = []
        for seq, (time, _, _, e) in enumerate(rows):
            agent = next((r["objectId"] for r in e.get("relationships", []) if r.get("qualifier") == "executed_by"), None)
            events.append(Event(activity=str(e.get("type")), timestamp=epoch_ms(time),
                                resource=agent_name(agent) if agent else "unknown",
                                attributes={a["name"]: a.get("value") for a in e.get("attributes", [])},
                                sequence=seq))
        outcome = {k: _decode(v) for k, v in _latest(objects[c].get("attributes", [])).items()}
        traces.append(Trace(case_id=c, events=events, outcome=outcome))
    if case_type != "run":
        notes.append(f"OCEL: the log was flattened on the object type {case_type!r}, so an event related to "
                     "several such objects appears in each of their cases")
    return traces
