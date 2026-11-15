"""What discovery does with the partial order, measured.

    python experiments/partial_order.py --data ~/Downloads --out results

The canonical trace keeps the partial order: tool calls a model issued in one
turn share a timestamp. Both logs keep it too, the XES export as identical
times plus a step attribute and the OCEL 2.0 log as identical times. This
script asks whether the discovery algorithms respect it, on tau2-bench airline,
tool events only. Four directly-follows graphs are built from the same 200 runs:

  flat (pipeline)       consecutive pairs over the serialisation
  partial (pipeline)    pairs from one step to the next; concurrent events
                        never follow each other
  pm4py DFG             pm4py.discover_dfg on the pipeline's XES file, read back
  pm4py OC-DFG          pm4py.discover_ocdfg on the OCEL 2.0 file, read back,
                        run object

If an algorithm serialises, its edge multiset equals the flat one and it counts
every within-turn pair as a succession. The output says which of the four do.
It then counts the ties in the two files as pm4py reads them, and repeats both
pm4py graphs on the same runs with the listing reversed inside every step: an
algorithm that used the steps would return the same graph, one that follows the
listing returns the flat graph of the reversed runs.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
import tempfile

import pm4py

from agentpm.analysis.discovery import (concurrency_summary, concurrent_pairs,
                                        directly_follows, directly_follows_flat)
from agentpm.ingest import tau2
from agentpm.logbuild.objects import BUILTIN
from agentpm.logbuild.ocel import build_ocel_from_traces
from agentpm.logbuild.xes import to_pm4py_eventlog
from agentpm.model import Trace
from data_dir import DATA   # noqa: E402

MESSAGES = {"assistant_message", "user_message"}


def tool_only(traces):
    return [Trace(t.case_id, [e for e in t.events if e.activity not in MESSAGES], t.outcome) for t in traces]


def reverse_within_steps(traces):
    """The same runs, listed with the events of every step in reverse order."""
    out = []
    for t in traces:
        events = [e for step in t.steps() for e in reversed(step)]
        out.append(Trace(t.case_id, [dataclasses.replace(e, sequence=i) for i, e in enumerate(events)], t.outcome))
    return out


def write_xes(traces, path):
    pm4py.write_xes(to_pm4py_eventlog(traces), path)


def write_ocel(traces, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(build_ocel_from_traces(traces, object_rules=BUILTIN["tau2"]), f, indent=1, sort_keys=True)


def read_xes(path):
    return pm4py.read_xes(path)


def pm4py_xes_dfg(log):
    dfg, _, _ = pm4py.discover_dfg(log)
    return {k: int(v) for k, v in dfg.items()}


def pm4py_ocdfg(ocel):
    ocdfg = pm4py.discover_ocdfg(ocel)
    couples = ocdfg["edges"]["event_couples"].get("run", {})
    return {k: len(v) for k, v in couples.items()}


def xes_ties(log):
    """Events whose time equals that of an earlier event of the same case."""
    sizes = log.groupby(["case:concept:name", "time:timestamp"]).size()
    return int((sizes - 1).sum()), len(log)


def ocel_ties(ocel):
    """Events whose time equals that of an earlier event of the same run."""
    rel = ocel.relations[ocel.relations[ocel.object_type_column] == "run"]
    sizes = rel.groupby([ocel.object_id_column, ocel.event_timestamp]).size()
    return int((sizes - 1).sum()), len(rel)


def compare(name, edges, flat, partial, within):
    total = sum(edges.values())
    same_as_flat = edges == flat
    same_as_partial = edges == partial
    within_counted = sum(min(edges.get(k, 0), n) for k, n in within.items()) if not same_as_partial else 0
    verdict = "serialises (equals the flat DFG)" if same_as_flat else (
        "respects the partial order (equals the pipeline's)" if same_as_partial else "neither")
    return f"  {name:22} {len(edges):3} distinct edges, {total:5} relations   {verdict}" + (
        f"; {within_counted} relations are within-turn pairs" if within_counted else "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    path = os.path.join(a.data, "tau-data/tau2-bench/submissions/claude-opus-4-5_sierra_2026-02-26",
                        "trajectories/claude-opus-4-5_high_airline_gpt-5.2_4trials.json")
    traces = tool_only(tau2.ingest(path))
    lines = []
    s = concurrency_summary(traces)
    lines.append(f"tau2-bench airline, {s['traces']} runs, tool events only")
    lines.append(f"  runs with at least one turn of several calls: {s['traces_with_concurrency']}")
    lines.append(f"  steps {s['steps']}, of which {s['steps_with_more_than_one_event']} hold more than one "
                 f"event (largest {s['largest_step']})")
    lines.append(f"  flat succession relations {s['flat_edges']}, of which {s['within_step_pairs']} are "
                 f"within-turn pairs ({s['within_step_pairs'] / s['flat_edges']:.0%})")
    lines.append(f"  partial-order succession relations {s['partial_order_edges']}")

    flat = directly_follows_flat(traces)
    partial = directly_follows(traces)
    within = concurrent_pairs(traces)
    only_flat = sorted(set(flat) - set(partial))
    lines.append(f"  distinct edges: flat {len(flat)}, partial {len(partial)}, "
                 f"{len(only_flat)} exist only because of serialisation: {only_flat}")

    ocel_dir = os.path.join(a.out, "ocel")
    os.makedirs(ocel_dir, exist_ok=True)
    ocel_path = os.path.join(ocel_dir, "tau2_airline.ocel.json")
    if not os.path.exists(ocel_path):
        write_ocel(traces, ocel_path)

    rev = reverse_within_steps(traces)
    flat_rev, partial_rev, within_rev = directly_follows_flat(rev), directly_follows(rev), concurrent_pairs(rev)
    with tempfile.TemporaryDirectory() as tmp:
        write_xes(traces, os.path.join(tmp, "listed.xes"))
        write_xes(rev, os.path.join(tmp, "reversed.xes"))
        write_ocel(rev, os.path.join(tmp, "reversed.ocel.json"))
        xes, xes_rev = read_xes(os.path.join(tmp, "listed.xes")), read_xes(os.path.join(tmp, "reversed.xes"))
        ocel, ocel_rev = (pm4py.read_ocel2_json(ocel_path),
                          pm4py.read_ocel2_json(os.path.join(tmp, "reversed.ocel.json")))

    lines.append("\nfour directly-follows graphs from the same runs")
    lines.append(compare("flat (pipeline)", flat, flat, partial, within))
    lines.append(compare("partial (pipeline)", partial, flat, partial, within))
    lines.append(compare("pm4py discover_dfg", pm4py_xes_dfg(xes), flat, partial, within) + "   (XES file)")
    lines.append(compare("pm4py discover_ocdfg", pm4py_ocdfg(ocel), flat, partial, within) + "   (OCEL file)")

    n_tied, n = xes_ties(xes)
    lines.append("\nwhat the files hold, as pm4py reads them back")
    lines.append(f"  XES   {n_tied} of {n} events share their time with an earlier event of the same run; "
                 f"attributes: {', '.join(k for k in ('step', 'position') if k in xes.columns) or 'none'}")
    n_tied, n = ocel_ties(ocel)
    lines.append(f"  OCEL  {n_tied} of {n} events share their time with an earlier event of the same run")
    lines.append(f"  canonical traces: {s['steps']} steps over {sum(len(t.events) for t in traces)} events, "
                 f"so {sum(len(t.events) for t in traces) - s['steps']} events share a step with an earlier one")

    lines.append("\nthe same runs with the listing reversed inside every step")
    lines.append(f"  partial (pipeline)     {'unchanged' if partial_rev == partial else 'CHANGED'}")
    lines.append(f"  flat (pipeline)        {'unchanged' if flat_rev == flat else 'changed'}")
    lines.append(compare("pm4py discover_dfg", pm4py_xes_dfg(xes_rev), flat_rev, partial, within_rev)
                 + ("   changed" if pm4py_xes_dfg(xes_rev) != pm4py_xes_dfg(xes) else "   unchanged"))
    lines.append(compare("pm4py discover_ocdfg", pm4py_ocdfg(ocel_rev), flat_rev, partial, within_rev)
                 + ("   changed" if pm4py_ocdfg(ocel_rev) != pm4py_ocdfg(ocel) else "   unchanged"))
    lines.append("  (\"the flat DFG\" is now the flat graph of the reversed listing)")

    lines.append("\nReading: both files hold the steps as identical times, and the XES file also as an")
    lines.append("attribute. Neither pm4py algorithm uses them: both sort by time, keep the file order")
    lines.append("for ties and count consecutive pairs, so reversing the listing inside a step changes")
    lines.append("their graphs and leaves the graph over the steps as it is. Respecting the partial order")
    lines.append("needs the discovery to read steps, which the pipeline's own DFG does. The verdicts that")
    lines.append("flip under reshuffling (experiments/run_three_corpora.py) are the conformance-side cost")
    lines.append("of the same serialisation.")

    text = "\n".join(lines)
    print(text)
    with open(os.path.join(a.out, "partial_order.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    sys.exit(main())
