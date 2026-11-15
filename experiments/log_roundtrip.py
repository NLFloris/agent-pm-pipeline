"""The event logs as input for the engine: canonical trace -> log -> canonical trace.

    python experiments/log_roundtrip.py [--xsd xes-ieee-1849-2016.xsd] > results/log_roundtrip.txt

The engine reads canonical traces. Since the pipeline's XES and OCEL logs keep the
steps, the outcome and the attributes, they can also be its input: the formats
`xes` and `ocel` read them back (agentpm.ingest.eventlog). Both logs leave out what
the benchmark prescribes for a task (agentpm.logbuild.ocel.PRESCRIBED: the solution
list and the benchmark's check of each action on it), since it describes how the
task should be solved and not how the run went. This script checks, for every
corpus the thesis uses and every tau2-bench submission, that the round trip loses
nothing else:

  shape     activity, agent, step and listing order of every event of every run
  outcome   the run's outcome without the solution list (XES leaves out None,
            since it has no null, and writes characters XML 1.0 cannot hold as
            \\uXXXX text)
  left out  no read-back run holds the solution list
  attrs     every event attribute, as both logs write it (lists and dicts as JSON
            text, characters XML 1.0 cannot hold as \\uXXXX text)
  again     XES: writing the read-back traces gives the same bytes;
            OCEL: building the log from the read-back traces gives the same log
            as building it from the original runs in the order of their
            identifiers (OCEL keeps no order of runs, and the builder dates a
            tool or agent object by the first run that uses it)
  verdicts  the engine's verdict and every violation, per run, for the normative
            airline model on the log alone, and for the per-task solution lists
            and the task-type models (whose type is read from the solution list)
            on the log with the solution list taken from the source again, by run
            identifier

It then reads the pipeline's XES and OCEL files with pm4py for the corpora of the
thesis (pm4py's directly-follows graph must equal the pipeline's graph over the
listing), and, with --xsd and lxml installed, validates every XES file against the
XML Schema of IEEE 1849-2016 from xes-standard.org. That schema declares no
namespace, so the namespace is removed before validating.
"""
from __future__ import annotations

import argparse
import dataclasses
import glob
import json
import os
import re
import sys
import tempfile
import time

from agentpm.analysis.conformance import check
from agentpm.analysis.discovery import directly_follows_flat
from agentpm.ingest import agenthallu, local_magentic, otel, tau2, traceelephant
from agentpm.ingest.claude_code import ClaudeCodeIngester
from agentpm.ingest.eventlog import ingest_ocel, ingest_xes
from agentpm.ingest.openai_agents import OpenAIAgentsIngester
from agentpm.logbuild.objects import builtin_rules
from agentpm.logbuild.ocel import PRESCRIBED, _val, build_ocel_from_traces
from agentpm.logbuild.xes import write_xes
from agentpm.model import Trace
from agentpm.reference import load_task_types
from data_dir import DATA, OPUS_AIRLINE, TAU2_SUBMISSIONS   # noqa: E402
from run_three_corpora import POLICY_REFERENCE, gold_reference   # noqa: E402

NOT_XML = re.compile("[\x00-\x08\x0b\x0c\x0e-\x1f\ud800-\udfff￾￿]")
TASK_TYPES = {d: load_task_types(f"examples/task_types_tau2_{d}.json") for d in ("airline", "retail")}
THESIS = {OPUS_AIRLINE, OPUS_AIRLINE.replace("_airline_", "_retail_")}


def shape(t):
    return [(e.activity, e.resource, k) for k, s in enumerate(t.steps()) for e in s]


def as_written(v):
    """A value as both logs hold it."""
    v = _val(v)
    return NOT_XML.sub(lambda m: "\\u%04x" % ord(m.group()), v) if isinstance(v, str) else v


def plain(v):
    return json.loads(json.dumps(v))


def verdict(t, ref):
    return dataclasses.asdict(check(t, ref))


def references(path):
    """(name, needs the solution list, function from a list of traces to
    [(case, verdict)]) for a tau2 file."""
    refs = [("solution list", True, lambda ts: [(t.case_id, verdict(t, gold_reference(t))) for t in ts
                                                if t.outcome.get("gold_actions")])]
    name = os.path.basename(path)
    if "_airline_" in name or name.startswith("airline_") or name.endswith("-airline.json"):
        refs.insert(0, ("normative", False, lambda ts: [(t.case_id, verdict(t, POLICY_REFERENCE)) for t in ts]))
    for d, tt in TASK_TYPES.items():
        if f"_{d}_" in name or name.startswith(f"{d}_") or name.endswith(f"-{d}.json"):
            refs.append(("task type", True, lambda ts, tt=tt: [(t.case_id, verdict(p, m)) for t, (p, m)
                                                               in zip([x for x in ts if tt.stated_type(x) or tt.solution(x)],
                                                                      tt.pairs(ts))]))
    return refs


def with_solution(back, traces):
    """The read-back runs with the solution list taken from the source again, by run identifier."""
    source = {t.case_id: t.outcome for t in traces}
    return [Trace(b.case_id, b.events, {**b.outcome, **{k: v for k, v in source[b.case_id].items() if k in PRESCRIBED}})
            for b in back]


class Tally:
    def __init__(self):
        self.n = {}

    def add(self, key, ok, total=1):
        a, b = self.n.get(key, (0, 0))
        self.n[key] = (a + ok, b + total)

    def text(self, key):
        a, b = self.n.get(key, (0, 0))
        return f"{a}/{b}" if a != b else f"all {b}"


def compare(traces, fmt, back, tally, ocel=None):
    by_case = {t.case_id: t for t in back}
    tally.add(f"{fmt} runs", sum(1 for t in traces if t.case_id in by_case), len(traces))
    for t in traces:
        b = by_case.get(t.case_id)
        if b is None:
            continue
        tally.add(f"{fmt} shape", shape(b) == shape(t))
        want = {k: plain(as_written(v) if fmt == "XES" and isinstance(v, str) else v)
                for k, v in t.outcome.items() if (fmt == "OCEL" or v is not None) and k not in PRESCRIBED}
        tally.add(f"{fmt} outcome", plain(b.outcome) == want)
        tally.add(f"{fmt} left out", not PRESCRIBED & set(b.outcome))
        same = all({k: as_written(v) for k, v in y.attributes.items() if v is not None or fmt == "OCEL"} ==
                   {k: as_written(v) for k, v in x.attributes.items() if v is not None or fmt == "OCEL"}
                   for x, y in zip(t.ordered(), b.ordered()))
        tally.add(f"{fmt} attrs", same)


def round_trip(name, traces, tmp, tally, refs=(), rules=(), xsd=None, pm4py_check=False, lines=None):
    xes_path, ocel_path = os.path.join(tmp, "log.xes"), os.path.join(tmp, "log.ocel.json")
    write_xes(traces, xes_path)
    ocel = build_ocel_from_traces(traces, object_rules=list(rules))
    with open(ocel_path, "w", encoding="utf-8") as f:
        json.dump(ocel, f, indent=1, sort_keys=True)
    via_xes, via_ocel = ingest_xes(xes_path), ingest_ocel(ocel_path)

    compare(traces, "XES", via_xes, tally)
    compare(traces, "OCEL", via_ocel, tally)
    again = os.path.join(tmp, "again.xes")
    write_xes(via_xes, again)
    with open(xes_path, "rb") as f1, open(again, "rb") as f2:
        tally.add("XES again", f1.read() == f2.read())
    by_id = sorted(traces, key=lambda t: t.case_id)
    tally.add("OCEL again", build_ocel_from_traces(via_ocel, object_rules=list(rules))
              == build_ocel_from_traces(by_id, object_rules=list(rules)))

    for ref_name, needs_solution, run in refs:
        direct = run(traces)
        for fmt, back in (("XES", via_xes), ("OCEL", via_ocel)):
            got = dict(run(with_solution(back, traces) if needs_solution else back))
            tally.add(f"verdicts {ref_name} {fmt}", sum(1 for c, v in direct if got.get(c) == v), len(direct))

    if xsd is not None:
        tally.add("XSD valid", xsd(xes_path))
    if pm4py_check:
        import pm4py
        log = pm4py.read_xes(xes_path)
        dfg, _, _ = pm4py.discover_dfg(log)
        flat = directly_follows_flat(traces)
        ocel_back = pm4py.read_ocel2_json(ocel_path)
        lines.append(f"  {name:34} pm4py.read_xes {len(log)} of {sum(len(t.events) for t in traces)} events, "
                     f"DFG {'equals' if dict(dfg) == dict(flat) else 'DIFFERS FROM'} the listing graph; "
                     f"pm4py.read_ocel2_json {len(ocel_back.events)} events")


def xsd_validator(path):
    try:
        from lxml import etree
    except ImportError:
        return None
    schema = etree.XMLSchema(etree.parse(path))

    def valid(xes_path):
        tree = etree.parse(xes_path)
        for el in tree.iter():
            if isinstance(el.tag, str) and el.tag.startswith("{"):
                el.tag = el.tag.split("}", 1)[1]
        etree.cleanup_namespaces(tree)
        ok = schema.validate(tree)
        if not ok:
            print("  XSD:", schema.error_log.last_error, file=sys.stderr)
        return ok
    return valid


def corpora():
    """(name, traces, references, object rules, read with pm4py) per corpus."""
    for path in sorted(glob.glob(f"{TAU2_SUBMISSIONS}/*/trajectories/*.json")):
        name = path.split("/submissions/")[1].split("/")[0] + "/" + os.path.basename(path)
        yield name, lambda p=path: tau2.ingest(p), references(path), builtin_rules("tau2"), path in THESIS
    others = [
        ("traceelephant magentic", lambda: traceelephant.ingest_dir(f"{DATA}/traceelephant/data/magentic-runs-gaia")),
        ("traceelephant swe-agent", lambda: traceelephant.ingest_dir(f"{DATA}/traceelephant/data/swe-agent-runs-swe-bench")),
        ("agenthallu magentic-one", lambda: agenthallu.ingest_dir(f"{DATA}/agenthallu/Magentic_One")),
        ("local magentic-one", lambda: local_magentic.ingest_dir("results/local")),
        ("local sub-agents", lambda: local_magentic.ingest_dir("results/local_subagents/runs")),
        ("otel live (AutoGen spans)", lambda: otel.ingest("results/otel_live/capture.jsonl")),
        ("claude code transcript", lambda: ClaudeCodeIngester().ingest("examples/claude_transcript_sample.jsonl")),
        ("openai agents sdk", lambda: OpenAIAgentsIngester().ingest("examples/openai_spans.jsonl")),
    ]
    for name, load in others:
        yield name, load, [], [], True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xsd", help="the XES schema from xes-standard.org, to validate every XES file")
    a = ap.parse_args()
    xsd = xsd_validator(a.xsd) if a.xsd else None
    start = time.time()
    total, pm_lines, rows = Tally(), [], []
    n_runs = n_events = 0
    with tempfile.TemporaryDirectory() as tmp:
        for name, load, refs, rules, pm in corpora():
            try:
                traces = load()
            except (FileNotFoundError, OSError):
                rows.append(f"  {name}: not found, skipped")
                continue
            tally = Tally()
            round_trip(name, traces, tmp, tally, refs, rules, xsd, pm, pm_lines)
            for k, (ok, n) in tally.n.items():
                total.add(k, ok, n)
            n_runs += len(traces)
            n_events += sum(len(t.events) for t in traces)
            bad = [k for k, (ok, n) in tally.n.items() if ok != n]
            rows.append(f"  {name:62} {len(traces):5} runs  " + ("ok" if not bad else "MISMATCH " + ", ".join(
                f"{k} {tally.text(k)}" for k in bad)))

    print("canonical trace -> XES / OCEL 2.0 -> canonical trace (agentpm.ingest.eventlog)")
    print(f"{n_runs} runs, {n_events} events, {len(rows)} corpora\n")
    print(f"({time.time() - start:.0f} s)", file=sys.stderr)
    keys = ["XES runs", "XES shape", "XES outcome", "XES left out", "XES attrs", "XES again",
            "OCEL runs", "OCEL shape", "OCEL outcome", "OCEL left out", "OCEL attrs", "OCEL again"]
    for k in keys:
        print(f"  {k:14} {total.text(k)}")
    print("\nverdicts identical to the direct route (runs); for the solution list and the task types,")
    print("the solution list is taken from the source again, since neither log holds it")
    for k in sorted(x for x in total.n if x.startswith("verdicts")):
        print(f"  {k[9:]:24} {total.text(k)}")
    if xsd is not None:
        print(f"\nXES files valid against the IEEE 1849-2016 schema: {total.text('XSD valid')}")
    print("\npm4py reads the files back")
    print("\n".join(pm_lines))
    print("\nper corpus")
    print("\n".join(rows))


if __name__ == "__main__":
    sys.exit(main())
