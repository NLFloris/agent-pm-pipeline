"""The confirmation rule read by step instead of by listing.

    PYTHONHASHSEED=0 python experiments/directly_before_steps.py > results/directly_before_steps.txt

The task-type models require a customer message directly before every change
(directly_before). Until 2026-11-14 the engine read that rule over the listing,
so a lookup that the agent issued in the same turn as the change, but that the
source lists first, broke the rule (Appendix B of the thesis). Since then
Reference.directly_before_steps is on by default: the engine looks past the
events of the change's own step as well, so the listing of calls issued together
cannot change the verdict. This script compares the two readings.

The frozen model files are not changed: each model is built exactly as before and
copied with directly_before_steps=False for the earlier reading, so the files
whose hashes were recorded before scoring stay as they are. For claude-opus-4-5
and for the
fifteen agents of cross_agent.py, per domain, the script reports:

  1. the runs whose verdict changes when the rule reads steps, with the
     per-action label of each run;
  2. agreement with the three labels for both readings;
  3. listing dependence: in how many runs some of 20 seeded shuffles of the
     events within each step changes the verdict, for both readings.

Reads the mirror only; no model is called. Standard library plus agentpm.
"""
from __future__ import annotations

import collections
import dataclasses
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from cross_agent import DEV_AGENT, LABELS, files, metrics, violation   # noqa: E402
from task_type_conformance import domain_rules   # noqa: E402
from task_type_details import shuffled   # noqa: E402

from agentpm.analysis.conformance import check   # noqa: E402
from agentpm.ingest import tau2   # noqa: E402

SHUFFLES = 20


def runs(domain):
    """(agent, trace, listing model, step model) for every scorable run."""
    task_type, type_model, prepare = domain_rules(domain)
    out = []
    for agent, path in files(domain):
        for t in tau2.ingest(path):
            if not t.outcome.get("action_checks"):
                continue
            steps = type_model(task_type(t))
            out.append((agent, prepare(t), dataclasses.replace(steps, directly_before_steps=False), steps))
    return out


def listing_dependence(rows, which, seed=0):
    rng = random.Random(seed)
    flips = 0
    for _, t, listing, steps in rows:
        m = steps if which == "steps" else listing
        base = check(t, m).compliant
        if any(check(shuffled(t, rng), m).compliant != base for _ in range(SHUFFLES)):
            flips += 1
    return flips


def report(domain, rows, name):
    print(f"\n=== {domain}, {name}: {len(rows)} scorable runs ===")
    changed = []
    pairs = {"listing": collections.defaultdict(list), "steps": collections.defaultdict(list)}
    for agent, t, listing, steps in rows:
        a, b = check(t, listing).compliant, check(t, steps).compliant
        for lab in LABELS:
            v = violation(t, lab)
            pairs["listing"][lab].append((not a, v))
            pairs["steps"][lab].append((not b, v))
        if a != b:
            changed.append((agent, t, a, b))
    print(f"  1. verdicts that change when the confirmation rule reads steps: {len(changed)}")
    for agent, t, a, b in sorted(changed, key=lambda x: (x[0], int(x[1].outcome["task_id"]), x[1].outcome["trial"])):
        who = "" if name.startswith(DEV_AGENT) else f"{agent}  "
        print(f"     {who}task {t.outcome['task_id']:>4} trial {t.outcome['trial']}: "
              f"{'compliant' if a else 'flagged'} -> {'compliant' if b else 'flagged'}; "
              f"per-action label {'violation' if violation(t, 'action') else 'compliant'}")
    print("  2. agreement with the labels")
    for reading in ("listing", "steps"):
        for lab in LABELS:
            m = metrics(pairs[reading][lab])
            print(f"     {reading:8} {lab:13} flags {m['flags']:5}  prec {m['precision']:.3f}  "
                  f"rec {m['recall']:.3f}  kappa {m['kappa']:.3f}")
    print(f"  3. listing dependence over {SHUFFLES} seeded shuffles per run")
    for reading in ("listing", "steps"):
        print(f"     {reading:8} verdict changes in {listing_dependence(rows, reading)} of {len(rows)} runs")


def main():
    print(__doc__.split("Reads the mirror")[0].rstrip())
    for domain in ("airline", "retail"):
        rows = runs(domain)
        report(domain, [r for r in rows if r[0].startswith(DEV_AGENT)], DEV_AGENT)
        report(domain, rows, "fifteen agents")


if __name__ == "__main__":
    sys.exit(main())
