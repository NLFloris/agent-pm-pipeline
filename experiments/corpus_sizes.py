"""Runs and events of the tau2-bench corpora in the table of corpora of Section 5.

    python experiments/corpus_sizes.py > results/corpus_sizes.txt

Counts what the tau2 ingester makes of each corpus: the runs, and the events of the
canonical traces (tool calls and messages; tool results are stored on their calls).
The agents per domain are those of cross_agent.py, Claude Opus 4.5 included.
No model is called.
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cross_agent import DEV_AGENT, files   # noqa: E402

from agentpm.ingest import tau2   # noqa: E402


def main() -> int:
    for domain in ("airline", "retail"):
        total_runs = total_events = 0
        rows = []
        for agent, path in files(domain):
            traces = tau2.ingest(path)
            runs, events = len(traces), sum(len(t.events) for t in traces)
            total_runs, total_events = total_runs + runs, total_events + events
            rows.append((agent, runs, events))
        print(f"tau2-bench {domain}, {len(rows)} agents")
        for agent, runs, events in rows:
            mark = "  (main agent)" if agent.startswith(DEV_AGENT) else ""
            print(f"  {agent:45} runs {runs:5}  events {events:7}{mark}")
        print(f"  {'all agents':45} runs {total_runs:5}  events {total_events:7}")
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
