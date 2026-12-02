"""Ten repetitions of the engine's verdicts on the airline and retail runs of Claude Opus 4.5 (R4).

    python experiments/engine_repetitions.py > results/engine_repetitions.txt

Every repetition is a new Python process with another hash seed. It reads the published runs
again, checks each scorable run against the model of its task type and hashes every verdict
with its fitness and its violations. No model is called.
"""
from __future__ import annotations

import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [HERE, ROOT]
from data_dir import OPUS_AIRLINE   # noqa: E402

from agentpm.analysis.conformance import check   # noqa: E402
from agentpm.cli import load, load_task_types   # noqa: E402
from agentpm.evaluation import verdict_hash   # noqa: E402

REPETITIONS = 10
DOMAINS = ("airline", "retail")


def one(domain):
    traces = load(OPUS_AIRLINE.replace("_airline_", f"_{domain}_"), "tau2")
    pairs = load_task_types(os.path.join(ROOT, "examples", f"task_types_tau2_{domain}.json")).pairs(traces)
    flags = sum(1 for t, ref in pairs if not check(t, ref).compliant)
    print(len(pairs), flags, verdict_hash(pairs))


def main():
    for domain in DOMAINS:
        rows = []
        print(f"=== {domain}, Claude Opus 4.5")
        for i in range(REPETITIONS):
            out = subprocess.run([sys.executable, os.path.abspath(__file__), domain], check=True, text=True,
                                 stdout=subprocess.PIPE, env={**os.environ, "PYTHONHASHSEED": str(i)}).stdout.split()
            rows.append(tuple(out))
            print(f"  repetition {i + 1:2}: {out[0]} runs, {out[1]} flags, SHA-256 {out[2]}")
        print(f"  {REPETITIONS} repetitions give {len(set(rows))} distinct verdict hash(es)\n")


if __name__ == "__main__":
    one(sys.argv[1]) if len(sys.argv) > 1 else main()
