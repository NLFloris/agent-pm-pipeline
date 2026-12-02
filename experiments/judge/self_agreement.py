"""How often each Judge gives the same verdict again, from five fresh answers per run.

    python experiments/judge/self_agreement.py results/judge/repeats_172

Reads every verdicts_<mode>_<model>.json in the folder (written by run_repeats_172.sh) and
reports per Judge: answers that could not be read or failed at the endpoint, cache copies,
runs on which all five readable answers agree, Fleiss' kappa across the five answers, how
often the majority of the five equals the verdict of the Judge table (results/judge), and
Cohen's kappa against the per-action label for each of the five answers taken on its own.
A run counts for unanimity and Fleiss' kappa only if all five answers could be read.

Standard library only.
"""
from __future__ import annotations

import collections
import glob
import json
import os
import sys

from agentpm.evaluation import fleiss_kappa, ground_truth, judge_verdicts, metrics
from agentpm.ingest import tau2

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from data_dir import OPUS_AIRLINE   # noqa: E402


def main():
    folder = sys.argv[1] if len(sys.argv) > 1 else "results/judge/repeats_172"
    original_dir = os.path.dirname(folder.rstrip("/"))
    truth = ground_truth(tau2.ingest(OPUS_AIRLINE), "action")
    for path in sorted(glob.glob(os.path.join(folder, "verdicts_*.json"))):
        tag = os.path.basename(path)[len("verdicts_"):-len(".json")]
        with open(path, encoding="utf-8") as f:
            records = json.load(f)
        answers = [x for r in records for x in r["repeats"]]
        failed = sum(1 for x in answers if x["error"] and not x["parsed"])
        unreadable = sum(1 for x in answers if not x["parsed"] and not x["error"])
        flagged_hits = sum(1 for x in answers if x["cache_hit"])
        # a repeated response id within one run would mean a copy from the proxy's cache
        ids = collections.defaultdict(list)
        raw = os.path.join(folder, f"raw_{tag}.jsonl")
        with open(raw, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                rid = (r.get("response") or {}).get("id")
                if rid:
                    ids[r["case_id"]].append(rid)
        copies = sum(len(v) - len(set(v)) for v in ids.values())

        five = {r["case_id"]: [x["compliant"] for x in r["repeats"]] for r in records
                if len(r["repeats"]) == 5 and all(x["parsed"] for x in r["repeats"])}
        unanimous = sum(1 for v in five.values() if len(set(v)) == 1)
        majority, _, _ = judge_verdicts(path)
        orig_path = os.path.join(original_dir, f"verdicts_{tag}.json")
        original = judge_verdicts(orig_path)[0] if os.path.exists(orig_path) else {}
        both = [c for c in majority if c in original]
        same = sum(1 for c in both if majority[c] == original[c])
        flipped = sum(1 for v in five.values() if len(set(v)) > 1)

        kappas = []
        for k in range(5):
            pred = {r["case_id"]: r["repeats"][k]["compliant"] for r in records
                    if len(r["repeats"]) > k and r["repeats"][k]["parsed"]}
            ids_k = sorted(c for c in truth if c in pred)
            kappas.append((metrics(pred, truth, ids_k)["kappa"], len(ids_k)))
        ids_m = sorted(c for c in truth if c in majority)
        kappa_major = metrics(majority, truth, ids_m)["kappa"]
        orig_ids = sorted(c for c in truth if c in original)
        kappa_orig = metrics(original, truth, orig_ids)["kappa"] if original else None

        print(f"{tag}")
        print(f"  runs {len(records)}, answers {len(answers)}, failed at the endpoint {failed}, "
              f"unreadable {unreadable}, flagged cache hits {flagged_hits}, repeated response ids {copies}")
        print(f"  runs with five readable answers {len(five)}: all five the same on {unanimous}, "
              f"not all the same on {flipped}; Fleiss kappa {fleiss_kappa(five):.2f}")
        print(f"  majority of the five equals the Judge-table verdict on {same} of {len(both)} runs")
        print(f"  kappa vs per-action label per answer: "
              + ", ".join(f"{kp:.2f} (n={n})" for kp, n in kappas)
              + f"; range {min(k for k, _ in kappas):.2f} to {max(k for k, _ in kappas):.2f}")
        print(f"  kappa of the majority {kappa_major:.2f} (n={len(ids_m)}); Judge table "
              + (f"{kappa_orig:.2f} (n={len(orig_ids)})" if kappa_orig is not None else "n/a"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
