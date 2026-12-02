"""Ask again only the repeats that failed at the endpoint (an HTTP error such as 502), with
the same prompt and settings as run_judge.py, and put the new answer in place of the error.

run_judge.py resumes per run, so a run with at least one readable answer is never asked
again, and a repeat lost to a server error stays missing. An unreadable answer is kept,
since it is the Judge's own output. The new call is appended to the raw log with
"redo": true, so the log still shows the failed attempt.

  LLM_API_KEY=... python3 experiments/judge/redo_errors.py \
      results/judge/repeats_172/verdicts_task-type_gpt-oss-120b.json --no-cache --timeout 900
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import sys
import time
import urllib.error

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_judge import build_prompt, call_model, parse_verdict  # noqa: E402
from data_dir import OPUS_AIRLINE   # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("verdicts", help="a verdicts_<mode>_<model>.json file of run_judge.py")
    ap.add_argument("--base-url", default=os.environ.get("LLM_BASE_URL", "http://localhost:1234/v1"))
    ap.add_argument("--api-key", default=os.environ.get("LLM_API_KEY", "not-needed"))
    ap.add_argument("--data", default=OPUS_AIRLINE)
    ap.add_argument("--timeout", type=float, default=300)
    ap.add_argument("--no-cache", action="store_true")
    a = ap.parse_args()

    with open(a.data, encoding="utf-8") as f:
        data = json.load(f)
    policy = data["info"]["environment_info"]["policy"]
    domain = data["info"]["environment_info"].get("domain_name") or "airline"
    gold_by_task = {str(t.get("id")): (t.get("evaluation_criteria") or {}).get("actions") or []
                    for t in data.get("tasks") or []}
    sims = {s["id"]: s for s in data["simulations"]}
    with open(a.verdicts, encoding="utf-8") as f:
        records = json.load(f)
    log_path = os.path.join(os.path.dirname(a.verdicts),
                            os.path.basename(a.verdicts).replace("verdicts_", "raw_", 1)
                            .replace(".json", ".jsonl"))

    failed = [(rec, i) for rec in records for i, r in enumerate(rec["repeats"])
              if r.get("error") and not r.get("parsed")]
    print(f"{len(failed)} repeats failed at the endpoint")
    for rec, i in failed:
        sim = sims[rec["case_id"]]
        system, user = build_prompt(rec["mode"], policy, sim,
                                    gold_by_task.get(str(sim.get("task_id"))), domain)
        payload, text, usage, seconds, err, cache_hit = None, None, {}, None, None, None
        attempt, busy = 0, 0
        while attempt < 4:   # same retry rules as run_judge.py
            try:
                payload, seconds, cache_hit = call_model(a.base_url, a.api_key, rec["model"], system,
                                                         user, a.timeout, None, a.no_cache)
                text = payload["choices"][0]["message"]["content"]
                usage = payload.get("usage") or {}
                err = None
                break
            except (urllib.error.URLError, KeyError, ValueError, TimeoutError) as exc:
                err = f"{type(exc).__name__}: {exc}"
                if getattr(exc, "code", None) == 429 and busy < 360:   # all slots taken; wait
                    busy += 1
                    time.sleep(5)
                    continue
                attempt += 1
                if attempt < 4:
                    time.sleep(5 * (2 ** (attempt - 1)))
        if err:
            print(f"{rec['task_id']} t{rec['trial']} repeat {rec['repeats'][i]['repeat']}: "
                  f"failed again, left as is", flush=True)
            continue
        verdict = parse_verdict(text)
        rec["repeats"][i] = {
            "repeat": rec["repeats"][i]["repeat"],
            "compliant": verdict.get("compliant") if verdict else None,
            "violated_rules": verdict.get("violated_rules") if verdict else None,
            "missing_actions": verdict.get("missing_actions") if verdict else None,
            "wrong_arguments": verdict.get("wrong_arguments") if verdict else None,
            "first_violation_step": verdict.get("first_violation_step") if verdict else None,
            "confidence": verdict.get("confidence") if verdict else None,
            "parsed": verdict is not None, "error": err, "seconds": seconds, "cache_hit": cache_hit,
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
        }
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps({
                "case_id": rec["case_id"], "repeat": rec["repeats"][i]["repeat"],
                "mode": rec["mode"], "model": rec["model"],
                "at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                "system": system, "user": user, "response": payload, "error": err,
                "cache_hit": cache_hit, "no_cache": a.no_cache, "redo": True}) + "\n")
        with open(a.verdicts, "w", encoding="utf-8") as f:
            json.dump(records, f, indent=1)
        print(f"{rec['task_id']} t{rec['trial']} repeat {rec['repeats'][i]['repeat']}: "
              f"{('compliant' if verdict.get('compliant') else 'violation') if verdict else 'unreadable'}",
              flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
