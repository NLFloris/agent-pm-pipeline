"""Two Judges and the engine, on airline and retail, against three labels.

    python experiments/judge/compare_judges.py > results/judge/two_judges.txt

The second Judge (glm-5.3-flash) validates the first (gpt-oss:120b): if the two
agree with each other and land in the same place against the labels, the Judge
results are not an artefact of one model. glm judged every airline run and a
stratified sample of 120 retail runs (sample_runs.py), because the proxy serves
it one request at a time; on retail every method is therefore also scored on
those 120 runs alone, so that all of them are compared on the same runs.

Reported per domain and label: alignment of each method (bootstrap 95% interval
on kappa, drawing single runs and, below it, whole tasks, since the
runs repeat each task), McNemar of the engine against each Judge, the two Judges' agreement
with each other per condition, the violations the engine flags and the
output-only Judge passes, how often that Judge flags the violations the engine
misses and the runs the label calls compliant, what the policy Judges cite on
runs the label calls compliant, and cost. Self-agreement (five fresh samples per run, cache
off) is reported from results/judge/self_agreement.

The overlap section (added 2026-11-15) counts, on the runs both scored, which
per-action violations the engine and each policy Judge flag: the engine only,
the Judge only, both or neither, split by the kinds of miss_reasons.py, the same
for the false alarms on compliant runs, and the union, a run flagged as soon as
either method flags it. It uses only the verdicts that exist.

The same-question section (added 2026-11-15) scores every method, the per-task
model included, on the one question the engine can answer: is a listed action
missing? The task-type condition, a Judge given the engine's own task-type model
in words (run_judge.py --mode task-type), is read like the other conditions as
soon as its verdict file exists.

A verdict the Judge returned as malformed JSON counts as not judged, so n
differs per method; that rate is reported too.
"""
from __future__ import annotations

import collections
import glob
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
from evaluate import (bootstrap, fleiss_kappa, ground_truth, judge_verdicts, mcnemar, metrics,   # noqa: E402
                      pm_verdicts, verdict_cost)
from miss_reasons import group   # noqa: E402
from task_type_conformance import DEFAULT_DATA   # noqa: E402

from agentpm.evaluation import task_clusters   # noqa: E402
from agentpm.ingest import tau2   # noqa: E402

DOMAINS = {
    "airline": {"judge": "results/judge", "pm": "results/task_type_conformance.json", "sample": None},
    "retail": {"judge": "results/judge/retail", "pm": "results/task_type_conformance_retail.json",
               "sample": "results/judge/retail/sample_120.json"},
}
LABELS = ("action", "action-or-db", "reward")
CONDITIONS = ("gold-actions", "full", "output-only", "task-type", "task-type-args", "task-type-request")
SHOWN = {"gold-actions": "required actions", "full": "policy", "output-only": "output only",
         "task-type": "task type", "task-type-args": "task type and arguments",
         "task-type-request": "task type and request"}
CONDITION_OF = {shown: cond for cond, shown in SHOWN.items()}
JUDGES = ("gpt-oss-120b", "glm-5-3-flash")


# Rules the policy Judge cites, grouped by keyword. The Judge words the same rule
# differently from run to run, so exact strings undercount; a run counts once
# per theme. Patterns follow the policy's own wording.
THEMES = [("unsupported information", r"information|knowledge|make up"),
          ("transfer to a human agent", r"transfer"),
          ("one tool call at a time", r"one tool call|at a time|same time|simultaneous")]

def cohen(a, b, ids):
    """Agreement of two verdict sets with each other, chance-corrected."""
    n = len(ids)
    if not n:
        return None, 0
    agree = sum(1 for i in ids if a[i] == b[i]) / n
    pa, pb = sum(1 for i in ids if a[i]) / n, sum(1 for i in ids if b[i]) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return ((agree - pe) / (1 - pe) if pe < 1 else 1.0), n


def load(domain):
    cfg = DOMAINS[domain]
    traces = tau2.ingest(DEFAULT_DATA[domain])
    with open(cfg["pm"], encoding="utf-8") as f:
        methods = {"engine, task type": {r["case_id"]: bool(r["compliant"]) for r in json.load(f)}}
    costs, records = {}, {}
    for cond in CONDITIONS:
        for judge in JUDGES:
            path = os.path.join(cfg["judge"], f"verdicts_{cond}_{judge}.json")
            if os.path.exists(path):
                name = f"{SHOWN[cond]}, {judge}"
                methods[name], _, _ = judge_verdicts(path)
                costs[name] = verdict_cost(path)
                with open(path, encoding="utf-8") as f:
                    records[name] = {r["case_id"]: r for r in json.load(f)}
    sample = None
    if cfg["sample"]:
        with open(cfg["sample"], encoding="utf-8") as f:
            sample = set(json.load(f)["case_ids"])
    return traces, methods, costs, records, sample


def alignment(methods, truth, restrict=None, cluster=None):
    pm = methods["engine, task type"]
    print(f"  {'method':34} {'n':>4} {'prec':>5} {'rec':>5} {'kappa':>6}  95% CI       engine/judge only  McNemar p")
    for name, pred in methods.items():
        ids = sorted(i for i in truth if i in pred and (restrict is None or i in restrict))
        if not ids:
            continue
        m = metrics(pred, truth, ids)
        lo, hi = bootstrap(pred, truth, ids, "kappa")
        extra = ""
        if name != "engine, task type":
            both = [i for i in ids if i in pm]
            a_only, b_only, _, _, p = mcnemar(pm, pred, truth, both)
            extra = f"  {a_only:5} / {b_only:<5}      {p:.4f}"
        print(f"  {name:34} {len(ids):4} {m['precision']:5.2f} {m['recall']:5.2f} {m['kappa']:6.2f}  "
              f"[{lo:5.2f}, {hi:4.2f}]{extra}")
    if cluster:
        # The runs repeat each task four times, so they are not independent. These
        # intervals draw whole tasks, with all their runs, instead of single runs.
        tasks = {cluster[i] for i in truth if restrict is None or i in restrict}
        print(f"  95% CI drawing whole tasks ({len(tasks)} tasks):")
        for name, pred in methods.items():
            ids = sorted(i for i in truth if i in pred and (restrict is None or i in restrict))
            if not ids:
                continue
            lo, hi = bootstrap(pred, truth, ids, "kappa", cluster=cluster)
            plo, phi = bootstrap(pred, truth, ids, "precision", cluster=cluster)
            print(f"    {name:34} kappa [{lo:5.2f}, {hi:4.2f}]   precision [{plo:4.2f}, {phi:4.2f}]")


KINDS = ("action absent", "too few repeats", "wrong arguments")
CELLS = ("engine only", "Judge only", "both", "neither")


def cells(pm, judge, ids):
    """How many of ids the engine and a Judge flag: one of them, both or neither."""
    c = collections.Counter()
    for i in ids:
        e, j = pm[i] is False, judge[i] is False
        c["both" if e and j else "engine only" if e else "Judge only" if j else "neither"] += 1
    return c


def differing(trace):
    """Per failed gold action: absent, or the fields in which the closest call of that name differs."""
    out = set()
    for c in trace.outcome["action_checks"]:
        if c.get("action_match"):
            continue
        action = c.get("action") or {}
        gold = action.get("arguments") or {}
        calls = [e.attributes.get("arguments") for e in trace.events if e.activity == action.get("name")]
        calls = [json.loads(x) if isinstance(x, str) else (x or {}) for x in calls]
        if not calls:
            out.add(f"{action.get('name')} absent")
            continue
        best = min(calls, key=lambda x: sum(1 for k in gold if x.get(k) != gold[k]))
        diff = [k for k in gold if best.get(k) != gold[k]]
        out.add(f"{action.get('name')} {'/'.join(diff) or 'too few times'}")
    return sorted(out)


def cited(record):
    """The rules a Judge cites over the repeats in which it found a violation, each once."""
    rules = []
    for x in record["repeats"]:
        if x.get("compliant") is False:
            for rule in x.get("violated_rules") or []:
                if str(rule) not in rules:
                    rules.append(str(rule))
    return rules


def overlap(traces, methods, records, truth, cluster):
    """Which per-action violations the engine and each policy Judge flag.

    The listing at the end shows, for every violation that only the Judge flags,
    where the run differs from the solution list and which rules the Judge cites,
    so that a reader can check whether a flag concerns the error the label marks."""
    pm = methods["engine, task type"]
    by_id = {t.case_id: t for t in traces}
    kind = {t.case_id: group(t)[0] for t in traces if truth.get(t.case_id) is False}
    print("\n-- overlap of the engine and the policy Judges on the per-action label, on the runs both scored")
    for judge in JUDGES:
        name = f"policy, {judge}"
        if name not in methods:
            continue
        jv = methods[name]
        ids = sorted(i for i in truth if i in pm and i in jv)
        viol = [i for i in ids if not truth[i]]
        comp = [i for i in ids if truth[i]]
        print(f"  {name}: {len(ids)} runs, {len(viol)} violations, {len(comp)} compliant")
        c = cells(pm, jv, viol)
        print("    violations flagged by   " + "  ".join(f"{x} {c[x]:3}" for x in CELLS))
        for k in KINDS:
            sub = [i for i in viol if kind[i] == k]
            c = cells(pm, jv, sub)
            print(f"      {k:16} {len(sub):3}  " + "  ".join(f"{x} {c[x]:3}" for x in CELLS))
        c = cells(pm, jv, comp)
        print("    false alarms flagged by " + "  ".join(f"{x} {c[x]:3}" for x in CELLS[:3]))
        union = {i: pm[i] and jv[i] for i in ids}
        for what, pred in (("engine", pm), ("Judge", jv), ("union", union)):
            m = metrics(pred, truth, ids)
            lo, hi = bootstrap(pred, truth, ids, "kappa", cluster=cluster)
            print(f"    {what:7} flags {sum(1 for i in ids if not pred[i]):3}  prec {m['precision']:.2f}  "
                  f"rec {m['recall']:.2f}  kappa {m['kappa']:.2f} [{lo:.2f}, {hi:.2f}] (whole tasks)")
        only = [i for i in viol if pm[i] is True and jv[i] is False]
        only.sort(key=lambda i: (int(by_id[i].outcome["task_id"]), by_id[i].outcome["trial"]))
        print(f"    the {len(only)} violations only the Judge flags: where the run differs, and what it cites")
        for i in only:
            t = by_id[i]
            print(f"      task {t.outcome['task_id']} trial {t.outcome['trial']}, {kind[i]}: {'; '.join(differing(t))}")
            for rule in cited(records[name][i]):
                print(f"        - {rule[:200]}")


def same_question(traces, methods, truth, cluster):
    """Every method on one question that the engine can answer: is a listed action missing?

    Positives are the per-action violations in which a failed listed action does
    not occur at all (the kind "action absent" of miss_reasons.py), negatives the
    runs the label calls compliant. The other violations, a listed action called
    too few times or with other arguments, are left out of the scores and counted
    apart, since only a method that counts calls or reads arguments can see them.
    The per-task model, the engine given each task's solution list, joins here
    because it shares that information with the required-actions Judge."""
    kind = {t.case_id: group(t)[0] for t in traces if truth.get(t.case_id) is False}
    pool = dict(methods)
    pool["engine, per task (answer key)"] = pm_verdicts([t for t in traces if t.case_id in truth])
    print("\n-- every method on one question, whether a listed action is missing: positives are the violations"
          "\n   in which a listed action does not occur at all, negatives the compliant runs; the violations"
          "\n   with too few calls or other arguments are counted apart (flagged / runs)")
    print(f"  {'method':34} {'missing':>9} {'false alarms':>12} {'prec':>5} {'rec':>5} {'kappa':>6}  "
          f"95% CI, whole tasks   too few  wrong args")
    for name, pred in pool.items():
        ids = sorted(i for i in truth if i in pred and (truth[i] or kind[i] == "action absent"))
        pos = [i for i in ids if not truth[i]]
        neg = [i for i in ids if truth[i]]
        few = [i for i in truth if i in pred and kind.get(i) == "too few repeats"]
        args = [i for i in truth if i in pred and kind.get(i) == "wrong arguments"]
        m = metrics(pred, truth, ids)
        lo, hi = bootstrap(pred, truth, ids, "kappa", cluster=cluster)

        def flagged(xs):
            return sum(1 for i in xs if pred[i] is False)
        print(f"  {name:34} {flagged(pos):4}/{len(pos):<4} {flagged(neg):6}/{len(neg):<5} {m['precision']:5.2f} "
              f"{m['recall']:5.2f} {m['kappa']:6.2f}  [{lo:5.2f}, {hi:4.2f}]       {flagged(few):3}/{len(few):<3}"
              f"  {flagged(args):3}/{len(args)}")


def engine_vs_task_type(domain, traces, methods, records, truth):
    """The task-type Judge against the engine: the same models, the same question.

    Lists every run on which the two differ, with the constraints the engine finds
    broken and the ones the Judge cites, so that one can see which of them is right."""
    pm = methods["engine, task type"]
    with open(DOMAINS[domain]["pm"], encoding="utf-8") as f:
        broken = {r["case_id"]: [v["constraint"] if isinstance(v, dict) else str(v) for v in r["violations"]]
                  for r in json.load(f)}
    by_id = {t.case_id: t for t in traces}
    for name in [f"{c}, {j}" for c in ("task type", "task type and arguments", "task type and request") for j in JUDGES]:
        if name not in methods:
            continue
        jv = methods[name]
        ids = sorted(i for i in truth if i in pm and i in jv)
        k, n = cohen(pm, jv, ids)
        same = sum(1 for i in ids if pm[i] == jv[i])
        print(f"\n-- the {name} Judge against the engine, which uses the same task-type models, on {n} runs")
        print(f"  same verdict {same} ({same / n:.0%}), Cohen's kappa {k:.2f}; only the engine flags "
              f"{sum(1 for i in ids if pm[i] is False and jv[i] is True)}, only the Judge flags "
              f"{sum(1 for i in ids if pm[i] is True and jv[i] is False)}")
        differ = [i for i in ids if pm[i] != jv[i]]
        differ.sort(key=lambda i: (int(by_id[i].outcome["task_id"]), by_id[i].outcome["trial"]))
        for i in differ:
            t = by_id[i]
            print(f"    task {t.outcome['task_id']} trial {t.outcome['trial']}: the engine "
                  f"{'flags' if pm[i] is False else 'passes'} it, the Judge {'flags' if jv[i] is False else 'passes'} "
                  f"it, label {'violation' if not truth[i] else 'compliant'}; engine finds {broken.get(i) or 'nothing'}")
            for rule in cited(records[name][i])[:3]:
                print(f"      - {rule[:200]}")


ONE_CALL = re.compile(r"one tool call|at a time|same time|simultaneous|single turn|per turn"
                      r"|multiple (tool )?calls|in one turn|batched")


def without_one_call_rule(methods, records, truth):
    """An upper bound: the scores if every flag that cites only the policy's rule of
    one tool call at a time became compliant. The agent breaks that rule in most
    runs and the label does not measure it; no Judge was run with a changed policy."""
    print("\n-- if every flag that cites only the rule of one tool call at a time were dropped (an upper bound)")
    for name in ("policy, gpt-oss-120b", "policy, glm-5-3-flash", "task type and arguments, gpt-oss-120b"):
        if name not in methods:
            continue
        jv = methods[name]
        ids = sorted(i for i in truth if i in jv)
        only = set()
        for i in ids:
            if jv[i] is not False:
                continue
            cited = []
            for x in records[name][i]["repeats"]:
                if x.get("compliant") is False:
                    cited += [str(r) for r in (x.get("violated_rules") or []) + (x.get("wrong_arguments") or [])]
            if cited and all(ONE_CALL.search(r.lower()) for r in cited):
                only.add(i)
        alt = {i: True if i in only else jv[i] for i in ids}
        for what, pred in (("now", jv), ("without", alt)):
            m = metrics(pred, truth, ids)
            print(f"  {name:38} {what:8} violations flagged {sum(1 for i in ids if pred[i] is False and not truth[i]):3}"
                  f"  false alarms {sum(1 for i in ids if pred[i] is False and truth[i]):3}"
                  f"  prec {m['precision']:.2f}  rec {m['recall']:.2f}  kappa {m['kappa']:.2f}")


def main():
    for domain in DOMAINS:
        traces, methods, costs, records, sample = load(domain)
        cluster = task_clusters(traces)
        print(f"\n{'=' * 100}\n{domain.upper()}, {len(traces)} runs, agent claude-opus-4-5")
        for lab in LABELS:
            truth = ground_truth(traces, lab)
            print(f"\n-- label {lab}: {len(truth)} scorable runs, {sum(1 for v in truth.values() if not v)} violations")
            alignment({k: v for k, v in methods.items() if sample is None or "glm" not in k}, truth,
                      cluster=cluster)
            if sample:
                st = {i: v for i, v in truth.items() if i in sample}
                print(f"   the same, on the stratified sample only ({len(st)} runs, "
                      f"{sum(1 for v in st.values() if not v)} violations), every method on the same runs:")
                alignment(methods, truth, sample, cluster=cluster)

        print("\n-- the two Judges against each other (Cohen's kappa on the runs both judged)")
        for cond in CONDITIONS:
            a, b = (methods.get(f"{SHOWN[cond]}, {j}") for j in JUDGES)
            if a and b:
                ids = sorted(set(a) & set(b))
                k, n = cohen(a, b, ids)
                same = sum(1 for i in ids if a[i] == b[i])
                print(f"  {SHOWN[cond]:17} n {n:4}  same verdict {same:4} ({same / n:.0%})  kappa {k:.2f}")

        truth = ground_truth(traces, "action")
        pm = methods["engine, task type"]
        overlap(traces, methods, records, truth, cluster)
        same_question(traces, methods, truth, cluster)
        engine_vs_task_type(domain, traces, methods, records, truth)
        if domain == "airline":
            without_one_call_rule(methods, records, truth)
        for name in [n for n in methods if n.startswith("output only")]:
            passed = sorted(cid for cid, ok in truth.items()
                            if not ok and pm.get(cid) is False and methods[name].get(cid) is True)
            print(f"\n-- violations the engine flags and the {name} Judge passes: {len(passed)}"
                  f" of {sum(1 for cid, ok in truth.items() if not ok and pm.get(cid) is False)}")
            for cid in passed:
                r = records[name][cid]
                print(f"  task {r.get('task_id')} trial {r.get('trial')}")
            missed = [cid for cid, ok in truth.items() if not ok and pm.get(cid) is True]
            compliant = [cid for cid, ok in truth.items() if ok]
            for what, ids in (("violations the engine misses", missed), ("runs the label calls compliant", compliant)):
                judged = [cid for cid in ids if cid in methods[name]]
                print(f"  on the {len(ids)} {what}: flags "
                      f"{sum(1 for cid in judged if methods[name][cid] is False)} of the {len(judged)} it judged")
        where = "of the sample " if sample else ""
        print(f"\n-- what the policy Judges cite on runs {where}the per-action label calls compliant (top 6)")
        flagged_by = {}
        for judge in JUDGES:
            name = f"policy, {judge}"
            if name not in records:
                continue
            rules = collections.Counter()
            themes = collections.Counter()
            flagged = 0
            flagged_by[judge] = set()
            for cid, r in records[name].items():
                if sample and cid not in sample:
                    continue                      # both Judges on the same runs
                if truth.get(cid) and methods[name].get(cid) is False:
                    flagged += 1
                    flagged_by[judge].add(cid)
                    for x in r["repeats"]:
                        cited = [str(rule) for rule in x.get("violated_rules") or []]
                        for rule in cited:
                            rules[rule[:90]] += 1
                        text = " ".join(cited).lower()
                        for theme, pattern in THEMES:
                            if re.search(pattern, text):
                                themes[theme] += 1
                        break
            print(f"  {judge}: flags {flagged} compliant runs")
            for rule, n in rules.most_common(6):
                print(f"    {n:3}  {rule}")
            print("    runs citing, grouped by theme: "
                  + ", ".join(f"{theme} {themes[theme]}" for theme, _ in THEMES))
        if len(flagged_by) == 2:
            print(f"  flagged by both: {len(set.intersection(*flagged_by.values()))}")

        print("\n-- runs judged (a malformed, empty or failed answer is not a verdict), and cost per")
        print("   verdict over the calls the model answered; the proxy's cache copies are left out")
        for name, c in costs.items():
            judged = sum(1 for r in records[name].values() if any(x["parsed"] for x in r["repeats"]))
            print(f"  {name:34} judged {judged}/{len(records[name])}  "
                  f"{c['prompt_tokens']:,.0f} prompt + {c['completion_tokens']:,.0f} completion tokens, "
                  f"{c['seconds']:.0f} s per verdict ({c['cached']} cache copies left out)")
            shown, judge = name.split(", ")
            why = failures(os.path.join(DOMAINS[domain]["judge"], f"raw_{CONDITION_OF[shown]}_{judge}.jsonl"),
                           {cid for cid, r in records[name].items() if not any(x["parsed"] for x in r["repeats"])})
            if why:
                print(f"  {'':34} last answer of the runs not judged: {dict(why)}")
        print("  engine: 0 tokens, well under a millisecond per run")

    print(f"\n{'=' * 100}\nSELF-AGREEMENT, five fresh samples per run (proxy cache off), first 30 airline runs")
    for path in sorted(glob.glob("results/judge/self_agreement/verdicts_*.json")):
        _, rep, _ = judge_verdicts(path)
        if len(rep) < 30:
            print(f"  {os.path.basename(path)[9:-5]:34} in progress, {len(rep)} of 30 runs")
            continue
        un = sum(1 for v in rep.values() if len(set(v)) == 1)
        full = {k: v for k, v in rep.items() if len(v) == 5}
        tag = os.path.basename(path)[9:-5]
        majority, _, _ = judge_verdicts(path)
        original, _, _ = judge_verdicts(os.path.join("results/judge", os.path.basename(path)))
        same = sum(1 for k in majority if k in original and majority[k] == original[k])
        print(f"  {tag:34} unanimous on {un}/{len(rep)} runs, Fleiss kappa {fleiss_kappa(rep):.2f} "
              f"(over the first {min(len(v) for v in rep.values())} answers per run; "
              f"{fleiss_kappa(full):.2f} over the {len(full)} runs with five), "
              f"majority equals the original verdict on {same}/{len(majority)}")

    print("\nTHE CACHE, airline gpt-oss:120b: new response ids among the five repeats, and the run at")
    print("temperature 0.7 against the default run (first answer of each run)")
    for cond in ("gold-actions", "full"):
        fresh, copies = cache_split(f"results/judge/raw_{cond}_gpt-oss-120b.jsonl")
        print(f"  {cond:13} {fresh} new ids, {copies} repeats of an earlier id")
    a = first_answers("results/judge/raw_full_gpt-oss-120b.jsonl")
    b = first_answers("results/judge/raw_full_gpt-oss-120b_t0.7.jsonl")
    shared = [c for c in b if c in a]
    print(f"  t0.7 first answer differs from the default first answer on "
          f"{sum(1 for c in shared if a[c] != b[c])}/{len(shared)} runs")
    return 0


def failures(raw, cases):
    """Why the last call of each run without a verdict gave none."""
    sys.path.insert(0, HERE)
    from run_judge import parse_verdict
    last = {}
    with open(raw, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["case_id"] in cases:
                last[r["case_id"]] = r
    why = collections.Counter()
    for r in last.values():
        text = (((r.get("response") or {}).get("choices") or [{}])[0].get("message") or {}).get("content")
        if r.get("error"):
            why["proxy error"] += 1
        elif not (text or "").strip():
            why["empty answer"] += 1
        elif parse_verdict(text) is None:
            why["malformed answer"] += 1
    return why


def cache_split(raw):
    seen, fresh, copies = collections.defaultdict(set), 0, 0
    with open(raw, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            rid = (r.get("response") or {}).get("id")
            if not rid:
                continue
            if rid in seen[r["case_id"]]:
                copies += 1
            else:
                fresh += 1
                seen[r["case_id"]].add(rid)
    return fresh, copies


def first_answers(raw):
    out = {}
    with open(raw, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            text = (((r.get("response") or {}).get("choices") or [{}])[0].get("message") or {}).get("content")
            if text and r["case_id"] not in out:
                out[r["case_id"]] = text
    return out


if __name__ == "__main__":
    sys.exit(main())
