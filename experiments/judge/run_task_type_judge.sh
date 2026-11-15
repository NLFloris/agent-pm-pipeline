#!/usr/bin/env bash
# The task-type Judge on the airline runs of claude-opus-4-5. 2026-11-15.
#
#   LLM_API_KEY=... bash experiments/judge/run_task_type_judge.sh
#
# The Judge gets the constraints of each run's task-type model, the engine's own
# model written out in words, and the transcript, and is asked whether those
# constraints hold (run_judge.py --mode task-type). Engine and Judge then share
# the information and the question, so only the technique differs.
#
# Like the other conditions: one fresh sample per run (--no-cache, one repeat)
# on the 172 scorable runs, then five fresh samples on the first 30 runs to
# measure the Judge's agreement with itself. Both commands resume where they
# stopped. compare_judges.py picks up the verdict files once they exist.
#
# The third command is the variant that also gets the policy and is asked whether
# the arguments fit (--mode task-type-args), one fresh sample per run.
set -euo pipefail
cd "$(dirname "$0")/../.."
export LLM_BASE_URL=${LLM_BASE_URL:-https://inference.proxy.ti.bfh.ch/v1}
export LLM_API_KEY=${LLM_API_KEY:-$(tr -d '[:space:]' < ~/.bfh_api_key)}
PY=${PY:-python3}
COMMON="--model gpt-oss:120b --mode task-type --no-cache --timeout 900 --workers ${WORKERS:-4}"

$PY experiments/judge/run_judge.py $COMMON --repeats 1
$PY experiments/judge/run_judge.py $COMMON --repeats 5 --limit 30 --out results/judge/self_agreement
$PY experiments/judge/run_judge.py --model gpt-oss:120b --mode task-type-args --no-cache --timeout 900 --workers ${WORKERS:-4} --repeats 1
