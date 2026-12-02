#!/usr/bin/env bash
# Five fresh verdicts per run on all 172 scorable airline runs of Claude Opus 4.5, for the
# five gpt-oss:120b Judges of the Judge table, to measure how often each Judge gives the
# same verdict again. Same prompts and the endpoint's
# default temperature as the first verdicts; the proxy cache is off, so every repeat is a
# new sample. glm-5.3-flash is left out: the endpoint serves it one request at a time.
#
#   LLM_API_KEY=... bash experiments/judge/run_repeats_172.sh
#
# Writes results/judge/repeats_172/{verdicts,raw}_<mode>_gpt-oss-120b.*; resumes where it stopped.
set -euo pipefail
cd "$(dirname "$0")/../.."
export LLM_BASE_URL=${LLM_BASE_URL:-https://inference.proxy.ti.bfh.ch/v1}
export LLM_API_KEY=${LLM_API_KEY:-$(tr -d '[:space:]' < ~/.bfh_api_key)}
PY=${PY:-python3}
OUT=results/judge/repeats_172
for mode in task-type gold-actions full task-type-args output-only; do
  $PY experiments/judge/run_judge.py --model gpt-oss:120b --mode "$mode" --out "$OUT" \
      --repeats 5 --no-cache --timeout 900 --workers "${WORKERS:-4}"
done
