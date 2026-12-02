"""Find the sampling settings the endpoint uses when a request sets none.

The Judges never set a temperature, so the endpoint's default applied. With a fixed seed,
gpt-oss:120b on the BFH endpoint returns the same answer every time, so the default can be
read off: the explicit setting whose answer equals the default answer, prompt for prompt,
is the default. Run on 2026-11-25 (results/judge/sampling_defaults.txt): of the settings
tried, only temperature 1.0 and top_p 0.95 reproduced the default answer on all three
prompts; temperature 0.95 matched on one prompt only, and in an earlier probe 0.99 and 1.01
also matched, so the temperature is resolved to a few hundredths.
glm-5.3-flash gives different answers even with a fixed seed, so its default cannot be
read off this way.

  LLM_API_KEY=... python3 experiments/judge/sampling_defaults.py
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
import urllib.error
import urllib.request

BASE = os.environ.get("LLM_BASE_URL", "https://inference.mlmp.ti.bfh.ch/v1")
KEY = os.environ.get("LLM_API_KEY", "")
MODEL = os.environ.get("JUDGE_MODEL", "gpt-oss:120b")
PROMPTS = [("Invent a name for a new airline and give a one-sentence slogan.", 42),
           ("Write two sentences about a customer who wants to change a flight.", 7),
           ("List three unusual pizza toppings, one per line.", 1234)]
SETTINGS = [{"temperature": t} for t in (0.0, 0.5, 0.7, 0.9, 0.95, 1.0, 1.05, 1.2)] + \
           [{"top_p": p} for p in (0.9, 0.95, 0.99)] + [{"temperature": 1.0, "top_p": 0.95}]


def answer(prompt, seed, extra):
    """Hash of the reasoning and the reply, so two answers compare in one string."""
    body = {"model": MODEL, "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 150, "seed": seed, "cache": {"no-cache": True}, **extra}
    req = urllib.request.Request(BASE.rstrip("/") + "/chat/completions",
                                 data=json.dumps(body).encode(), method="POST",
                                 headers={"Authorization": f"Bearer {KEY}",
                                          "Content-Type": "application/json"})
    for _ in range(60):
        try:
            with urllib.request.urlopen(req, timeout=300) as resp:
                msg = json.loads(resp.read())["choices"][0]["message"]
            break
        except urllib.error.HTTPError as exc:
            if exc.code != 429:   # 429: both parallel slots of the key are taken; wait
                raise
            time.sleep(5)
    text = (msg.get("reasoning_content") or "") + "||" + (msg.get("content") or "")
    return hashlib.sha1(text.encode()).hexdigest()[:8]


def main():
    for prompt, seed in PROMPTS:
        default, again = answer(prompt, seed, {}), answer(prompt, seed, {})
        print(f"seed {seed}: default {default}, again {again}"
              + ("" if default == again else "  -> seed not honored, default cannot be read off"))
        if default != again:
            continue
        for extra in SETTINGS:
            h = answer(prompt, seed, extra)
            print(f"  {json.dumps(extra):40} {h}{'  = default' if h == default else ''}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
