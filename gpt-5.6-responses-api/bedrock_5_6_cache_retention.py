#!/usr/bin/env python3
"""
Does prompt_cache_retention actually DO anything on Bedrock, or is it merely
accepted and ignored? (GPT-5.6, direct SigV4 — no litellm.)

Why this needs its own test
---------------------------
bedrock_5_6_cache_coverage.py established only that the parameter is ACCEPTED:
    prompt_cache_retention="in_memory" -> HTTP 200
    prompt_cache_retention="24h"       -> HTTP 200
    prompt_cache_retention="in-memory" -> HTTP 400 (so there IS value validation)
Acceptance is not function. The multi_agent lesson applies: a 200 can mean the
knob was silently dropped. And there's a direct contradiction to resolve —
prompt_cache_options.ttl REJECTS "1h"/"24h" and permits only "30m", yet
prompt_cache_retention happily takes "24h". Both express retention. If retention
really worked, Bedrock would be offering a 24h cache lifetime by a side door
while explicitly refusing it through ttl.

Checks
------
 1. Value validation surface — which retention values pass? (Establishes that
    Bedrock parses the field rather than ignoring it outright.)
 2. Conflict test — send ttl="30m" together with retention="24h". A backend that
    honors both semantics should reject the contradiction or normalize it; one
    that ignores retention will just return 200.
 3. Behavioral test — the decisive one. Warm a >1024-token prefix under
    retention="in_memory" (documented as expiring after ~5-10 min idle) and under
    the default (30m TTL). Wait --idle minutes with NO calls (a read would refresh
    the TTL), then re-probe both. If retention is functional, in_memory expires
    while the default still hits. Default --idle 12 straddles the documented
    5-10 min in-memory window while staying under 30m.

VERIFIED 2026-07-27 (terra, us-east-1) — ACCEPTED BUT NOT WIRED UP:
  [1] Value domain IS validated (so the field is parsed, not blindly ignored):
        in_memory -> 200 | 24h -> 200
        in-memory / 5m / 1h / forever / "" -> 400 invalid_value
  [2] Contradiction with ttl, and no cross-validation:
        prompt_cache_options.ttl=24h -> 400 ("Supported values are: '30m'")
        prompt_cache_retention=24h   -> 200
        ttl=30m + retention=24h      -> 200 (no conflict raised)
  [3] DECISIVE — no behavioral difference: in_memory is documented to lapse after
      ~5-10 min idle, yet after 12 MINUTES of silence it still hit fully
      (cached=3210), identical to the 30m default. Retention was NOT shortened.
  => On Bedrock, cache lifetime is governed solely by prompt_cache_options.ttl,
     which accepts only "30m". OpenAI-direct's in-memory / 24h extended retention
     is effectively unavailable; passing prompt_cache_retention is a no-op.
     Caveat: only a 12-min idle was tested (1.2x the documented 10-min ceiling);
     a window landing between 12 and 30 min is not formally excluded.
  LESSON (same shape as the multi_agent false 200): HTTP 200 proves ACCEPTANCE,
  never FUNCTION. Non-standard params need a behavioral check.

Usage:
    python bedrock_5_6_cache_retention.py                 # checks 1-2 only (fast)
    python bedrock_5_6_cache_retention.py --idle 12       # + behavioral test (~12 min)
Requires: boto3 + AWS creds with Bedrock GPT-5.6 access.
"""

import argparse
import json
import time
import urllib.error
import urllib.request

import boto3
from botocore.auth import SigV4Auth
from botocore.awsrequest import AWSRequest

MODEL_ALIASES = {"sol": "openai.gpt-5.6-sol", "terra": "openai.gpt-5.6-terra",
                 "luna": "openai.gpt-5.6-luna"}
PREFIX = "Retention probe reference text. " + ("The quick brown fox jumps over the lazy dog. " * 320)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="terra")
    p.add_argument("--region", default="us-east-1")
    p.add_argument("--idle", type=float, default=0,
                   help="minutes of silence for the behavioral test (0 = skip)")
    args = p.parse_args()
    model = MODEL_ALIASES.get(args.model) or args.model
    region = args.region
    creds = boto3.Session(region_name=region).get_credentials().get_frozen_credentials()
    url = f"https://bedrock-mantle.{region}.api.aws/openai/v1/responses"

    def post(body: dict):
        data = json.dumps(body).encode()
        req = AWSRequest(method="POST", url=url, data=data,
                         headers={"Content-Type": "application/json"})
        SigV4Auth(creds, "bedrock", region).add_auth(req)
        r = req.prepare()
        try:
            resp = urllib.request.urlopen(
                urllib.request.Request(r.url, data=data, headers=dict(r.headers),
                                       method="POST"), timeout=180)
            return resp.status, json.loads(resp.read())
        except urllib.error.HTTPError as e:
            try:
                return e.code, json.loads(e.read())
            except Exception:  # noqa: BLE001
                return e.code, {}

    def cache_of(out: dict) -> tuple[int, int]:
        d = (out.get("usage", {}) or {}).get("input_tokens_details", {}) or {}
        return (d.get("cache_write_tokens") or 0, d.get("cached_tokens") or 0)

    def body(key: str, retention: str | None = None, ttl: str | None = None) -> dict:
        b: dict = {
            "model": model, "max_output_tokens": 20, "prompt_cache_key": key,
            "prompt_cache_options": {"mode": "explicit"},
            "input": [{"role": "user", "content": [
                {"type": "input_text", "text": PREFIX,
                 "prompt_cache_breakpoint": {"mode": "explicit"}},
                {"type": "input_text", "text": "Reply OK."}]}],
        }
        if retention is not None:
            b["prompt_cache_retention"] = retention
        if ttl is not None:
            b["prompt_cache_options"]["ttl"] = ttl
        return b

    print(f"model={model} region={region}")
    print("=" * 74)
    print("[1] prompt_cache_retention value validation")
    for val in ("in_memory", "24h", "in-memory", "5m", "1h", "forever", ""):
        st, out = post(body("gpt56-ret-val", retention=val))
        msg = "" if st == 200 else json.dumps(out.get("error", out))[:100]
        print(f"    retention={val!r:<12} -> HTTP {st} {msg}")

    print("=" * 74)
    print("[2] conflict: prompt_cache_options.ttl=30m  +  retention=24h")
    st, out = post(body("gpt56-ret-conflict", retention="24h", ttl="30m"))
    print(f"    both set -> HTTP {st} "
          f"{'(accepted; no conflict detection)' if st == 200 else json.dumps(out.get('error', out))[:120]}")
    st, out = post(body("gpt56-ret-conflict2", retention="24h", ttl="24h"))
    print(f"    retention=24h + ttl=24h -> HTTP {st} "
          f"{json.dumps(out.get('error', out))[:120] if st != 200 else '(accepted)'}")

    if not args.idle:
        print("=" * 74)
        print("Behavioral test SKIPPED. prompt_cache_retention being ACCEPTED does not")
        print("prove it WORKS. Re-run with --idle 12 to test whether in_memory expires")
        print("earlier than the default 30m TTL.")
        return 0

    print("=" * 74)
    print(f"[3] behavioral: does retention=in_memory expire before the 30m default?")
    k_mem, k_def = "gpt56-ret-inmem", "gpt56-ret-default"
    st, out = post(body(k_mem, retention="in_memory"))
    print(f"    warm in_memory: HTTP {st} write={cache_of(out)[0]} cached={cache_of(out)[1]}")
    st, out = post(body(k_def))
    print(f"    warm default  : HTTP {st} write={cache_of(out)[0]} cached={cache_of(out)[1]}")
    time.sleep(9)
    # Confirm both are warm before the idle window (a read here also resets TTL,
    # which is fine — the idle period starts after this point for both equally).
    for label, kk, ret in (("in_memory", k_mem, "in_memory"), ("default", k_def, None)):
        st, out = post(body(kk, retention=ret))
        print(f"    pre-idle {label:<10}: cached={cache_of(out)[1]} (expect >0)")

    print(f"    ... idling {args.idle} min with NO calls (reads would refresh TTL) ...",
          flush=True)
    time.sleep(args.idle * 60)

    print(f"    after {args.idle} min idle:")
    res = {}
    for label, kk, ret in (("in_memory", k_mem, "in_memory"), ("default", k_def, None)):
        st, out = post(body(kk, retention=ret))
        w, c = cache_of(out)
        res[label] = c
        print(f"      {label:<10}: write={w} cached={c} -> {'STILL CACHED' if c else 'EXPIRED'}")

    print("=" * 74)
    if res["in_memory"] == 0 and res["default"] > 0:
        print("VERDICT: retention=in_memory expired EARLIER than default -> the parameter")
        print("         is FUNCTIONAL on Bedrock.")
    elif res["in_memory"] > 0 and res["default"] > 0:
        print("VERDICT: both still cached -> in_memory did NOT shorten retention at this")
        print("         idle length. Consistent with the parameter being accepted but")
        print("         IGNORED (or its window exceeding the idle time tested).")
    else:
        print("VERDICT: inconclusive/both expired -> idle exceeded the 30m TTL, or")
        print("         cache was evicted for unrelated reasons. Retry with smaller --idle.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
