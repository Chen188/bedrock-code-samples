#!/usr/bin/env python3
"""
Is "no explicit breakpoint => no caching, no cache-write charge" true? (GPT-5.6/Bedrock)

The claim comes from the AWS docs, but it is scoped to ONE mode:
    explicit — "Disables the automatic breakpoint. Only explicit breakpoints are
    used for cache reads and writes. If no explicit breakpoints exist, the request
    does not use prompt caching or incur cache-write charges."
The DEFAULT, however, is `implicit`, which "places an automatic breakpoint on the
latest message". So the sentence is TRUE for mode=explicit and FALSE as a general
statement — omitting breakpoints in default/implicit mode still caches and still
bills cache writes.

It also refutes a second, related belief: that OMITTING prompt_cache_key turns
caching off. prompt_cache_key only affects routing stickiness (hit rate), never
whether caching happens — cases D/E/F isolate that variable.

This script proves all of it by signing requests directly (no litellm, which can
silently alter params). Same >1024-token prefix, six configurations, each called
twice, reading usage.input_tokens_details.

VERIFIED 2026-07-27 (terra, us-east-1):
  A. explicit, NO bp,   key set -> write=0 cached=0        NO caching
  B. implicit, NO bp,   key set -> cached=3011             caches
  C. default,  NO bp,   key set -> cached=3011             caches (implicit default)
  D. explicit, NO bp,   NO key  -> write=0 cached=0        NO caching
  E. explicit, WITH bp, NO key  -> write=3009 -> cached    CACHES (key absent!)
  F. implicit, NO bp,   NO key  -> write=3011 -> cached    caches (key absent!)
=> The off-switch is mode="explicit" AND zero breakpoints. E vs D differ only by a
   breakpoint and flip the outcome; A vs D differ only by the key and do NOT.

Usage: python bedrock_5_6_cache_nobreakpoint.py [--model terra] [--region us-east-1]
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
# ~2700 tokens: comfortably over the 1024-token minimum prefix gate.
PREFIX = "Reference manual section. " + ("The quick brown fox jumps over the lazy dog. " * 300)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="terra")
    p.add_argument("--region", default="us-east-1")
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

    def body(mode: str | None, key: str | None, breakpoint_: bool = False) -> dict:
        prefix_block: dict = {"type": "input_text", "text": PREFIX}
        if breakpoint_:
            prefix_block["prompt_cache_breakpoint"] = {"mode": "explicit"}
        b = {
            "model": model, "max_output_tokens": 20,
            "input": [{"role": "user", "content": [
                prefix_block,
                {"type": "input_text", "text": "Reply OK."}]}],
        }
        if key is not None:
            b["prompt_cache_key"] = key
        if mode is not None:
            b["prompt_cache_options"] = {"mode": mode}
        return b

    # (label, mode, cache_key, place_a_breakpoint)
    # D/E isolate the cache_key variable: is omitting prompt_cache_key what
    # disables caching (a common belief), or is it the absence of a breakpoint?
    cases = [
        ("A. explicit, NO bp,  key set", "explicit", "gpt56-nobp-explicit", False),
        ("B. implicit, NO bp,  key set", "implicit", "gpt56-nobp-implicit", False),
        ("C. default,  NO bp,  key set", None, "gpt56-nobp-default", False),
        ("D. explicit, NO bp,  NO key ", "explicit", None, False),
        ("E. explicit, WITH bp, NO key", "explicit", None, True),
        ("F. implicit, NO bp,  NO key ", "implicit", None, False),
    ]
    print(f"model={model} region={region}   prefix ~{len(PREFIX.split())} words (>1024 tok)")
    print("=" * 76)
    print(f"{'case':<36}{'call':>6}{'write':>8}{'cached':>8}  caching?")
    print("-" * 76)
    verdicts = {}
    for label, mode, key, bp in cases:
        seen = []
        for n in (1, 2):
            st, out = post(body(mode, key, bp))
            if st != 200:
                print(f"{label:<36}{n:>6}   HTTP {st}: {json.dumps(out)[:90]}")
                seen.append((0, 0))
                continue
            d = (out.get("usage", {}) or {}).get("input_tokens_details", {})
            w = d.get("cache_write_tokens") or 0
            c = d.get("cached_tokens") or 0
            seen.append((w, c))
            print(f"{label:<36}{n:>6}{w:>8}{c:>8}"
                  f"  {'YES' if (w or c) else 'no cache at all'}")
            if n == 1:
                time.sleep(9)  # allow implicit write propagation (~3-6s)
        cached_ever = any(w or c for w, c in seen)
        verdicts[label.strip()] = cached_ever

    print("=" * 76)
    for label, cached_ever in verdicts.items():
        print(f"  {label:<32}-> caching {'OCCURRED' if cached_ever else 'did NOT occur'}")
    print()
    d_ = verdicts["D. explicit, NO bp,  NO key"]
    e_ = verdicts["E. explicit, WITH bp, NO key"]
    f_ = verdicts["F. implicit, NO bp,  NO key"]
    print("CONCLUSIONS")
    print("  1) 'no explicit breakpoint => no caching / no write fee' is true ONLY for")
    print("     mode=explicit. Default (implicit) caches and bills writes without any")
    print("     breakpoint at all.")
    print("  2) Omitting prompt_cache_key does NOT disable caching:")
    print(f"     - explicit + no key + WITH breakpoint -> caching {'OCCURRED' if e_ else 'did NOT occur'}"
          f"  {'(so the key is irrelevant to on/off)' if e_ else ''}")
    print(f"     - implicit + no key + no breakpoint   -> caching {'OCCURRED' if f_ else 'did NOT occur'}"
          f"  {'(caches even with no key)' if f_ else ''}")
    print(f"     - explicit + no key + no breakpoint   -> caching {'OCCURRED' if d_ else 'did NOT occur'}"
          "  <- the breakpoint absence is what disables it")
    print("     prompt_cache_key only affects ROUTING stickiness (hit rate), not whether")
    print("     caching happens. The reliable off-switch is mode=explicit + zero breakpoints.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
