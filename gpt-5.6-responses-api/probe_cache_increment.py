#!/usr/bin/env python3
"""
Does a cache breakpoint AFTER the first live one require another >=1024-token
INCREMENT, or only that the cumulative prefix has already crossed 1024 once?

Design (positional isolation, tiny increments):
  S0 = big (~2000 tokens, safely > 1024)   -> P1 prefix ~2000
  S1 = tiny (~30 tokens)                    -> P2 prefix ~2030
  S2 = tiny (~30 tokens)                    -> P3 prefix ~2060
  S3 = tiny (~30 tokens)                    -> P4 prefix ~2090
Explicit breakpoint after every segment. 4 breakpoints = at the cap, so none is
evicted. Nested prefixes P1..P4.

Probe k modifies ONLY segment k; the longest unchanged stored prefix then ends at
checkpoint P(k) (= end of segment k-1). So cached_tokens names the last live
checkpoint:
    modify S0 -> cached ~0
    modify S1 -> cached ~2000  (needs P1)
    modify S2 -> cached ~2030  (needs P2)   <-- P2 is only +30 tok past P1
    modify S3 -> cached ~2060  (needs P3)
    identical -> cached ~2090  (needs P4)

If cached STEPS UP by ~30 at S2/S3/identical => later breakpoints DO take effect
with a sub-1024 increment => the gate is "first point >=1024", NOT "each point
+1024". If cached STAYS at ~2000 for modify-S2/S3 => later points needed a bigger
increment (N*1024-style).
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
# S0 just over the 1024 gate (~1100 tok), increments ~215 tok (measurable, i.e.
# above the ~128-tok cache chunk, but small enough that P2..P4 cumulative stays
# UNDER 2048). This is what makes "cumulative>=1024 once" vs "each point +1024"
# give OPPOSITE predictions:
#   first-gate  -> cached steps up  ~1100 -> 1325 -> 1540 -> 1755
#   N*1024 rule -> only P1 lives (P2 needs 2048 but only ~1325) -> stays ~1100
BIG_WORDS = 360    # ~1100 tokens for S0 (just over the 1024 gate)
INC_WORDS = 70     # ~215 tokens per subsequent segment


def make_signer(region):
    creds = boto3.Session(region_name=region).get_credentials().get_frozen_credentials()
    url = f"https://bedrock-mantle.{region}.api.aws/openai/v1/responses"

    def post(body):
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
            except Exception:
                return e.code, {}
    return post


def build(model, mutate, key):
    """4 segments: S0 big, S1..S3 tiny. breakpoint after each."""
    sizes = [BIG_WORDS, INC_WORDS, INC_WORDS, INC_WORDS]
    blocks = []
    for i, w in enumerate(sizes):
        token = f"alt{i}" if mutate == i else f"seg{i}"
        blocks.append({
            "type": "input_text",
            "text": f"[S{i}] " + (f"{token}word " * w),
            "prompt_cache_breakpoint": {"mode": "explicit"},
        })
    blocks.append({"type": "input_text", "text": "Reply OK."})
    return {
        "model": model, "max_output_tokens": 20,
        "prompt_cache_key": key,
        "prompt_cache_options": {"mode": "explicit"},
        "input": [{"role": "user", "content": blocks}],
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="sol")
    p.add_argument("--region", default="us-east-1")
    args = p.parse_args()
    model = MODEL_ALIASES.get(args.model) or args.model
    post = make_signer(args.region)
    key = "gpt56-cache-increment-probe-v2"

    print(f"model={model} region={args.region}  S0~{BIG_WORDS}w  S1..S3~{INC_WORDS}w each")
    print("=" * 82)

    st, out = post(build(model, None, key))
    if st != 200:
        print(f"[{st}] WARM FAILED: {json.dumps(out)[:300]}"); return 1
    d = (out.get("usage", {}) or {}).get("input_tokens_details", {})
    print(f"[200] warm: input={out['usage'].get('input_tokens')} "
          f"write={d.get('cache_write_tokens')} cached={d.get('cached_tokens')}")
    time.sleep(8)

    print("-" * 82)
    print(f"{'probe':<22}{'cached':>9}{'write':>9}   interpretation")
    print("-" * 82)
    labels = {0: "modify S0", 1: "modify S1", 2: "modify S2", 3: "modify S3", None: "identical replay"}
    needs = {0: "P0 none", 1: "P1(~S0)", 2: "P2(S0+S1)", 3: "P3(S0+S1+S2)", None: "P4(all)"}
    results = {}
    for k in [0, 1, 2, 3, None]:
        st, out = post(build(model, k, key))
        d = (out.get("usage", {}) or {}).get("input_tokens_details", {})
        cached = d.get("cached_tokens") or 0
        write = d.get("cache_write_tokens") or 0
        results[k] = cached
        print(f"{labels[k]:<22}{cached:>9}{write:>9}   needs {needs[k]}")

    print("=" * 82)
    # Decisive: do P2/P3/P4 give strictly larger cached than P1?
    c1, c2, c3, c4 = results[1], results[2], results[3], results[None]
    print(f"cached at P1={c1}  P2={c2}  P3={c3}  P4={c4}")
    if c2 > c1 and c3 > c2 and c4 > c3:
        print("=> VERDICT: later breakpoints TAKE EFFECT with sub-1024 increments.")
        print("   The gate is 'first breakpoint needs cumulative >=1024'; subsequent")
        print("   breakpoints do NOT each require another +1024. cached steps up per point.")
    elif c2 == c1 == c3:
        print("=> VERDICT: later breakpoints with tiny increments did NOT take effect")
        print("   (cached stuck at P1). Subsequent points appear to need a larger increment.")
    else:
        print("=> VERDICT: mixed/ambiguous — inspect the steps above.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
