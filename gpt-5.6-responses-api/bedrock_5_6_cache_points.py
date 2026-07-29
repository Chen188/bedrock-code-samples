#!/usr/bin/env python3
"""
WHICH explicit cache breakpoints actually take effect? (GPT-5.6 on Bedrock)

Motivation
----------
AWS docs say GPT-5.6 allows a "Maximum number of cache checkpoints per request = 4".
But Bedrock does NOT reject a request that carries 5+ breakpoints — it returns 200.
Merely observing "200, and an identical replay hits 100%" cannot tell you WHETHER
a 5th breakpoint was honored, nor WHICH breakpoint got dropped if one did. That
test has no resolving power.

Method (positional isolation)
-----------------------------
N segments S0..S(N-1), each > 1024 tokens, with an explicit breakpoint after each.
Those breakpoints define NESTED prefixes:
    P1 = S0            P2 = S0S1          P3 = S0S1S2   ...   PN = S0..S(N-1)
Cache reads match the LONGEST stored prefix that is still unchanged. So if we
re-send the prompt with ONLY segment k modified, the read can only reach the
breakpoint at the end of segment k-1 — i.e. the hit size is decided by exactly
ONE checkpoint, P(k):

    modify segment 0        -> needs nothing   -> expect cached = 0
    modify segment k (k>=1) -> needs P(k)      -> expect cached ~= k segments
    modify nothing          -> needs P(N)      -> expect cached ~= N segments

Each probe therefore isolates a single breakpoint. Read cached_tokens and convert
to "how many segments were served from cache": that number names the last live
checkpoint. If only 4 of 5 are honored, one probe comes up short and tells us
which position was dropped (first? last? middle?) instead of leaving us guessing.

VERIFIED RESULTS (2026-07-27, terra, us-east-1)
-----------------------------------------------
    N=5 -> live P2,P3,P4,P5      dropped P1
    N=8 -> live P5,P6,P7,P8      dropped P1,P2,P3,P4
=> The 4-checkpoint cap is REAL and enforced, but silently: Bedrock returns 200
   and simply keeps the LAST 4 breakpoints, evicting the EARLIEST ones
   (keep-newest / drop-oldest). Exactly 4 survive regardless of how many you send.
   An identical replay only exercises the final checkpoint, which is always alive
   — that is why a naive "replay hits 100%" test cannot see the eviction at all.

NOTE: OpenAI's own guide distinguishes "max 4 NEW CACHE WRITES per request" from
"up to 50 breakpoints considered for cache READS". On Bedrock that second half does
NOT apply — bedrock_5_6_cache_coverage.py warms 6 prefixes incrementally (one new
write per request, all 6 written successfully) and STILL only 4 stay readable
(P3..P6 live, P1/P2 evicted). So 4 is the cap for reads too; you cannot buy extra
live breakpoints by spreading writes across requests.

PRACTICAL CONSEQUENCE: breakpoints are a scarce resource (4). If you mark an
never-changing system prompt early AND then place 5+ breakpoints, the valuable
early checkpoint is the one thrown away. Spend breakpoints only at genuine
change-frequency boundaries, never one-per-segment.

Usage:
    python bedrock_5_6_cache_points.py            # N=5
    python bedrock_5_6_cache_points.py --n 8      # push past the documented max
    python bedrock_5_6_cache_points.py --region us-east-1 --model terra

Requires: boto3 + AWS creds with Bedrock GPT-5.6 access. NO litellm — litellm can
silently drop/alter params, so cache probing must talk to Bedrock directly.
"""

import argparse
import json
import time
import urllib.error
import urllib.request

import boto3
from botocore.auth import SigV4Auth
from botocore.awsrequest import AWSRequest

MODEL_ALIASES = {
    "sol": "openai.gpt-5.6-sol",
    "terra": "openai.gpt-5.6-terra",
    "luna": "openai.gpt-5.6-luna",
}
SEG_WORDS = 900  # ~1800 tokens/segment, safely above the 1024-token gate


def make_signer(region: str):
    creds = boto3.Session(region_name=region).get_credentials().get_frozen_credentials()
    url = f"https://bedrock-mantle.{region}.api.aws/openai/v1/responses"

    def post(body: dict) -> tuple[int, dict]:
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

    return post


def build(model: str, n: int, mutate: int | None, key: str) -> dict:
    """n segments, breakpoint after each. `mutate` = index of the ONE segment whose
    content differs from the warm baseline (None = identical replay)."""
    blocks = []
    for i in range(n):
        token = f"alt{i}" if mutate == i else f"seg{i}"
        blocks.append({
            "type": "input_text",
            "text": f"[S{i}] " + (f"{token}word " * SEG_WORDS),
            "prompt_cache_breakpoint": {"mode": "explicit"},
        })
    blocks.append({"type": "input_text", "text": "Reply OK."})
    return {
        "model": model,
        "max_output_tokens": 20,
        "prompt_cache_key": key,
        "prompt_cache_options": {"mode": "explicit"},
        "input": [{"role": "user", "content": blocks}],
    }


def main() -> int:
    p = argparse.ArgumentParser(description="Determine which explicit cache breakpoints take effect.")
    p.add_argument("--n", type=int, default=5, help="number of segments/breakpoints")
    p.add_argument("--model", default="terra")
    p.add_argument("--region", default="us-east-1")
    args = p.parse_args()

    model = MODEL_ALIASES.get(args.model) or args.model
    post = make_signer(args.region)
    n = args.n
    key = f"gpt56-cachepoint-n{n}"

    print(f"model={model} region={args.region}  N={n} breakpoints, ~{SEG_WORDS} words/segment")
    print("=" * 78)

    # Warm: write the full chain of nested prefixes.
    st, out = post(build(model, n, None, key))
    u = out.get("usage", {})
    d = u.get("input_tokens_details", {})
    total_in = u.get("input_tokens") or 0
    wrote = d.get("cache_write_tokens") or 0
    if st != 200:
        print(f"[{st}] WARM FAILED: {json.dumps(out)[:300]}")
        return 1
    per_seg = total_in / n if n else 0
    print(f"[200] warm: input={total_in} write={wrote} cached={d.get('cached_tokens')}"
          f"   (~{per_seg:.0f} tok/segment)")
    time.sleep(8)  # let the write settle

    # Positional probes. Probe k modifies segment k, so a hit requires checkpoint P(k).
    # segments_hit ~= cached_tokens / per_seg tells us the last live checkpoint.
    print("-" * 78)
    print(f"{'probe':<26}{'cached':>8}{'write':>8}{'≈segs hit':>11}{'expect':>8}  verdict")
    print("-" * 78)
    rows = []
    for k in list(range(n)) + [None]:
        st, out = post(build(model, n, k, key))
        d = (out.get("usage", {}) or {}).get("input_tokens_details", {})
        cached = d.get("cached_tokens") or 0
        write = d.get("cache_write_tokens") or 0
        segs = cached / per_seg if per_seg else 0
        expect = n if k is None else k
        label = "identical replay" if k is None else f"modify segment {k}"
        # A checkpoint counts as live if the hit reaches ~the expected segment count.
        ok = abs(segs - expect) < 0.5
        verdict = ("n/a (no bp needed)" if expect == 0 and cached == 0
                   else f"P{expect} LIVE" if ok else f"P{expect} NOT honored")
        print(f"{label:<26}{cached:>8}{write:>8}{segs:>11.2f}{expect:>8}  {verdict}")
        rows.append((expect, segs, ok))

    print("=" * 78)
    live = [e for e, _, ok in rows if e > 0 and ok]
    dead = [e for e, _, ok in rows if e > 0 and not ok]
    print(f"live checkpoints  : {['P%d' % e for e in live] or 'none'}")
    print(f"NOT honored       : {['P%d' % e for e in dead] or 'none'}")
    print(f"=> {len(live)} of {n} explicit breakpoints actually took effect.")
    if dead:
        print("   Dropped positions above name exactly WHICH breakpoints were ignored.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
