#!/usr/bin/env python3
"""
Coverage probe for the prompt-caching features OpenAI documents, checked against
GPT-5.6 on Amazon Bedrock (direct SigV4 — no litellm, which alters params).

Source: https://developers.openai.com/api/docs/guides/prompt-caching
Gaps this script closes (everything else was already covered by
bedrock_5_6_capabilities.py --only cache / _cache_points / _cache_nobreakpoint):

  1. WRITES-per-request (4) vs BREAKPOINTS-considered-for-READS (50).
     The docs say "maximum 4 NEW CACHE WRITES per request" and "up to 50
     breakpoints considered for cache reads" — these are DIFFERENT budgets.
     Earlier testing conflated them: warming 8 breakpoints in ONE request left
     only the last 4 live, which is the 4-WRITE cap, not a 4-read cap. If the
     budgets really differ, warming INCREMENTALLY (a few new prefixes per
     request) should make MORE than 4 breakpoints simultaneously readable.
  2. prompt_cache_options.ttl — is "30m" accepted / other values rejected?
  3. prompt_cache_retention — docs call it deprecated for GPT-5.6; is it accepted
     or rejected on Bedrock?
  4. tools array participating in the cached prefix.
  5. Structured-output schema (text.format json_schema) as part of the prefix.

VERIFIED 2026-07-27 (terra, us-east-1):
  [1] Incremental warm of 6 segments DID write every prefix (write=2708 per
      request, i.e. exactly one new segment each time), yet only 4 breakpoints
      end up simultaneously readable: P3,P4,P5,P6 live; P1,P2 evicted.
      => The documented "up to 50 breakpoints considered for cache reads" does
         NOT hold on Bedrock. Bedrock's cap is 4 for READS as well as writes,
         still keep-newest/drop-oldest. Spreading writes across requests does
         not buy more simultaneously-live breakpoints.
  [2] prompt_cache_options.ttl: only "30m" accepted; 5m / 1h / 24h -> 400
      invalid_value ("Supported values are: '30m'"). OpenAI-direct's 5-10min
      in-memory and 24h extended retention are not available here.
  [3] prompt_cache_retention: ACCEPTED on Bedrock ("in_memory", "24h"; note the
      underscore — "in-memory" is a 400), despite OpenAI docs calling it deprecated
      for GPT-5.6. CAVEAT: acceptance is NOT proof it works — see
      bedrock_5_6_cache_retention.py, which probes the value domain, the
      ttl-vs-retention contradiction, and the actual expiry behavior.
  [4] tools array IS part of the cached prefix: same tools replay -> cached=1880;
      renaming the tools -> cached=0, write=1880 (full invalidation).
  [5] Structured-output json_schema IS part of the prefix: same schema replay ->
      cached=1528; changing a property name -> cached=0 (invalidated).

Usage: python bedrock_5_6_cache_coverage.py [--model terra] [--region us-east-1]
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
SEG_WORDS = 900  # ~1800 tok/segment, above the 1024 gate


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="terra")
    p.add_argument("--region", default="us-east-1")
    p.add_argument("--n", type=int, default=6, help="segments for the incremental-warm test")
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

    def usage(out: dict) -> tuple[int, int, int]:
        u = out.get("usage", {}) or {}
        d = u.get("input_tokens_details", {}) or {}
        return (u.get("input_tokens") or 0, d.get("cache_write_tokens") or 0,
                d.get("cached_tokens") or 0)

    print(f"model={model} region={region}")

    # ---------------------------------------------------------------- 1 -------
    # 4 writes/request vs 50 breakpoints for reads.
    # Warm INCREMENTALLY: request k contains segments 0..k with breakpoints after
    # each, so each request only needs ~1 NEW write (the rest are reads). Then
    # probe every position to count how many breakpoints are simultaneously live.
    n = args.n
    key = f"gpt56-cov-incr-n{n}"
    print("=" * 78)
    print(f"[1] 4-writes/request vs 50-breakpoints-for-reads  (N={n}, incremental warm)")

    def segs_body(count: int, mutate: int | None = None) -> dict:
        blocks = []
        for i in range(count):
            tok = f"alt{i}" if mutate == i else f"seg{i}"
            blocks.append({"type": "input_text",
                           "text": f"[S{i}] " + (f"{tok}word " * SEG_WORDS),
                           "prompt_cache_breakpoint": {"mode": "explicit"}})
        blocks.append({"type": "input_text", "text": "Reply OK."})
        return {"model": model, "max_output_tokens": 20, "prompt_cache_key": key,
                "prompt_cache_options": {"mode": "explicit"},
                "input": [{"role": "user", "content": blocks}]}

    for k in range(1, n + 1):
        st, out = post(segs_body(k))
        i_, w, c = usage(out)
        print(f"    warm {k}/{n} segs: input={i_:>6} write={w:>6} cached={c:>6}")
        time.sleep(7)  # let each write settle before the next request

    st, out = post(segs_body(n))
    total_in, _, _ = usage(out)
    per_seg = total_in / n
    print(f"    (~{per_seg:.0f} tok/segment)")
    live = []
    for kmod in range(1, n + 1):
        st, out = post(segs_body(n, mutate=kmod))
        _, w, c = usage(out)
        hit = c / per_seg
        ok = abs(hit - kmod) < 0.5
        if ok:
            live.append(kmod)
        print(f"    modify S{kmod}: cached={c:>6} (~{hit:.2f} segs, expect {kmod})"
              f"  P{kmod} {'LIVE' if ok else 'not honored'}")
    print(f"    => {len(live)} breakpoints simultaneously live: {['P%d' % x for x in live]}")
    print(f"    => {'CONFIRMS >4 readable (4 is a per-request WRITE cap)' if len(live) > 4 else 'only <=4 live even with incremental warm'}")

    # ---------------------------------------------------------------- 2 -------
    print("=" * 78)
    print("[2] prompt_cache_options.ttl values")
    base_in = [{"role": "user", "content": [
        {"type": "input_text", "text": "ttl probe " + ("pad " * 1200),
         "prompt_cache_breakpoint": {"mode": "explicit"}},
        {"type": "input_text", "text": "Reply OK."}]}]
    for ttl in ("30m", "5m", "1h", "24h"):
        st, out = post({"model": model, "max_output_tokens": 20,
                        "prompt_cache_options": {"mode": "explicit", "ttl": ttl},
                        "input": base_in})
        msg = "" if st == 200 else json.dumps(out.get("error", out))[:110]
        print(f"    ttl={ttl:<4} -> HTTP {st} {msg}")

    # ---------------------------------------------------------------- 3 -------
    print("=" * 78)
    print("[3] prompt_cache_retention (deprecated for GPT-5.6 per OpenAI docs)")
    for val in ("in-memory", "24h"):
        st, out = post({"model": model, "max_output_tokens": 20,
                        "prompt_cache_retention": val, "input": base_in})
        msg = "" if st == 200 else json.dumps(out.get("error", out))[:110]
        print(f"    prompt_cache_retention={val:<10} -> HTTP {st} {msg}")

    # ---------------------------------------------------------------- 4 -------
    # tools array in the cached prefix: warm with a big tool list, replay, then
    # CHANGE a tool name and confirm the cache is invalidated.
    print("=" * 78)
    print("[4] tools array participates in the cached prefix")

    def tools_body(variant: str, k: str) -> dict:
        tools = [{"type": "function", "name": f"{variant}_tool_{i}",
                  "description": "Tool " + ("description padding " * 60),
                  "parameters": {"type": "object",
                                 "properties": {"q": {"type": "string"}}}}
                 for i in range(12)]
        return {"model": model, "max_output_tokens": 20, "prompt_cache_key": k,
                "tools": tools,
                "input": [{"role": "user", "content": [
                    {"type": "input_text", "text": "Say OK. " + ("pad " * 200)}]}]}

    st, out = post(tools_body("alpha", "gpt56-cov-tools"))
    print(f"    warm  (12 tools): HTTP {st} write={usage(out)[1]} cached={usage(out)[2]}")
    time.sleep(8)
    st, out = post(tools_body("alpha", "gpt56-cov-tools"))
    _, w2, c2 = usage(out)
    print(f"    replay same tools: write={w2} cached={c2}  {'-> tools ARE cached' if c2 else '-> no hit'}")
    st, out = post(tools_body("beta", "gpt56-cov-tools"))
    _, w3, c3 = usage(out)
    print(f"    tools RENAMED    : write={w3} cached={c3}"
          f"  {'-> changing tools INVALIDATED the cache' if c3 < c2 else '-> unchanged?'}")

    # ---------------------------------------------------------------- 5 -------
    print("=" * 78)
    print("[5] structured-output schema as part of the prefix")

    def schema_body(prop: str, k: str) -> dict:
        return {"model": model, "max_output_tokens": 60, "prompt_cache_key": k,
                "text": {"format": {"type": "json_schema", "name": "out",
                                    "strict": True,
                                    "schema": {"type": "object",
                                               "properties": {prop: {"type": "string"}},
                                               "required": [prop],
                                               "additionalProperties": False}}},
                "input": [{"role": "user", "content": [
                    {"type": "input_text",
                     "text": "Reference: " + ("schema prefix padding " * 500)}]}]}

    st, out = post(schema_body("answer", "gpt56-cov-schema"))
    print(f"    warm  (schema A): HTTP {st} write={usage(out)[1]} cached={usage(out)[2]}")
    time.sleep(8)
    st, out = post(schema_body("answer", "gpt56-cov-schema"))
    _, w5, c5 = usage(out)
    print(f"    replay schema A : write={w5} cached={c5}  {'-> cached' if c5 else '-> no hit'}")
    st, out = post(schema_body("result", "gpt56-cov-schema"))
    _, w6, c6 = usage(out)
    print(f"    schema CHANGED  : write={w6} cached={c6}"
          f"  {'-> schema change invalidated cache' if c6 < c5 else '-> schema not part of prefix'}")

    print("=" * 78)
    print("DONE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
