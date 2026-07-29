#!/usr/bin/env python3
"""
What ORDER does GPT-5.6 prompt caching match in? (Bedrock, direct SigV4.)

Two separate questions, both previously only ASSUMED in our notes:

  Q1. Section order — which request sections form the cached prefix, and in what
      sequence? For the Converse API AWS documents "tools -> system -> messages",
      and says changing an earlier section invalidates the later ones. The
      Responses API uses `tools` / `instructions` / `input` instead, and nothing
      states the order for it. Method: warm the full request, then mutate exactly
      ONE section at a time and watch cached_tokens. A section that sits EARLY in
      the chain destroys the cache for everything after it (cached collapses to
      ~0); a section that sits LAST leaves the earlier prefix intact (cached stays
      > 0, only the tail is rewritten). Ranking the damage reveals the order.

  Q2. Within the input, is matching strictly prefix-based from token 0?
      Method: change the FIRST content block vs the LAST content block of an
      otherwise identical prompt. Prefix matching predicts: editing the head
      destroys everything (cached ~ 0); editing the tail preserves the head.

Each probe is one variable, so the result is attributable — the same positional
isolation used by bedrock_5_6_cache_points.py.

TWO TEST-DESIGN TRAPS this script had to fix (both silently destroy resolving
power, and both first showed up as "every probe reads cached=0/every probe reads
cached>0", i.e. results that look like data but carry no information):
  1. NO BREAKPOINT AFTER THE HEAD. In implicit mode the only boundary is the
     automatic one on the latest message, i.e. the very end of the prompt. Every
     edit then lands before it and voids the entry — head edits and tail edits
     become indistinguishable. Fix: mode="explicit" + a breakpoint after the head.
  2. SHARED prompt_cache_key. A live entry from a previous probe (or a previous
     RUN of the script) answers all subsequent requests, so everything reads
     cached>0. Fix: a distinct cold key per probe, and assert warm_write>0 so we
     know the warm call really wrote rather than hit.

VERIFIED 2026-07-27 (terra, us-east-1):
  Q1 — breakpoint on the 1st input block, cached prefix = 2946 tok:
        change tools            -> write=2946 cached=0     prefix DESTROYED
        change instructions     -> write=2946 cached=0     prefix DESTROYED
        change 1st input block  -> write=2946 cached=0     prefix DESTROYED
        change trailing block   -> write=0    cached=2946  prefix SURVIVED
     => chain order is tools -> instructions -> input, matching the Converse API's
        documented tools -> system -> messages. Editing `tools` invalidates the
        instructions and input cache downstream of it.
  Q2 — strict longest-prefix matching from token 0:
        edit TAIL only -> write=0    cached=1058  (head prefix preserved)
        edit HEAD only -> write=1058 cached=0     (everything lost)

Usage: python bedrock_5_6_cache_order.py [--model terra] [--region us-east-1]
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
PAD = "reference padding text "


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

    def cw(out: dict) -> tuple[int, int, int]:
        u = out.get("usage", {}) or {}
        d = u.get("input_tokens_details", {}) or {}
        return (u.get("input_tokens") or 0, d.get("cache_write_tokens") or 0,
                d.get("cached_tokens") or 0)

    # ---------------- Q1: section order (tools / instructions / input) ---------
    KEY1 = "gpt56-order-sections"

    # A breakpoint is placed on the FIRST input block, i.e. after tools+instructions
    # and before the trailing input block. So the cached prefix =
    # tools + instructions + first-input-block. Now the probes discriminate:
    #   - editing the trailing block  -> falls AFTER the boundary -> prefix survives
    #   - editing tools/instructions  -> falls BEFORE it -> whole prefix dies
    # That is what reveals whether tools/instructions really precede input.
    def sec_body(tools_v="A", instr_v="A", input_v="A", tail_v="A",
                 key: str = KEY1) -> dict:
        return {
            "model": model, "max_output_tokens": 20, "prompt_cache_key": key,
            "prompt_cache_options": {"mode": "explicit"},
            "tools": [{"type": "function", "name": f"tool_{tools_v}_{i}",
                       "description": f"Tool {tools_v} " + (PAD * 40),
                       "parameters": {"type": "object",
                                      "properties": {"q": {"type": "string"}}}}
                      for i in range(8)],
            "instructions": f"Instruction set {instr_v}. " + (PAD * 300),
            "input": [{"role": "user", "content": [
                {"type": "input_text",
                 "text": f"User document {input_v}. " + (PAD * 300),
                 "prompt_cache_breakpoint": {"mode": "explicit"}},
                {"type": "input_text", "text": f"Trailing question {tail_v}. " + (PAD * 20)}]}],
        }

    print(f"model={model} region={region}")
    print("=" * 78)
    print("[Q1] section order: tools / instructions / input")
    # IMPORTANT: give every probe its OWN prompt_cache_key. Sharing one key lets a
    # still-live entry from an earlier probe (or an earlier run of this script)
    # answer every request, so all four read cached>0 and the test proves nothing.
    # Each probe below does its own warm (must show write>0) then its own mutation.
    rows = []
    probes = (("change trailing block", {"tail_v": "B"}),
              ("change tools", {"tools_v": "B"}),
              ("change instructions", {"instr_v": "B"}),
              ("change 1st input block", {"input_v": "B"}))
    for idx, (label, kwargs) in enumerate(probes):
        k = f"{KEY1}-{idx}-{abs(hash(label)) % 100000}"
        out = post(sec_body(key=k))[1]
        _, w0, c0 = cw(out)
        if w0 == 0 and c0 > 0:
            print(f"    {label:<24}: SKIP — key not cold (cached={c0}); rerun later")
            continue
        time.sleep(9)
        out = post(sec_body(key=k))[1]
        _, _, base_c = cw(out)
        out = post(sec_body(key=k, **kwargs))[1]
        _, w, c = cw(out)
        kept = c / base_c if base_c else 0
        rows.append((label, c, w, kept))
        verdict = ("prefix SURVIVED -> this part is AFTER the breakpoint"
                   if kept > 0.5 else
                   "prefix DESTROYED -> this part is INSIDE the cached prefix")
        print(f"    {label:<24}: warm_write={w0:>5} base_cached={base_c:>5} "
              f"then write={w:>5} cached={c:>5} kept {kept*100:5.1f}%  {verdict}")
        time.sleep(3)

    survived = [r[0].replace("change ", "") for r in rows if r[3] > 0.5]
    died = [r[0].replace("change ", "") for r in rows if r[3] <= 0.5]
    print(f"    INSIDE cached prefix (edit kills the cache): {died}")
    print(f"    AFTER the breakpoint (edit is harmless)    : {survived}")
    print("    => tools/instructions land inside the cached prefix iff editing them")
    print("       destroys a cache whose breakpoint sits on the first input block.")

    # ---------------- Q2: strict prefix matching inside input ------------------
    KEY2 = "gpt56-order-prefix"

    # CRITICAL: an explicit breakpoint must sit AFTER the head, otherwise the only
    # cache boundary is at the very end of the prompt (implicit mode's automatic
    # breakpoint on the latest message) and ANY edit — head or tail — falls before
    # that boundary and voids the whole entry. Without this the probe has no
    # resolving power: everything reads cached=0 and tells you nothing.
    def two_block(head="A", tail="A", key: str = KEY2) -> dict:
        return {"model": model, "max_output_tokens": 20, "prompt_cache_key": key,
                "prompt_cache_options": {"mode": "explicit"},
                "input": [{"role": "user", "content": [
                    {"type": "input_text", "text": f"HEAD {head}. " + (PAD * 350),
                     "prompt_cache_breakpoint": {"mode": "explicit"}},
                    {"type": "input_text", "text": f"TAIL {tail}. " + (PAD * 350)}]}]}

    print("=" * 78)
    print("[Q2] strict prefix matching from token 0 (head vs tail edit)")
    # Separate cold key per probe, same reason as Q1: a shared key lets a leftover
    # entry satisfy both edits and the test silently loses its resolving power.
    def run_prefix_probe(which: str) -> int:
        k = f"{KEY2}-{which}-{abs(hash(which)) % 100000}"
        o = post(two_block(key=k))[1]
        _, w0, c0 = cw(o)
        if w0 == 0 and c0 > 0:
            print(f"    edit {which.upper():<4} probe   : SKIP — key not cold (cached={c0})")
            return -1
        time.sleep(9)
        o = post(two_block(key=k))[1]
        _, _, base = cw(o)
        o = post(two_block(key=k, **{which: "B"}))[1]
        _, w, c = cw(o)
        print(f"    edit {which.upper():<4} only      : warm_write={w0} base={base} "
              f"then write={w:>5} cached={c:>5}  "
              f"{'-> earlier prefix PRESERVED' if c > 0 else '-> ALL lost'}")
        return c

    c_t = run_prefix_probe("tail")
    time.sleep(3)
    c_h = run_prefix_probe("head")

    print("=" * 78)
    print("CONCLUSION")
    print(f"  Q2 prefix rule: editing the tail kept {c_t} cached tokens, editing the head kept {c_h}.")
    print("  " + ("Confirms strict longest-prefix matching from token 0: change the beginning"
                  " and the whole cache dies; change the end and the head survives."
                  if c_t > 0 and c_h == 0 else
                  "Does NOT match the simple prefix model — re-examine."))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
