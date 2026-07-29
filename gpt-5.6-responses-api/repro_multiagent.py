#!/usr/bin/env python3
"""
Probe: does Bedrock's OpenAI Responses API support Multi-Agent
(https://developers.openai.com/api/docs/guides/responses-multi-agent)?

Multi-agent surface per the docs:
  - request param  multi_agent={"enabled": true, "max_concurrent_subagents": N}
  - beta gate      betas=["responses_multi_agent=v1"]
  - output items   multi_agent_call / multi_agent_call_output / agent_message
  - agent tree     /root, /root/<child>, ...

We reuse the exact SigV4 raw-HTTP surface from repro_responses_api.py so this
exercises the same endpoint the report used. Each probe isolates ONE variable so
a rejection tells us WHICH part is unsupported (param vs beta gate vs behavior).
"""
from __future__ import annotations

import json
import os
import sys

# reuse the signed-call helpers from the main harness
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from repro_responses_api import call, create, MODEL, REGION  # noqa: E402

REGION = os.environ.get("AWS_REGION", REGION)
RAW = os.path.join(os.path.dirname(os.path.abspath(__file__)), "raw_repro")


def dump(label: str, r) -> str:
    os.makedirs(RAW, exist_ok=True)
    fn = os.path.join(RAW, f"MA_{label}.txt")
    body = r.text
    with open(fn, "w") as f:
        f.write(f"HTTP {r.status_code}\n\n{body}")
    return body


def short(body: str, n: int = 600) -> str:
    return body[:n].replace("\n", " ")


# A task explicitly asking the model to delegate — should trigger spawn_agent if
# the tree is actually live server-side.
DELEGATE_TASK = (
    "You are a root orchestrator. Delegate to two subagents: one to write a "
    "haiku about the ocean, one to write a haiku about mountains. Spawn them, "
    "collect their results, and return both haikus."
)


def call_ma(body: dict, headers: dict | None = None, label: str = "x"):
    """POST /responses with an arbitrary body; return (status, json_or_text)."""
    b = {"model": MODEL, **body}
    r = call("POST", "/responses", REGION, b, timeout=180)
    txt = dump(label, r)
    try:
        return r.status_code, json.loads(txt)
    except Exception:
        return r.status_code, txt


def probe(label: str, desc: str, body: dict):
    print(f"\n=== {label}: {desc} ===")
    st, j = call_ma(body, label=label)
    print(f"HTTP {st}")
    if isinstance(j, dict):
        if "error" in j:
            e = j["error"]
            msg = e.get("message", e) if isinstance(e, dict) else e
            print(f"  error: {short(str(msg), 400)}")
        else:
            # inspect output items for multi-agent evidence
            items = j.get("output", [])
            types = [it.get("type") for it in items] if isinstance(items, list) else []
            print(f"  status={j.get('status')} output_types={types}")
            ma = [t for t in types if t and "multi_agent" in t or t == "agent_message"]
            if ma:
                print(f"  *** MULTI-AGENT ITEMS PRESENT: {ma} ***")
    else:
        print(f"  text: {short(str(j), 400)}")
    return st, j


def main():
    print(f"region={REGION} model={MODEL}")

    # MA1: param only, no beta gate
    probe("MA1_param_only",
          "multi_agent param, NO betas gate",
          {"input": DELEGATE_TASK,
           "multi_agent": {"enabled": True, "max_concurrent_subagents": 3}})

    # MA2: param + betas field in body
    probe("MA2_param_plus_betas_body",
          "multi_agent param + betas field in request body",
          {"input": DELEGATE_TASK,
           "multi_agent": {"enabled": True, "max_concurrent_subagents": 3},
           "betas": ["responses_multi_agent=v1"]})

    # MA3: enabled=false (is the KEY itself recognized?)
    probe("MA3_enabled_false",
          "multi_agent.enabled=false (does server recognize the key at all?)",
          {"input": "Say hello.",
           "multi_agent": {"enabled": False}})

    # MA4: empty object (schema shape check)
    probe("MA4_empty_obj",
          "multi_agent={} empty object",
          {"input": "Say hello.", "multi_agent": {}})

    # MA5: bogus subkey — does it validate the sub-schema or ignore whole key?
    probe("MA5_bogus_subkey",
          "multi_agent with bogus subkey (validation depth check)",
          {"input": "Say hello.",
           "multi_agent": {"enabled": True, "totally_made_up_field": 123}})

    print("\n(raw responses in raw_repro/MA_*.txt)")


if __name__ == "__main__":
    main()
