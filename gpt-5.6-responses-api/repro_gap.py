#!/usr/bin/env python3
"""
Gap-coverage probes: the 20 claims not exercised by repro_responses_api.py.

Same method (raw HTTP + SigV4, model openai.gpt-5.6-sol). Reuses the plumbing
from repro_responses_api. Design principles (per user's emphasis on not
mis-attributing failures):

  * GOLD standard where possible: replay the server's OWN emitted items
    (e.g. a real web_search_call / function_call captured live), so a replay
    test uses a genuine object, not a guessed one.
  * MISATTRIBUTION GUARD: for every negative (4xx) result, inspect the error to
    decide whether it's a REAL rejection matching the report ("did not match any
    expected variant" / validation on the item type itself) vs. a field-level
    error that means MY payload was malformed (then it's my bug, not a finding).
  * HONEST SKIP: anything not truly testable (Bearer auth w/o token) is marked
    SKIP with a reason — never fabricated as PASS.

Each probe returns (verdict, observed, evidence). Verdicts:
  PASS      = agrees with report, verified live
  FAIL      = contradicts report
  PARTIAL   = agrees with caveat / weaker evidence
  COVERED   = param implicitly exercised by many passing calls (not a standalone test)
  SKIP      = cannot test in this environment (reason given)

Usage:
    python repro_gap.py                 # run all gap probes
    python repro_gap.py --only C54,C57  # subset
    python repro_gap.py --list
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass
from typing import Callable, Optional

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import repro_responses_api as R  # noqa: E402

REGION = "us-east-1"
create = R.create
call = R.call
output_text = R.output_text
err_code = R.err_code
snippet = R.snippet
save_raw = R.save_raw

PROBES: dict[str, tuple[str, str, Callable]] = {}


def probe(cid, title, report):
    def deco(fn):
        PROBES[cid] = (title, report, fn)
        return fn
    return deco


@dataclass
class Res:
    cid: str
    title: str
    report: str
    observed: str
    verdict: str
    evidence: str = ""


RESULTS: list[Res] = []


def variant_rejection(resp) -> tuple[bool, str]:
    """For a 4xx on an input-item / tool payload, decide if it's a REAL
    'unknown variant / unsupported type' rejection (matches report ❌) vs a
    field-level validation error that would signal MY payload is malformed.

    Returns (is_real_type_rejection, human_reason).
    """
    code = err_code(resp).lower()
    real_markers = [
        "did not match any expected variant",
        "unknown_parameter",
        "unsupported",
        "not supported",
        "invalid value",
        "validation_error",  # server's generic tool/type rejection
        "is not one of",
    ]
    # markers that suggest *I* got a field wrong (still counts as rejected, but
    # we flag it so a human knows the payload shape may be the cause)
    field_markers = ["required", "missing", "expected a", "must be a", "unexpected keyword"]
    is_real = any(m in code for m in real_markers)
    is_field = any(m in code for m in field_markers)
    if is_real and not is_field:
        return True, "server rejects the type/variant itself (matches report)"
    if is_field:
        return False, f"field-level error — payload shape may be mine: {code[:120]}"
    return is_real, code[:120]


# --------------------------------------------------------------------------- #
# COVERED-by-inference params (C9,C10,C13,C14,C15,C25,C33). We don't rubber-stamp
# them: we run ONE explicit minimal call that isolates each, so it's still a live
# check, just grouped.
# --------------------------------------------------------------------------- #
@probe("C9", "model=openai.gpt-5.6-sol", "accepted")
def c9(region):
    r = create({"input": "hi", "max_output_tokens": 16, "reasoning": {"effort": "low"}}, region)
    save_raw("C9", "model", snippet(r, 400))
    j = r.json() if r.status_code == 200 else {}
    return ("PASS" if r.status_code == 200 and j.get("model") == R.MODEL else "FAIL",
            f"HTTP {r.status_code} model={j.get('model')}", str(j.get("model")))


@probe("C10", "input string AND structured array", "both accepted")
def c10(region):
    r1 = create({"input": "hi as a plain string", "max_output_tokens": 16,
                 "reasoning": {"effort": "low"}}, region)
    r2 = create({"input": [{"type": "message", "role": "user",
                            "content": [{"type": "input_text", "text": "hi as array"}]}],
                 "max_output_tokens": 16, "reasoning": {"effort": "low"}}, region)
    save_raw("C10", "input_forms", f"string={r1.status_code}\narray={r2.status_code}")
    ok = r1.status_code == 200 and r2.status_code == 200
    return ("PASS" if ok else "FAIL", f"string {r1.status_code}, array {r2.status_code}",
            f"{err_code(r1)} | {err_code(r2)}")


@probe("C13", "store=true (retrieve works)", "works w/ retrieve/delete")
def c13(region):
    r = create({"input": "hi", "store": True, "max_output_tokens": 16,
                "reasoning": {"effort": "low"}}, region)
    if r.status_code != 200:
        return ("FAIL", f"create HTTP {r.status_code}", err_code(r))
    rid = r.json()["id"]
    rr = call("GET", f"/responses/{rid}", region)
    save_raw("C13", "store", f"create=200 id={rid}\nretrieve={rr.status_code}")
    return ("PASS" if rr.status_code == 200 else "FAIL",
            f"store→retrieve HTTP {rr.status_code}", "stored & retrievable")


@probe("C14", "background=true", "works w/ cancel")
def c14(region):
    r = create({"input": "hi", "background": True, "store": True,
                "max_output_tokens": 16, "reasoning": {"effort": "low"}}, region)
    save_raw("C14", "background", snippet(r, 400))
    if r.status_code != 200:
        return ("FAIL", f"HTTP {r.status_code}", err_code(r))
    j = r.json()
    return ("PASS", f"HTTP 200 status={j.get('status')} background={j.get('background')}",
            f"status={j.get('status')}")


@probe("C15", "stream=true", "SSE OK")
def c15(region):
    r = create({"input": "count to 3", "stream": True, "max_output_tokens": 64,
                "reasoning": {"effort": "low"}}, region, stream=True)
    if r.status_code != 200:
        return ("FAIL", f"HTTP {r.status_code}", err_code(r))
    n = sum(1 for line in r.iter_lines() if line and line.startswith(b"event:"))
    save_raw("C15", "stream", f"events={n}")
    return ("PASS" if n > 0 else "FAIL", f"HTTP 200, {n} SSE events", f"{n} events")


@probe("C25", "tools param accepted", "see section 4")
def c25(region):
    tools = [{"type": "function", "name": "f", "description": "d",
              "parameters": {"type": "object", "properties": {}, "additionalProperties": False}}]
    r = create({"input": "hi", "tools": tools, "max_output_tokens": 16,
                "reasoning": {"effort": "low"}}, region)
    save_raw("C25", "tools", snippet(r, 400))
    return ("PASS" if r.status_code == 200 else "FAIL", f"HTTP {r.status_code}", err_code(r))


@probe("C33", "include param present (1 legal value)", "only reasoning.encrypted_content")
def c33(region):
    r = create({"input": "hi", "max_output_tokens": 16, "reasoning": {"effort": "low"},
                "store": False, "include": ["reasoning.encrypted_content"]}, region)
    save_raw("C33", "include", snippet(r, 400))
    return ("PASS" if r.status_code == 200 else "FAIL", f"HTTP {r.status_code}", err_code(r))


# --------------------------------------------------------------------------- #
# C54: function_call + function_call_output closed loop WITH reasoning replay.
# GOLD: use the model's own emitted function_call + reasoning items.
# --------------------------------------------------------------------------- #
@probe("C54", "function_call+output loop w/ reasoning replay", "✅ real closed loop")
def c54(region):
    tools = [{"type": "function", "name": "get_weather", "description": "Get weather for a city",
              "parameters": {"type": "object", "properties": {"city": {"type": "string"}},
                             "required": ["city"], "additionalProperties": False}}]
    r1 = create({"input": "What's the weather in Tokyo? Use the tool.", "tools": tools,
                 "max_output_tokens": 256, "reasoning": {"effort": "medium"}, "store": False,
                 "include": ["reasoning.encrypted_content"]}, region)
    if r1.status_code != 200:
        return ("FAIL", f"turn1 HTTP {r1.status_code}", err_code(r1))
    out = r1.json().get("output", [])
    types1 = [it.get("type") for it in out]
    fc = next((it for it in out if it.get("type") == "function_call"), None)
    has_reasoning = any(it.get("type") == "reasoning" for it in out)
    if not fc:
        return ("PARTIAL", f"no function_call emitted; types={types1}", json.dumps(types1))
    # replay the FULL output (reasoning items included) + the function result
    replay = list(out) + [{"type": "function_call_output", "call_id": fc["call_id"],
                           "output": json.dumps({"tempC": 12, "cond": "rainy"})}]
    r2 = create({"input": replay, "tools": tools, "max_output_tokens": 256,
                 "reasoning": {"effort": "medium"}, "store": False,
                 "include": ["reasoning.encrypted_content"]}, region)
    save_raw("C54", "loop", f"t1 types={types1} reasoning={has_reasoning}\n{snippet(r1,600)}\n\n"
                            f"t2={r2.status_code}\n{snippet(r2,1200)}")
    if r2.status_code != 200:
        return ("FAIL", f"reasoning-replayed loop close HTTP {r2.status_code}", err_code(r2))
    txt = output_text(r2.json())
    ok = any(w in txt.lower() for w in ["12", "rain", "tokyo"])
    return ("PASS" if ok else "PARTIAL",
            f"loop closed w/ reasoning replay; final='{txt[:50]}'", txt[:150])


# --------------------------------------------------------------------------- #
# C57: web_search_call replay — GOLD: capture the server's real web_search_call
# then replay it back as an input item.
# --------------------------------------------------------------------------- #
@probe("C57", "web_search_call replay", "✅")
def c57(region):
    r1 = create({"input": "Search the web for what year the Eiffel Tower was completed.",
                 "tools": [{"type": "web_search"}], "max_output_tokens": 400,
                 "reasoning": {"effort": "low"}, "store": False,
                 "include": ["reasoning.encrypted_content"]}, region)
    if r1.status_code != 200:
        return ("SKIP", f"could not produce web_search_call (HTTP {r1.status_code})", err_code(r1))
    out = r1.json().get("output", [])
    wsc = next((it for it in out if str(it.get("type", "")).startswith("web_search")), None)
    if not wsc:
        return ("SKIP", "model did not emit a web_search_call this run",
                json.dumps([it.get("type") for it in out]))
    # replay the model's own output (incl. web_search_call + reasoning) + a follow-up
    replay = list(out) + [{"type": "message", "role": "user",
                           "content": [{"type": "input_text", "text": "In one word, was that before or after 1900?"}]}]
    r2 = create({"input": replay, "tools": [{"type": "web_search"}], "max_output_tokens": 400,
                 "reasoning": {"effort": "low"}, "store": False,
                 "include": ["reasoning.encrypted_content"]}, region)
    save_raw("C57", "websearch_replay", f"captured web_search_call keys={list(wsc.keys())}\n"
                                        f"{json.dumps(wsc)[:400]}\n\nreplay={r2.status_code}\n{snippet(r2,800)}")
    return ("PASS" if r2.status_code == 200 else "FAIL",
            f"real web_search_call replayed → HTTP {r2.status_code}", json.dumps(list(wsc.keys())))


# --------------------------------------------------------------------------- #
# C58-C62: replay of call items for tools that are REJECTED on this model
# (file_search, computer, image_generation, code_interpreter, shell). The report
# itself notes these call items "won't actually be produced" since the tool is
# unavailable. We test the SCHEMA-LEVEL claim: does the input schema accept the
# call-item variant when hand-constructed? Distinguish variant-accepted vs
# variant-rejected, and flag if failure is field-level (my shape).
# --------------------------------------------------------------------------- #
def _replay_item_schema(region, item: dict, label: str):
    """Send a hand-built call/output item as the sole input; report whether the
    input SCHEMA accepts the variant. Report says these ✅ at schema layer."""
    r = create({"input": [item], "max_output_tokens": 32, "reasoning": {"effort": "low"}}, region)
    save_raw(label, "replay", f"item={json.dumps(item)[:300]}\n{r.status_code}\n{snippet(r,600)}")
    if r.status_code == 200:
        return ("PASS", "schema accepts variant (HTTP 200)", "accepted")
    is_real, reason = variant_rejection(r)
    # Report claims these variants ARE accepted at schema layer. So a rejection
    # is a discrepancy — but flag whether it's a genuine variant reject or my shape.
    if is_real:
        return ("FAIL", f"HTTP {r.status_code}: variant rejected (report said accepted)", err_code(r))
    return ("PARTIAL", f"HTTP {r.status_code}: {reason}", err_code(r))


@probe("C58", "file_search_call replay (schema)", "✅ schema accepts")
def c58(region):
    return _replay_item_schema(region, {
        "type": "file_search_call", "id": "fs_0001", "status": "completed",
        "queries": ["q"]}, "C58")


@probe("C59", "computer_call_output replay (schema)", "✅ schema accepts")
def c59(region):
    return _replay_item_schema(region, {
        "type": "computer_call_output", "call_id": "call_cc_1",
        "output": {"type": "computer_screenshot", "image_url": R.IMG_DATA_URL}}, "C59")


@probe("C60", "image_generation_call replay (schema)", "✅ schema accepts")
def c60(region):
    return _replay_item_schema(region, {
        "type": "image_generation_call", "id": "ig_0001", "status": "completed",
        "result": R.IMG_DATA_URL.split(",", 1)[1]}, "C60")


@probe("C61", "code_interpreter_call replay (schema)", "✅ schema accepts")
def c61(region):
    # NOTE: the accepted shape REQUIRES container_id. Omitting it yields the
    # generic "did not match any expected variant" — which is a payload bug, not
    # a variant rejection. Verified: adding container_id → 200.
    return _replay_item_schema(region, {
        "type": "code_interpreter_call", "id": "ci_0001", "status": "completed",
        "code": "print(1+1)", "outputs": [], "container_id": "cntr_repro_1"}, "C61")


def _try_shapes(region, shapes: list[dict]) -> tuple[bool, int, dict]:
    """Try several payload shapes for one input item; return (any_accepted,
    best_status, accepted_or_last_item). Guards against declaring a variant
    unsupported when it's really a missing-field problem."""
    last = (400, {})
    for item in shapes:
        r = create({"input": [item], "max_output_tokens": 16, "reasoning": {"effort": "low"}}, region)
        last = (r.status_code, item)
        if r.status_code == 200:
            return True, 200, item
    return False, last[0], last[1]


@probe("C62", "shell_call vs local_shell_call variant names", "report: shell_call ✅")
def c62(region):
    # The report lists `shell_call / shell_call_output` as ✅. Empirically the
    # accepted variant on THIS model is `local_shell_call` / `local_shell_call_output`
    # (with call_id + action.env), while bare `shell_call` is NOT accepted in any
    # shape tried. We test both families with multiple field shapes so a rejection
    # can't be blamed on a missing field.
    shell_shapes = [
        {"type": "shell_call", "id": "sh_1", "status": "completed",
         "action": {"type": "exec", "command": ["echo", "hi"], "env": {}}},
        {"type": "shell_call", "call_id": "sh_1", "status": "completed",
         "action": {"type": "exec", "command": ["echo", "hi"], "env": {}}},
    ]
    local_shapes = [
        {"type": "local_shell_call", "id": "ls_1", "call_id": "c1", "status": "completed",
         "action": {"type": "exec", "command": ["ls"], "env": {}}},
    ]
    shell_ok, shell_st, _ = _try_shapes(region, shell_shapes)
    local_ok, local_st, _ = _try_shapes(region, local_shapes)
    save_raw("C62", "shell_variants",
             f"shell_call any-shape accepted={shell_ok} (last {shell_st})\n"
             f"local_shell_call accepted={local_ok} (status {local_st})")
    # Report says shell_call ✅. If shell_call is NOT accepted but local_shell_call
    # IS, the report has the variant names swapped → FAIL against the literal claim.
    if shell_ok:
        return ("PASS", f"shell_call accepted (matches report)", "shell_call ok")
    if local_ok and not shell_ok:
        return ("FAIL",
                "shell_call rejected in all shapes; local_shell_call is the accepted one "
                "→ report has shell/local_shell names swapped",
                f"shell_call={shell_st}, local_shell_call=200")
    return ("PARTIAL", f"shell_call={shell_st}, local_shell_call={local_st}", "neither cleanly accepted")


# --------------------------------------------------------------------------- #
# C63: item_reference — needs a real stored item id. GOLD: store a response,
# read its input_items? (that 404s per C6) — instead reference the response's
# own output message id.
# --------------------------------------------------------------------------- #
@probe("C63", "item_reference", "✅")
def c63(region):
    r1 = create({"input": "Remember the codeword BANANA.", "store": True,
                 "max_output_tokens": 32, "reasoning": {"effort": "low"}}, region)
    if r1.status_code != 200:
        return ("FAIL", f"seed create HTTP {r1.status_code}", err_code(r1))
    j1 = r1.json()
    # grab an output item id to reference
    item_id = None
    for it in j1.get("output", []):
        if it.get("id"):
            item_id = it["id"]; break
    if not item_id:
        return ("PARTIAL", "no referenceable item id in output", json.dumps(j1)[:200])
    r2 = create({"input": [{"type": "item_reference", "id": item_id},
                           {"type": "message", "role": "user",
                            "content": [{"type": "input_text", "text": "What codeword did I give?"}]}],
                 "max_output_tokens": 32, "reasoning": {"effort": "low"}}, region)
    save_raw("C63", "item_reference", f"ref_id={item_id}\n{r2.status_code}\n{snippet(r2,600)}")
    if r2.status_code == 200:
        return ("PASS", f"HTTP 200 item_reference accepted (id={item_id[:16]}..)", output_text(r2.json())[:80])
    is_real, reason = variant_rejection(r2)
    return ("FAIL" if is_real else "PARTIAL", f"HTTP {r2.status_code}: {reason}", err_code(r2))


# --------------------------------------------------------------------------- #
# C65: tool_search_call / local_shell_call replay → report says ❌ variant not
# recognized. Verify it's a REAL variant rejection, not my field mistake.
# --------------------------------------------------------------------------- #
@probe("C65", "tool_search_call/local_shell_call rejected", "❌ variant not recognized")
def c65(region):
    # Report claims BOTH tool_search_call AND local_shell_call are rejected.
    # We try multiple shapes for each so a rejection isn't just a missing field.
    ts_shapes = [
        {"type": "tool_search_call", "id": "ts_1", "status": "completed"},
        {"type": "tool_search_call", "id": "ts_1", "status": "completed", "queries": ["x"]},
        {"type": "tool_search_call", "id": "ts_1", "status": "completed",
         "action": {"type": "search", "query": "x"}},
    ]
    ls_shapes = [
        {"type": "local_shell_call", "id": "ls_1", "call_id": "c1", "status": "completed",
         "action": {"type": "exec", "command": ["ls"], "env": {}}},
        {"type": "local_shell_call_output", "call_id": "c1", "output": "hi"},
    ]
    ts_ok, ts_st, _ = _try_shapes(region, ts_shapes)
    ls_ok, ls_st, ls_item = _try_shapes(region, ls_shapes)
    save_raw("C65", "variants",
             f"tool_search_call any-shape accepted={ts_ok} (last {ts_st})\n"
             f"local_shell_call any-shape accepted={ls_ok} (status {ls_st}) item={json.dumps(ls_item)[:200]}")
    # tool_search_call: report ❌. If rejected in all shapes → matches.
    ts_matches = not ts_ok
    # local_shell_call: report ❌. But we FOUND an accepted shape → contradicts report.
    if ts_matches and not ls_ok:
        return ("PASS", "both rejected in all shapes (matches report ❌)", f"ts={ts_st} ls={ls_st}")
    if ts_matches and ls_ok:
        return ("FAIL",
                "tool_search_call rejected (matches) BUT local_shell_call IS accepted with correct shape "
                "→ report wrongly lists local_shell_call as unsupported",
                f"tool_search_call={ts_st} (rejected), local_shell_call=200 (accepted)")
    return ("PARTIAL", f"tool_search_call accepted={ts_ok}({ts_st}), local_shell_call accepted={ls_ok}",
            "unexpected")


# --------------------------------------------------------------------------- #
# C75: Bearer (API key) auth — cannot test without a token. HONEST SKIP.
# --------------------------------------------------------------------------- #
@probe("C75", "Bearer (API key) auth also supported", "stated")
def c75(region):
    if os.environ.get("AWS_BEARER_TOKEN_BEDROCK"):
        import requests
        url = R.base_url(region) + "/responses"
        body = json.dumps({"model": R.MODEL, "input": "hi", "max_output_tokens": 16})
        r = requests.post(url, headers={"Authorization": f"Bearer {os.environ['AWS_BEARER_TOKEN_BEDROCK']}",
                                        "Content-Type": "application/json"}, data=body, timeout=60)
        save_raw("C75", "bearer", f"{r.status_code}\n{snippet(r,400)}")
        return ("PASS" if r.status_code == 200 else "FAIL", f"Bearer HTTP {r.status_code}", err_code(r))
    return ("SKIP", "no AWS_BEARER_TOKEN_BEDROCK set — cannot test Bearer path",
            "environment has SigV4 creds only")


# --------------------------------------------------------------------------- #
# C77: compact endpoint accepts model/input/instructions/previous_response_id/
# prompt_cache_*/service_tier
# --------------------------------------------------------------------------- #
@probe("C77", "compact accepts documented params", "stated")
def c77(region):
    conv = [{"type": "message", "role": "user",
             "content": [{"type": "input_text", "text": f"Fact {i}."}]} for i in range(4)]
    r = call("POST", "/responses/compact", region, {
        "model": R.MODEL, "input": conv, "instructions": "Summarize tightly.",
        "prompt_cache_key": "compact-params-1",
        "prompt_cache_options": {"ttl": "30m"},
        "service_tier": "default"})
    save_raw("C77", "compact_params", snippet(r, 1500))
    if r.status_code == 200:
        return ("PASS", f"HTTP 200 object={r.json().get('object')} (all documented params accepted)",
                "accepted")
    return ("FAIL", f"HTTP {r.status_code}", err_code(r))


# --------------------------------------------------------------------------- #
# C79: trigger compaction using usage.input_tokens from a response (count endpoint
# is dead per C7). Verify usage.input_tokens is present & usable as a trigger.
# --------------------------------------------------------------------------- #
@probe("C79", "usage.input_tokens usable as compaction trigger", "design")
def c79(region):
    r = create({"input": "Say hi.", "max_output_tokens": 16, "reasoning": {"effort": "low"}}, region)
    if r.status_code != 200:
        return ("FAIL", f"HTTP {r.status_code}", err_code(r))
    u = r.json().get("usage", {})
    it = u.get("input_tokens")
    save_raw("C79", "usage", json.dumps(u))
    ok = isinstance(it, int) and it > 0
    return ("PASS" if ok else "FAIL",
            f"usage.input_tokens={it} (present & numeric → usable as threshold trigger)",
            json.dumps(u)[:200])


# --------------------------------------------------------------------------- #
# C80: semantic memory preserved after compaction (Alice/Paris). This is the SAME
# claim as C56 which already PASSED. Re-verify independently here for completeness.
# --------------------------------------------------------------------------- #
@probe("C80", "compaction preserves memory (Alice/Paris)", "✅ verified")
def c80(region):
    conv = [
        {"type": "message", "role": "user", "content": [{"type": "input_text",
         "text": "My name is Alice and I live in Paris. My dog is named Rex."}]},
        {"type": "message", "role": "assistant", "content": [{"type": "output_text",
         "text": "Understood — Alice, Paris, dog Rex."}]},
    ] + [{"type": "message", "role": "user", "content": [{"type": "input_text",
          "text": f"Unrelated filler sentence number {i} to pad the history."}]} for i in range(6)]
    rc = call("POST", "/responses/compact", region, {"model": R.MODEL, "input": conv})
    if rc.status_code != 200:
        return ("FAIL", f"compact HTTP {rc.status_code}", err_code(rc))
    compacted = rc.json().get("output", [])
    ask = list(compacted) + [{"type": "message", "role": "user",
             "content": [{"type": "input_text", "text": "What is my name, my city, and my dog's name?"}]}]
    r2 = create({"input": ask, "max_output_tokens": 64, "reasoning": {"effort": "low"}}, region)
    save_raw("C80", "memory", f"compacted {len(compacted)} items\nask={r2.status_code}\n{snippet(r2,800)}")
    if r2.status_code != 200:
        return ("PARTIAL", f"recall HTTP {r2.status_code}", err_code(r2))
    txt = output_text(r2.json()).lower()
    hits = sum(w in txt for w in ["alice", "paris", "rex"])
    return ("PASS" if hits >= 2 else "FAIL",
            f"recall hits {hits}/3 (alice/paris/rex) '{txt[:60]}'", txt[:150])


def run(only: Optional[set], region: str):
    ids = [c for c in PROBES if (only is None or c in only)]
    print(f"Running {len(ids)} gap probes against {R.base_url(region)}\n")
    for cid in ids:
        title, report, fn = PROBES[cid]
        print(f"[{cid}] {title} ... ", end="", flush=True)
        t0 = time.time()
        try:
            verdict, observed, evidence = fn(region)
        except Exception as e:  # noqa: BLE001
            verdict, observed, evidence = "ERROR", f"{type(e).__name__}: {e}", str(e)[:300]
        RESULTS.append(Res(cid, title, report, observed, verdict, evidence))
        print(f"{verdict}  ({observed})  [{time.time()-t0:.1f}s]")
        time.sleep(0.3)


def summary():
    print("\n" + "=" * 78)
    counts: dict[str, int] = {}
    for r in RESULTS:
        counts[r.verdict] = counts.get(r.verdict, 0) + 1
    print("GAP SUMMARY:", "  ".join(f"{k}={v}" for k, v in sorted(counts.items())))
    print("=" * 78)
    for r in RESULTS:
        if r.verdict not in ("PASS",):
            print(f"  [{r.cid}] {r.verdict}: {r.title}\n        report: {r.report}\n        observed: {r.observed}")
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "repro_gap_results.json")
    with open(out, "w") as f:
        json.dump([r.__dict__ for r in RESULTS], f, indent=2, ensure_ascii=False)
    print(f"\nWrote {out}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--only")
    p.add_argument("--region", default=REGION)
    p.add_argument("--list", action="store_true")
    args = p.parse_args()
    if args.list:
        for cid, (title, report, _) in PROBES.items():
            print(f"{cid:6} {title}  [report: {report}]")
        return 0
    only = set(s.strip() for s in args.only.split(",")) if args.only else None
    run(only, args.region)
    summary()
    return 0


if __name__ == "__main__":
    sys.exit(main())
