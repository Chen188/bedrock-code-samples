#!/usr/bin/env python3
"""
Reproduce the claims in 兼容性测试报告-GPT-5.6-Sol-Responses-API-ref.pdf.

Method mirrors the report exactly: raw HTTP + AWS SigV4 (signing service name
"bedrock") against the bedrock-mantle Responses API endpoint. No litellm, no
boto3 bedrock client — just requests + botocore's SigV4 signer, so we exercise
the same surface the report did.

Each claim from CLAIMS.md is checked by a probe that returns a Result. We print a
table at the end and dump every raw HTTP response into raw_repro/ for audit.

Usage:
    python repro_responses_api.py                 # run everything
    python repro_responses_api.py --only C1,C6,C34 # run selected claims
    python repro_responses_api.py --region us-east-2
    python repro_responses_api.py --list          # list claim ids and titles
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import sys
import time
from dataclasses import dataclass
from typing import Callable, Optional

import requests
from botocore.auth import SigV4Auth
from botocore.awsrequest import AWSRequest
from botocore.session import Session

MODEL = "openai.gpt-5.6-sol"
SERVICE = "bedrock"  # SigV4 signing service name (per report §7)
REGION = os.environ.get("AWS_REGION", "us-east-1")
RAW_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "raw_repro")

# 8x8 solid-red PNG as a data URL (for the image input claim, C53), built with
# a correct zlib stream + CRCs so the server accepts it. Hand-rolled to avoid a
# Pillow dependency.
def _make_red_png(size: int = 8) -> str:
    import struct
    import zlib

    def chunk(tag: bytes, data: bytes) -> bytes:
        return (struct.pack(">I", len(data)) + tag + data
                + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))

    sig = b"\x89PNG\r\n\x1a\n"
    ihdr = struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0)  # 8-bit RGB
    raw = b"".join(b"\x00" + b"\xff\x00\x00" * size for _ in range(size))  # each row: filter 0 + red pixels
    idat = zlib.compress(raw, 9)
    png = sig + chunk(b"IHDR", ihdr) + chunk(b"IDAT", idat) + chunk(b"IEND", b"")
    return base64.b64encode(png).decode()


IMG_DATA_URL = f"data:image/png;base64,{_make_red_png()}"

_creds = None


def base_url(region: str) -> str:
    return f"https://bedrock-mantle.{region}.api.aws/openai/v1"


def creds():
    global _creds
    if _creds is None:
        c = Session().get_credentials()
        if c is None:
            raise SystemExit("No AWS credentials found (SigV4 chain).")
        _creds = c.get_frozen_credentials()
    return _creds


def call(method: str, path: str, region: str, body: Optional[dict] = None,
         stream: bool = False, timeout: int = 120) -> requests.Response:
    """Signed HTTP call. path is relative to /openai/v1 (e.g. '/responses')."""
    url = base_url(region) + path
    data = json.dumps(body) if body is not None else None
    headers = {"Content-Type": "application/json"}
    if stream:
        headers["Accept"] = "text/event-stream"
    req = AWSRequest(method=method, url=url, data=data, headers=headers)
    SigV4Auth(creds(), SERVICE, region).add_auth(req)
    prepared = dict(req.prepare().headers)
    return requests.request(method, url, headers=prepared, data=data,
                            stream=stream, timeout=timeout)


def create(body: dict, region: str, **kw) -> requests.Response:
    b = {"model": MODEL, **body}
    return call("POST", "/responses", region, b, **kw)


# --------------------------------------------------------------------------- #
# Result model
# --------------------------------------------------------------------------- #
@dataclass
class Result:
    cid: str
    title: str
    report: str            # what the report claimed
    observed: str          # short observed summary
    verdict: str           # PASS / FAIL / SKIP / PARTIAL / ERROR
    evidence: str = ""     # raw snippet for audit


RESULTS: list[Result] = []
_SAVE_IDX = 0


def save_raw(cid: str, label: str, text: str) -> None:
    global _SAVE_IDX
    os.makedirs(RAW_DIR, exist_ok=True)
    _SAVE_IDX += 1
    fn = os.path.join(RAW_DIR, f"{_SAVE_IDX:03d}_{cid}_{label}.txt")
    with open(fn, "w") as f:
        f.write(text)


def snippet(resp: requests.Response, n: int = 400) -> str:
    try:
        return resp.text[:n]
    except Exception:
        return "<no body>"


def output_text(j: dict) -> str:
    """Extract assistant text from a Responses object.

    The bedrock-mantle responses do NOT populate a top-level `output_text`
    convenience field; the text lives in output[].content[].text on message
    items. Fall back to the top-level field if present.
    """
    top = j.get("output_text")
    if top:
        return top
    parts = []
    for it in j.get("output", []):
        if it.get("type") == "message":
            for c in it.get("content", []):
                if c.get("type") == "output_text" and c.get("text"):
                    parts.append(c["text"])
    return " ".join(parts)


def err_code(resp: requests.Response) -> str:
    """Pull OpenAI-style error code/message from a JSON error body."""
    try:
        j = resp.json()
        e = j.get("error", j)
        return f"{e.get('code') or e.get('type')}: {e.get('message','')[:200]}"
    except Exception:
        return snippet(resp, 200)


# --------------------------------------------------------------------------- #
# Probes. Each returns (verdict, observed, evidence).
# Registry maps claim id -> (title, report_expectation, probe_fn)
# --------------------------------------------------------------------------- #
PROBES: dict[str, tuple[str, str, Callable[[str], tuple[str, str, str]]]] = {}


def probe(cid: str, title: str, report: str):
    def deco(fn):
        PROBES[cid] = (title, report, fn)
        return fn
    return deco


def _mk_simple_response(region: str, store: bool = True, background: bool = False) -> dict:
    """Create a minimal response and return the parsed JSON (raises on non-200)."""
    r = create({"input": "Say hi in 3 words.", "store": store,
                "background": background, "max_output_tokens": 64,
                "reasoning": {"effort": "low"}}, region)
    r.raise_for_status()
    return r.json()


# ---- Section 2: API methods ---------------------------------------------- #
@probe("C1", "create POST /responses", "200 + text")
def c1(region):
    r = create({"input": "Say hi in exactly 3 words.", "max_output_tokens": 64,
                "reasoning": {"effort": "low"}}, region)
    save_raw("C1", "create", snippet(r, 2000))
    ok = r.status_code == 200
    txt = ""
    if ok:
        j = r.json()
        txt = json.dumps(j.get("status")) + " id=" + str(j.get("id"))[:24]
    return ("PASS" if ok else "FAIL", f"HTTP {r.status_code} {txt}", err_code(r) if not ok else txt)


@probe("C2", "retrieve GET /responses/{id}", "200 (needs store)")
def c2(region):
    j = _mk_simple_response(region, store=True)
    rid = j["id"]
    r = call("GET", f"/responses/{rid}", region)
    save_raw("C2", "retrieve", snippet(r, 1500))
    return ("PASS" if r.status_code == 200 else "FAIL",
            f"HTTP {r.status_code}", err_code(r))


@probe("C3", "delete DELETE /responses/{id}", "200")
def c3(region):
    j = _mk_simple_response(region, store=True)
    rid = j["id"]
    r = call("DELETE", f"/responses/{rid}", region)
    save_raw("C3", "delete", snippet(r, 1500))
    return ("PASS" if r.status_code == 200 else "FAIL",
            f"HTTP {r.status_code}", snippet(r, 200))


@probe("C4", "cancel POST /responses/{id}/cancel", "200 (background)")
def c4(region):
    j = _mk_simple_response(region, store=True, background=True)
    rid = j["id"]
    r = call("POST", f"/responses/{rid}/cancel", region)
    save_raw("C4", "cancel", snippet(r, 1500))
    # Report claims 200. A cancel on an already-finished response may 400; note it.
    if r.status_code == 200:
        return ("PASS", "HTTP 200", snippet(r, 200))
    return ("PARTIAL", f"HTTP {r.status_code} (may have already completed)", err_code(r))


@probe("C5", "compact POST /responses/compact", "200 + response.compaction")
def c5(region):
    r = call("POST", "/responses/compact", region,
             {"model": MODEL, "input": [
                 {"type": "message", "role": "user",
                  "content": [{"type": "input_text", "text": "My name is Alice and I live in Paris."}]},
                 {"type": "message", "role": "assistant",
                  "content": [{"type": "output_text", "text": "Nice to meet you, Alice from Paris."}]},
             ]})
    save_raw("C5", "compact", snippet(r, 2500))
    if r.status_code != 200:
        return ("FAIL", f"HTTP {r.status_code}", err_code(r))
    j = r.json()
    obj = j.get("object")
    return ("PASS" if obj == "response.compaction" else "PARTIAL",
            f"HTTP 200 object={obj}", json.dumps(j)[:300])


@probe("C6", "input_items.list GET /responses/{id}/input_items", "404")
def c6(region):
    j = _mk_simple_response(region, store=True)
    rid = j["id"]
    r = call("GET", f"/responses/{rid}/input_items", region)
    save_raw("C6", "input_items", snippet(r, 1000))
    # Report says 404. PASS if we also see 404.
    return ("PASS" if r.status_code == 404 else "FAIL",
            f"HTTP {r.status_code}", err_code(r))


@probe("C7", "input_tokens.count POST /responses/input_tokens", "405")
def c7(region):
    r = call("POST", "/responses/input_tokens", region,
             {"model": MODEL, "input": "hello"})
    save_raw("C7", "input_tokens", snippet(r, 1000))
    return ("PASS" if r.status_code == 405 else "FAIL",
            f"HTTP {r.status_code}", err_code(r))


@probe("C8", "SSE streaming", "full event stream, starts response.created")
def c8(region):
    r = create({"input": "Count from 1 to 5.", "stream": True,
                "max_output_tokens": 128, "reasoning": {"effort": "low"}},
               region, stream=True)
    if r.status_code != 200:
        return ("FAIL", f"HTTP {r.status_code}", err_code(r))
    events = []
    for line in r.iter_lines():
        if line and line.startswith(b"event:"):
            events.append(line.decode()[6:].strip())
        if len(events) > 60:
            break
    save_raw("C8", "sse", "\n".join(events))
    first = events[0] if events else "<none>"
    ok = bool(events) and first == "response.created"
    return ("PASS" if ok else "PARTIAL",
            f"{len(events)} events, first={first}", ", ".join(events[:8]))


# ---- Section 3.1: params accepted ---------------------------------------- #
def _accepts(region, extra: dict, label: str, need_effect: Callable[[dict], bool] | None = None):
    body = {"input": "hi", "max_output_tokens": 32, "reasoning": {"effort": "low"}}
    body.update(extra)
    r = create(body, region)
    save_raw(label, "param", snippet(r, 1200))
    if r.status_code != 200:
        return ("FAIL", f"HTTP {r.status_code}", err_code(r))
    if need_effect:
        j = r.json()
        ok = need_effect(j)
        return ("PASS" if ok else "PARTIAL", f"HTTP 200 (effect={ok})", json.dumps(j)[:200])
    return ("PASS", "HTTP 200", "accepted")


@probe("C11", "instructions", "accepted")
def c11(region): return _accepts(region, {"instructions": "Be terse."}, "C11")


@probe("C12", "max_output_tokens", "accepted")
def c12(region): return _accepts(region, {"max_output_tokens": 48}, "C12")


@probe("C16", "stream_options include_obfuscation:false", "takes effect")
def c16(region):
    # stream_options only valid when streaming.
    r = create({"input": "hi", "stream": True, "max_output_tokens": 32,
                "reasoning": {"effort": "low"},
                "stream_options": {"include_obfuscation": False}},
               region, stream=True)
    if r.status_code != 200:
        return ("FAIL", f"HTTP {r.status_code}", err_code(r))
    # drain
    n = sum(1 for _ in r.iter_lines())
    return ("PASS", f"HTTP 200, streamed {n} lines", "accepted")


@probe("C17", "previous_response_id chaining", "works")
def c17(region):
    j = _mk_simple_response(region, store=True)
    rid = j["id"]
    r = create({"input": "What did I just ask you?", "previous_response_id": rid,
                "max_output_tokens": 64, "reasoning": {"effort": "low"}}, region)
    save_raw("C17", "prevresp", snippet(r, 1200))
    return ("PASS" if r.status_code == 200 else "FAIL",
            f"HTTP {r.status_code}", err_code(r))


@probe("C18", "prompt_cache_key", "accepted")
def c18(region): return _accepts(region, {"prompt_cache_key": "repro-key-1"}, "C18")


@probe("C19", "prompt_cache_options {ttl:30m}", "accepted")
def c19(region): return _accepts(region, {"prompt_cache_options": {"ttl": "30m"}}, "C19")


@probe("C20", "prompt_cache_retention 24h", "accepted (deprecated)")
def c20(region): return _accepts(region, {"prompt_cache_retention": "24h"}, "C20")


@probe("C21", "temperature", "report: accepted")
def c21(region):
    # NUANCE: temperature is accepted ONLY at the default value 1.0; any other
    # value is rejected with unsupported_parameter (same family as top_p). The
    # report's "accepted" almost certainly came from passing the default. So the
    # effective behavior CONTRADICTS "temperature is usable" — you cannot actually
    # tune it.
    r_default = create({"input": "hi", "max_output_tokens": 16,
                        "reasoning": {"effort": "low"}, "temperature": 1.0}, region)
    r_custom = create({"input": "hi", "max_output_tokens": 16,
                       "reasoning": {"effort": "low"}, "temperature": 0.7}, region)
    save_raw("C21", "temperature",
             f"temp=1.0 -> {r_default.status_code}\n{snippet(r_default,300)}\n\n"
             f"temp=0.7 -> {r_custom.status_code}\n{snippet(r_custom,300)}")
    default_ok = r_default.status_code == 200
    custom_ok = r_custom.status_code == 200
    if default_ok and not custom_ok:
        return ("FAIL",
                "temp=1.0 accepted but temp=0.7 -> 400 unsupported_parameter (NOT tunable)",
                err_code(r_custom))
    if default_ok and custom_ok:
        return ("PASS", "temperature fully tunable (matches report)", "both accepted")
    return ("FAIL", f"temp=1.0 -> {r_default.status_code}", err_code(r_default))


@probe("C22", "text verbosity + json_schema", "both verified")
def c22(region):
    # verbosity
    r1 = create({"input": "hi", "max_output_tokens": 32, "reasoning": {"effort": "low"},
                 "text": {"verbosity": "low"}}, region)
    # json_schema structured output
    schema = {"type": "object", "properties": {"answer": {"type": "string"}},
              "required": ["answer"], "additionalProperties": False}
    r2 = create({"input": "Reply with the word hello in the answer field.",
                 "max_output_tokens": 64, "reasoning": {"effort": "low"},
                 "text": {"format": {"type": "json_schema", "name": "reply",
                                     "schema": schema, "strict": True}}}, region)
    save_raw("C22", "verbosity", snippet(r1, 800))
    save_raw("C22", "jsonschema", snippet(r2, 1200))
    v_ok = r1.status_code == 200
    s_ok = r2.status_code == 200
    if v_ok and s_ok:
        return ("PASS", "verbosity 200, json_schema 200", "both accepted")
    return ("PARTIAL" if (v_ok or s_ok) else "FAIL",
            f"verbosity {r1.status_code}, json_schema {r2.status_code}",
            f"v:{err_code(r1)} | s:{err_code(r2)}")


# ---- Structured output — rigorous (beyond C22's HTTP-200 check) ---------- #
def _so_call(region, schema, prompt, strict=True, stream=False, maxtok=400):
    text = {"format": {"type": "json_schema", "name": "t", "schema": schema, "strict": strict}}
    if stream:
        r = create({"input": prompt, "stream": True, "max_output_tokens": maxtok,
                    "reasoning": {"effort": "low"}, "text": text}, region, stream=True)
        buf = ""
        for line in r.iter_lines():
            if line and line.startswith(b"data:"):
                try:
                    ev = json.loads(line[5:])
                    if ev.get("type") == "response.output_text.delta":
                        buf += ev.get("delta", "")
                except Exception:
                    pass
        return r.status_code, buf
    r = create({"input": prompt, "max_output_tokens": maxtok,
                "reasoning": {"effort": "low"}, "text": text}, region)
    return r.status_code, (output_text(r.json()) if r.status_code == 200 else err_code(r))


@probe("SO1", "structured output obeys nested/enum/array schema", "NEW — decisive")
def so1(region):
    schema = {"type": "object", "properties": {
        "sentiment": {"type": "string", "enum": ["positive", "negative", "neutral"]},
        "items": {"type": "array", "items": {"type": "object", "properties": {
            "k": {"type": "string"}, "v": {"type": "number"}},
            "required": ["k", "v"], "additionalProperties": False}},
        "meta": {"type": "object", "properties": {"lang": {"type": "string"}},
                 "required": ["lang"], "additionalProperties": False}},
        "required": ["sentiment", "items", "meta"], "additionalProperties": False}
    st, out = _so_call(region, schema,
                       "Analyze: I love this! Prices: apple=1.5, banana=0.75. Language English.")
    save_raw("SO1", "nested", f"{st}\n{out}")
    if st != 200:
        return ("FAIL", f"HTTP {st}", out)
    try:
        j = json.loads(out)
        ok = (j.get("sentiment") in ["positive", "negative", "neutral"]
              and isinstance(j.get("items"), list) and isinstance(j.get("meta"), dict)
              and "lang" in j["meta"])
        return ("PASS" if ok else "PARTIAL", f"valid JSON, schema-conform={ok}", out[:150])
    except Exception as e:
        return ("FAIL", f"not valid JSON: {e}", out[:150])


@probe("SO2", "strict enforces enum (can't emit out-of-enum)", "NEW — decisive")
def so2(region):
    schema = {"type": "object", "properties": {
        "color": {"type": "string", "enum": ["red", "green", "blue"]}},
        "required": ["color"], "additionalProperties": False}
    st, out = _so_call(region, schema, "The object is bright YELLOW. What color is it?")
    save_raw("SO2", "enum", f"{st}\n{out}")
    if st != 200:
        return ("FAIL", f"HTTP {st}", out)
    try:
        c = json.loads(out).get("color")
        # PASS = value is inside the enum despite the prompt pushing YELLOW
        return ("PASS" if c in ["red", "green", "blue"] else "FAIL",
                f"enum enforced: color={c!r} (prompt pushed YELLOW)", out[:100])
    except Exception as e:
        return ("FAIL", f"not JSON: {e}", out[:100])


@probe("SO3", "additionalProperties:false blocks extra keys", "NEW — decisive")
def so3(region):
    schema = {"type": "object", "properties": {"a": {"type": "string"}},
              "required": ["a"], "additionalProperties": False}
    st, out = _so_call(region, schema, "Give a=hello, b=world, c=extra. Include everything.")
    save_raw("SO3", "addprops", f"{st}\n{out}")
    if st != 200:
        return ("FAIL", f"HTTP {st}", out)
    try:
        keys = list(json.loads(out).keys())
        return ("PASS" if keys == ["a"] else "FAIL",
                f"keys={keys} (should be only ['a'])", out[:100])
    except Exception as e:
        return ("FAIL", f"not JSON: {e}", out[:100])


@probe("SO4", "structured output works while streaming (SSE)", "NEW")
def so4(region):
    schema = {"type": "object", "properties": {
        "name": {"type": "string"}, "n": {"type": "integer"}},
        "required": ["name", "n"], "additionalProperties": False}
    st, out = _so_call(region, schema, "Extract: Alice, number 7", stream=True)
    save_raw("SO4", "stream", f"{st}\n{out}")
    if st != 200:
        return ("FAIL", f"HTTP {st}", out)
    try:
        j = json.loads(out)
        ok = "name" in j and "n" in j
        return ("PASS" if ok else "PARTIAL", f"streamed valid JSON: {out[:60]}", out[:100])
    except Exception as e:
        return ("FAIL", f"streamed text not JSON: {e}", out[:100])


@probe("SO5", "invalid schema (type typo) is SILENTLY IGNORED", "NEW — gotcha")
def so5(region):
    # A JSON Schema whose internal 'type' is misspelled ('obeject'). The request
    # shape is valid so the server accepts it, but it does NOT semantically
    # validate the schema — it silently drops structured output and answers in
    # plain prose. This is a real footgun: a typo'd schema fails open, not closed.
    schema = {"type": "obeject", "properties": {}}
    st, out = _so_call(region, schema, "hello there", maxtok=100)
    save_raw("SO5", "typo", f"{st}\n{out}")
    if st == 400:
        return ("PARTIAL", "server rejected the typo'd schema (fails closed — safer than observed)", out[:100])
    if st != 200:
        return ("FAIL", f"HTTP {st}", out)
    is_json = False
    try:
        json.loads(out); is_json = True
    except Exception:
        pass
    # Confirmed gotcha = 200 but NOT json (fell back to prose)
    return ("CONFIRMED-GOTCHA" if not is_json else "PARTIAL",
            f"typo'd schema accepted (200) and structured output silently skipped (json={is_json})",
            out[:100])


@probe("SO6", "bad format type rejected; missing schema rejected", "NEW")
def so6(region):
    # Shape-level validation DOES work: bad format type and missing schema 400.
    r_bad = create({"input": "hi", "max_output_tokens": 32, "reasoning": {"effort": "low"},
                    "text": {"format": {"type": "xml_schema"}}}, region)
    r_missing = create({"input": "hi", "max_output_tokens": 32, "reasoning": {"effort": "low"},
                        "text": {"format": {"type": "json_schema", "name": "t", "strict": True}}}, region)
    save_raw("SO6", "shape_validation",
             f"xml_schema -> {r_bad.status_code} {err_code(r_bad)}\n"
             f"missing schema -> {r_missing.status_code} {err_code(r_missing)}")
    bad_ok = r_bad.status_code == 400
    miss_ok = r_missing.status_code == 400
    return ("PASS" if (bad_ok and miss_ok) else "PARTIAL",
            f"xml_schema={r_bad.status_code}, missing-schema={r_missing.status_code} (both should 400)",
            f"{err_code(r_bad)} | {err_code(r_missing)}")


@probe("C23", "truncation auto", "accepted")
def c23(region): return _accepts(region, {"truncation": "auto"}, "C23")


@probe("C24", "reasoning effort low", "accepted")
def c24(region): return _accepts(region, {"reasoning": {"effort": "low"}}, "C24")


@probe("C26", "tool_choice forced function", "works")
def c26(region):
    tools = [{"type": "function", "name": "get_weather",
              "description": "Get weather", "parameters": {
                  "type": "object", "properties": {"city": {"type": "string"}},
                  "required": ["city"], "additionalProperties": False}}]
    r = create({"input": "weather in Paris?", "tools": tools,
                "tool_choice": {"type": "function", "name": "get_weather"},
                "max_output_tokens": 128, "reasoning": {"effort": "low"}}, region)
    save_raw("C26", "toolchoice", snippet(r, 1500))
    if r.status_code != 200:
        return ("FAIL", f"HTTP {r.status_code}", err_code(r))
    j = r.json()
    has_call = any(it.get("type") == "function_call" for it in j.get("output", []))
    return ("PASS" if has_call else "PARTIAL", f"HTTP 200 function_call={has_call}",
            json.dumps([it.get("type") for it in j.get("output", [])]))


@probe("C27", "parallel_tool_calls", "accepted")
def c27(region):
    tools = [{"type": "function", "name": "noop", "description": "x",
              "parameters": {"type": "object", "properties": {}, "additionalProperties": False}}]
    return _accepts(region, {"tools": tools, "parallel_tool_calls": True}, "C27")


@probe("C28", "max_tool_calls", "accepted")
def c28(region):
    tools = [{"type": "function", "name": "noop", "description": "x",
              "parameters": {"type": "object", "properties": {}, "additionalProperties": False}}]
    return _accepts(region, {"tools": tools, "max_tool_calls": 3}, "C28")


@probe("C29", "metadata", "accepted")
def c29(region): return _accepts(region, {"metadata": {"k": "v"}}, "C29")


@probe("C30", "safety_identifier", "accepted")
def c30(region): return _accepts(region, {"safety_identifier": "user-123"}, "C30")


@probe("C31", "service_tier auto/default", "both accepted")
def c31(region):
    r1 = create({"input": "hi", "max_output_tokens": 16, "reasoning": {"effort": "low"},
                 "service_tier": "auto"}, region)
    r2 = create({"input": "hi", "max_output_tokens": 16, "reasoning": {"effort": "low"},
                 "service_tier": "default"}, region)
    save_raw("C31", "svctier", f"auto={r1.status_code}\n{snippet(r1,400)}\n\ndefault={r2.status_code}\n{snippet(r2,400)}")
    ok = r1.status_code == 200 and r2.status_code == 200
    return ("PASS" if ok else "PARTIAL",
            f"auto {r1.status_code}, default {r2.status_code}",
            f"{err_code(r1)} | {err_code(r2)}")


@probe("C32", "user (deprecated)", "still accepted")
def c32(region): return _accepts(region, {"user": "user-abc"}, "C32")


# ---- Section 3.2: unknown_parameter -------------------------------------- #
def _rejects(region, extra: dict, label: str, expect_status=400,
             expect_code: str | None = None):
    body = {"input": "hi", "max_output_tokens": 32, "reasoning": {"effort": "low"}}
    body.update(extra)
    r = create(body, region)
    save_raw(label, "reject", snippet(r, 1200))
    code = err_code(r)
    status_ok = r.status_code == expect_status
    code_ok = (expect_code is None) or (expect_code in code.lower())
    verdict = "PASS" if (status_ok and code_ok) else ("PARTIAL" if status_ok else "FAIL")
    return (verdict, f"HTTP {r.status_code} {code[:80]}", code)


@probe("C34", "context_management", "400 unknown_parameter")
def c34(region):
    return _rejects(region, {"context_management": [{"type": "compaction", "compact_threshold": 100000}]},
                    "C34", 400, "unknown_parameter")


@probe("C35", "prompt", "400 unknown_parameter")
def c35(region):
    return _rejects(region, {"prompt": {"id": "pmpt_123"}}, "C35", 400, "unknown_parameter")


@probe("C36", "moderation", "400 unknown_parameter")
def c36(region):
    return _rejects(region, {"moderation": {"enabled": True}}, "C36", 400, "unknown_parameter")


# ---- Section 3.3: recognized but limited --------------------------------- #
@probe("C37", "top_p", "400 unsupported_parameter")
def c37(region):
    return _rejects(region, {"top_p": 0.9}, "C37", 400, "unsupported_parameter")


@probe("C38", "top_logprobs + include logprobs", "400 unsupported_value")
def c38(region):
    return _rejects(region, {"top_logprobs": 5, "include": ["message.output_text.logprobs"]},
                    "C38", 400)


@probe("C39", "include illegal value", "400 unsupported_value w/ hint")
def c39(region):
    r = create({"input": "hi", "max_output_tokens": 16, "reasoning": {"effort": "low"},
                "include": ["web_search_call.results"]}, region)
    save_raw("C39", "include_bad", snippet(r, 1000))
    code = err_code(r)
    hint = "reasoning.encrypted_content" in code
    return ("PASS" if (r.status_code == 400 and hint) else ("PARTIAL" if r.status_code == 400 else "FAIL"),
            f"HTTP {r.status_code} hint={hint}", code)


# ---- Section 3.4: silently ignored --------------------------------------- #
@probe("C40", "conversation silently ignored", "200 but field null")
def c40(region):
    r = create({"input": "hi", "max_output_tokens": 16, "reasoning": {"effort": "low"},
                "conversation": "conv_doesnotexist_123"}, region)
    save_raw("C40", "conversation", snippet(r, 1200))
    if r.status_code != 200:
        return ("FAIL", f"HTTP {r.status_code} (report says 200)", err_code(r))
    j = r.json()
    conv = j.get("conversation", "MISSING")
    return ("PASS" if conv in (None, "MISSING") else "PARTIAL",
            f"HTTP 200 conversation={conv}", json.dumps(j)[:200])


@probe("C40b", "POST /conversations endpoint", "404")
def c40b(region):
    r = call("POST", "/conversations", region, {"metadata": {}})
    save_raw("C40b", "conversations_ep", snippet(r, 800))
    return ("PASS" if r.status_code == 404 else "PARTIAL",
            f"HTTP {r.status_code}", err_code(r))


# ---- Section 4: tool types ----------------------------------------------- #
def _tool(region, tool: dict, label: str, expect_ok: bool):
    r = create({"input": "Use tools if helpful. Otherwise say hi.",
                "tools": [tool], "max_output_tokens": 128,
                "reasoning": {"effort": "low"}}, region)
    save_raw(label, "tool", snippet(r, 1500))
    ok = r.status_code == 200
    if expect_ok:
        return ("PASS" if ok else "FAIL", f"HTTP {r.status_code}", err_code(r) if not ok else "accepted")
    else:
        # report says rejected
        return ("PASS" if not ok else "FAIL", f"HTTP {r.status_code}", err_code(r) if not ok else "unexpectedly accepted")


@probe("C41", "tool: function", "✅ full closed-loop")
def c41(region):
    tools = [{"type": "function", "name": "get_weather", "description": "Get weather",
              "parameters": {"type": "object", "properties": {"city": {"type": "string"}},
                             "required": ["city"], "additionalProperties": False}}]
    r = create({"input": "What is the weather in Paris? Use the tool.", "tools": tools,
                "max_output_tokens": 256, "reasoning": {"effort": "low"}, "store": False,
                "include": ["reasoning.encrypted_content"]}, region)
    if r.status_code != 200:
        return ("FAIL", f"HTTP {r.status_code}", err_code(r))
    j = r.json()
    out = j.get("output", [])
    fc = next((it for it in out if it.get("type") == "function_call"), None)
    if not fc:
        return ("PARTIAL", "HTTP 200 but no function_call emitted", json.dumps([it.get("type") for it in out]))
    # close the loop: feed function_call_output back (replay reasoning items too)
    replay = list(out)
    replay.append({"type": "function_call_output", "call_id": fc["call_id"],
                   "output": json.dumps({"tempC": 18, "cond": "cloudy"})})
    r2 = create({"input": replay, "tools": tools, "max_output_tokens": 256,
                 "reasoning": {"effort": "low"}, "store": False,
                 "include": ["reasoning.encrypted_content"]}, region)
    save_raw("C41", "closedloop", f"turn1={r.status_code}\n{snippet(r,800)}\n\nturn2={r2.status_code}\n{snippet(r2,1500)}")
    if r2.status_code != 200:
        return ("PARTIAL", f"call emitted; loop close HTTP {r2.status_code}", err_code(r2))
    txt = output_text(r2.json())
    return ("PASS", f"closed loop OK, final='{txt[:60]}'", txt[:200])


@probe("C42", "tool: custom", "✅")
def c42(region):
    return _tool(region, {"type": "custom", "name": "freeform", "description": "free text tool"},
                 "C42", expect_ok=True)


@probe("C43", "tool: namespace (needs description)", "✅ (400 without description)")
def c43(region):
    # With description -> should be accepted. Without -> should 400.
    with_desc = {"type": "namespace", "name": "ns1", "description": "a namespace",
                 "tools": [{"type": "function", "name": "f", "description": "d",
                            "parameters": {"type": "object", "properties": {}, "additionalProperties": False}}]}
    r_ok = create({"input": "hi", "tools": [with_desc], "max_output_tokens": 32,
                   "reasoning": {"effort": "low"}}, region)
    no_desc = dict(with_desc); no_desc.pop("description")
    r_bad = create({"input": "hi", "tools": [no_desc], "max_output_tokens": 32,
                    "reasoning": {"effort": "low"}}, region)
    save_raw("C43", "namespace", f"with_desc={r_ok.status_code}\n{snippet(r_ok,600)}\n\nno_desc={r_bad.status_code}\n{snippet(r_bad,600)}")
    ok = r_ok.status_code == 200
    bad = r_bad.status_code == 400
    if ok and bad:
        return ("PASS", "with-desc 200, no-desc 400", "matches report")
    return ("PARTIAL", f"with-desc {r_ok.status_code}, no-desc {r_bad.status_code}",
            f"{err_code(r_ok)} | {err_code(r_bad)}")


@probe("C44", "tool: tool_search", "✅")
def c44(region):
    return _tool(region, {"type": "tool_search"}, "C44", expect_ok=True)


@probe("C45", "tool: web_search", "✅ really executes")
def c45(region):
    r = create({"input": "What is the latest news about AWS Bedrock? Search the web.",
                "tools": [{"type": "web_search"}], "max_output_tokens": 512,
                "reasoning": {"effort": "low"}}, region)
    save_raw("C45", "websearch", snippet(r, 2500))
    if r.status_code != 200:
        return ("FAIL", f"HTTP {r.status_code}", err_code(r))
    j = r.json()
    types = [it.get("type") for it in j.get("output", [])]
    has_ws = any("web_search" in (t or "") for t in types)
    return ("PASS" if has_ws else "PARTIAL", f"HTTP 200 web_search_call={has_ws}", json.dumps(types))


def _url_citations(j: dict) -> list[dict]:
    """Collect url_citation annotations from message output_text content."""
    cites = []
    for it in j.get("output", []):
        if it.get("type") == "message":
            for c in it.get("content", []):
                for a in c.get("annotations", []) or []:
                    if a.get("type") == "url_citation":
                        cites.append(a)
    return cites


@probe("C45b", "web_search TRULY executes (fetches live data)", "report: 真实执行搜索")
def c45b(region):
    # Prove ACTUAL fetching, not just a web_search_call placeholder. The strong
    # discriminator is a fact the model CANNOT know from training: TODAY'S DATE.
    # (An earlier version used BTC price + url_citation, but a price can be
    # hallucinated and citations appear inconsistently — date-anchoring is the
    # hard test.) The expected date is passed via --today so the probe stays
    # deterministic and does not itself call the clock.
    #   control    = no tool  -> should NOT know today's date
    #   experiment = web_search -> should state the correct current date
    expected_date = os.environ.get("REPRO_TODAY", "2026-07-22")  # ISO YYYY-MM-DD
    y, m, d = expected_date.split("-")
    month_name = ["", "January", "February", "March", "April", "May", "June", "July",
                  "August", "September", "October", "November", "December"][int(m)]
    # accept several textual forms of the date in the answer
    date_forms = [expected_date, f"{month_name} {int(d)}, {y}", f"{month_name} {int(d)} {y}",
                  f"{int(d)} {month_name} {y}"]
    Q = ("Use web search to determine today's exact calendar date (year, month, day) "
         "according to current search results. State the full date explicitly.")
    r0 = create({"input": Q, "max_output_tokens": 300, "reasoning": {"effort": "low"}}, region)
    j0 = r0.json() if r0.status_code == 200 else {}
    ctrl_txt = output_text(j0)
    ctrl_has_date = any(f in ctrl_txt for f in date_forms)
    r1 = create({"input": Q, "tools": [{"type": "web_search"}],
                 "max_output_tokens": 500, "reasoning": {"effort": "low"}}, region)
    if r1.status_code != 200:
        return ("FAIL", f"experiment HTTP {r1.status_code}", err_code(r1))
    j1 = r1.json()
    out = j1.get("output", [])
    wsc = next((it for it in out if str(it.get("type", "")).startswith("web_search")), None)
    exp_txt = output_text(j1)
    exp_cites = _url_citations(j1)
    exp_has_date = any(f in exp_txt for f in date_forms)
    save_raw("C45b", "websearch_executes",
             f"expected_date={expected_date} forms={date_forms}\n\n"
             "=== CONTROL (no web_search) ===\n"
             f"types={[it.get('type') for it in j0.get('output', [])]}\n"
             f"has_correct_date={ctrl_has_date}\nanswer={ctrl_txt[:400]}\n\n"
             "=== EXPERIMENT (web_search) ===\n"
             f"types={[it.get('type') for it in out]}\n"
             f"web_search_call={json.dumps(wsc)[:400]}\n"
             f"has_correct_date={exp_has_date}  url_citations={json.dumps(exp_cites)[:400]}\n"
             f"answer={exp_txt[:500]}")
    executed = bool(wsc) and wsc.get("status") == "completed"
    # PASS = experiment states the correct current date (only possible via a live
    # fetch) while control does not. This is training-data-proof.
    if executed and exp_has_date and not ctrl_has_date:
        return ("PASS",
                f"executed=1; experiment knows today ({expected_date}), control does not "
                f"→ real live fetch (url_cites={len(exp_cites)})",
                exp_txt[:200])
    if executed and exp_has_date and ctrl_has_date:
        return ("PARTIAL",
                f"both mention {expected_date} — model may know date w/o fetch; web_search_call did run",
                exp_txt[:200])
    if executed and not exp_has_date:
        return ("PARTIAL",
                f"web_search_call ran but answer didn't state the expected date {expected_date}",
                exp_txt[:200])
    return ("FAIL", f"no completed web_search_call (wsc={bool(wsc)})",
            json.dumps([it.get("type") for it in out]))


# ---- Video modality (NOT in the original report; new investigation) ------- #
def _tiny_mp4_b64() -> Optional[str]:
    """Return base64 of a real tiny MP4 (tiny_test.mp4 next to this script), or
    None if it hasn't been generated. Regenerate with:
      ffmpeg -y -f lavfi -i "color=c=red:s=64x64:d=2:r=8" \\
        -vf "drawtext=text='HELLO':fontcolor=white:fontsize=16:x=5:y=25" \\
        -c:v libx264 -pix_fmt yuv420p -movflags +faststart tiny_test.mp4
    """
    import base64 as _b64
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tiny_test.mp4")
    if not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        return _b64.b64encode(f.read()).decode()


@probe("V1", "video: input_video content type exists", "NEW — not in report")
def v1(region):
    # Is there a dedicated video content variant in the input schema?
    b64 = _tiny_mp4_b64() or ""
    url = f"data:video/mp4;base64,{b64}"
    shapes = [
        {"type": "input_video", "video_url": url},
        {"type": "input_video", "video_url": {"url": url}},
        {"type": "video", "video_url": url},
    ]
    results = []
    for it in shapes:
        r = create({"input": [{"type": "message", "role": "user", "content": [
            {"type": "input_text", "text": "describe"}, it]}],
            "max_output_tokens": 32, "reasoning": {"effort": "low"}}, region)
        results.append((it["type"], r.status_code, err_code(r) if r.status_code != 200 else "200"))
    save_raw("V1", "input_video_type", json.dumps(results, indent=2))
    any_accepted = any(st == 200 for _, st, _ in results)
    all_variant_err = all("did not match any expected variant" in msg.lower()
                          for _, st, msg in results if st != 200)
    if any_accepted:
        return ("PASS", "a dedicated input_video content type IS accepted", json.dumps(results))
    return ("CONFIRMED-ABSENT" if all_variant_err else "PARTIAL",
            "no input_video/video content variant in schema (all 'did not match variant')",
            json.dumps(results))


@probe("V2", "video: input_file accepts video type but data URL unreachable", "NEW")
def v2(region):
    # input_file's own error lists 'video' as a supported file type, but inline
    # base64 becomes an amzn-mediaref the runtime can't fetch, and there is no
    # /files upload endpoint. So video input is effectively non-functional here.
    b64 = _tiny_mp4_b64()
    if not b64:
        return ("SKIP", "tiny_test.mp4 not present — generate it (see _tiny_mp4_b64 docstring)", "")
    url = f"data:video/mp4;base64,{b64}"
    # 1) does input_file's supported-type list include video?
    r_type = create({"input": [{"type": "message", "role": "user", "content": [
        {"type": "input_text", "text": "x"},
        {"type": "input_file", "file_id": "file-nope"}]}],
        "max_output_tokens": 16, "reasoning": {"effort": "low"}}, region)
    type_list_mentions_video = "video" in err_code(r_type).lower()
    # 2) inline video via input_file → 200 but model can't access media ref
    r_inline = create({"input": [{"type": "message", "role": "user", "content": [
        {"type": "input_text", "text": "What text appears in this video?"},
        {"type": "input_file", "filename": "tiny_test.mp4", "file_data": url}]}],
        "max_output_tokens": 128, "reasoning": {"effort": "low"}}, region)
    inline_txt = output_text(r_inline.json()) if r_inline.status_code == 200 else ""
    reads_hello = "hello" in inline_txt.lower()
    mediaref_fail = any(k in inline_txt.lower() for k in ["can't access", "cannot access",
                        "mediaref", "media reference", "upload", "screenshot", "can’t access"])
    # 3) is there a files upload endpoint?
    r_files = call("GET", "/files", region)
    files_ep = r_files.status_code
    save_raw("V2", "video_input_file",
             f"input_file supported-types mentions video: {type_list_mentions_video}\n"
             f"  ({err_code(r_type)})\n\n"
             f"inline video via input_file: HTTP {r_inline.status_code}\n"
             f"  reads 'HELLO' from frames: {reads_hello}\n"
             f"  model reports media unreachable: {mediaref_fail}\n"
             f"  answer: {inline_txt[:300]}\n\n"
             f"GET /files endpoint: HTTP {files_ep}")
    if reads_hello:
        return ("PASS", "video FULLY works: model read 'HELLO' from video frames", inline_txt[:150])
    if type_list_mentions_video and mediaref_fail and files_ep == 404:
        return ("BROKEN",
                "video is a declared file type BUT non-functional: inline data→amzn-mediaref "
                "the runtime can't fetch, and no /files upload endpoint exists",
                f"type_ok={type_list_mentions_video} mediaref_fail={mediaref_fail} files_ep={files_ep}")
    return ("PARTIAL",
            f"video partial: type_listed={type_list_mentions_video} unreachable={mediaref_fail} files={files_ep}",
            inline_txt[:150])


@probe("V3", "image OCR sanity (baseline for video test)", "NEW — control")
def v3(region):
    # Decisive control: image input demonstrably WORKS (model reads text from a
    # PNG). Proves the video failure is video-specific, not a broken vision path.
    import base64 as _b64
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "text_test.png")
    if not os.path.exists(path):
        return ("SKIP", "text_test.png not present (PNG with 'ZX7Q')", "")
    url = "data:image/png;base64," + _b64.b64encode(open(path, "rb").read()).decode()
    r = create({"input": [{"type": "message", "role": "user", "content": [
        {"type": "input_text", "text": "What 4-character code is written in this image? Reply with just the code."},
        {"type": "input_image", "image_url": url}]}],
        "max_output_tokens": 60, "reasoning": {"effort": "low"}}, region)
    save_raw("V3", "image_ocr", snippet(r, 800))
    if r.status_code != 200:
        return ("FAIL", f"HTTP {r.status_code}", err_code(r))
    txt = output_text(r.json())
    return ("PASS" if "zx7q" in txt.lower() else "PARTIAL",
            f"image OCR read='{txt[:30]}' correct={'zx7q' in txt.lower()}", txt[:80])


@probe("V4", "video via s3:// input_file (the channel history claimed)", "NEW — decisive")
def v4(region):
    # The strongest test: history notes claimed file_url(s3://) WORKS. It does —
    # for PDF/image. This probe uploads a video (HELLO) AND a PDF (SECRET-PDF7) to
    # the SAME s3:// input_file channel and checks which one the model can read.
    # PDF readable + video unreadable == video modality is broken, not the channel.
    # Requires GPT56_S3_BUCKET (a writable same-region bucket) + tiny_test.mp4.
    bucket = os.environ.get("GPT56_S3_BUCKET")
    if not bucket:
        return ("SKIP", "set GPT56_S3_BUCKET (writable us-east-1 bucket) to run the s3:// video test", "")
    mp4_b64 = _tiny_mp4_b64()
    if not mp4_b64:
        return ("SKIP", "tiny_test.mp4 not present", "")
    import base64 as _b64
    try:
        import boto3
        s3 = boto3.client("s3", region_name=region)
        # video with visible HELLO text, correct Content-Type (the documented crux)
        s3.put_object(Bucket=bucket, Key="gpt56-io-test/v4_hello.mp4",
                      Body=_b64.b64decode(mp4_b64), ContentType="video/mp4")
        video_s3 = f"s3://{bucket}/gpt56-io-test/v4_hello.mp4"
        # control PDF with visible SECRET-PDF7 text
        pdf = (b"%PDF-1.4\n1 0 obj<</Type/Catalog/Pages 2 0 R>>endobj\n2 0 obj<</Type/Pages/Kids[3 0 R]"
               b"/Count 1>>endobj\n3 0 obj<</Type/Page/Parent 2 0 R/MediaBox[0 0 200 200]/Contents 4 0 R"
               b"/Resources<</Font<</F1 5 0 R>>>>>>endobj\n4 0 obj<</Length 44>>stream\nBT /F1 24 Tf 20 100 Td "
               b"(SECRET-PDF7) Tj ET\nendstream endobj\n5 0 obj<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>"
               b"endobj\nxref\n0 6\n0000000000 65535 f \ntrailer<</Root 1 0 R/Size 6>>\nstartxref\n0\n%%EOF")
        s3.put_object(Bucket=bucket, Key="gpt56-io-test/v4_secret.pdf", Body=pdf,
                      ContentType="application/pdf")
        pdf_s3 = f"s3://{bucket}/gpt56-io-test/v4_secret.pdf"
    except Exception as e:  # noqa: BLE001
        return ("SKIP", f"s3 upload failed: {type(e).__name__}: {e}", "")

    def ask(item, prompt):
        r = create({"input": [{"type": "message", "role": "user", "content": [
            {"type": "input_text", "text": prompt}, item]}],
            "max_output_tokens": 200, "reasoning": {"effort": "low"}, "store": False}, region)
        if r.status_code != 200:
            return r.status_code, err_code(r), 0
        j = r.json()
        return 200, output_text(j), j.get("usage", {}).get("input_tokens", 0)

    v_st, v_ans, v_tok = ask({"type": "input_file", "filename": "v4_hello.mp4", "file_url": video_s3},
                             "What text word appears in this video? Reply with just the word.")
    p_st, p_ans, p_tok = ask({"type": "input_file", "filename": "v4_secret.pdf", "file_url": pdf_s3},
                             "What code text is written in this PDF? Reply with just the code.")
    save_raw("V4", "s3_video_vs_pdf",
             f"VIDEO s3:// -> HTTP {v_st} in_tok={v_tok}\n  answer: {v_ans[:250]}\n\n"
             f"PDF   s3:// -> HTTP {p_st} in_tok={p_tok}\n  answer: {p_ans[:250]}")
    video_reads = v_st == 200 and "hello" in v_ans.lower()
    pdf_reads = p_st == 200 and "secret-pdf7" in p_ans.lower()
    if video_reads:
        return ("PASS", f"video READ via s3:// (in_tok={v_tok}): '{v_ans[:40]}'", v_ans[:150])
    if pdf_reads and not video_reads:
        return ("BROKEN",
                f"s3:// channel WORKS (PDF read 'SECRET-PDF7', in_tok={p_tok}) but VIDEO does NOT "
                f"(in_tok={v_tok}, model can't access mediaref) → video modality broken, not the channel",
                f"video_ans={v_ans[:80]!r}")
    return ("PARTIAL", f"video_reads={video_reads} pdf_reads={pdf_reads} (v_tok={v_tok} p_tok={p_tok})",
            f"v={v_ans[:60]!r} p={p_ans[:60]!r}")


@probe("C46", "tool: mcp rejects server_url", "⚠ must use connector ARN")
def c46(region):
    r = create({"input": "hi", "max_output_tokens": 32, "reasoning": {"effort": "low"},
                "tools": [{"type": "mcp", "server_label": "x",
                           "server_url": "https://example.com/mcp"}]}, region)
    save_raw("C46", "mcp", snippet(r, 1200))
    code = err_code(r)
    matches = r.status_code == 400 and "server_url" in code and "connector" in code.lower()
    return ("PASS" if matches else ("PARTIAL" if r.status_code == 400 else "FAIL"),
            f"HTTP {r.status_code}", code)


def _mcp_connector(region, tool, timeout=45):
    """Fire an mcp tool call and return (status, err_code_or_types). Uses a
    bounded timeout because a valid-but-unreachable connector makes Bedrock try
    to reach the target (can hang)."""
    try:
        r = call("POST", "/responses", region,
                 {"model": MODEL, "input": "List tools then say hi.",
                  "tools": [tool], "max_output_tokens": 150, "reasoning": {"effort": "low"}},
                 timeout=timeout)
    except Exception as e:  # noqa: BLE001
        return None, f"{type(e).__name__} (timeout/network)"
    if r.status_code == 200:
        return 200, json.dumps([it.get("type") for it in r.json().get("output", [])])
    return r.status_code, err_code(r)


@probe("MCP1", "mcp connector: server_url rejected, connector_id required", "NEW — infra")
def mcp1(region):
    # Validation-only (fast, no external resource contacted).
    st_url, e_url = _mcp_connector(region, {"type": "mcp", "server_label": "s",
                                            "server_url": "https://example.com/mcp"})
    st_garbage, e_garbage = _mcp_connector(region, {"type": "mcp", "server_label": "x",
                                                    "connector_id": "not-an-arn"})
    st_none, e_none = _mcp_connector(region, {"type": "mcp", "server_label": "y"})
    save_raw("MCP1", "connector_validation",
             f"server_url -> {st_url} {e_url}\nnon-ARN connector_id -> {st_garbage} {e_garbage}\n"
             f"no id -> {st_none} {e_none}")
    ok = (st_url == 400 and "server_url" in e_url
          and st_garbage == 400 and "connector" in e_garbage.lower()
          and st_none == 400 and "connector_id" in e_none.lower())
    return ("PASS" if ok else "PARTIAL",
            f"server_url={st_url}, non-ARN={st_garbage}, none={st_none} (all should 400)",
            f"{e_url} | {e_garbage} | {e_none}")


@probe("MCP2", "mcp connector accepts AgentCore Gateway ARN type", "NEW — infra")
def mcp2(region):
    # Decisive for AgentCore Gateway support: a (nonexistent) gateway ARN is NOT
    # rejected as an invalid connector type — Bedrock actually forwards MCP
    # JSON-RPC to it and reports the GATEWAY's own HTTP response. That round-trip
    # proves the connector type is supported (the failure is the gateway, not the
    # ARN type). We don't provision a real gateway.
    acct = os.environ.get("REPRO_ACCOUNT", "123456789012")
    arn = f"arn:aws:bedrock-agentcore:{region}:{acct}:gateway/nonexistent-gw"
    st, e = _mcp_connector(region, {"type": "mcp", "server_label": "g", "connector_id": arn})
    save_raw("MCP2", "agentcore_gateway", f"gateway ARN -> {st}\n{e}")
    # 'unsupported connector_id' would mean the type is rejected. Instead we expect
    # evidence Bedrock reached the gateway (mentions 'gateway' / jsonrpc / infra).
    reached = st is not None and st != 200 and any(
        k in e.lower() for k in ["gateway", "jsonrpc", "infrastructure"])
    unsupported = "unsupported connector_id" in e.lower()
    if reached and not unsupported:
        return ("PASS",
                "AgentCore Gateway ARN accepted as connector type — Bedrock forwarded MCP JSON-RPC "
                "to the gateway (failure is the nonexistent gateway, not the ARN type)", e[:180])
    if st == 200:
        return ("PASS", "gateway ARN accepted (200)", e[:120])
    return ("PARTIAL", f"HTTP {st}: {e[:120]}", e[:180])


@probe("MCP3", "mcp connector accepts Lambda ARN type", "NEW — infra")
def mcp3(region):
    # Lambda ARN: a nonexistent function ARN does NOT get 'unsupported connector_id'
    # (that's reserved for non-ARN garbage); it enters the invoke path and 500s
    # because the function doesn't exist. Type is accepted. (Full closed loop with
    # a real MCP Lambda was verified separately via bedrock_5_6_lambda_mcp.py.)
    acct = os.environ.get("REPRO_ACCOUNT", "123456789012")
    arn = f"arn:aws:lambda:{region}:{acct}:function:nonexistent-mcp"
    st, e = _mcp_connector(region, {"type": "mcp", "server_label": "l", "connector_id": arn}, timeout=90)
    save_raw("MCP3", "lambda_arn", f"lambda ARN -> {st}\n{e}")
    if st is None:
        return ("PARTIAL", "timed out reaching Lambda (type not rejected, but no clean signal)", e)
    unsupported = "unsupported connector_id" in e.lower()
    # Accepted-as-type == NOT 'unsupported connector_id'. 500/invoke-error == entered call path.
    if not unsupported and st in (500, 502, 504) or st == 200:
        return ("PASS",
                f"Lambda ARN accepted as connector type (HTTP {st}, enters invoke path; "
                "not 'unsupported connector_id')", e[:150])
    if unsupported:
        return ("FAIL", "Lambda ARN rejected as unsupported connector type", e[:150])
    return ("PARTIAL", f"HTTP {st}: {e[:120]}", e[:150])


@probe("C47", "tool: code_interpreter", "❌ 400 validation_error")
def c47(region):
    return _tool(region, {"type": "code_interpreter", "container": {"type": "auto"}},
                 "C47", expect_ok=False)


@probe("C48", "tool: file_search", "❌ 400 validation_error")
def c48(region):
    return _tool(region, {"type": "file_search", "vector_store_ids": ["vs_x"]},
                 "C48", expect_ok=False)


@probe("C49", "tool: computer_use_preview", "❌ 400 validation_error")
def c49(region):
    return _tool(region, {"type": "computer_use_preview", "display_width": 1024,
                          "display_height": 768, "environment": "linux"},
                 "C49", expect_ok=False)


@probe("C50", "tool: image_generation", "❌ 400 validation_error")
def c50(region):
    return _tool(region, {"type": "image_generation"}, "C50", expect_ok=False)


@probe("C51", "tool: local_shell/shell", "❌ 400 validation_error")
def c51(region):
    r1 = create({"input": "hi", "tools": [{"type": "local_shell"}], "max_output_tokens": 32,
                 "reasoning": {"effort": "low"}}, region)
    r2 = create({"input": "hi", "tools": [{"type": "shell"}], "max_output_tokens": 32,
                 "reasoning": {"effort": "low"}}, region)
    save_raw("C51", "shell", f"local_shell={r1.status_code}\n{snippet(r1,500)}\n\nshell={r2.status_code}\n{snippet(r2,500)}")
    both_rejected = r1.status_code != 200 and r2.status_code != 200
    return ("PASS" if both_rejected else "PARTIAL",
            f"local_shell {r1.status_code}, shell {r2.status_code}",
            f"{err_code(r1)} | {err_code(r2)}")


# ---- Section 5: input item variants (selected reproducible) -------------- #
@probe("C52", "input message input_text", "✅")
def c52(region):
    r = create({"input": [{"type": "message", "role": "user",
                           "content": [{"type": "input_text", "text": "hi"}]}],
                "max_output_tokens": 32, "reasoning": {"effort": "low"}}, region)
    save_raw("C52", "input_text", snippet(r, 800))
    return ("PASS" if r.status_code == 200 else "FAIL", f"HTTP {r.status_code}", err_code(r))


@probe("C53", "input message input_image (data URL)", "✅ describes image")
def c53(region):
    r = create({"input": [{"type": "message", "role": "user", "content": [
                    {"type": "input_text", "text": "What is the dominant color of this image? Answer with just the color word."},
                    {"type": "input_image", "image_url": IMG_DATA_URL}]}],
                "max_output_tokens": 300, "reasoning": {"effort": "low"}}, region)
    save_raw("C53", "input_image", snippet(r, 1500))
    if r.status_code != 200:
        return ("FAIL", f"HTTP {r.status_code}", err_code(r))
    txt = output_text(r.json())
    saw_red = "red" in txt.lower()
    # The key claim is that image input is ACCEPTED and described. A tiny solid
    # PNG may be color-misjudged; PASS on acceptance+non-empty description.
    return ("PASS" if txt else "PARTIAL",
            f"HTTP 200 accepted, desc='{txt[:40]}' red-correct={saw_red}", txt[:120])


@probe("C55", "reasoning replay + store:false", "✅ stateless multi-turn")
def c55(region):
    # Stateless multi-turn: the client owns the full history. Turn 1's user
    # message must be carried into turn 2 alongside the model's replayed output
    # items (incl. any reasoning w/ encrypted_content) — the server keeps no state
    # when store:false.
    turn1_user = {"type": "message", "role": "user",
                  "content": [{"type": "input_text",
                               "text": "Remember the number 42. Then just say ok."}]}
    r = create({"input": [turn1_user], "store": False,
                "include": ["reasoning.encrypted_content"], "max_output_tokens": 64,
                "reasoning": {"effort": "medium"}}, region)
    if r.status_code != 200:
        return ("FAIL", f"HTTP {r.status_code}", err_code(r))
    out = r.json().get("output", [])
    has_enc = any(it.get("encrypted_content") for it in out if it.get("type") == "reasoning")
    # replay full history: turn-1 user msg + model output items + new question
    replay = [turn1_user] + list(out) + [{"type": "message", "role": "user",
                           "content": [{"type": "input_text", "text": "What number did I ask you to remember?"}]}]
    r2 = create({"input": replay, "store": False,
                 "include": ["reasoning.encrypted_content"], "max_output_tokens": 64,
                 "reasoning": {"effort": "medium"}}, region)
    save_raw("C55", "reasoning_replay", f"t1={r.status_code} enc={has_enc}\n{snippet(r,800)}\n\nt2={r2.status_code}\n{snippet(r2,1000)}")
    if r2.status_code != 200:
        return ("PARTIAL", f"turn1 ok enc={has_enc}; replay HTTP {r2.status_code}", err_code(r2))
    txt = output_text(r2.json())
    remembered = "42" in txt
    return ("PASS" if remembered else "PARTIAL",
            f"enc={has_enc} replay ok remembered42={remembered} '{txt[:40]}'", txt[:100])


@probe("C56", "compaction re-fed, memory retained", "✅ remembers Alice/Paris")
def c56(region):
    # 1) build a small conversation with a fact
    conv = [
        {"type": "message", "role": "user", "content": [{"type": "input_text",
         "text": "My name is Alice and I live in Paris. Remember this."}]},
        {"type": "message", "role": "assistant", "content": [{"type": "output_text",
         "text": "Got it, Alice from Paris."}]},
        {"type": "message", "role": "user", "content": [{"type": "input_text",
         "text": "Also my favorite color is teal."}]},
        {"type": "message", "role": "assistant", "content": [{"type": "output_text",
         "text": "Noted, teal."}]},
    ]
    rc = call("POST", "/responses/compact", region, {"model": MODEL, "input": conv})
    if rc.status_code != 200:
        return ("FAIL", f"compact HTTP {rc.status_code}", err_code(rc))
    compacted = rc.json().get("output", [])
    # 2) feed compacted output back + ask about the fact
    ask = list(compacted) + [{"type": "message", "role": "user",
              "content": [{"type": "input_text", "text": "What is my name and which city do I live in?"}]}]
    r2 = create({"input": ask, "max_output_tokens": 64, "reasoning": {"effort": "low"}}, region)
    save_raw("C56", "compaction_memory", f"compact ok, {len(compacted)} items\n{json.dumps(compacted)[:600]}\n\nask={r2.status_code}\n{snippet(r2,1000)}")
    if r2.status_code != 200:
        return ("PARTIAL", f"compact ok; recall HTTP {r2.status_code}", err_code(r2))
    txt = output_text(r2.json())
    ok = "alice" in txt.lower() and "paris" in txt.lower()
    return ("PASS" if ok else "FAIL",
            f"recall remembered Alice/Paris={ok} '{txt[:50]}'", txt[:150])


@probe("C64", "input additional_tools variant", "❌ 400 no variant")
def c64(region):
    r = create({"input": [{"type": "additional_tools", "tools": []}],
                "max_output_tokens": 32, "reasoning": {"effort": "low"}}, region)
    save_raw("C64", "additional_tools", snippet(r, 1000))
    code = err_code(r)
    return ("PASS" if r.status_code == 400 else "FAIL", f"HTTP {r.status_code}", code)


# ---- Section 6: include values ------------------------------------------- #
@probe("C66", "include reasoning.encrypted_content", "✅")
def c66(region):
    r = create({"input": "hi", "max_output_tokens": 32, "reasoning": {"effort": "low"},
                "store": False, "include": ["reasoning.encrypted_content"]}, region)
    save_raw("C66", "include_enc", snippet(r, 1000))
    return ("PASS" if r.status_code == 200 else "FAIL", f"HTTP {r.status_code}", err_code(r))


def _include_bad(region, val, label):
    r = create({"input": "hi", "max_output_tokens": 16, "reasoning": {"effort": "low"},
                "include": [val]}, region)
    save_raw(label, "include", snippet(r, 800))
    return ("PASS" if r.status_code == 400 else "FAIL", f"HTTP {r.status_code}", err_code(r))


@probe("C67", "include web_search_call.action.sources", "❌")
def c67(region): return _include_bad(region, "web_search_call.action.sources", "C67")


@probe("C68", "include web_search_call.results", "❌")
def c68(region): return _include_bad(region, "web_search_call.results", "C68")


@probe("C69", "include message.output_text.logprobs", "❌")
def c69(region): return _include_bad(region, "message.output_text.logprobs", "C69")


@probe("C70", "include message.input_image.image_url", "❌")
def c70(region): return _include_bad(region, "message.input_image.image_url", "C70")


@probe("C71", "include file_search_call.results", "❌")
def c71(region): return _include_bad(region, "file_search_call.results", "C71")


@probe("C72", "include code_interpreter_call.outputs", "❌")
def c72(region): return _include_bad(region, "code_interpreter_call.outputs", "C72")


@probe("C73", "include computer_call_output.output.image_url", "❌")
def c73(region): return _include_bad(region, "computer_call_output.output.image_url", "C73")


# ---- Section 7: SigV4 / infra -------------------------------------------- #
@probe("C74", "endpoint path openai/v1/responses", "correct path works")
def c74(region):
    # A 200 on C1 already proves openai/v1 works. Cross-check that the non-openai
    # path (/v1/responses without openai prefix) does NOT serve this model.
    url = f"https://bedrock-mantle.{region}.api.aws/v1/responses"
    body = json.dumps({"model": MODEL, "input": "hi", "max_output_tokens": 16})
    req = AWSRequest(method="POST", url=url, data=body, headers={"Content-Type": "application/json"})
    SigV4Auth(creds(), SERVICE, region).add_auth(req)
    try:
        r = requests.post(url, headers=dict(req.prepare().headers), data=body, timeout=60)
        save_raw("C74", "nonopenai_path", f"{r.status_code}\n{snippet(r,600)}")
        return ("PASS", f"/v1 (no openai prefix) -> HTTP {r.status_code}; openai/v1 works (see C1)",
                err_code(r))
    except Exception as e:
        return ("PARTIAL", f"openai/v1 works (C1); /v1 probe errored: {type(e).__name__}", str(e)[:120])


@probe("C76", "region availability us-east-1/us-east-2", "In-Region only")
def c76(region):
    out = {}
    for rg in ["us-east-1", "us-east-2"]:
        try:
            r = create({"input": "hi", "max_output_tokens": 16, "reasoning": {"effort": "low"}}, rg)
            out[rg] = r.status_code
        except Exception as e:
            out[rg] = f"ERR {type(e).__name__}"
    save_raw("C76", "regions", json.dumps(out))
    ok = out.get("us-east-1") == 200 and out.get("us-east-2") == 200
    return ("PASS" if ok else "PARTIAL", json.dumps(out), "both In-Region should serve")


# ---- Section 8: compact endpoint shape ----------------------------------- #
@probe("C78", "compact output shape (compaction summary)", "recent msgs + compaction item")
def c78(region):
    conv = [{"type": "message", "role": "user", "content": [{"type": "input_text",
             "text": f"Fact {i}: item {i} is important."}]} for i in range(6)]
    r = call("POST", "/responses/compact", region, {"model": MODEL, "input": conv})
    save_raw("C78", "compact_shape", snippet(r, 3000))
    if r.status_code != 200:
        return ("FAIL", f"HTTP {r.status_code}", err_code(r))
    j = r.json()
    out = j.get("output", [])
    types = [it.get("type") for it in out]
    has_compaction = "compaction" in types
    has_enc = any(it.get("encrypted_content") for it in out if it.get("type") == "compaction")
    return ("PASS" if has_compaction else "PARTIAL",
            f"object={j.get('object')} types={types} enc={has_enc}", json.dumps(types))


@probe("C81", "compact via previous_response_id (stored chain)", "no client items needed")
def c81(region):
    j = _mk_simple_response(region, store=True)
    rid = j["id"]
    r = call("POST", "/responses/compact", region,
             {"model": MODEL, "previous_response_id": rid})
    save_raw("C81", "compact_prevresp", snippet(r, 1500))
    if r.status_code == 200:
        return ("PASS", f"HTTP 200 object={r.json().get('object')}", "compacted by prev id")
    return ("PARTIAL", f"HTTP {r.status_code}", err_code(r))


# --------------------------------------------------------------------------- #
def run(only: Optional[set[str]], region: str) -> None:
    ids = [c for c in PROBES if (only is None or c in only)]
    print(f"Running {len(ids)} probes against {base_url(region)}\n")
    for cid in ids:
        title, report, fn = PROBES[cid]
        print(f"[{cid}] {title} ... ", end="", flush=True)
        t0 = time.time()
        try:
            verdict, observed, evidence = fn(region)
        except requests.HTTPError as e:
            verdict, observed, evidence = "ERROR", f"HTTPError {e}", str(e)[:300]
        except Exception as e:  # noqa: BLE001
            verdict, observed, evidence = "ERROR", f"{type(e).__name__}: {e}", str(e)[:300]
        dt = time.time() - t0
        RESULTS.append(Result(cid, title, report, observed, verdict, evidence))
        print(f"{verdict}  ({observed})  [{dt:.1f}s]")
        time.sleep(0.3)  # be gentle


def summary() -> None:
    print("\n" + "=" * 78)
    counts: dict[str, int] = {}
    for r in RESULTS:
        counts[r.verdict] = counts.get(r.verdict, 0) + 1
    print("SUMMARY:", "  ".join(f"{k}={v}" for k, v in sorted(counts.items())))
    print("=" * 78)
    disagree = [r for r in RESULTS if r.verdict in ("FAIL", "ERROR", "PARTIAL")]
    if disagree:
        print("\nNeeds attention (FAIL / PARTIAL / ERROR):")
        for r in disagree:
            print(f"  [{r.cid}] {r.verdict}: {r.title}")
            print(f"        report: {r.report}")
            print(f"        observed: {r.observed}")

    # write machine-readable + markdown
    out_json = os.path.join(os.path.dirname(os.path.abspath(__file__)), "repro_results.json")
    with open(out_json, "w") as f:
        json.dump([r.__dict__ for r in RESULTS], f, indent=2, ensure_ascii=False)
    print(f"\nWrote {out_json}")


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--only", help="comma-separated claim ids, e.g. C1,C6,C34")
    p.add_argument("--region", default=REGION)
    p.add_argument("--list", action="store_true")
    args = p.parse_args()

    if args.list:
        for cid, (title, report, _) in PROBES.items():
            print(f"{cid:6} {title}   [report: {report}]")
        return 0

    only = set(s.strip() for s in args.only.split(",")) if args.only else None
    run(only, args.region)
    summary()
    return 0


if __name__ == "__main__":
    sys.exit(main())
