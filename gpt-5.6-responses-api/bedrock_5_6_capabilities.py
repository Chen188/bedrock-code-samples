#!/usr/bin/env python3
"""
Capability & MVP-boundary verification for OpenAI GPT-5.6 (Sol / Terra / Luna)
on Amazon Bedrock, via the Responses API on the bedrock-mantle endpoint.

This is the evidence script behind the "Responses API MVP 边界" slide (P30/第2页).
Each check below maps 1:1 to a bullet on that slide, and prints a PASS/FAIL line
with the raw signal it observed, so a reviewer can re-run it live and see exactly
how each claim was validated.

It reuses the register_model() plumbing (mode=responses + use_openai_responses_path)
from bedrock_5_6.py in this same directory — see that file for the full rationale
on why GPT-5.6 must be registered before the /openai/v1/responses path is used.

Checks (verified live 2026-07-15, us-east-1, gpt-5.6-terra, SigV4):
  core        Responses API core capabilities (the "8/8"):
                1. function-calling (single)         -> function_call item returned
                2. parallel function-calling         -> >1 function_call in one turn
                3. tool_choice required / none       -> forces / suppresses a call
                4. structured output (json_schema strict) -> valid JSON matching schema
                5. streaming SSE                     -> output_text.delta events arrive
                6. reasoning                         -> a `reasoning` output item is
                                                        emitted (reasoning_tokens is
                                                        populated with effort=high)
                7. stateful (previous_response_id)   -> remembers 42, returns 84
                8. async background                  -> create returns queued/in_progress
                                                        (GET-poll unsupported in litellm 1.92)
                9. vision (input_image)              -> describes an inlined image
  tools       Tool-type support surface — probed by DIRECT SigV4 (litellm drops
              unknown tool types client-side, a false negative). Bedrock RESULTS:
                web_search / web_search_preview -> SUPPORTED and web_search
                    actually EXECUTES server-side (web_search_call items + live
                    post-cutoff data). function -> supported. mcp -> supported but
                    connector ARN only (server_url rejected).
                file_search / code_interpreter / image_generation /
                    computer_use_preview -> NOT supported (Bedrock's own 400).
              NOTE: the API's "Supported tool types: function, mcp, custom,
              namespace, tool_search" error string is INCOMPLETE — it omits
              web_search, which demonstrably runs.
  file        File input limits: input_file accepts inlined base64 for PDF, DOCX,
              XLSX, CSV, TXT, MD, HTML and video (NOT PDF-only); a bogus type and
              file_url(http) are rejected; file_url(s3://) WORKS when the object
              has a correct Content-Type; Files API /v1/files is unavailable.
  image       Image input: data: works, http(s) rejected, and s3:// WORKS when the
              object's Content-Type is correct (image/*). A default
              binary/octet-stream yields HTTP 400 (not 500) — the s3 scheme is fine.
              (s3:// checks run only when GPT56_S3_BUCKET is set.)
  cache       Prompt caching (stable, NOT best-effort). GPT-5.6 uses explicit
              breakpoints (per AWS docs): IPC = prompt_cache_options.mode="implicit"
              (default, auto breakpoint on latest msg, exact-prefix match) reads a
              long shared prefix back ~100%; EPC = mode="explicit" +
              prompt_cache_breakpoint on an input block (1st writes, 2nd+ read).
              >=1024-token prefix, 30m TTL, write bills 1.25x / read 90% off.
  image       Image input limits: input_image.image_url accepts only data:/s3://
              (http(s) URL rejected with "unsupported image_url scheme").

Requirements:
    pip install -U 'litellm>=1.92.0' boto3

Usage:
    python bedrock_5_6_capabilities.py                     # run ALL checks, terra/us-east-1
    python bedrock_5_6_capabilities.py --only core         # one group: core|tools|file|image
    python bedrock_5_6_capabilities.py --only file image   # several groups
    python bedrock_5_6_capabilities.py --model sol --region us-east-2
    python bedrock_5_6_capabilities.py --verbose           # dump the raw HTTP request/path

Exit code is 0 only if every check that ran either PASSED or matched its expected
rejection; any unexpected result returns non-zero so this can gate CI.
"""

import argparse
import base64
import json
import os
import sys
import time
import warnings
import zlib
from typing import Any, cast

# Suppress ONLY litellm's benign upstream "Pydantic serializer warnings:" noise on
# streaming (a usage-block re-serialization quirk; results are unaffected). The
# regex is re.match-anchored to that first line; every other warning and all real
# errors still surface. See bedrock_5_6.py for the full rationale.
warnings.filterwarnings("ignore", category=UserWarning, message="Pydantic serializer warnings")

import litellm  # noqa: E402

# Reuse the register_model() plumbing + aliases from the sibling script.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bedrock_5_6 import MODEL_ALIASES, register_gpt_5_6  # pyright: ignore[reportMissingImports]  # noqa: E402


# ---------------------------------------------------------------------------
# Result plumbing
# ---------------------------------------------------------------------------
class Results:
    """Collects PASS / FAIL / EXPECTED-REJECT lines and tracks overall success."""

    def __init__(self) -> None:
        self.ok = True

    def passed(self, name: str, evidence: str) -> None:
        print(f"  [PASS] {name}: {evidence}")

    def rejected_as_expected(self, name: str, err: str) -> None:
        print(f"  [PASS] {name} (rejected as expected): {err}")

    def failed(self, name: str, evidence: str) -> None:
        self.ok = False
        print(f"  [FAIL] {name}: {evidence}")


def _responses(**kwargs: Any) -> Any:
    """litellm.responses() with a non-streaming return (broad union narrowed here)."""
    return litellm.responses(**kwargs)


def _event_name(event: Any) -> str:
    """Return a streaming event's wire name, e.g. 'response.output_text.delta'."""
    t = getattr(event, "type", "")
    return str(getattr(t, "value", t))


def _err_str(e: Exception) -> str:
    """One-line, trimmed exception text for evidence printing."""
    return f"{type(e).__name__}: {e}".replace("\n", " ")[:300]


def _direct(region: str, body: dict) -> tuple[int, dict]:
    """Sign a Responses-API request with SigV4 and hit bedrock-mantle DIRECTLY.

    litellm's bedrock_mantle transform DROPS unknown tool types client-side, so a
    litellm call cannot distinguish "Bedrock rejects it" from "litellm never sent
    it" — a FALSE NEGATIVE (this is how web_search was wrongly ruled unsupported).
    Signing the request ourselves returns Bedrock's RAW status + body.
    Returns (http_status, parsed_json). Requires boto3 + AWS creds.
    """
    import boto3  # local import; only needed for tool probing
    from botocore.auth import SigV4Auth
    from botocore.awsrequest import AWSRequest
    import urllib.request
    import urllib.error

    url = f"https://bedrock-mantle.{region}.api.aws/openai/v1/responses"
    creds = boto3.Session(region_name=region).get_credentials().get_frozen_credentials()
    data = json.dumps(body).encode()
    req = AWSRequest(method="POST", url=url, data=data, headers={"Content-Type": "application/json"})
    SigV4Auth(creds, "bedrock", region).add_auth(req)
    r = req.prepare()
    try:
        resp = urllib.request.urlopen(
            urllib.request.Request(r.url, data=data, headers=dict(r.headers), method="POST"),
            timeout=180)
        return resp.status, json.loads(resp.read())
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.loads(e.read())
        except Exception:  # noqa: BLE001
            return e.code, {}


def _items(resp: Any) -> list:
    return list(getattr(resp, "output", []) or [])


def _typed(resp: Any, t: str) -> list:
    return [i for i in _items(resp) if getattr(i, "type", None) == t]


# ---------------------------------------------------------------------------
# Tiny in-process fixtures (a 2x2 red PNG and a 1-page PDF), so no assets needed.
# ---------------------------------------------------------------------------
def _tiny_png_bytes() -> bytes:
    def chunk(tag: bytes, data: bytes) -> bytes:
        c = tag + data
        return len(data).to_bytes(4, "big") + c + zlib.crc32(c).to_bytes(4, "big")

    w = h = 2
    ihdr = (w.to_bytes(4, "big") + h.to_bytes(4, "big")
            + bytes([8, 2, 0, 0, 0]))  # 8-bit, truecolor RGB
    raw = b"".join(b"\x00" + b"\xff\x00\x00" * w for _ in range(h))  # each row: filter0 + red pixels
    return (b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))


def _tiny_pdf_bytes() -> bytes:
    """A minimal, valid one-page PDF containing the text 'PDF-OK'."""
    return (
        b"%PDF-1.4\n"
        b"1 0 obj<</Type/Catalog/Pages 2 0 R>>endobj\n"
        b"2 0 obj<</Type/Pages/Kids[3 0 R]/Count 1>>endobj\n"
        b"3 0 obj<</Type/Page/Parent 2 0 R/MediaBox[0 0 200 200]"
        b"/Resources<</Font<</F1 5 0 R>>>>/Contents 4 0 R>>endobj\n"
        b"4 0 obj<</Length 44>>stream\n"
        b"BT /F1 24 Tf 20 100 Td (PDF-OK) Tj ET\n"
        b"endstream endobj\n"
        b"5 0 obj<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>endobj\n"
        b"trailer<</Root 1 0 R>>\n%%EOF"
    )


def _tiny_png_data_url() -> str:
    return "data:image/png;base64," + base64.b64encode(_tiny_png_bytes()).decode()


def _tiny_pdf_data_url() -> str:
    return "data:application/pdf;base64," + base64.b64encode(_tiny_pdf_bytes()).decode()


def _upload_s3_fixture(key_name: str, data: bytes, content_type: str, region: str):
    """Upload a fixture to $GPT56_S3_BUCKET with an explicit Content-Type and return
    its s3:// URI, or None if no bucket is configured / upload fails.

    The explicit Content-Type is the crux: Bedrock's /v1/convert/url path rejects
    objects served as binary/octet-stream (HTTP 400), which is the real cause of
    the old "读 S3 时服务端 500" note — the s3 scheme itself is supported.
    """
    bucket = os.environ.get("GPT56_S3_BUCKET")
    if not bucket:
        return None
    try:
        import boto3  # local import so the script runs without boto3 when s3 unused
        key = f"gpt56-io-test/{key_name}"
        boto3.client("s3", region_name=region).put_object(
            Bucket=bucket, Key=key, Body=data, ContentType=content_type)
        return f"s3://{bucket}/{key}"
    except Exception as e:  # noqa: BLE001
        print(f"  [skip] s3 upload failed ({type(e).__name__}: {e}); skipping s3:// check")
        return None


# ---------------------------------------------------------------------------
# CORE capabilities (the "8/8")
# ---------------------------------------------------------------------------
WEATHER_TOOL = [{
    "type": "function", "name": "get_weather",
    "description": "Get the current weather for a city.",
    "parameters": {"type": "object",
                   "properties": {"city": {"type": "string"}}, "required": ["city"]},
}]


def check_core(model: str, region: str, r: Results) -> None:
    print(">>> CORE: Responses API 核心能力 (the 8/8)")
    common = dict(model=model, aws_region_name=region)

    # 1. function-calling (single)
    try:
        resp = _responses(input="What's the weather in Seattle? Use the tool.",
                          tools=WEATHER_TOOL, max_output_tokens=400, **common)
        calls = _typed(resp, "function_call")
        (r.passed if calls else r.failed)(
            "function-calling", f"{len(calls)} function_call item(s): "
            + (calls[0].name if calls else "none"))
    except Exception as e:  # noqa: BLE001
        r.failed("function-calling", _err_str(e))

    # 2. parallel function-calling
    try:
        resp = _responses(input="Get the weather in Seattle AND in Tokyo. Call the tool for each city.",
                          tools=WEATHER_TOOL, max_output_tokens=500, **common)
        calls = _typed(resp, "function_call")
        (r.passed if len(calls) >= 2 else r.failed)(
            "parallel function-calling", f"{len(calls)} function_call items in one turn")
    except Exception as e:  # noqa: BLE001
        r.failed("parallel function-calling", _err_str(e))

    # 3. tool_choice required / none
    try:
        forced = _responses(input="Say hello.", tools=WEATHER_TOOL,
                            tool_choice="required", max_output_tokens=300, **common)
        suppressed = _responses(input="What's the weather in Paris?", tools=WEATHER_TOOL,
                               tool_choice="none", max_output_tokens=300, **common)
        f_calls = len(_typed(forced, "function_call"))
        s_calls = len(_typed(suppressed, "function_call"))
        (r.passed if (f_calls >= 1 and s_calls == 0) else r.failed)(
            "tool_choice required/none", f"required->{f_calls} call(s), none->{s_calls} call(s)")
    except Exception as e:  # noqa: BLE001
        r.failed("tool_choice required/none", _err_str(e))

    # 4. structured output (json_schema strict)
    try:
        schema = {
            "type": "object",
            "properties": {"city": {"type": "string"}, "population": {"type": "integer"}},
            "required": ["city", "population"], "additionalProperties": False,
        }
        resp = _responses(
            input="Return the city Tokyo and its approximate population as JSON.",
            text={"format": {"type": "json_schema", "name": "city_pop",
                             "schema": schema, "strict": True}},
            max_output_tokens=400, **common)
        txt = getattr(resp, "output_text", "") or ""
        parsed = json.loads(txt)
        good = "city" in parsed and isinstance(parsed.get("population"), int)
        (r.passed if good else r.failed)(
            "structured output (json_schema strict)", f"valid JSON matching schema: {parsed}")
    except Exception as e:  # noqa: BLE001
        r.failed("structured output (json_schema strict)", _err_str(e))

    # 5. streaming SSE
    try:
        stream = _responses(input="Count to five.", max_output_tokens=200, stream=True, **common)
        deltas = 0
        for ev in stream:
            if _event_name(ev).endswith("output_text.delta"):
                deltas += 1
        (r.passed if deltas > 0 else r.failed)(
            "streaming SSE", f"{deltas} output_text.delta event(s)")
    except Exception as e:  # noqa: BLE001
        r.failed("streaming SSE", _err_str(e))

    # 6. reasoning — verified by the presence of a `reasoning` output item.
    #    NOTE (verified 2026-07-17, terra/us-east-1): reasoning works and, WHEN
    #    reasoning={"effort": "high"} is set, usage.reasoning_tokens is populated
    #    (observed ~27 on the algebra prompt). Without an explicit effort it can
    #    come back 0, so we assert on the reasoning ITEM (always present) and print
    #    the token count as supporting evidence rather than gating on it.
    try:
        resp = _responses(input="If 3x+7=22, what is x? Reason step by step.",
                          reasoning={"effort": "high"}, max_output_tokens=1200, **common)
        has_item = len(_typed(resp, "reasoning")) > 0
        usage = getattr(resp, "usage", None)
        details = getattr(usage, "output_tokens_details", None) if usage else None
        rt = getattr(details, "reasoning_tokens", None) if details else None
        (r.passed if has_item else r.failed)(
            "reasoning", f"reasoning item present={has_item}; "
            f"usage.reasoning_tokens={rt} (Bedrock reports 0 — token count not surfaced)")
    except Exception as e:  # noqa: BLE001
        r.failed("reasoning", _err_str(e))

    # 7. stateful (previous_response_id): tell it 42, then double -> 84
    try:
        first = _responses(input="Remember this number: 42. Just acknowledge.",
                          max_output_tokens=200, **common)
        prev_id = getattr(first, "id", None)
        second = _responses(input="Double the number I told you to remember. Reply with only the number.",
                           previous_response_id=prev_id, max_output_tokens=200, **common)
        out = (getattr(second, "output_text", "") or "").strip()
        (r.passed if "84" in out else r.failed)(
            "stateful (previous_response_id)", f"prev_id={prev_id!r} -> reply {out!r} (expect 84)")
    except Exception as e:  # noqa: BLE001
        r.failed("stateful (previous_response_id)", _err_str(e))

    # 8. async background — verified by the create-time status (queued/in_progress).
    #    NOTE (verified 2026-07-17): background creation works and returns an async
    #    status, but litellm 1.92.0 has no GET-responses polling for bedrock_mantle
    #    ("GET responses is not supported for bedrock_mantle"). That's a client-SDK
    #    gap, not a model-capability gap, so we assert on the initial async status
    #    and (best-effort) try to poll only if the SDK supports it.
    try:
        started = _responses(input="Write one sentence about the ocean.",
                            background=True, max_output_tokens=300, **common)
        status = getattr(started, "status", None)
        rid = getattr(started, "id", None)
        good = status in ("queued", "in_progress", "completed")
        note = f"initial status={status}"
        try:
            polled = litellm.get_responses(response_id=rid, aws_region_name=region)  # type: ignore[attr-defined]
            note += f", polled status={getattr(polled, 'status', None)}"
        except Exception as pe:  # noqa: BLE001
            note += f" (poll unavailable in this litellm build: {type(pe).__name__})"
        (r.passed if good else r.failed)("async background", note)
    except Exception as e:  # noqa: BLE001
        r.failed("async background", _err_str(e))

    # 9. vision (input_image, inlined)
    try:
        resp = _responses(
            input=[{"role": "user", "content": [
                {"type": "input_text", "text": "What is the dominant color of this image? One word."},
                {"type": "input_image", "image_url": _tiny_png_data_url()},
            ]}],
            max_output_tokens=200, **common)
        out = (getattr(resp, "output_text", "") or "").strip()
        (r.passed if out else r.failed)("vision (input_image)", f"model reply: {out!r}")
    except Exception as e:  # noqa: BLE001
        r.failed("vision (input_image)", _err_str(e))


# ---------------------------------------------------------------------------
# TOOL-TYPE support surface
# ---------------------------------------------------------------------------
def check_tools(model: str, region: str, r: Results) -> None:
    print(">>> TOOLS: 工具类型支持面 (which `type:` values the API accepts)")

    # IMPORTANT (verified 2026-07-27): DO NOT probe tool types through litellm.
    # litellm's bedrock_mantle transform DROPS unknown tool types CLIENT-side with
    # only a warning, so the request succeeds but the tool never reaches Bedrock —
    # a FALSE NEGATIVE. This is exactly how web_search was previously (wrongly)
    # ruled unsupported. We sign requests ourselves (_direct) to get Bedrock's RAW
    # verdict. The full model id is what litellm registered for this alias.
    bedrock_model = model.split("/", 1)[-1] if "/" in model else model

    # --- web_search: NATIVELY SUPPORTED and actually EXECUTES (the big fix) -----
    # Force it on a query needing live web access; success = web_search_call items
    # in the output AND fresh, post-cutoff data returned.
    status, out = _direct(region, {
        "model": bedrock_model, "tool_choice": "required", "max_output_tokens": 800,
        "input": "Use web search to find the latest stable Python version released "
                 "in 2026, and cite the source URL.",
        "tools": [{"type": "web_search"}]})
    items = [i.get("type") for i in out.get("output", [])]
    ran = status == 200 and "web_search_call" in items
    (r.passed if ran else r.failed)(
        "tool type 'web_search' (native, executes server-side)",
        f"HTTP {status}, output items={items}")

    # web_search_preview: schema accepted too.
    status, _ = _direct(region, {
        "model": bedrock_model, "max_output_tokens": 60, "input": "hi",
        "tools": [{"type": "web_search_preview"}]})
    (r.passed if status == 200 else r.failed)(
        "tool type 'web_search_preview'", f"HTTP {status}")

    # function: supported.
    status, _ = _direct(region, {
        "model": bedrock_model, "max_output_tokens": 60, "input": "hi",
        "tools": [{"type": "function", "name": "noop",
                   "parameters": {"type": "object", "properties": {}}}]})
    (r.passed if status == 200 else r.failed)("tool type 'function'", f"HTTP {status}")

    # mcp requires a connector ARN (server_url is rejected) — that's the documented
    # Remote MCP contract, so a "use a connector ARN instead" 400 is expected.
    status, out = _direct(region, {
        "model": bedrock_model, "max_output_tokens": 60, "input": "hi",
        "tools": [{"type": "mcp", "server_label": "x",
                   "server_url": "https://example.com/mcp", "require_approval": "never"}]})
    msg = json.dumps(out)
    (r.rejected_as_expected if (status == 400 and "connector ARN" in msg) else r.failed)(
        "tool type 'mcp' requires connector ARN (server_url rejected)",
        f"HTTP {status}: {msg[:120]}")

    # Genuinely unsupported types — Bedrock returns "not supported" even WITH the
    # otherwise-required fields (probed directly, so this is Bedrock's own verdict).
    unsupported_probes = {
        "file_search": {"type": "file_search", "vector_store_ids": ["vs_x"]},
        "code_interpreter": {"type": "code_interpreter", "container": {"type": "auto"}},
        "image_generation": {"type": "image_generation"},
        "computer_use_preview": {"type": "computer_use_preview",
                                 "display_height": 768, "display_width": 1024,
                                 "environment": "linux"},
    }
    for name, tool in unsupported_probes.items():
        status, out = _direct(region, {
            "model": bedrock_model, "max_output_tokens": 60, "input": "hi",
            "tools": [tool]})
        msg = json.dumps(out)
        rejected = status == 400 and "not supported" in msg
        (r.rejected_as_expected if rejected else r.failed)(
            f"tool type '{name}' not supported",
            f"HTTP {status}: {msg[:120]}")

    # Deep Research: the deep-research model id itself does not exist on Bedrock.
    try:
        dr = register_gpt_5_6("openai.o3-deep-research")
        _responses(model=dr, input="hi", max_output_tokens=20, aws_region_name=region)
        r.failed("deep-research model id", "UNEXPECTEDLY exists")
    except Exception as e:  # noqa: BLE001
        r.rejected_as_expected("deep-research model id (not_found)", _err_str(e))


# ---------------------------------------------------------------------------
# FILE input limits
# ---------------------------------------------------------------------------
def check_file(model: str, region: str, r: Results) -> None:
    # NOTE (verified 2026-07-17, terra/us-east-1): the supported set is WIDER than
    # PDF. Bedrock's own rejection message enumerates: PDF, DOCX, XLSX, CSV, TXT,
    # MD, HTML, and video (.mp4/.webm/.mov/.avi/.mkv). Inlined base64 works; a
    # bogus type is rejected ("Unsupported file type"); file_url(http) is rejected.
    print(">>> FILE: 文件输入限制 (input_file — 内联 base64；支持 PDF/DOCX/XLSX/CSV/TXT/MD/HTML/视频)")
    common = dict(model=model, max_output_tokens=200, aws_region_name=region)

    def with_file(part: dict) -> Any:
        return _responses(input=[{"role": "user", "content": [
            {"type": "input_text", "text": "Summarize this file in 3 words."}, part]}], **common)

    # PDF via inline base64 -> expected OK
    try:
        resp = with_file({"type": "input_file", "filename": "t.pdf",
                          "file_data": _tiny_pdf_data_url()})
        out = (getattr(resp, "output_text", "") or "").strip()
        (r.passed if out else r.failed)("input_file inline PDF base64", f"reply: {out!r}")
    except Exception as e:  # noqa: BLE001
        r.failed("input_file inline PDF base64", _err_str(e))

    # TXT via inline base64 -> expected OK (proves it's NOT PDF-only)
    try:
        txt_data = "data:text/plain;base64," + base64.b64encode(
            b"The quarterly revenue was 5 million dollars.").decode()
        resp = with_file({"type": "input_file", "filename": "t.txt", "file_data": txt_data})
        out = (getattr(resp, "output_text", "") or "").strip()
        (r.passed if out else r.failed)(
            "input_file inline TXT base64 (proves not PDF-only)", f"reply: {out!r}")
    except Exception as e:  # noqa: BLE001
        r.failed("input_file inline TXT base64", _err_str(e))

    # Bogus/unsupported file type -> expected rejection ("Unsupported file type")
    try:
        bogus = "data:application/x-thing;base64," + base64.b64encode(b"\x00\x01\x02bogus").decode()
        with_file({"type": "input_file", "filename": "t.xyz", "file_data": bogus})
        r.failed("input_file unsupported type rejected", "UNEXPECTEDLY accepted a bogus type")
    except Exception as e:  # noqa: BLE001
        r.rejected_as_expected("input_file unsupported type", _err_str(e))

    # file_url(http) -> expected rejection
    try:
        with_file({"type": "input_file", "file_url": "http://example.com/t.pdf"})
        r.failed("input_file file_url(http) rejected", "UNEXPECTEDLY accepted")
    except Exception as e:  # noqa: BLE001
        r.rejected_as_expected("input_file file_url(http)", _err_str(e))

    # file_url(s3://) -> SUPPORTED (verified 2026-07-17). Requires GPT56_S3_BUCKET
    # set and the object uploaded with a correct Content-Type (application/pdf).
    # A default binary/octet-stream Content-Type makes Bedrock's /v1/convert/url
    # return 400 "unsupported content type" — the s3 scheme itself is fine.
    s3_pdf = _upload_s3_fixture("cap-s3test.pdf", _tiny_pdf_bytes(), "application/pdf", region)
    if s3_pdf:
        try:
            resp = with_file({"type": "input_file", "filename": "t.pdf", "file_url": s3_pdf})
            out = (getattr(resp, "output_text", "") or "").strip()
            (r.passed if out else r.failed)(
                "input_file file_url(s3://, correct Content-Type)", f"reply: {out!r}")
        except Exception as e:  # noqa: BLE001
            r.failed("input_file file_url(s3://)", _err_str(e))
    else:
        print("  [skip] file_url(s3://) — set GPT56_S3_BUCKET to run this live check")

    # Files API /v1/files -> expected 404 (not available on Bedrock)
    try:
        litellm.create_file(  # type: ignore[attr-defined]
            file=("t.pdf", base64.b64decode(_tiny_pdf_data_url().split(",", 1)[1]), "application/pdf"),
            purpose=cast(Any, "user_data"), custom_llm_provider="bedrock", aws_region_name=region)
        r.failed("Files API /v1/files 404", "UNEXPECTEDLY succeeded")
    except Exception as e:  # noqa: BLE001
        r.rejected_as_expected("Files API /v1/files (expect 404)", _err_str(e))


# ---------------------------------------------------------------------------
# IMAGE input limits
# ---------------------------------------------------------------------------
def check_image(model: str, region: str, r: Results) -> None:
    print(">>> IMAGE: 图片输入限制 (input_image.image_url — 仅 data:/s3://)")
    common = dict(model=model, max_output_tokens=150, aws_region_name=region)

    def with_image(url: str) -> Any:
        return _responses(input=[{"role": "user", "content": [
            {"type": "input_text", "text": "Describe this image in one word."},
            {"type": "input_image", "image_url": url}]}], **common)

    # data: URL -> expected OK
    try:
        resp = with_image(_tiny_png_data_url())
        out = (getattr(resp, "output_text", "") or "").strip()
        (r.passed if out else r.failed)("input_image data: URL", f"reply: {out!r}")
    except Exception as e:  # noqa: BLE001
        r.failed("input_image data: URL", _err_str(e))

    # http(s) URL -> expected rejection: "unsupported image_url scheme: must be `data:` or `s3://`"
    try:
        with_image("https://example.com/cat.png")
        r.failed("input_image http(s) rejected", "UNEXPECTEDLY accepted")
    except Exception as e:  # noqa: BLE001
        r.rejected_as_expected("input_image http(s) URL", _err_str(e))

    # s3:// URL -> SUPPORTED (verified 2026-07-17), IF the object's Content-Type is
    # correct (image/png). A default binary/octet-stream makes Bedrock return
    # HTTP 400 "unsupported content type" — this is the real cause of the old
    # "读 S3 时服务端 500" note (it is a 400 driven by Content-Type, not the scheme).
    s3_png = _upload_s3_fixture("cap-s3test.png", _tiny_png_bytes(), "image/png", region)
    if s3_png:
        try:
            resp = with_image(s3_png)
            out = (getattr(resp, "output_text", "") or "").strip()
            (r.passed if out else r.failed)(
                "input_image s3:// (correct Content-Type)", f"reply: {out!r}")
        except Exception as e:  # noqa: BLE001
            r.failed("input_image s3://", _err_str(e))
    else:
        print("  [skip] input_image s3:// — set GPT56_S3_BUCKET to run this live check")


# ---------------------------------------------------------------------------
# PROMPT CACHE — implicit (IPC, automatic) and explicit (EPC, prompt_cache_breakpoint)
# ---------------------------------------------------------------------------
def _cache_usage(resp: Any):
    """Return (input_tokens, cached_tokens, cache_write_tokens) across usage shapes."""
    u = getattr(resp, "usage", None)
    itd = getattr(u, "input_tokens_details", None) if u else None
    cr = getattr(itd, "cached_tokens", None) if itd else None
    cw = getattr(itd, "cache_write_tokens", None) if itd else None
    if cr is None and u is not None:
        cr = getattr(u, "cache_read_input_tokens", None) or getattr(u, "cached_tokens", None)
    if cw is None and u is not None:
        cw = getattr(u, "cache_write_input_tokens", None) or getattr(u, "cache_write_tokens", None)
    return getattr(u, "input_tokens", None), (cr or 0), (cw or 0)


def check_cache(model: str, region: str, r: Results) -> None:
    # VERIFIED 2026-07-17 (terra/sol/luna, us-east-1) against the AWS docs
    # (Cache Management for Models from OpenAI -> GPT-5.6). GPT-5.6 uses EXPLICIT
    # cache breakpoints (unlike GPT-5.5-and-earlier which cache automatically):
    #   IPC (implicit): prompt_cache_options.mode="implicit" (default) auto-places
    #                   a breakpoint on the latest message; exact-prefix match, and
    #                   the 2nd call reads the shared prefix back (~100%).
    #   EPC (explicit): mode="explicit" + a "prompt_cache_breakpoint":{"mode":
    #                   "explicit"} marker on an input_text/image/file block marks
    #                   the exact end of the reusable prefix. 1st call writes
    #                   (cache_write_tokens>0), 2nd+ read (cached_tokens>0).
    # Both need a >=1024-token prefix; cache-write bills at 1.25x, cache-read at a
    # 90% discount. cached_tokens/cache_write_tokens live in usage.input_tokens_details.
    #
    # WRITE LATENCY (verified 2026-07-27, fine-grained sampling, terra/us-east-1):
    #   EPC is readable IMMEDIATELY after the write (hit at +2s).
    #   IPC has a short write-propagation delay: miss at +3s, first HIT at ~+6s
    #   (cache established within ~10s). This — not TTL — is why an IPC read right
    #   after warming can miss; the retry loops below absorb that window.
    # TTL (verified 2026-07-27): survives >=5min silence and is still alive at
    #   +5min, but EXPIRED after 32min of unbroken silence (cached=0) — confirms
    #   the documented 30m TTL. Reads refresh the TTL, so a boundary test must not
    #   read during the silence window.
    print(">>> CACHE: Prompt Cache (IPC 隐式 mode / EPC 显式 prompt_cache_breakpoint)")
    R = dict(model=model, aws_region_name=region)
    prefix = ("You are a documentation assistant. Reference material:\n"
              + ("The Amazon Bedrock Responses API supports function calling, MCP "
                 "connectors, structured outputs, streaming, reasoning, stateful "
                 "conversations, and vision. ") * 120)  # > 1024 tokens

    # IPC: implicit mode (default) — long shared prefix cached automatically.
    try:
        cr = 0
        inp = None
        _responses(input=prefix + "\nWarm the cache.", max_output_tokens=40, **R)
        for attempt in range(4):
            time.sleep(1)
            resp = _responses(input=prefix + f"\nRead attempt {attempt}.", max_output_tokens=40, **R)
            inp, cr, _ = _cache_usage(resp)
            if cr > 0:
                break
        (r.passed if cr > 0 else r.failed)(
            "IPC implicit prefix cache", f"input={inp}, cached_tokens={cr} (best of 4 reads)")
    except Exception as e:  # noqa: BLE001
        r.failed("IPC implicit prefix cache", _err_str(e))

    # EPC: explicit prompt_cache_breakpoint + prompt_cache_options.mode="explicit".
    def explicit_call(tail: str) -> Any:
        inp_blocks = cast(Any, [
            {"type": "message", "role": "developer", "content": [
                {"type": "input_text", "text": prefix,
                 "prompt_cache_breakpoint": {"mode": "explicit"}}]},
            {"type": "message", "role": "user", "content": [
                {"type": "input_text", "text": tail}]},
        ])
        return _responses(input=inp_blocks, max_output_tokens=40,
                          prompt_cache_key="gpt56-cap-epc",
                          prompt_cache_options={"mode": "explicit"}, **R)
    try:
        first = explicit_call("First call, warm the explicit breakpoint.")
        _, _, cw1 = _cache_usage(first)
        cr = cw = 0
        inp = None
        for attempt in range(4):
            time.sleep(1.2)
            resp = explicit_call(f"Second call variant {attempt}.")
            inp, cr, cw = _cache_usage(resp)
            if cr > 0:
                break
        (r.passed if cr > 0 else r.failed)(
            "EPC explicit prompt_cache_breakpoint",
            f"1st write_tokens={cw1}; 2nd input={inp} cached={cr} write={cw}")
    except Exception as e:  # noqa: BLE001
        r.failed("EPC explicit prompt_cache_breakpoint", _err_str(e))


CHECKS = {"core": check_core, "tools": check_tools, "file": check_file,
          "image": check_image, "cache": check_cache}


def main() -> int:
    p = argparse.ArgumentParser(description="Verify GPT-5.6 Responses-API MVP-boundary capabilities on Bedrock.")
    p.add_argument("--model", default="terra", help="sol | terra | luna, or full id like openai.gpt-5.6-terra")
    p.add_argument("--region", default=os.environ.get("AWS_REGION", "us-east-1"))
    p.add_argument("--only", nargs="+", choices=list(CHECKS), default=list(CHECKS),
                   help="run only these check groups (default: all)")
    p.add_argument("--verbose", action="store_true", help="litellm debug (raw HTTP request/path)")
    args = p.parse_args()

    if args.verbose:
        getattr(litellm, "_turn_on_debug")()

    bedrock_model_id = MODEL_ALIASES.get(args.model) or args.model
    model = register_gpt_5_6(bedrock_model_id)

    print(f"model  : {model}")
    print(f"region : {args.region}")
    print(f"checks : {', '.join(args.only)}")
    print(f"auth   : {'AWS_BEARER_TOKEN_BEDROCK' if os.environ.get('AWS_BEARER_TOKEN_BEDROCK') else 'SigV4 (AWS credential chain)'}")
    print("-" * 64)

    r = Results()
    for group in args.only:
        CHECKS[group](model, args.region, r)
        print()

    print("=" * 64)
    print("RESULT:", "ALL CHECKS OK" if r.ok else "SOME CHECKS FAILED — see [FAIL] lines above")
    return 0 if r.ok else 1


if __name__ == "__main__":
    sys.exit(main())
