#!/usr/bin/env python3
"""
Call OpenAI GPT-5.6 (Sol / Terra / Luna) on Amazon Bedrock through LiteLLM,
using the *chat completions* interface — no LiteLLM gateway/proxy needed.

Background (verified live on 2026-07-15 against us-east-1 with an AWS profile):
  * GPT-5.6 on Bedrock is Responses-API-only, served on the bedrock-mantle
    endpoint at .../openai/v1/responses (note the `openai/` prefix — different
    from the plain /v1/responses used by gpt-oss etc.).
  * LiteLLM >= 1.92.0 ships the `bedrock_mantle` provider + the chat->responses
    bridge. Your system litellm 1.81.3 is too old (no mantle support at all).
  * LiteLLM picks the path data-drivenly from the price-map flag
    `use_openai_responses_path` keyed `bedrock_mantle/{model}`. GPT-5.5 has it
    built in; GPT-5.6 is NOT in the built-in cost map yet, so without the
    register_model() below it wrongly falls back to /v1/responses and Bedrock
    rejects it with "does not support the '/v1/responses' API".

What this script does:
  1. register_model() to give 5.6 the two flags it needs (mode=responses so the
     chat call auto-bridges, and use_openai_responses_path=True so it hits the
     correct /openai/v1 path). Also fills in full pricing — base rates, cached
     reads, cache writes, and the >272K-token long-context surcharge — for
     correct cost tracking.
  2. Call it via litellm.completion() (chat interface).
  3. Optionally also demo the native litellm.responses() call.

Auth: uses the standard AWS credential chain (SigV4). A profile / env creds /
IAM role all work. If you have a Bedrock long-term API key instead, set
AWS_BEARER_TOKEN_BEDROCK and LiteLLM will use Bearer auth automatically.

Requirements:
    pip install -U 'litellm>=1.92.0' boto3

Usage:
    python bedrock_5_6.py                        # default: terra in us-east-1, chat call
    python bedrock_5_6.py --model sol            # sol | terra | luna, or full openai.gpt-5.6-*
    python bedrock_5_6.py --region us-east-2
    python bedrock_5_6.py --native              # also run native responses() demo
    python bedrock_5_6.py --stream              # stream tokens as they arrive
    python bedrock_5_6.py --stream --native     # stream both the chat and native calls
    python bedrock_5_6.py --prompt "..."         # custom prompt
    python bedrock_5_6.py --verbose             # dump the raw HTTP request LiteLLM builds
"""

import argparse
import os
import sys
import warnings
from typing import Any, cast

# On streaming, litellm re-serializes the usage block and pydantic emits a benign
# UserWarning whose first line is "Pydantic serializer warnings:" (the
# ResponseAPIUsage mismatch detail is on a later line). This is an UPSTREAM
# litellm/pydantic quirk, not a problem in this code — tokens and usage still
# stream and total correctly. Suppress ONLY this exact warning; the `message`
# arg is a regex matched from the start of the text (re.match), so we anchor on
# that first line. Real errors are never touched — every model call below is in a
# try/except that prints the actual exception. Any *other* warning still surfaces.
warnings.filterwarnings("ignore", category=UserWarning, message="Pydantic serializer warnings")

import litellm  # noqa: E402
from litellm import ModelResponse

# ---------------------------------------------------------------------------
# Region availability (per AWS launch, 2026-07-13):
#   sol   -> us-east-1, us-east-2
#   terra -> us-east-1, us-east-2, us-west-2
#   luna  -> us-east-1, us-east-2, us-west-2
# ---------------------------------------------------------------------------
MODEL_ALIASES = {
    "sol": "openai.gpt-5.6-sol",
    "terra": "openai.gpt-5.6-terra",
    "luna": "openai.gpt-5.6-luna",
}

# Per-token costs. AWS states Bedrock pricing "matches OpenAI first-party rates,"
# so these are the official GPT-5.6 list prices (per 1M tokens, /1e6 here),
# verified 2026-07-15:
#             input    output   cached-read   cache-write (1.25x input)
#   Sol       $5.00    $30.00   $0.50         $6.25
#   Terra     $2.50    $15.00   $0.25         $3.125
#   Luna      $1.00    $6.00    $0.10         $1.25
# Cached reads get the standard 90% discount; cache writes bill at 1.25x uncached
# input for GPT-5.6 and later.
#
# NOTE on the long-context surcharge (>272K input tokens):
#   On OpenAI's first-party API, GPT-5.6 has a 1.05M-token context window and
#   prompts over 272K input tokens are surcharged at 2x input / 1.5x output for
#   the whole request. We keep that pricing logic below (via LiteLLM's native
#   `*_cost_per_token_above_272k_tokens` fields), BUT be aware:
#     >>> On Bedrock this tier currently never fires. The AWS model card caps the
#         GPT-5.6 context window at 272K tokens (verified 2026-07-15) and rejects
#         any request that exceeds it, so `max_input_tokens=272000` below is the
#         real Bedrock ceiling. The surcharge fields only become live if AWS
#         later raises the Bedrock window, or if you point this script at the
#         OpenAI-direct endpoint (which does allow the full 1.05M).
#             above-272k in   above-272k out
#     Sol       $10.00          $45.00
#     Terra     $5.00           $22.50
#     Luna      $2.00           $9.00
_MTOK = 1e6


def _tier(inp: float, out: float, cached: float, cache_write: float) -> dict:
    """Build a LiteLLM cost entry from per-1M-token USD rates, including the
    >272K-token long-context surcharge (2x input / 1.5x output).

    The surcharge tier is retained for correctness/portability, but note it does
    NOT trigger on Bedrock today — Bedrock caps GPT-5.6 at a 272K context window
    (see the module-level NOTE and max_input_tokens=272000).
    """
    return {
        "input_cost_per_token": inp / _MTOK,
        "output_cost_per_token": out / _MTOK,
        "cache_read_input_token_cost": cached / _MTOK,
        "cache_creation_input_token_cost": cache_write / _MTOK,
        # Live only above the 272K window (OpenAI-direct, or a future Bedrock
        # window increase). On Bedrock today these are unreachable — kept so cost
        # tracking stays correct if/when the ceiling changes.
        "input_cost_per_token_above_272k_tokens": (inp * 2) / _MTOK,
        "output_cost_per_token_above_272k_tokens": (out * 1.5) / _MTOK,
    }


MODEL_COSTS = {
    "openai.gpt-5.6-sol":   _tier(inp=5.00, out=30.00, cached=0.50, cache_write=6.25),
    "openai.gpt-5.6-terra": _tier(inp=2.50, out=15.00, cached=0.25, cache_write=3.125),
    "openai.gpt-5.6-luna":  _tier(inp=1.00, out=6.00,  cached=0.10, cache_write=1.25),
}


def register_gpt_5_6(bedrock_model_id: str) -> str:
    """Register a GPT-5.6 Bedrock model with LiteLLM so both the native
    Responses call and the chat->responses bridge route to /openai/v1/responses.

    Returns the fully-qualified litellm model string (bedrock_mantle/<id>).
    """
    key = f"bedrock_mantle/{bedrock_model_id}"
    costs = MODEL_COSTS.get(bedrock_model_id, {})
    litellm.register_model({
        key: {
            "litellm_provider": "bedrock_mantle",
            # mode=responses makes litellm.completion() (chat) transparently
            # bridge to the Responses API for this responses-only model.
            "mode": "responses",
            # THE crucial flag: selects .../openai/v1/responses instead of /v1.
            "use_openai_responses_path": True,
            "supported_endpoints": ["/v1/responses"],
            "max_input_tokens": 272000,
            "max_output_tokens": 128000,
            **costs,
        }
    })
    return key


def _stream_chat(model: str, prompt: str, max_tokens: int, region: str) -> str:
    """Stream a chat-interface (bridged-to-Responses) call, printing deltas live.

    litellm.completion(stream=True) yields ChatCompletion-style chunks even for
    responses-only models — the bridge maps the Responses SSE deltas back into
    `choices[0].delta.content`. Returns the fully assembled text.
    """
    stream = litellm.completion(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=max_tokens,
        aws_region_name=region,
        stream=True,
    )
    text = ""
    for chunk in stream:  # type: ignore[union-attr]
        choices = getattr(chunk, "choices", None)
        if not choices:
            continue
        delta = getattr(choices[0], "delta", None)
        piece = getattr(delta, "content", None) if delta else None
        if piece:
            text += piece
            print(piece, end="", flush=True)
    print()
    return text


def _event_name(event: Any) -> str:
    """Return the Responses SSE event's string name (e.g. 'response.output_text.delta').

    litellm yields an enum for `.type` whose str() is the enum *name*
    (ResponsesAPIStreamEvents.OUTPUT_TEXT_DELTA), not the wire value — the value
    is on `.value`. Normalize to the wire string so `.endswith(...)` works.
    """
    t = getattr(event, "type", "")
    return str(getattr(t, "value", t))


def _stream_responses(model: str, prompt: str, max_tokens: int, region: str) -> str:
    """Stream a native Responses call, printing output_text deltas live.

    The native stream emits typed Responses SSE events; we accumulate the
    `response.output_text.delta` events (attr `delta`) into the final text.
    """
    stream = litellm.responses(
        model=model,
        input=prompt,
        max_output_tokens=max_tokens,
        aws_region_name=region,
        stream=True,
    )
    text = ""
    for event in stream:  # type: ignore[union-attr]
        if _event_name(event).endswith("output_text.delta"):
            piece = getattr(event, "delta", "") or ""
            text += piece
            print(piece, end="", flush=True)
    print()
    return text


def main() -> int:
    p = argparse.ArgumentParser(description="Call GPT-5.6 on Bedrock via LiteLLM (chat interface).")
    p.add_argument("--model", default="terra",
                   help="sol | terra | luna, or a full id like openai.gpt-5.6-terra")
    p.add_argument("--region", default=os.environ.get("AWS_REGION", "us-east-1"),
                   help="AWS region (default: $AWS_REGION or us-east-1)")
    p.add_argument("--prompt", default="Say hi in exactly 3 words.")
    p.add_argument("--max-tokens", type=int, default=200)
    p.add_argument("--native", action="store_true",
                   help="Also run a native litellm.responses() call as a demo.")
    p.add_argument("--stream", action="store_true",
                   help="Stream the response incrementally instead of waiting for the full result.")
    p.add_argument("--verbose", action="store_true",
                   help="Turn on LiteLLM debug to see the raw HTTP request/path.")
    args = p.parse_args()

    if args.verbose:
        # _turn_on_debug is the documented debug entrypoint; the leading
        # underscore trips Pyright's private-import check, hence getattr.
        getattr(litellm, "_turn_on_debug")()

    bedrock_model_id: str = MODEL_ALIASES.get(args.model) or args.model
    model = register_gpt_5_6(bedrock_model_id)

    try:
        from importlib.metadata import version as _pkg_version
        litellm_version = _pkg_version("litellm")
    except Exception:  # noqa: BLE001
        litellm_version = "?"
    print(f"litellm      : {litellm_version}")
    print(f"model        : {model}")
    print(f"region       : {args.region}")
    bearer = "AWS_BEARER_TOKEN_BEDROCK" if os.environ.get("AWS_BEARER_TOKEN_BEDROCK") else "SigV4 (AWS credential chain)"
    print(f"auth         : {bearer}")
    print("-" * 60)

    stream_tag = " (streaming)" if args.stream else ""

    # --- Chat completions interface (what you asked for) --------------------
    print(f">>> litellm.completion() [chat interface -> auto-bridged to /openai/v1/responses]{stream_tag}")
    try:
        if args.stream:
            print("OK : ", end="")
            _stream_chat(model, args.prompt, args.max_tokens, args.region)
        else:
            # Non-streaming call -> ModelResponse (cast narrows the streaming union).
            resp = cast(ModelResponse, litellm.completion(
                model=model,
                messages=[{"role": "user", "content": args.prompt}],
                max_tokens=args.max_tokens,
                aws_region_name=args.region,
            ))
            print("OK :", resp.choices[0].message.content)  # type: ignore[union-attr]
    except Exception as e:  # noqa: BLE001 - surface the real Bedrock error to the user
        print(f"ERR: {type(e).__name__}: {e}")
        return 1

    # --- Native Responses interface (optional demo) -------------------------
    if args.native:
        print()
        print(f">>> litellm.responses() [native Responses API]{stream_tag}")
        try:
            if args.stream:
                print("OK : ", end="")
                _stream_responses(model, args.prompt, args.max_tokens, args.region)
            else:
                r = litellm.responses(
                    model=model,
                    input=args.prompt,
                    max_output_tokens=args.max_tokens,
                    aws_region_name=args.region,
                )
                print("OK :", getattr(r, "output_text", r))
        except Exception as e:  # noqa: BLE001
            print(f"ERR: {type(e).__name__}: {e}")
            return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
