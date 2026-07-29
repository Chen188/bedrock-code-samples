#!/usr/bin/env python3
"""
End-to-end verification for AgentCore Runtime as a Remote MCP endpoint, two ways:

  A) DIRECT: SigV4-signed MCP JSON-RPC to the AgentCore Runtime /invocations URL
     (service name "bedrock-agentcore"). Proves the runtime + IAM inbound works
     standalone, no OAuth/JWT.

  B) GPT-5.6 connector_id: pass the runtime ARN as tools[].connector_id (type
     "mcp") to the bedrock-mantle Responses API and observe the MCP lifecycle
     (mcp_list_tools + mcp_call). This is the real end-to-end loop that MCP2/MCP3
     only type-validated before.

Set the connector ARN under test via the AGENTCORE_ARN env var, e.g.:
  export AGENTCORE_ARN=arn:aws:bedrock-agentcore:us-east-1:<ACCOUNT_ID>:gateway/<id>
(Provision one with provision_gateway.py.) Note: connector_id accepts a Gateway
ARN or a Lambda ARN, but NOT an AgentCore *Runtime* ARN (unsupported connector_id).
"""
from __future__ import annotations

import json
import os
import sys
import urllib.parse

import requests
from botocore.auth import SigV4Auth
from botocore.awsrequest import AWSRequest
from botocore.session import Session

REGION = os.environ.get("AWS_REGION", "us-east-1")
# The MCP connector ARN to test: a Gateway ARN or a Lambda ARN (NOT a Runtime ARN).
RUNTIME_ARN = os.environ.get("AGENTCORE_ARN", "")
if not RUNTIME_ARN:
    raise SystemExit(
        "Set AGENTCORE_ARN to a Gateway or Lambda ARN "
        "(e.g. arn:aws:bedrock-agentcore:us-east-1:<ACCOUNT_ID>:gateway/<id>).")
MODEL = os.environ.get("GPT56_MODEL", "openai.gpt-5.6-sol")

_creds = None


def creds():
    global _creds
    if _creds is None:
        c = Session().get_credentials()
        if c is None:
            raise SystemExit("No AWS credentials (SigV4 chain).")
        _creds = c.get_frozen_credentials()
    return _creds


def signed(method, url, service, body=None, extra_headers=None, timeout=120, stream=False):
    data = json.dumps(body) if body is not None else None
    headers = {"Content-Type": "application/json"}
    if extra_headers:
        headers.update(extra_headers)
    req = AWSRequest(method=method, url=url, data=data, headers=headers)
    SigV4Auth(creds(), service, REGION).add_auth(req)
    prepared = dict(req.prepare().headers)
    return requests.request(method, url, headers=prepared, data=data,
                            timeout=timeout, stream=stream)


# --------------------------------------------------------------------------
# A) DIRECT SigV4 MCP call to the AgentCore Runtime
# --------------------------------------------------------------------------
def agentcore_url():
    enc = urllib.parse.quote(RUNTIME_ARN, safe="")
    return f"https://bedrock-agentcore.{REGION}.amazonaws.com/runtimes/{enc}/invocations?qualifier=DEFAULT"


def _parse_mcp_response(r):
    """AgentCore MCP replies may be application/json or SSE (text/event-stream)."""
    ct = r.headers.get("content-type", "")
    txt = r.text
    if "event-stream" in ct:
        for line in txt.splitlines():
            if line.startswith("data:"):
                try:
                    return json.loads(line[5:].strip())
                except json.JSONDecodeError:
                    continue
        return None
    try:
        return json.loads(txt)
    except json.JSONDecodeError:
        return None


def direct_mcp(method, params, req_id):
    body = {"jsonrpc": "2.0", "id": req_id, "method": method, "params": params}
    # MCP over streamable-http wants this Accept; AgentCore requires a session header too.
    hdrs = {
        "Accept": "application/json, text/event-stream",
        "X-Amzn-Bedrock-AgentCore-Runtime-Session-Id": "verify-sess-0001-0001-0001-000000000001",
    }
    r = signed("POST", agentcore_url(), "bedrock-agentcore", body=body,
               extra_headers=hdrs, timeout=90)
    return r


def test_direct():
    print("=" * 72)
    print("A) DIRECT SigV4 MCP -> AgentCore Runtime")
    print("   URL:", agentcore_url()[:100] + "...")
    ok = True

    r = direct_mcp("initialize", {
        "protocolVersion": "2025-06-18",
        "capabilities": {},
        "clientInfo": {"name": "verify", "version": "1.0"},
    }, 1)
    print(f"\n  initialize     -> HTTP {r.status_code} ct={r.headers.get('content-type','')[:40]}")
    j = _parse_mcp_response(r)
    if r.status_code != 200:
        print("    body:", r.text[:400])
        ok = False
    else:
        srv = (j or {}).get("result", {}).get("serverInfo", {})
        print("    serverInfo:", srv or "(none)")

    r = direct_mcp("tools/list", {}, 2)
    print(f"\n  tools/list     -> HTTP {r.status_code}")
    j = _parse_mcp_response(r)
    tools = (j or {}).get("result", {}).get("tools", []) if j else []
    names = [t.get("name") for t in tools]
    print("    tools:", names or "(none)")
    if not names:
        print("    body:", r.text[:400])
        ok = False

    r = direct_mcp("tools/call",
                   {"name": "get_unread_summary", "arguments": {"top": 3}}, 3)
    print(f"\n  tools/call     -> HTTP {r.status_code}")
    j = _parse_mcp_response(r)
    content = (j or {}).get("result", {}).get("content", []) if j else []
    text = content[0].get("text", "") if content else ""
    if text:
        try:
            summ = json.loads(text)
            print("    unread_total:", summ.get("unread_total"),
                  "top_items:", len(summ.get("top_items", [])))
        except json.JSONDecodeError:
            print("    text:", text[:200])
    else:
        print("    body:", r.text[:400])
        ok = False

    print("\n  RESULT A:", "PASS" if ok else "FAIL")
    return ok


# --------------------------------------------------------------------------
# B) GPT-5.6 connector_id -> AgentCore Runtime ARN
# --------------------------------------------------------------------------
def mantle_url():
    return f"https://bedrock-mantle.{REGION}.api.aws/openai/v1/responses"


def test_gpt56_connector():
    print("\n" + "=" * 72)
    print("B) GPT-5.6 connector_id -> AgentCore Runtime ARN")
    tools = [{
        "type": "mcp",
        "server_label": "email_mcp",
        "connector_id": RUNTIME_ARN,
        "server_description": "Mock email MCP on AgentCore Runtime",
        "require_approval": "never",
    }]
    body = {
        "model": MODEL,
        "input": "Call the get_unread_summary tool (top=3) and tell me how many "
                 "unread emails there are, in one sentence.",
        "tools": tools,
        "max_output_tokens": 800,
        "reasoning": {"effort": "low"},
    }
    r = signed("POST", mantle_url(), "bedrock", body=body, timeout=180)
    print(f"  create -> HTTP {r.status_code}")
    if r.status_code != 200:
        print("  body:", r.text[:600])
        print("\n  RESULT B: FAIL (request rejected)")
        return False

    j = r.json()
    items = j.get("output", []) or []
    types = [it.get("type") for it in items]
    print("  output item types:", types)

    listed = [it for it in items if it.get("type") == "mcp_list_tools"]
    calls = [it for it in items if it.get("type") == "mcp_call"]
    tool_names = []
    for it in listed:
        tool_names += [t.get("name") for t in (it.get("tools") or [])]
    print("  mcp_list_tools:", tool_names or "(none)")
    for c in calls:
        print(f"  mcp_call: name={c.get('name')} error={c.get('error')}")

    # final text
    final = ""
    for it in items:
        if it.get("type") == "message":
            for c in it.get("content", []):
                if c.get("type") in ("output_text", "text"):
                    final += c.get("text", "")
    print("  FINAL:", (final or "(empty)")[:200])

    call_ok = any(not c.get("error") for c in calls)
    ok = bool(listed) and bool(calls) and call_ok
    print("\n  RESULT B:", "PASS — full MCP lifecycle via GPT-5.6 connector_id" if ok
          else "PARTIAL/FAIL — see above")
    # save raw
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "raw_repro", "AGENTCORE_gpt56_connector.json"), "w") as f:
        json.dump(j, f, indent=2)
    return ok


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    print("runtime ARN:", RUNTIME_ARN)
    print("region     :", REGION)
    ra = rb = None
    if which in ("all", "a", "direct"):
        ra = test_direct()
    if which in ("all", "b", "connector"):
        rb = test_gpt56_connector()
    print("\n" + "=" * 72)
    print(f"SUMMARY: direct={ra} connector={rb}")
