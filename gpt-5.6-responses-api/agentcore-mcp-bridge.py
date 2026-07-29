#!/usr/bin/env python3
"""
AgentCore MCP Bridge - stdio to streamable-http with SigV4 signing.
Bridges Claude Code (stdio MCP) to AgentCore Gateway (streamable-http + SigV4).

Requirements: boto3 (pip install boto3)
"""

import json
import sys
import os

import boto3
from botocore.auth import SigV4Auth
from botocore.awsrequest import AWSRequest

# Configuration. Point AGENTCORE_GATEWAY_ID at your own AgentCore Gateway, e.g.
# a web-search gateway id like "my-web-search-gw-xxxxxxxxxx".
GATEWAY_ID = os.environ.get("AGENTCORE_GATEWAY_ID")
if not GATEWAY_ID:
    sys.exit("Set AGENTCORE_GATEWAY_ID to your AgentCore Gateway id "
             "(e.g. export AGENTCORE_GATEWAY_ID=my-web-search-gw-xxxxxxxxxx).")
REGION = os.environ.get("AWS_REGION", "us-east-1")
SERVICE = "bedrock-agentcore"
ENDPOINT = f"https://{GATEWAY_ID}.gateway.{SERVICE}.{REGION}.amazonaws.com/mcp"


def send_to_gateway(payload_bytes):
    """Send a signed request to the AgentCore Gateway and return the response."""
    import urllib.request
    import urllib.error

    session = boto3.Session()
    credentials = session.get_credentials().get_frozen_credentials()

    # Create and sign the request
    request = AWSRequest(method="POST", url=ENDPOINT, data=payload_bytes,
                         headers={"Content-Type": "application/json",
                                  "Accept": "application/json, text/event-stream"})
    SigV4Auth(credentials, SERVICE, REGION).add_auth(request)

    req = urllib.request.Request(
        ENDPOINT, data=payload_bytes, method="POST",
        headers=dict(request.headers)
    )

    try:
        with urllib.request.urlopen(req) as resp:
            return resp.read()
    except urllib.error.HTTPError as e:
        error_body = e.read().decode()
        err = {"jsonrpc": "2.0", "id": None,
               "error": {"code": -32000, "message": f"Gateway error {e.code}: {error_body}"}}
        try:
            err["id"] = json.loads(payload_bytes).get("id")
        except Exception:
            pass
        return json.dumps(err).encode()


def main():
    """Read JSON-RPC from stdin, forward to gateway, write response to stdout."""
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue

        try:
            response_text = send_to_gateway(line.encode()).decode().strip()

            for resp_line in response_text.split("\n"):
                resp_line = resp_line.strip()
                if not resp_line or resp_line.startswith("event:"):
                    continue
                if resp_line.startswith("data:"):
                    resp_line = resp_line[5:].strip()
                if not resp_line:
                    continue
                try:
                    json.loads(resp_line)  # validate JSON
                    sys.stdout.write(resp_line + "\n")
                    sys.stdout.flush()
                except json.JSONDecodeError:
                    continue

        except Exception as e:
            try:
                req_id = json.loads(line).get("id")
            except Exception:
                req_id = None
            err = json.dumps({"jsonrpc": "2.0", "id": req_id,
                              "error": {"code": -32603, "message": str(e)}})
            sys.stdout.write(err + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
