#!/usr/bin/env python3
"""
Provision an AgentCore GATEWAY (AWS_IAM inbound) fronting a Lambda MCP target,
so GPT-5.6's connector_id can actually reach it end-to-end.

Why a Gateway (not the Runtime we deployed earlier): GPT-5.6 connector_id rejects
AgentCore *Runtime* ARNs ("unsupported connector_id") but accepts *Gateway* ARNs.

Stack built here (account resolved from your AWS credentials, us-east-1):
  1. IAM role  gpt56-gw-exec-role      (trusts bedrock-agentcore, can invoke the Lambda)
  2. Lambda    gpt56-gw-email-tools    (Gateway->Lambda contract, 3 email tools)
  3. Gateway   gpt56-email-gw          (protocol MCP, authorizer AWS_IAM)
  4. Target    email-tools (lambda)    (inline toolSchema for the 3 tools)

Gateway->Lambda contract (differs from raw MCP JSON-RPC!):
  - event      = the tool's input arguments (a plain dict)
  - tool name  = context.client_context.custom['bedrockAgentCoreToolName']
                 (may be prefixed "<targetName>___<tool>"; we split on '___')
  - return     = whatever the tool produces (dict/str); Gateway wraps it as MCP content

Idempotent-ish: reuses resources if they already exist. Prints the Gateway ARN.
"""
import io
import json
import time
import zipfile

import os

import boto3

REGION = os.environ.get("AWS_REGION", "us-east-1")
# Resolve the account from the caller's credentials; override with AWS_ACCOUNT_ID.
ACCOUNT = os.environ.get("AWS_ACCOUNT_ID") or boto3.client(
    "sts", region_name=REGION).get_caller_identity()["Account"]
ROLE_NAME = "gpt56-gw-exec-role"
LAMBDA_NAME = "gpt56-gw-email-tools"
GATEWAY_NAME = "gpt56-email-gw"
TARGET_NAME = "emailtools"

iam = boto3.client("iam", region_name=REGION)
lam = boto3.client("lambda", region_name=REGION)
acc = boto3.client("bedrock-agentcore-control", region_name=REGION)

# --------------------------------------------------------------------------
# Lambda source — Gateway->Lambda contract
# --------------------------------------------------------------------------
LAMBDA_SRC = '''
import json
from datetime import datetime, timezone, timedelta

# Small deterministic mock mailbox (self-contained; no imports beyond stdlib).
def _mailbox():
    now = datetime.now(timezone.utc)
    def iso(mins): return (now - timedelta(minutes=mins)).isoformat().replace("+00:00", "Z")
    return [
        {"id":"msg-1000","from":{"name":"Dana Cho","company":"NorthWind"},"subject":"Contract renewal — needs sign-off",
         "importance":"high","category":"customer","unread":True,"received_at":iso(3),
         "snippet":"Please approve the renewal by EOD.","suggested_actions":["Approve","Reply"]},
        {"id":"msg-1001","from":{"name":"Finance Bot","company":"Acme"},"subject":"Wire confirmation $48,200",
         "importance":"high","category":"finance","unread":True,"received_at":iso(9),
         "snippet":"Wire executed successfully.","suggested_actions":["View receipt"]},
        {"id":"msg-1002","from":{"name":"Sam Lee","company":"Initech"},"subject":"Lunch next week?",
         "importance":"low","category":"internal","unread":True,"received_at":iso(40),
         "snippet":"Are you free Tuesday?","suggested_actions":["Reply"]},
        {"id":"msg-1003","from":{"name":"AWS Billing","company":"AWS"},"subject":"Your July invoice is ready",
         "importance":"medium","category":"finance","unread":False,"received_at":iso(120),
         "snippet":"Total due: $1,204.55","suggested_actions":["View invoice"]},
    ]

def _rank(m): return {"high":0,"medium":1,"low":2}[m["importance"]]

def list_emails(args):
    msgs = _mailbox()
    if args.get("unread_only"): msgs = [m for m in msgs if m["unread"]]
    if args.get("importance"): msgs = [m for m in msgs if m["importance"] == args["importance"]]
    limit = max(1, min(50, int(args.get("limit", 10))))
    msgs = sorted(msgs, key=lambda m: m["received_at"], reverse=True)[:limit]
    return {"returned": len(msgs), "emails": msgs}

def get_email(args):
    mid = args.get("id")
    m = next((x for x in _mailbox() if x["id"] == mid), None)
    return m or {"error": "no email with id " + str(mid)}

def get_unread_summary(args):
    top = max(1, min(20, int(args.get("top", 5))))
    unread = [m for m in _mailbox() if m["unread"]]
    unread = sorted(unread, key=lambda m: (_rank(m), m["received_at"]))
    by_imp = {"high":0,"medium":0,"low":0}
    for m in unread: by_imp[m["importance"]] += 1
    return {"unread_total": len(unread), "by_importance": by_imp,
            "top_items": [{"id":m["id"],"from":m["from"]["name"],"subject":m["subject"],
                           "importance":m["importance"],"snippet":m["snippet"],
                           "suggested_actions":m["suggested_actions"]} for m in unread[:top]]}

TOOLS = {"list_emails": list_emails, "get_email": get_email, "get_unread_summary": get_unread_summary}

def lambda_handler(event, context):
    # Gateway passes the tool name via client_context.custom.bedrockAgentCoreToolName
    tool = None
    try:
        cc = context.client_context
        if cc and getattr(cc, "custom", None):
            tool = cc.custom.get("bedrockAgentCoreToolName")
    except Exception:
        pass
    if tool and "___" in tool:
        tool = tool.split("___", 1)[1]
    print("GW_TOOL=" + str(tool) + " EVENT=" + json.dumps(event, default=str))
    args = event if isinstance(event, dict) else {}
    fn = TOOLS.get(tool)
    if not fn:
        return {"error": "unknown tool: " + str(tool)}
    return fn(args)
'''

# Tool schema (inline) for the Gateway target. inputSchema is JSON-Schema-ish.
TOOL_SCHEMA = [
    {"name": "list_emails", "description": "List emails, newest first.",
     "inputSchema": {"type": "object", "properties": {
         "unread_only": {"type": "boolean", "description": "Only unread"},
         "importance": {"type": "string", "description": "high|medium|low"},
         "limit": {"type": "integer", "description": "max results 1-50"}}}},
    {"name": "get_email", "description": "Get one email by id.",
     "inputSchema": {"type": "object", "properties": {
         "id": {"type": "string", "description": "email id e.g. msg-1000"}},
         "required": ["id"]}},
    {"name": "get_unread_summary", "description": "Prioritized summary of unread emails.",
     "inputSchema": {"type": "object", "properties": {
         "top": {"type": "integer", "description": "top N items 1-20"}}}},
]


def ensure_role():
    trust = {"Version": "2012-10-17", "Statement": [{
        "Effect": "Allow",
        "Principal": {"Service": "bedrock-agentcore.amazonaws.com"},
        "Action": "sts:AssumeRole",
        "Condition": {"StringEquals": {"aws:SourceAccount": ACCOUNT}},
    }]}
    try:
        r = iam.create_role(RoleName=ROLE_NAME,
                            AssumeRolePolicyDocument=json.dumps(trust),
                            Description="AgentCore Gateway exec role for GPT-5.6 email tools")
        arn = r["Role"]["Arn"]
        print(f"  created role {ROLE_NAME}")
    except iam.exceptions.EntityAlreadyExistsException:
        arn = iam.get_role(RoleName=ROLE_NAME)["Role"]["Arn"]
        # keep trust policy current
        iam.update_assume_role_policy(RoleName=ROLE_NAME, PolicyDocument=json.dumps(trust))
        print(f"  reusing role {ROLE_NAME}")
    policy = {"Version": "2012-10-17", "Statement": [{
        "Effect": "Allow", "Action": ["lambda:InvokeFunction"],
        "Resource": f"arn:aws:lambda:{REGION}:{ACCOUNT}:function:{LAMBDA_NAME}",
    }]}
    iam.put_role_policy(RoleName=ROLE_NAME, PolicyName="invoke-target-lambda",
                        PolicyDocument=json.dumps(policy))
    return arn


def _find_lambda_exec_role():
    for r in iam.list_roles()["Roles"]:
        if r["RoleName"].startswith("AmazonBedrockLambdaExecutionRole-"):
            return r["Arn"]
    raise SystemExit("no lambda exec role found")


def ensure_lambda(exec_role):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("lambda_function.py", LAMBDA_SRC)
    code = buf.getvalue()
    try:
        r = lam.create_function(
            FunctionName=LAMBDA_NAME, Runtime="python3.12", Role=exec_role,
            Handler="lambda_function.lambda_handler", Code={"ZipFile": code},
            Timeout=30, Description="Gateway Lambda target: mock email tools")
        arn = r["FunctionArn"]
        print(f"  created lambda {LAMBDA_NAME}")
    except lam.exceptions.ResourceConflictException:
        lam.update_function_code(FunctionName=LAMBDA_NAME, ZipFile=code)
        arn = lam.get_function_configuration(FunctionName=LAMBDA_NAME)["FunctionArn"]
        print(f"  updated lambda {LAMBDA_NAME}")
    lam.get_waiter("function_active_v2").wait(FunctionName=LAMBDA_NAME)
    # allow the gateway (bedrock-agentcore) to invoke
    try:
        lam.add_permission(FunctionName=LAMBDA_NAME, StatementId="agentcore-gw-invoke",
                           Action="lambda:InvokeFunction",
                           Principal="bedrock-agentcore.amazonaws.com")
        print("  granted bedrock-agentcore invoke permission")
    except lam.exceptions.ResourceConflictException:
        print("  invoke permission already present")
    return arn


def ensure_gateway(role_arn):
    for g in acc.list_gateways().get("items", []):
        if g["name"] == GATEWAY_NAME:
            print(f"  reusing gateway {GATEWAY_NAME}")
            return acc.get_gateway(gatewayIdentifier=g["gatewayId"])
    r = acc.create_gateway(
        name=GATEWAY_NAME, roleArn=role_arn, protocolType="MCP",
        authorizerType="AWS_IAM", description="GPT-5.6 email tools gateway")
    print(f"  created gateway {GATEWAY_NAME}")
    return r


def ensure_target(gw_id, lambda_arn):
    for t in acc.list_gateway_targets(gatewayIdentifier=gw_id).get("items", []):
        if t["name"] == TARGET_NAME:
            print(f"  reusing target {TARGET_NAME}")
            return t
    tc = {"mcp": {"lambda": {
        "lambdaArn": lambda_arn,
        "toolSchema": {"inlinePayload": TOOL_SCHEMA},
    }}}
    r = acc.create_gateway_target(
        gatewayIdentifier=gw_id, name=TARGET_NAME,
        description="mock email tools lambda", targetConfiguration=tc,
        credentialProviderConfigurations=[{"credentialProviderType": "GATEWAY_IAM_ROLE"}])
    print(f"  created target {TARGET_NAME}")
    return r


def main():
    print(">>> IAM role"); role_arn = ensure_role()
    time.sleep(8)  # let the new role/trust propagate before AgentCore assumes it
    print(">>> Lambda"); lambda_arn = ensure_lambda(_find_lambda_exec_role())
    print(">>> Gateway"); gw = ensure_gateway(role_arn)
    gw_id = gw["gatewayId"]
    gw_arn = gw.get("gatewayArn")
    gw_url = gw.get("gatewayUrl")
    # wait until gateway READY
    for _ in range(30):
        st = acc.get_gateway(gatewayIdentifier=gw_id)
        if st.get("status") in ("READY", "ACTIVE"):
            gw_arn = st.get("gatewayArn"); gw_url = st.get("gatewayUrl"); break
        time.sleep(5)
    print(">>> Target"); ensure_target(gw_id, lambda_arn)
    print("\n" + "=" * 60)
    print("gatewayId :", gw_id)
    print("gatewayArn:", gw_arn)
    print("gatewayUrl:", gw_url)
    print("status    :", acc.get_gateway(gatewayIdentifier=gw_id).get("status"))


if __name__ == "__main__":
    main()
