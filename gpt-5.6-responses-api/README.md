# GPT-5.6 on Amazon Bedrock — Responses API compatibility probes

Reproducible probes for the OpenAI **Responses API** surface of `openai.gpt-5.6-*`
on Amazon Bedrock (`bedrock-mantle`), plus focused studies of **prompt caching**
and **Remote MCP** (AgentCore Gateway / Lambda connectors).

All scripts talk to Bedrock with **raw HTTP + AWS SigV4** (signing service name
`bedrock`) — no `litellm`, no high-level SDK — so they exercise the exact wire
surface and don't silently drop or rewrite parameters.

> Core methodology: **HTTP 200 ≠ functional.** Every claim is checked with a
> decisive test (OCR for images, date-anchoring for web_search, positional
> isolation for cache breakpoints, etc.), not just a non-error status.

## Endpoint & auth

- Endpoint: `https://bedrock-mantle.<region>.api.aws/openai/v1` (note the `openai/` prefix)
- Auth: standard AWS credential chain (SigV4). A profile / env creds / IAM role all work.
- Region: defaults to `us-east-1`; override with `AWS_REGION`.

## Prerequisites

```bash
pip install boto3 requests
export AWS_REGION=us-east-1
# credentials via your usual AWS chain (AWS_PROFILE=..., env vars, or an IAM role)
```

No account IDs or ARNs are hard-coded. Where an account is needed, scripts read
it from your caller identity or from an env var (`AWS_ACCOUNT_ID`, `REPRO_ACCOUNT`,
`AGENTCORE_ARN`); placeholders in comments use the AWS-doc convention `123456789012`.

## Scripts

### Responses API compatibility
| File | What it probes |
|---|---|
| `repro_responses_api.py` | Main harness: API methods, ~31 create params, tool types, input-item variants, structured output, multimodal, MCP connector validation. Dumps raw responses for audit. `--list` to see probe ids, `--only C1,C6` to select. |
| `repro_gap.py` | Gap probes filling coverage holes left by the main harness. |
| `repro_multiagent.py` | Confirms the server-side multi-agent tree is unsupported (rejected at the schema layer). Reuses the signing plumbing from `repro_responses_api.py`. |
| `bedrock_5_6_capabilities.py` | Broad capability sweep (uses `litellm`): tools, multimodal, and **S3 input** — `input_image.image_url` / `file_url` accept `s3://` (http(s) rejected). S3 checks run only when `GPT56_S3_BUCKET` is set. Depends on `bedrock_5_6.py`. |
| `bedrock_5_6.py` | Shared helper: registers the GPT-5.6 model ids with `litellm` and points it at the Bedrock Responses endpoint. Imported by `bedrock_5_6_capabilities.py`. |
| `probe_s3_input_perms.py` | Decisive A/B (self-contained SigV4): reads an `s3://` image with **no bucket policy** vs a bucket policy trusting `bedrock.amazonaws.com`, using OCR to confirm the image was truly read. Shows S3 input is **caller-credential pass-through** — no Bedrock bucket policy needed. Creates & cleans up a temp bucket in your account. |

### Prompt caching
| File | What it probes |
|---|---|
| `repro_cache_ttl.py` | 40-minute TTL survival matrix (write-once / read-once lanes) — shows the default ~30 min sliding window and that TTL knobs are no-ops on Bedrock. |
| `bedrock_5_6_cache_points.py` | Positional isolation: which explicit cache breakpoints actually take effect (4-breakpoint cap, keep-newest / drop-oldest). |
| `bedrock_5_6_cache_coverage.py` | Incremental warm across many prefixes — only 4 stay readable. |
| `bedrock_5_6_cache_nobreakpoint.py` | Explicit vs implicit modes; whether a request caches without a breakpoint; role of `prompt_cache_key`. |
| `bedrock_5_6_cache_order.py` | Prefix match order (`tools` → `instructions` → `input`) and strict longest-prefix behavior. |
| `bedrock_5_6_cache_retention.py` | Whether `prompt_cache_retention` values are accepted-and-ignored. |
| `probe_cache_increment.py` | Shows the ≥1024-token gate applies only to the **first** breakpoint; later breakpoints register with sub-1024 increments. |
| `probe_cache_min_increment.py` | Binary-searches the minimum increment a later breakpoint needs (~one ~128-token cache chunk, not 1 token). |

### Remote MCP (AgentCore Gateway / Lambda)
| File | What it does |
|---|---|
| `provision_gateway.py` | Provisions an AgentCore **Gateway** (`authorizerType: AWS_IAM`) fronting a Lambda MCP target, with the IAM role + Lambda resource policy the connector needs. Prints the Gateway ARN. Account resolved from your credentials. |
| `verify_agentcore_mcp.py` | Verifies an MCP connector two ways: (A) direct SigV4 MCP call, and (B) GPT-5.6 `connector_id` → the ARN, asserting the full `mcp_list_tools` + `mcp_call` lifecycle. Set `AGENTCORE_ARN` to the Gateway/Lambda ARN under test. |
| `agentcore-mcp-bridge.py` | Generic stdio↔streamable-http MCP bridge with SigV4 signing — lets a stdio MCP client (e.g. Claude Code) call any AgentCore Gateway, such as a web-search gateway. Set `AGENTCORE_GATEWAY_ID` to your gateway id. |

## Remote MCP: key facts

- `connector_id` takes an **ARN**, not a `server_url`.
- Accepted: **AgentCore Gateway ARN** and **Lambda ARN**. **Rejected:** AgentCore
  **Runtime** ARN (`unsupported connector_id`) — Runtime is what consumers like
  Amazon Quick use over JWT, not a GPT-5.6 connector.
- Gateway inbound uses `AWS_IAM` (Bedrock reaches it via SigV4 — no OAuth/IdP needed).
- Authorization service principal is **`bedrock-agentcore.amazonaws.com`** (the
  Gateway execution role's trust + the Lambda resource policy), not `bedrock.amazonaws.com`.

## S3 input: key facts

- `input_image.image_url` / `input_file.file_url` accept **`s3://`** URIs (and `data:`);
  `http(s)` is rejected. The object needs a correct `Content-Type` (e.g. `image/png`)
  or Bedrock returns HTTP 400.
- **Permission model is caller-credential pass-through.** Verified decisively
  (`probe_s3_input_perms.py`, same account, OCR-confirmed): the object is read even
  with **no bucket policy** trusting Bedrock. So the identity making the Responses API
  call just needs **`s3:GetObject`** on the object — **no Bedrock bucket policy required**.
  (Contrast with Remote MCP, which is a service-side call needing `bedrock-agentcore` trust.)
- Not tested: cross-account S3 reads, and `kms:Decrypt` for SSE-KMS objects.

## Example

```bash
# List all Responses-API probe ids, then run a couple:
python repro_responses_api.py --list
python repro_responses_api.py --only C1,C34

# Prompt-cache breakpoint threshold study:
python probe_cache_increment.py --model sol

# Remote MCP end-to-end:
python provision_gateway.py                 # prints a Gateway ARN
export AGENTCORE_ARN=arn:aws:bedrock-agentcore:us-east-1:<ACCOUNT_ID>:gateway/<id>
python verify_agentcore_mcp.py              # runs both direct + connector_id checks
```

Findings are point-in-time observations against `us-east-1` (2026-07); other
models/regions may differ, and the platform iterates.
