"""Test $ref/$defs support for structured output on Amazon Bedrock."""
import json, boto3

client = boto3.client("bedrock-runtime", region_name="us-east-1")

# Schema with internal $ref/$defs
INTERNAL_REF_SCHEMA = {
    "type": "object",
    "properties": {
        "shipping_address": {"$ref": "#/$defs/address"},
        "billing_address": {"$ref": "#/$defs/address"}
    },
    "$defs": {
        "address": {
            "type": "object",
            "properties": {
                "street": {"type": "string"},
                "city": {"type": "string"},
                "zip": {"type": "string"}
            },
            "required": ["street", "city", "zip"],
            "additionalProperties": False
        }
    },
    "required": ["shipping_address", "billing_address"],
    "additionalProperties": False
}

# Schema with recursive $ref (references self)
RECURSIVE_REF_SCHEMA = {
    "type": "object",
    "properties": {
        "name": {"type": "string"},
        "children": {
            "type": "array",
            "items": {"$ref": "#"}
        }
    },
    "required": ["name", "children"],
    "additionalProperties": False
}

# Schema with nested $defs cross-referencing
NESTED_DEFS_SCHEMA = {
    "type": "object",
    "properties": {
        "order": {"$ref": "#/$defs/order"}
    },
    "$defs": {
        "address": {
            "type": "object",
            "properties": {
                "street": {"type": "string"},
                "city": {"type": "string"}
            },
            "required": ["street", "city"],
            "additionalProperties": False
        },
        "order": {
            "type": "object",
            "properties": {
                "id": {"type": "string"},
                "destination": {"$ref": "#/$defs/address"}
            },
            "required": ["id", "destination"],
            "additionalProperties": False
        }
    },
    "required": ["order"],
    "additionalProperties": False
}

# Baseline: no $ref at all (control test)
FLAT_SCHEMA = {
    "type": "object",
    "properties": {
        "name": {"type": "string"},
        "city": {"type": "string"}
    },
    "required": ["name", "city"],
    "additionalProperties": False
}

PROMPT = "Generate sample data for a customer with shipping address in Seattle and billing address in New York. Use realistic fake data."
PROMPT_RECURSIVE = "Generate an org chart: CEO with 2 VPs, each VP has 2 directors. Use realistic names."
PROMPT_NESTED = "Generate a sample order shipped to San Francisco. Use realistic fake data."
PROMPT_FLAT = "Give me a person name and city."

SEPARATOR = "=" * 60

def test_claude_invokemodel(schema, prompt, label):
    """Test Claude via InvokeModel API (Anthropic native format)."""
    print(f"\n{SEPARATOR}")
    print(f"Claude InvokeModel - {label}")
    print(SEPARATOR)
    try:
        body = {
            "anthropic_version": "bedrock-2023-05-31",
            "max_tokens": 1024,
            "messages": [{"role": "user", "content": [{"type": "text", "text": prompt}]}],
            "output_config": {
                "format": {
                    "type": "json_schema",
                    "schema": schema
                }
            }
        }
        resp = client.invoke_model(
            modelId="us.anthropic.claude-opus-4-6-v1",
            body=json.dumps(body)
        )
        result = json.loads(resp["body"].read())
        text = result["content"][0]["text"]
        parsed = json.loads(text)
        print(f"  SUCCESS")
        print(f"  {json.dumps(parsed, indent=2, ensure_ascii=False)}")
        return "SUCCESS"
    except Exception as e:
        err = str(e)
        print(f"  FAILED: {err[:200]}")
        return f"FAILED: {err[:120]}"

def test_claude_converse(schema, prompt, label):
    """Test Claude via Converse API."""
    print(f"\n{SEPARATOR}")
    print(f"Claude Converse - {label}")
    print(SEPARATOR)
    try:
        resp = client.converse(
            modelId="us.anthropic.claude-opus-4-6-v1",
            messages=[{"role": "user", "content": [{"text": prompt}]}],
            inferenceConfig={"maxTokens": 1024},
            outputConfig={
                "textFormat": {
                    "type": "json_schema",
                    "structure": {
                        "jsonSchema": {
                            "name": "test_ref",
                            "schema": json.dumps(schema)
                        }
                    }
                }
            }
        )
        text = resp["output"]["message"]["content"][0]["text"]
        parsed = json.loads(text)
        print(f"  SUCCESS")
        print(f"  {json.dumps(parsed, indent=2, ensure_ascii=False)}")
        return "SUCCESS"
    except Exception as e:
        err = str(e)
        print(f"  FAILED: {err[:200]}")
        return f"FAILED: {err[:120]}"

def test_opensource_invokemodel(model_id, model_name, schema, prompt, label):
    """Test open source model via InvokeModel API."""
    print(f"\n{SEPARATOR}")
    print(f"{model_name} InvokeModel - {label}")
    print(SEPARATOR)
    try:
        body = {
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 1024,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "test_ref",
                    "schema": schema
                }
            }
        }
        resp = client.invoke_model(modelId=model_id, body=json.dumps(body))
        result = json.loads(resp["body"].read())
        text = result["choices"][0]["message"]["content"]
        parsed = json.loads(text)
        print(f"  SUCCESS")
        print(f"  {json.dumps(parsed, indent=2, ensure_ascii=False)}")
        return "SUCCESS"
    except Exception as e:
        err = str(e)
        print(f"  FAILED: {err[:200]}")
        return f"FAILED: {err[:120]}"

OS_MODELS = [
    ("mistral.mistral-large-3-675b-instruct", "Mistral Large 3"),
    ("deepseek.v3.2", "DeepSeek V3.2"),
]

results = {}

# ---- TEST 0: Baseline flat schema (no $ref) ----
print(f"\n\n{'#'*60}")
print("TEST 0: BASELINE - Flat schema (no $ref)")
print(f"{'#'*60}")
results["Flat - Claude InvokeModel"] = test_claude_invokemodel(FLAT_SCHEMA, PROMPT_FLAT, "Flat (baseline)")
results["Flat - Claude Converse"] = test_claude_converse(FLAT_SCHEMA, PROMPT_FLAT, "Flat (baseline)")
for mid, mname in OS_MODELS:
    results[f"Flat - {mname}"] = test_opensource_invokemodel(mid, mname, FLAT_SCHEMA, PROMPT_FLAT, "Flat (baseline)")

# ---- TEST 1: Internal $ref/$defs ----
print(f"\n\n{'#'*60}")
print("TEST 1: Internal $ref/$defs")
print(f"{'#'*60}")
results["InternalRef - Claude InvokeModel"] = test_claude_invokemodel(INTERNAL_REF_SCHEMA, PROMPT, "Internal $ref/$defs")
results["InternalRef - Claude Converse"] = test_claude_converse(INTERNAL_REF_SCHEMA, PROMPT, "Internal $ref/$defs")
for mid, mname in OS_MODELS:
    results[f"InternalRef - {mname}"] = test_opensource_invokemodel(mid, mname, INTERNAL_REF_SCHEMA, PROMPT, "Internal $ref/$defs")

# ---- TEST 2: Recursive $ref ----
print(f"\n\n{'#'*60}")
print("TEST 2: Recursive $ref")
print(f"{'#'*60}")
results["Recursive - Claude InvokeModel"] = test_claude_invokemodel(RECURSIVE_REF_SCHEMA, PROMPT_RECURSIVE, "Recursive $ref")
results["Recursive - Claude Converse"] = test_claude_converse(RECURSIVE_REF_SCHEMA, PROMPT_RECURSIVE, "Recursive $ref")
for mid, mname in OS_MODELS:
    results[f"Recursive - {mname}"] = test_opensource_invokemodel(mid, mname, RECURSIVE_REF_SCHEMA, PROMPT_RECURSIVE, "Recursive $ref")

# ---- TEST 3: Nested $defs cross-ref ----
print(f"\n\n{'#'*60}")
print("TEST 3: Nested $defs cross-referencing")
print(f"{'#'*60}")
results["NestedDefs - Claude InvokeModel"] = test_claude_invokemodel(NESTED_DEFS_SCHEMA, PROMPT_NESTED, "Nested $defs cross-ref")
results["NestedDefs - Claude Converse"] = test_claude_converse(NESTED_DEFS_SCHEMA, PROMPT_NESTED, "Nested $defs cross-ref")
for mid, mname in OS_MODELS:
    results[f"NestedDefs - {mname}"] = test_opensource_invokemodel(mid, mname, NESTED_DEFS_SCHEMA, PROMPT_NESTED, "Nested $defs cross-ref")

# ---- Summary ----
print(f"\n\n{'#'*60}")
print("SUMMARY")
print(f"{'#'*60}")
for k, v in results.items():
    status = "PASS" if v == "SUCCESS" else "FAIL"
    print(f"  [{status}] {k}")
