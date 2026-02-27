"""
Structured Output: Strict Tool Use with Open-Source Models (Amazon Bedrock)
Tests strict: true on tool definitions across open-source models via Converse API and InvokeModel API.
"""
import boto3
import json

client = boto3.client('bedrock-runtime', region_name='us-east-1')

SEPARATOR = "=" * 60

# Common tool definition for Converse API
CONVERSE_TOOLS = {
    'tools': [{
        'toolSpec': {
            'name': 'get_weather',
            'description': 'Get the current weather for a given city',
            'strict': True,
            'inputSchema': {
                'json': {
                    'type': 'object',
                    'properties': {
                        'city': {'type': 'string', 'description': 'City name'},
                        'country_code': {'type': 'string', 'description': 'ISO 3166-1 alpha-2 country code'},
                        'units': {
                            'type': 'string',
                            'enum': ['celsius', 'fahrenheit']
                        }
                    },
                    'required': ['city', 'country_code', 'units'],
                    'additionalProperties': False
                }
            }
        }
    }]
}

# Same tool but without strict
CONVERSE_TOOLS_NO_STRICT = {
    'tools': [{
        'toolSpec': {
            'name': 'get_weather',
            'description': 'Get the current weather for a given city',
            'inputSchema': {
                'json': {
                    'type': 'object',
                    'properties': {
                        'city': {'type': 'string', 'description': 'City name'},
                        'country_code': {'type': 'string', 'description': 'ISO 3166-1 alpha-2 country code'},
                        'units': {
                            'type': 'string',
                            'enum': ['celsius', 'fahrenheit']
                        }
                    },
                    'required': ['city', 'country_code', 'units'],
                    'additionalProperties': False
                }
            }
        }
    }]
}

PROMPT = "What's the weather like in Tokyo, Japan? Use celsius."

# Models to test via Converse API
CONVERSE_MODELS = [
    ("minimax.minimax-m2.1", "MiniMax M2.1"),
    ("moonshotai.kimi-k2.5", "Kimi K2.5"),
    ("zai.glm-4.7", "GLM 4.7"),
]

# ============================================================
# TEST 1: Converse API — strict: true
# ============================================================
print(f"\n{'#'*60}")
print("TEST 1: Converse API — strict: true")
print(f"{'#'*60}")

for model_id, model_name in CONVERSE_MODELS:
    print(f"\n{SEPARATOR}")
    print(f"{model_name} — Converse strict: true")
    print(SEPARATOR)
    try:
        resp = client.converse(
            modelId=model_id,
            messages=[{'role': 'user', 'content': [{'text': PROMPT}]}],
            inferenceConfig={'maxTokens': 1024},
            toolConfig=CONVERSE_TOOLS
        )
        for block in resp['output']['message']['content']:
            if 'toolUse' in block:
                print(f"  Tool: {block['toolUse']['name']}")
                print(f"  Input: {json.dumps(block['toolUse']['input'], indent=2)}")
                # Validate all required fields are present
                inp = block['toolUse']['input']
                missing = [f for f in ['city', 'country_code', 'units'] if f not in inp]
                extra = [f for f in inp if f not in ['city', 'country_code', 'units']]
                if missing:
                    print(f"  WARNING: Missing required fields: {missing}")
                if extra:
                    print(f"  WARNING: Extra fields (additionalProperties): {extra}")
                if not missing and not extra:
                    print(f"  VALIDATION: All required fields present, no extra fields")
            elif 'text' in block:
                print(f"  Text (no tool call): {block['text'][:150]}...")
    except Exception as e:
        print(f"  FAILED: {str(e)[:200]}")

# ============================================================
# TEST 2: Converse API — strict: false (comparison)
# ============================================================
print(f"\n\n{'#'*60}")
print("TEST 2: Converse API — without strict (comparison)")
print(f"{'#'*60}")

for model_id, model_name in CONVERSE_MODELS:
    print(f"\n{SEPARATOR}")
    print(f"{model_name} — Converse without strict")
    print(SEPARATOR)
    try:
        resp = client.converse(
            modelId=model_id,
            messages=[{'role': 'user', 'content': [{'text': PROMPT}]}],
            inferenceConfig={'maxTokens': 1024},
            toolConfig=CONVERSE_TOOLS_NO_STRICT
        )
        for block in resp['output']['message']['content']:
            if 'toolUse' in block:
                print(f"  Tool: {block['toolUse']['name']}")
                print(f"  Input: {json.dumps(block['toolUse']['input'], indent=2)}")
            elif 'text' in block:
                print(f"  Text (no tool call): {block['text'][:150]}...")
    except Exception as e:
        print(f"  FAILED: {str(e)[:200]}")

# ============================================================
# TEST 3: Converse API — Multi-tool strict with open-source
# ============================================================
print(f"\n\n{'#'*60}")
print("TEST 3: Converse API — Multi-tool strict")
print(f"{'#'*60}")

MULTI_TOOL_CONFIG = {
    'tools': [
        {
            'toolSpec': {
                'name': 'search_product',
                'description': 'Search for a product in the catalog',
                'strict': True,
                'inputSchema': {
                    'json': {
                        'type': 'object',
                        'properties': {
                            'query': {'type': 'string', 'description': 'Search query'},
                            'category': {
                                'type': 'string',
                                'enum': ['electronics', 'clothing', 'books', 'food']
                            },
                            'max_price': {'type': 'number', 'description': 'Maximum price in USD'},
                            'in_stock_only': {'type': 'boolean'}
                        },
                        'required': ['query', 'category', 'max_price', 'in_stock_only'],
                        'additionalProperties': False
                    }
                }
            }
        },
        {
            'toolSpec': {
                'name': 'add_to_cart',
                'description': 'Add a product to the shopping cart',
                'strict': True,
                'inputSchema': {
                    'json': {
                        'type': 'object',
                        'properties': {
                            'product_id': {'type': 'string'},
                            'quantity': {'type': 'integer', 'enum': [1, 2, 3, 4, 5]}
                        },
                        'required': ['product_id', 'quantity'],
                        'additionalProperties': False
                    }
                }
            }
        }
    ]
}

MULTI_PROMPT = "I'm looking for a laptop under $1500 in the electronics category. Only show items in stock."

for model_id, model_name in CONVERSE_MODELS:
    print(f"\n{SEPARATOR}")
    print(f"{model_name} — Multi-tool strict")
    print(SEPARATOR)
    try:
        resp = client.converse(
            modelId=model_id,
            messages=[{'role': 'user', 'content': [{'text': MULTI_PROMPT}]}],
            inferenceConfig={'maxTokens': 1024},
            toolConfig=MULTI_TOOL_CONFIG
        )
        for block in resp['output']['message']['content']:
            if 'toolUse' in block:
                print(f"  Tool: {block['toolUse']['name']}")
                inp = block['toolUse']['input']
                print(f"  Input: {json.dumps(inp, indent=2, ensure_ascii=False)}")
                # Type validation
                if block['toolUse']['name'] == 'search_product':
                    checks = []
                    if isinstance(inp.get('query'), str): checks.append('query:str OK')
                    if isinstance(inp.get('category'), str): checks.append('category:str OK')
                    if isinstance(inp.get('max_price'), (int, float)): checks.append('max_price:number OK')
                    if isinstance(inp.get('in_stock_only'), bool): checks.append('in_stock_only:bool OK')
                    print(f"  TYPE CHECK: {', '.join(checks)}")
            elif 'text' in block:
                print(f"  Text: {block['text'][:150]}...")
    except Exception as e:
        print(f"  FAILED: {str(e)[:200]}")

# ============================================================
# TEST 4: InvokeModel API — Tool use with open-source models
# (Open-source models use OpenAI-compatible tool format)
# ============================================================
print(f"\n\n{'#'*60}")
print("TEST 4: InvokeModel API — Tool use with open-source models")
print(f"{'#'*60}")

INVOKEMODEL_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather for a given city",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "City name"},
                    "country_code": {"type": "string", "description": "ISO 3166-1 alpha-2 country code"},
                    "units": {
                        "type": "string",
                        "enum": ["celsius", "fahrenheit"]
                    }
                },
                "required": ["city", "country_code", "units"],
                "additionalProperties": False
            }
        }
    }
]

INVOKEMODEL_MODELS = [
    ("minimax.minimax-m2.1", "MiniMax M2.1"),
    ("moonshotai.kimi-k2.5", "Kimi K2.5"),
    ("zai.glm-4.7", "GLM 4.7"),
]

for model_id, model_name in INVOKEMODEL_MODELS:
    print(f"\n{SEPARATOR}")
    print(f"{model_name} — InvokeModel tool use (strict)")
    print(SEPARATOR)
    try:
        body = {
            "messages": [{"role": "user", "content": PROMPT}],
            "max_tokens": 1024,
            "tools": INVOKEMODEL_TOOLS,
            "tool_choice": "auto"
        }
        resp = client.invoke_model(modelId=model_id, body=json.dumps(body))
        result = json.loads(resp["body"].read())
        msg = result["choices"][0]["message"]

        if msg.get("tool_calls"):
            for tc in msg["tool_calls"]:
                fn = tc["function"]
                args = json.loads(fn["arguments"]) if isinstance(fn["arguments"], str) else fn["arguments"]
                print(f"  Tool: {fn['name']}")
                print(f"  Args: {json.dumps(args, indent=2)}")
                missing = [f for f in ['city', 'country_code', 'units'] if f not in args]
                extra = [f for f in args if f not in ['city', 'country_code', 'units']]
                if missing:
                    print(f"  WARNING: Missing required fields: {missing}")
                if extra:
                    print(f"  WARNING: Extra fields: {extra}")
                if not missing and not extra:
                    print(f"  VALIDATION: All required fields present, no extra fields")
        else:
            content = msg.get("content", "")
            print(f"  No tool call. Response: {content[:200]}...")
    except Exception as e:
        print(f"  FAILED: {str(e)[:200]}")

# ============================================================
# TEST 5: InvokeModel API — without strict (comparison)
# ============================================================
print(f"\n\n{'#'*60}")
print("TEST 5: InvokeModel API — without strict (comparison)")
print(f"{'#'*60}")

INVOKEMODEL_TOOLS_NO_STRICT = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather for a given city",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "City name"},
                    "country_code": {"type": "string", "description": "ISO 3166-1 alpha-2 country code"},
                    "units": {
                        "type": "string",
                        "enum": ["celsius", "fahrenheit"]
                    }
                },
                "required": ["city", "country_code", "units"],
                "additionalProperties": False
            }
        }
    }
]

for model_id, model_name in INVOKEMODEL_MODELS:
    print(f"\n{SEPARATOR}")
    print(f"{model_name} — InvokeModel tool use (no strict)")
    print(SEPARATOR)
    try:
        body = {
            "messages": [{"role": "user", "content": PROMPT}],
            "max_tokens": 1024,
            "tools": INVOKEMODEL_TOOLS_NO_STRICT,
            "tool_choice": "auto"
        }
        resp = client.invoke_model(modelId=model_id, body=json.dumps(body))
        result = json.loads(resp["body"].read())
        msg = result["choices"][0]["message"]

        if msg.get("tool_calls"):
            for tc in msg["tool_calls"]:
                fn = tc["function"]
                args = json.loads(fn["arguments"]) if isinstance(fn["arguments"], str) else fn["arguments"]
                print(f"  Tool: {fn['name']}")
                print(f"  Args: {json.dumps(args, indent=2)}")
        else:
            content = msg.get("content", "")
            print(f"  No tool call. Response: {content[:200]}...")
    except Exception as e:
        print(f"  FAILED: {str(e)[:200]}")

print(f"\n\n{'#'*60}")
print("ALL TESTS COMPLETE")
print(f"{'#'*60}")
