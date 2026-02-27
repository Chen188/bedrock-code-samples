"""Test Converse API strict tool use with user-provided payload (no additionalProperties)."""
import boto3, json

client = boto3.client('bedrock-runtime', region_name='us-east-1')

TOOL_CONFIG = {
    "tools": [
        {
            "toolSpec": {
                "name": "get_weather",
                "description": "Get the current weather for a specified location",
                "strict": True,
                "inputSchema": {
                    "json": {
                        "type": "object",
                        "properties": {
                            "location": {
                                "type": "string",
                                "description": "The city and state, e.g. San Francisco, CA"
                            },
                            "unit": {
                                "type": "string",
                                "enum": ["fahrenheit", "celsius"],
                                "description": "The temperature unit to use"
                            }
                        },
                        "required": ["location", "unit"]
                    }
                }
            }
        }
    ]
}

MESSAGES = [{"role": "user", "content": [{"text": "What's the weather like in New York?"}]}]

MODELS = [
    ("us.anthropic.claude-opus-4-6-v1", "Claude Opus 4.6"),
    ("mistral.mistral-large-3-675b-instruct", "Mistral Large 3"),
    ("deepseek.v3.2", "DeepSeek V3.2"),
    ("minimax.minimax-m2.1", "MiniMax M2.1"),
    ("moonshotai.kimi-k2.5", "Kimi K2.5"),
    ("zai.glm-4.7", "GLM 4.7"),
    ("us.amazon.nova-pro-v1:0", "Amazon Nova Pro"),
]

for model_id, model_name in MODELS:
    print(f"\n{'='*60}")
    print(f"{model_name} — Converse strict: true (no additionalProperties)")
    print("=" * 60)
    try:
        resp = client.converse(
            modelId=model_id,
            messages=MESSAGES,
            inferenceConfig={"maxTokens": 1024},
            toolConfig=TOOL_CONFIG
        )
        for block in resp['output']['message']['content']:
            if 'toolUse' in block:
                print(f"  Tool: {block['toolUse']['name']}")
                print(f"  Input: {json.dumps(block['toolUse']['input'], indent=2)}")
            elif 'text' in block:
                print(f"  Text: {block['text'][:150]}...")
    except Exception as e:
        print(f"  FAILED: {str(e)[:200]}")


#   汇总对比：
#   ┌─────────────────┬──────┬──────────────────────────────────────────────────────┐
#   │      模型       │ 结果 │                       错误信息                       │
#   ├─────────────────┼──────┼──────────────────────────────────────────────────────┤
#   │ Claude Opus 4.6 │ FAIL │ additionalProperties must be explicitly set to false │
#   ├─────────────────┼──────┼──────────────────────────────────────────────────────┤
#   │ Mistral Large 3 │ PASS │ —                                                    │
#   ├─────────────────┼──────┼──────────────────────────────────────────────────────┤
#   │ DeepSeek V3.2   │ FAIL │ The provided request is not valid                    │
#   ├─────────────────┼──────┼──────────────────────────────────────────────────────┤
#   │ MiniMax M2.1    │ FAIL │ The provided request is not valid                    │
#   ├─────────────────┼──────┼──────────────────────────────────────────────────────┤
#   │ Kimi K2.5       │ FAIL │ The provided request is not valid                    │
#   ├─────────────────┼──────┼──────────────────────────────────────────────────────┤
#   │ GLM 4.7         │ FAIL │ The provided request is not valid                    │
#   ├─────────────────┼──────┼──────────────────────────────────────────────────────┤
#   │ Amazon Nova Pro │ FAIL │ The provided request is not valid                    │
#   └─────────────────┴──────┴──────────────────────────────────────────────────────┘
#   两类不同的失败原因：
#   - Claude: 支持 strict: true，但 schema 校验更严格 — 必须显式声明 additionalProperties: false
#   - 其他开源模型: Converse API 根本不支持 strict: true 参数，直接拒绝请求（通用 ValidationException）
#   - Mistral Large 3: 唯一不要求 additionalProperties 也能通过的开源模型
