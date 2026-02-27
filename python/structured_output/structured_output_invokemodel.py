"""
Structured Output: JSON Schema via InvokeModel API (Amazon Bedrock)
Demonstrates both Claude (Anthropic native) and open-source model formats.
"""
import boto3
import json

client = boto3.client('bedrock-runtime', region_name='us-east-1')

# ============================================================
# Example 1: Claude — InvokeModel API with output_config.format
# (Anthropic native format)
# ============================================================
print("=" * 60)
print("Example 1: Claude — InvokeModel JSON Schema (Anthropic Native)")
print("=" * 60)

claude_body = {
    'anthropic_version': 'bedrock-2023-05-31',
    'max_tokens': 2048,
    'temperature': 1.0,
    'messages': [{
        'role': 'user',
        'content': [{
            'type': 'text',
            'text': (
                'Analyze this API error log and extract structured diagnostics:\n\n'
                '2025-02-20T14:23:45Z ERROR [api-gateway] '
                'Request POST /v2/orders failed: ConnectionTimeout to orders-svc:8080 '
                'after 30000ms. Circuit breaker OPEN for orders-svc (failures: 15/20). '
                'Upstream: orders-svc -> inventory-svc (HTTP 503). '
                'Trace-ID: abc-123-def. Region: us-east-1. '
                'Impact: Order creation blocked for ~2000 RPM traffic.'
            )
        }]
    }],
    'output_config': {
        'format': {
            'type': 'json_schema',
            'schema': {
                'type': 'object',
                'properties': {
                    'timestamp': {'type': 'string', 'description': 'ISO 8601 timestamp'},
                    'error_type': {'type': 'string', 'description': 'Type of error'},
                    'service': {'type': 'string', 'description': 'Originating service'},
                    'endpoint': {'type': 'string', 'description': 'Failed endpoint'},
                    'root_cause': {
                        'type': 'object',
                        'properties': {
                            'service': {'type': 'string'},
                            'error_code': {'type': 'string'},
                            'timeout_ms': {'type': 'integer'},
                            'upstream_dependency': {'type': 'string'}
                        },
                        'required': ['service', 'error_code', 'timeout_ms', 'upstream_dependency'],
                        'additionalProperties': False
                    },
                    'circuit_breaker': {
                        'type': 'object',
                        'properties': {
                            'state': {'type': 'string', 'enum': ['CLOSED', 'OPEN', 'HALF_OPEN']},
                            'failure_count': {'type': 'integer'},
                            'threshold': {'type': 'integer'}
                        },
                        'required': ['state', 'failure_count', 'threshold'],
                        'additionalProperties': False
                    },
                    'trace_id': {'type': 'string'},
                    'region': {'type': 'string'},
                    'impact_summary': {'type': 'string'},
                    'severity': {'type': 'string', 'enum': ['low', 'medium', 'high', 'critical']},
                    'recommended_actions': {
                        'type': 'array',
                        'items': {'type': 'string'}
                    }
                },
                'required': [
                    'timestamp', 'error_type', 'service', 'endpoint',
                    'root_cause', 'circuit_breaker', 'trace_id', 'region',
                    'impact_summary', 'severity', 'recommended_actions'
                ],
                'additionalProperties': False
            }
        }
    }
}

resp = client.invoke_model(
    modelId='us.anthropic.claude-opus-4-6-v1',
    body=json.dumps(claude_body)
)
result = json.loads(resp['body'].read())
parsed = json.loads(result['content'][0]['text'])
print(json.dumps(parsed, indent=2, ensure_ascii=False))

# ============================================================
# Example 2: Open-source model — InvokeModel with response_format
# (Uses different parameter name: response_format instead of output_config)
# ============================================================
print("\n" + "=" * 60)
print("Example 2: Mistral Large 3 — InvokeModel JSON Schema (Open-Weight)")
print("=" * 60)

oss_body = {
    'messages': [
        {
            'role': 'user',
            'content': (
                'Extract product info from this description:\n\n'
                'The MacBook Pro 16" M4 Max starts at $3,499. '
                'It features 48GB unified memory, 1TB SSD, '
                'a Liquid Retina XDR display with ProMotion (up to 120Hz), '
                'and up to 24 hours battery life. Available in Space Black and Silver.'
            )
        }
    ],
    'max_tokens': 1024,
    'temperature': 1.0,
    'response_format': {
        'type': 'json_schema',
        'json_schema': {
            'name': 'product_extraction',
            'schema': {
                'type': 'object',
                'properties': {
                    'product_name': {'type': 'string'},
                    'brand': {'type': 'string'},
                    'price_usd': {'type': 'number'},
                    'specifications': {
                        'type': 'object',
                        'properties': {
                            'processor': {'type': 'string'},
                            'memory_gb': {'type': 'integer'},
                            'storage': {'type': 'string'},
                            'display': {'type': 'string'},
                            'battery_hours': {'type': 'integer'}
                        },
                        'required': ['processor', 'memory_gb', 'storage', 'display', 'battery_hours'],
                        'additionalProperties': False
                    },
                    'colors_available': {
                        'type': 'array',
                        'items': {'type': 'string'}
                    }
                },
                'required': ['product_name', 'brand', 'price_usd', 'specifications', 'colors_available'],
                'additionalProperties': False
            }
        }
    }
}

resp_oss = client.invoke_model(
    modelId='mistral.mistral-large-3-675b-instruct',
    body=json.dumps(oss_body)
)
result_oss = json.loads(resp_oss['body'].read())
# Mistral response uses choices[].message.content format
if 'choices' in result_oss:
    parsed_oss = json.loads(result_oss['choices'][0]['message']['content'])
else:
    parsed_oss = json.loads(result_oss['content'][0]['text'])
print(json.dumps(parsed_oss, indent=2, ensure_ascii=False))
