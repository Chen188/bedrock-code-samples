"""
Structured Output: Combined JSON Schema + Strict Tool Use (Amazon Bedrock)
Demonstrates using both features together in one request.
"""
import boto3
import json

bedrock_runtime = boto3.client('bedrock-runtime', region_name='us-east-1')

# ============================================================
# Combined: JSON Schema Output + Strict Tool Use
# Agent workflow: tool calls have validated params AND
# final response follows structured JSON schema
# ============================================================
print("=" * 60)
print("Combined: JSON Schema Output + Strict Tool Use")
print("=" * 60)

# Step 1: Initial request with both features
response = bedrock_runtime.invoke_model(
    modelId='us.anthropic.claude-opus-4-6-v1',
    body=json.dumps({
        'anthropic_version': 'bedrock-2023-05-31',
        'max_tokens': 2048,
        'temperature': 1.0,
        'messages': [{
            'role': 'user',
            'content': [{
                'type': 'text',
                'text': 'Look up the weather in Tokyo and create a packing list for a 5-day trip.'
            }]
        }],
        # JSON Schema: controls final response format
        'output_config': {
            'format': {
                'type': 'json_schema',
                'schema': {
                    'type': 'object',
                    'properties': {
                        'destination': {'type': 'string'},
                        'trip_duration_days': {'type': 'integer'},
                        'weather_summary': {'type': 'string'},
                        'packing_list': {
                            'type': 'array',
                            'items': {
                                'type': 'object',
                                'properties': {
                                    'category': {'type': 'string'},
                                    'items': {
                                        'type': 'array',
                                        'items': {'type': 'string'}
                                    }
                                },
                                'required': ['category', 'items'],
                                'additionalProperties': False
                            }
                        },
                        'tips': {
                            'type': 'array',
                            'items': {'type': 'string'}
                        }
                    },
                    'required': ['destination', 'trip_duration_days', 'weather_summary', 'packing_list', 'tips'],
                    'additionalProperties': False
                }
            }
        },
        # Strict Tool Use: validates tool call parameters
        'tools': [{
            'name': 'get_weather',
            'description': 'Get weather forecast for a city',
            'strict': True,
            'input_schema': {
                'type': 'object',
                'properties': {
                    'city': {'type': 'string'},
                    'days': {'type': 'integer', 'enum': [1, 3, 5, 7]}
                },
                'required': ['city', 'days'],
                'additionalProperties': False
            }
        }]
    })
)

result = json.loads(response['body'].read())

# Check if Claude wants to call a tool first
for block in result['content']:
    if block['type'] == 'tool_use':
        print(f"[Tool Call] {block['name']}: {json.dumps(block['input'], indent=2)}")
        print("\n--- Simulating tool response and continuing... ---\n")

        # Step 2: Provide tool result and let Claude generate structured final response
        response2 = bedrock_runtime.invoke_model(
            modelId='us.anthropic.claude-opus-4-6-v1',
            body=json.dumps({
                'anthropic_version': 'bedrock-2023-05-31',
                'max_tokens': 2048,
                'temperature': 1.0,
                'messages': [
                    {
                        'role': 'user',
                        'content': [{'type': 'text', 'text': 'Look up the weather in Tokyo and create a packing list for a 5-day trip.'}]
                    },
                    {
                        'role': 'assistant',
                        'content': result['content']
                    },
                    {
                        'role': 'user',
                        'content': [{
                            'type': 'tool_result',
                            'tool_use_id': block['id'],
                            'content': json.dumps({
                                'city': 'Tokyo',
                                'forecast': [
                                    {'day': 1, 'temp_c': 12, 'condition': 'Partly Cloudy'},
                                    {'day': 2, 'temp_c': 14, 'condition': 'Sunny'},
                                    {'day': 3, 'temp_c': 10, 'condition': 'Rain'},
                                    {'day': 4, 'temp_c': 13, 'condition': 'Cloudy'},
                                    {'day': 5, 'temp_c': 15, 'condition': 'Sunny'}
                                ]
                            })
                        }]
                    }
                ],
                'output_config': {
                    'format': {
                        'type': 'json_schema',
                        'schema': {
                            'type': 'object',
                            'properties': {
                                'destination': {'type': 'string'},
                                'trip_duration_days': {'type': 'integer'},
                                'weather_summary': {'type': 'string'},
                                'packing_list': {
                                    'type': 'array',
                                    'items': {
                                        'type': 'object',
                                        'properties': {
                                            'category': {'type': 'string'},
                                            'items': {
                                                'type': 'array',
                                                'items': {'type': 'string'}
                                            }
                                        },
                                        'required': ['category', 'items'],
                                        'additionalProperties': False
                                    }
                                },
                                'tips': {
                                    'type': 'array',
                                    'items': {'type': 'string'}
                                }
                            },
                            'required': ['destination', 'trip_duration_days', 'weather_summary', 'packing_list', 'tips'],
                            'additionalProperties': False
                        }
                    }
                },
                'tools': [{
                    'name': 'get_weather',
                    'description': 'Get weather forecast for a city',
                    'strict': True,
                    'input_schema': {
                        'type': 'object',
                        'properties': {
                            'city': {'type': 'string'},
                            'days': {'type': 'integer', 'enum': [1, 3, 5, 7]}
                        },
                        'required': ['city', 'days'],
                        'additionalProperties': False
                    }
                }]
            })
        )
        result2 = json.loads(response2['body'].read())
        for block2 in result2['content']:
            if block2['type'] == 'text':
                parsed_final = json.loads(block2['text'])
                print("[Final Structured Response]")
                print(json.dumps(parsed_final, indent=2, ensure_ascii=False))
    elif block['type'] == 'text':
        # If Claude skips tool call and responds directly
        parsed = json.loads(block['text'])
        print("[Direct Structured Response]")
        print(json.dumps(parsed, indent=2, ensure_ascii=False))
