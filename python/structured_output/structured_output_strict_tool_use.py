"""
Structured Output: Strict Tool Use (Amazon Bedrock)
Demonstrates strict: true on tool definitions for guaranteed parameter validation.
Works with Converse API and InvokeModel API.
"""
import boto3
import json

bedrock_runtime = boto3.client('bedrock-runtime', region_name='us-east-1')

# ============================================================
# Example 1: Converse API — Strict Tool Use (Claude)
# ============================================================
print("=" * 60)
print("Example 1: Converse API — Strict Tool Use")
print("=" * 60)

response = bedrock_runtime.converse(
    modelId='us.anthropic.claude-opus-4-6-v1',
    messages=[{
        'role': 'user',
        'content': [{'text': 'Book a flight from Beijing to San Francisco for 2 people on March 15, 2025, economy class'}]
    }],
    toolConfig={
        'tools': [{
            'toolSpec': {
                'name': 'book_flight',
                'description': 'Book a flight reservation',
                'strict': True,  # <-- Enable strict mode
                'inputSchema': {
                    'json': {
                        'type': 'object',
                        'properties': {
                            'origin': {'type': 'string', 'description': 'Departure city or airport code'},
                            'destination': {'type': 'string', 'description': 'Arrival city or airport code'},
                            'departure_date': {'type': 'string', 'format': 'date', 'description': 'YYYY-MM-DD'},
                            'passengers': {'type': 'integer', 'enum': [1, 2, 3, 4, 5, 6, 7, 8]},
                            'cabin_class': {
                                'type': 'string',
                                'enum': ['economy', 'premium_economy', 'business', 'first']
                            },
                            'round_trip': {'type': 'boolean', 'description': 'Whether this is a round trip'}
                        },
                        'required': ['origin', 'destination', 'departure_date', 'passengers', 'cabin_class', 'round_trip'],
                        'additionalProperties': False
                    }
                }
            }
        }]
    }
)

for block in response['output']['message']['content']:
    if 'toolUse' in block:
        print(f"Tool called: {block['toolUse']['name']}")
        print(f"Input (guaranteed valid): {json.dumps(block['toolUse']['input'], indent=2)}")

# ============================================================
# Example 2: InvokeModel API — Strict Tool Use (Claude)
# ============================================================
print("\n" + "=" * 60)
print("Example 2: InvokeModel API — Strict Tool Use (Claude)")
print("=" * 60)

invoke_body = {
    'anthropic_version': 'bedrock-2023-05-31',
    'max_tokens': 1024,
    'temperature': 1.0,
    'messages': [{
        'role': 'user',
        'content': [{
            'type': 'text',
            'text': 'Create a JIRA ticket: Critical bug in payment processing — orders above $10,000 fail with timeout. Assign to backend team, P1 priority.'
        }]
    }],
    'tools': [{
        'name': 'create_ticket',
        'description': 'Create a JIRA ticket for issue tracking',
        'strict': True,  # <-- Strict mode for InvokeModel
        'input_schema': {
            'type': 'object',
            'properties': {
                'title': {'type': 'string', 'description': 'Ticket title'},
                'description': {'type': 'string', 'description': 'Detailed description'},
                'issue_type': {
                    'type': 'string',
                    'enum': ['bug', 'feature', 'task', 'improvement']
                },
                'priority': {
                    'type': 'string',
                    'enum': ['P1', 'P2', 'P3', 'P4']
                },
                'assignee_team': {'type': 'string'},
                'labels': {
                    'type': 'array',
                    'items': {'type': 'string'}
                },
                'affects_version': {'type': 'string'}
            },
            'required': ['title', 'description', 'issue_type', 'priority', 'assignee_team', 'labels', 'affects_version'],
            'additionalProperties': False
        }
    }]
}

resp = bedrock_runtime.invoke_model(
    modelId='us.anthropic.claude-opus-4-6-v1',
    body=json.dumps(invoke_body)
)
result = json.loads(resp['body'].read())

for block in result['content']:
    if block['type'] == 'tool_use':
        print(f"Tool: {block['name']}")
        print(f"Input: {json.dumps(block['input'], indent=2, ensure_ascii=False)}")

# ============================================================
# Example 3: Converse API — Multi-Tool Strict Agent
# ============================================================
print("\n" + "=" * 60)
print("Example 3: Multi-Tool Strict Agent (Travel Planner)")
print("=" * 60)

multi_tool_response = bedrock_runtime.converse(
    modelId='us.anthropic.claude-opus-4-6-v1',
    messages=[{
        'role': 'user',
        'content': [{'text': 'Help me plan a trip to Tokyo for 2 people, departing March 20, staying 5 nights. Find flights and hotel.'}]
    }],
    toolConfig={
        'tools': [
            {
                'toolSpec': {
                    'name': 'search_flights',
                    'description': 'Search for available flights',
                    'strict': True,
                    'inputSchema': {
                        'json': {
                            'type': 'object',
                            'properties': {
                                'origin': {'type': 'string'},
                                'destination': {'type': 'string'},
                                'departure_date': {'type': 'string', 'format': 'date'},
                                'return_date': {'type': 'string', 'format': 'date'},
                                'travelers': {'type': 'integer', 'enum': [1, 2, 3, 4, 5, 6]}
                            },
                            'required': ['origin', 'destination', 'departure_date', 'return_date', 'travelers'],
                            'additionalProperties': False
                        }
                    }
                }
            },
            {
                'toolSpec': {
                    'name': 'search_hotels',
                    'description': 'Search for available hotels',
                    'strict': True,
                    'inputSchema': {
                        'json': {
                            'type': 'object',
                            'properties': {
                                'city': {'type': 'string'},
                                'check_in': {'type': 'string', 'format': 'date'},
                                'check_out': {'type': 'string', 'format': 'date'},
                                'guests': {'type': 'integer', 'enum': [1, 2, 3, 4]},
                                'rooms': {'type': 'integer', 'enum': [1, 2, 3]}
                            },
                            'required': ['city', 'check_in', 'check_out', 'guests', 'rooms'],
                            'additionalProperties': False
                        }
                    }
                }
            }
        ]
    }
)

for block in multi_tool_response['output']['message']['content']:
    if 'toolUse' in block:
        print(f"\nTool: {block['toolUse']['name']}")
        print(f"Input: {json.dumps(block['toolUse']['input'], indent=2)}")
    elif 'text' in block:
        print(f"\nAssistant: {block['text'][:200]}...")
