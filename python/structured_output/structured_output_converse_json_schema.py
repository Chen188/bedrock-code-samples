"""
Structured Output: JSON Schema via Converse API (Amazon Bedrock)
Works with Claude models AND open-source models on Bedrock.
"""
import boto3
import json

bedrock_runtime = boto3.client('bedrock-runtime', region_name='us-east-1')

# ============================================================
# Example 1: Claude model — Converse API with JSON Schema
# ============================================================
print("=" * 60)
print("Example 1: Claude — Converse API JSON Schema Output")
print("=" * 60)

response = bedrock_runtime.converse(
    modelId='us.anthropic.claude-opus-4-6-v1',
    messages=[{
        'role': 'user',
        'content': [{
            'text': (
                'Given the following unstructured meeting notes, '
                'extract structured data:\n\n'
                'Meeting with John Smith (john@acme.com) on 2025-02-20. '
                'Discussed Q1 roadmap. Action items: 1) Finalize API design by March 1, '
                '2) Set up staging environment, 3) Schedule security review. '
                'Next meeting: Feb 27 at 2pm. Priority: High.'
            )
        }]
    }],
    inferenceConfig={'maxTokens': 1024, 'temperature': 1},
    outputConfig={
        'textFormat': {
            'type': 'json_schema',
            'structure': {
                'jsonSchema': {
                    'schema': json.dumps({
                        'type': 'object',
                        'properties': {
                            'attendee_name': {'type': 'string', 'description': 'Name of the attendee'},
                            'attendee_email': {'type': 'string', 'description': 'Email of the attendee'},
                            'meeting_date': {'type': 'string', 'description': 'Date of the meeting'},
                            'topics_discussed': {
                                'type': 'array',
                                'items': {'type': 'string'},
                                'description': 'List of topics discussed'
                            },
                            'action_items': {
                                'type': 'array',
                                'items': {
                                    'type': 'object',
                                    'properties': {
                                        'task': {'type': 'string'},
                                        'deadline': {'type': 'string'}
                                    },
                                    'required': ['task', 'deadline'],
                                    'additionalProperties': False
                                },
                                'description': 'List of action items with deadlines'
                            },
                            'next_meeting': {'type': 'string', 'description': 'Next meeting date/time'},
                            'priority': {'type': 'string', 'enum': ['Low', 'Medium', 'High', 'Critical']}
                        },
                        'required': [
                            'attendee_name', 'attendee_email', 'meeting_date',
                            'topics_discussed', 'action_items', 'next_meeting', 'priority'
                        ],
                        'additionalProperties': False
                    }),
                    'name': 'meeting_extraction',
                    'description': 'Extract structured meeting data from unstructured notes'
                }
            }
        }
    }
)

result_text = response['output']['message']['content'][0]['text']
parsed = json.loads(result_text)
print(json.dumps(parsed, indent=2, ensure_ascii=False))

# ============================================================
# Example 2: Open-source model — Converse API with JSON Schema
# (Same outputConfig structure works for all Bedrock models)
# ============================================================
print("\n" + "=" * 60)
print("Example 2: Mistral Large 3 — Converse API JSON Schema Output")
print("=" * 60)

response_oss = bedrock_runtime.converse(
    modelId='mistral.mistral-large-3-675b-instruct',
    messages=[{
        'role': 'user',
        'content': [{
            'text': (
                'Classify this customer feedback:\n\n'
                '"The new dashboard is great but loading times are awful. '
                'Also the export feature is broken on Firefox. '
                'Love the new dark mode though!"'
            )
        }]
    }],
    inferenceConfig={'maxTokens': 1024, 'temperature': 1},
    outputConfig={
        'textFormat': {
            'type': 'json_schema',
            'structure': {
                'jsonSchema': {
                    'schema': json.dumps({
                        'type': 'object',
                        'properties': {
                            'overall_sentiment': {
                                'type': 'string',
                                'enum': ['positive', 'negative', 'mixed', 'neutral']
                            },
                            'categories': {
                                'type': 'array',
                                'items': {'type': 'string'}
                            },
                            'issues': {
                                'type': 'array',
                                'items': {
                                    'type': 'object',
                                    'properties': {
                                        'description': {'type': 'string'},
                                        'severity': {'type': 'string', 'enum': ['low', 'medium', 'high']},
                                        'component': {'type': 'string'}
                                    },
                                    'required': ['description', 'severity', 'component'],
                                    'additionalProperties': False
                                }
                            },
                            'positive_mentions': {
                                'type': 'array',
                                'items': {'type': 'string'}
                            }
                        },
                        'required': ['overall_sentiment', 'categories', 'issues', 'positive_mentions'],
                        'additionalProperties': False
                    }),
                    'name': 'feedback_classification',
                    'description': 'Classify customer feedback into structured categories'
                }
            }
        }
    }
)

result_oss = json.loads(response_oss['output']['message']['content'][0]['text'])
print(json.dumps(result_oss, indent=2, ensure_ascii=False))
