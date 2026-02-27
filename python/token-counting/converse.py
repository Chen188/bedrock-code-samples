import boto3
import json

from botocore.exceptions import ClientError

# Create a Bedrock Runtime client in the AWS Region of your choice.
client = boto3.client("bedrock-runtime", region_name="us-east-1")

# raw_model_id = "anthropic.claude-3-7-sonnet-20250219-v1:0"
raw_model_id = "anthropic.claude-sonnet-4-20250514-v1:0"

payload = {
    "inferenceConfig": {
        'maxTokens': 500,
    },
    "messages":[
        {
            "role": "user",
            "content": [
                {
                    "text": "what's in this link:https://www.baidu.com/"
                }
            ]
        },
    ],
    "toolConfig":{
        "tools": [
            {
                'toolSpec': {
                    'name': 'test__-linkreader',
                    'description': 'A specialized tool to fetch odetailed from a URL and extract full-text content from PDF files linked to the URL.',
                    'inputSchema': {
                        'json': {
                            "type": "object",
                            "properties": {
                                "url": {
                                    "type": "string",
                                    "description": "the url to read"
                                }
                            }
                        }
                    }
                }
            },
        ]
    }
}

# only supports the follow fields: 
# messages, system, toolConfig, additionalModelRequestFields
payload.pop("inferenceConfig")

# Invoke the model with the request.
response = client.count_tokens(
    modelId = raw_model_id,
    input={
        "converse": payload
    },
)

print(response['inputTokens'])