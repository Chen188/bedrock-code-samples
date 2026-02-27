import boto3
import json
import time

from botocore.exceptions import ClientError

client = boto3.client("bedrock-runtime", region_name="us-east-1")
model_id = 'amazon.nova-pro-v1:0'

try:
    # Invoke the model with the request.
    response = client.converse_stream(
        modelId = model_id,
        inferenceConfig={
            'maxTokens': 200,
        },
        serviceTier = {
            "type": "priority"
        },
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "text": 'hi'
                    },
                ]
            },
        ]
    )

except (ClientError, Exception) as e:
    print(f"ERROR: Can't invoke '{model_id}'. Reason: {e}")
    exit(1)

# Decode the response body.
print(response)

for evt in response['stream']:
    if evt.get('contentBlockDelta'):
        text = evt['contentBlockDelta']['delta'].get('text')
        tool =  evt['contentBlockDelta']['delta'].get('toolUse')
        if text:
            print(text, end='')
        if tool:
            print(tool, end='')
    
    if evt.get('metadata'):
        usage = evt['metadata'].get('usage')
        print()
        print(usage)