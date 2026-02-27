import boto3
import json

from botocore.exceptions import ClientError

client = boto3.client(
    "bedrock-runtime",
    region_name="us-east-1",
    # replace with your VPC endpoint URL
    endpoint_url="https://vpce-xxxxxxxxxxxxxxxxx-xxxxxxxx.bedrock-runtime.us-east-1.vpce.amazonaws.com"
)

model_id = 'amazon.nova-lite-v1:0'

try:
    response = client.converse(
        modelId = model_id,
        inferenceConfig={
            'maxTokens': 10,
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

print(response)
