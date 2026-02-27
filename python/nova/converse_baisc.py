import boto3
import json

from botocore.exceptions import ClientError

# Create a Bedrock Runtime client in the AWS Region of your choice.
client = boto3.client("bedrock-runtime", region_name="us-east-1")

# Set the model ID
model_id = 'amazon.nova-lite-v1:0'

try:
    # Invoke the model with the request.
    response = client.converse(
        modelId = model_id,
        inferenceConfig={
            'maxTokens': 1,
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