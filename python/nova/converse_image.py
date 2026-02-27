import boto3
import json

from botocore.exceptions import ClientError

# Create a Bedrock Runtime client in the AWS Region of your choice.
client = boto3.client("bedrock-runtime", region_name="us-east-1")

# Set the model ID
model_id = 'us.amazon.nova-lite-v1:0'

with open("../../data/exam-shot.png", 'rb') as f:
    image_file_bytes = f.read()

try:
    # Invoke the model with the request.
    response = client.converse(
        modelId = model_id,
        inferenceConfig={
            'maxTokens': 100,
        },
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "image": {
                            "source": {
                                "bytes": image_file_bytes
                            },
                            "format": 'png', # png | jpeg
                        }
                    }
                ]
            },
        ]
    )

except (ClientError, Exception) as e:
    print(f"ERROR: Can't invoke '{model_id}'. Reason: {e}")
    exit(1)

# Decode the response body.
print(response)