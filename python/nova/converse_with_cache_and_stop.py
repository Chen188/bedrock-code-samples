import boto3
import json

from botocore.config import Config
from botocore.exceptions import ClientError

# Create a Bedrock Runtime client in the AWS Region of your choice.
client = boto3.client(
    "bedrock-runtime",
    region_name="us-east-1",
    config=Config(
        connect_timeout=3600,  # 60 minutes
        read_timeout=3600,     # 60 minutes
        retries={'max_attempts': 1}
    )
)

model_id = 'amazon.nova-lite-v1:0'

try:
    # Invoke the model with the request.
    response = client.converse(
        modelId = model_id,
        system = [
            {
                "text": "You're ..." * 1
            },
            # {
            #     "cachePoint": {
            #         "type": "default"
            #     }
            # }
        ],
        inferenceConfig={
            'maxTokens': 100,
            'stopSequences': [
                "</end>", # example stop sequence
            ]
        },
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "text": 'write a short poem in 20 words about a sunset, wrap it in <start> and </end> tags, after that say hello to user'
                    },
                    {
                        "cachePoint": {
                            "type": "default"
                        }
                    }
                ]
            },
        ],
    )

except (ClientError, Exception) as e:
    print(f"ERROR: Can't invoke '{model_id}'. Reason: {e}")
    exit(1)

# Decode the response body.
print(response)