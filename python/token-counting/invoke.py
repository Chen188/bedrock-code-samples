import os
import boto3
import json
import time

bedrock_runtime = boto3.client("bedrock-runtime", region_name="us-east-1")
input_to_count = json.dumps({
    "anthropic_version": "bedrock-2023-05-31",
    "max_tokens": 500,
    "messages": [
        {
            "role": "user",
            "content": "What is the capital of France?"
        }
    ]
})

start = time.time()
response = bedrock_runtime.count_tokens(
    modelId="anthropic.claude-3-5-haiku-20241022-v1:0",
    input={
        "invokeModel": {
            "body": input_to_count
        }
    }
)

end = time.time()
print(f"Time taken: {end - start} seconds")
print(response["inputTokens"])