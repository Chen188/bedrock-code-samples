import boto3
import json
import os

# use default profile
session = boto3.Session(profile_name="default")
br = session.client("bedrock-runtime", region_name="us-east-1")

payload = {
    # "system":[
    #   {
    #     "type": "text",
    #     "text": "You're ...",
    #     "cache_control": {"type": "ephemeral"}
    #   }
    # ],
    "messages": [
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": "你是谁",
                    "cache_control": {"type": "ephemeral"}
                },
            ],
        },
    ],
    "tools": [
        {
            "name": "get_weather",
            "description": "Get the current weather in a given location",
            "input_schema": {
                "type": "object",
                "properties": {
                    "location": {
                        "type": "string",
                        "description": "The city and state, e.g. San Francisco, CA" * 200
                    }
                },
                "required": ["location"]
            },
        }
    ],
    "anthropic_version": "bedrock-2023-05-31",
    "max_tokens": 1
}


for i in range(1):
    res = br.invoke_model(
        body=json.dumps(payload),
        # modelId="us.anthropic.claude-3-7-sonnet-20250219-v1:0"
        modelId="us.anthropic.claude-sonnet-4-20250514-v1:0"
    )
    print(res)

    print(json.dumps(json.loads(res.get('body').read()), indent=2))