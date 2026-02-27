import boto3
import json
from botocore.exceptions import ClientError

client = boto3.client("bedrock-runtime", region_name="us-east-1")
# model_id = "us.anthropic.claude-3-7-sonnet-20250219-v1:0"
model_id = "us.anthropic.claude-sonnet-4-20250514-v1:0"

# Format the request payload using the model's native structure.
native_request = {
    "anthropic_version": "bedrock-2023-05-31",
    "max_tokens": 500,
    "temperature": 1,  # Must be 1 for thinking mode
    "messages": [
        {
            "role": "user",
            "content": [{"type": "text", "text": "What's the total revenue if we sold 150 units of product A at $50 each, and how does this compare to our average monthly revenue from the database?"}],
        }
    ],
    "thinking": {
        "type": "enabled",
        "budget_tokens": 1024,  # budget is larger than max_tokens
    },
    "anthropic_beta": ["interleaved-thinking-2025-05-14"],  # note the beta flag
    "tools": [
        {
            "name": "calculator",
            "description": "Perform mathematical calculations",
            "input_schema": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "Mathematical expression to evaluate"
                    }
                },
                "required": ["expression"]
            }
        },
        {
            "name": "database_query",
            "description": "Query product database",
            "input_schema": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "SQL query to execute"
                    }
                },
                "required": ["query"]
            }
        }
    ]
}

# Convert the native request to JSON.
request = json.dumps(native_request)

try:
    print('....AWS SDK....')
    # Invoke the model with the request.
    response = client.invoke_model(modelId=model_id, body=request)
    print(response)
    print("Response body:")
    # Decode the response body.
    model_response = json.loads(response["body"].read())
    print(model_response)

except (ClientError, Exception) as e:
    print(f"ERROR: Can't invoke '{model_id}'. Reason: {e}")
    exit(1)



print('....HTTP Request....')
api_key="YOUR_API_KEY"
import requests
url = f"https://bedrock-runtime.us-east-1.amazonaws.com/model/{model_id}/invoke"


headers = {
  "Content-Type": "application/json",
  "Authorization": f"Bearer {api_key}"
}

response = requests.request("POST", url, json=native_request, headers=headers)
print(response)
print("Response body:")
model_response = response.json()
print(model_response)