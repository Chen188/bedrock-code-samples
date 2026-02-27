import boto3
import json

from botocore.exceptions import ClientError

# Create a Bedrock Runtime client in the AWS Region of your choice.
client = boto3.client("bedrock-runtime", region_name="us-east-1")

# Set the model ID
model_ids = ["us.anthropic.claude-sonnet-4-20250514-v1:0", "global.anthropic.claude-sonnet-4-5-20250929-v1:0"]

# Define the prompt for the model.
prompt = "capture the screen."

# Format the request payload using the model's native structure.
native_request = {
    "anthropic_version": "bedrock-2023-05-31",
    "max_tokens": 512,
    "temperature": 0.5,
    "messages": [
        {
            "role": "user",
            "content": [{"type": "text", "text": prompt}],
        }
    ],
    "anthropic_beta": ["computer-use-2025-01-24"],
    "tools": [
        # {"type": "bash_20250124", "name": "bash"},
        # {"type": "text_editor_20250124","name": "str_replace_editor"},
        {
            "type": "computer_20250124","name": "computer", 
            "display_height_px": 768,
            "display_width_px":  1024,
            "display_number":    1
        }
    ]
}

# Convert the native request to JSON.
request = json.dumps(native_request)

for model_id in model_ids:
    print(f"Invoking model: {model_id}")
    try:
        # Invoke the model with the request.
        response = client.invoke_model(modelId=model_id, body=request)

    except (ClientError, Exception) as e:
        print(f"ERROR: Can't invoke '{model_id}'. Reason: {e}")
        exit(1)

    # Decode the response body.
    model_response = json.loads(response["body"].read())
    print(model_response)