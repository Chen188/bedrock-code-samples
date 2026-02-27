import os
import boto3

api_key = "YOUR_API_KEY_HERE"  # Replace with your actual API key
os.environ['AWS_BEARER_TOKEN_BEDROCK'] = api_key

############################################

# Create an Amazon Bedrock client
client = boto3.client(
    service_name="bedrock-runtime",
    region_name="us-east-1"
)

# Define the model and message
model_id = "us.anthropic.claude-3-5-haiku-20241022-v1:0"
messages = [{"role": "user", "content": [{"text": "Hello"}]}]

response = client.converse(
    modelId=model_id,
    messages=messages,
)

print(response['output']['message']['content'][0]['text'])



############################################
import requests
url = "https://bedrock-runtime.us-east-1.amazonaws.com/model/us.anthropic.claude-3-5-haiku-20241022-v1:0/converse"
payload = { "messages": messages }
headers = {
  "Content-Type": "application/json",
  "Authorization": f"Bearer {api_key}"
}

response = requests.request("POST", url, json=payload, headers=headers)
print(response.text)

import requests
url = "https://bedrock-runtime.us-east-1.amazonaws.com/model/us.anthropic.claude-3-5-haiku-20241022-v1:0/converse-stream"
payload = { "messages": [{"role": "user", "content": [{"text": "Hello"}]}] }
headers = {
  "Content-Type": "application/json",
  "Authorization": f"Bearer {api_key}"
}

response = requests.request("POST", url, json=payload, headers=headers)
print(response)