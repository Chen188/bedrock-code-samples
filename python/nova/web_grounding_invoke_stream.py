import boto3, json
try:
    session = boto3.Session(region_name='us-east-1')
    client = session.client('bedrock-runtime')
    question = "What are the current AWS regions and their locations?"
    conversation = [
        {
            "role": "user",
            "content": [{"text": question}],
        }
    ]
    model_id = "us.amazon.nova-premier-v1:0"
    request_body = {
        "schemaVersion": "messages-v1",
        "messages": conversation,
        "toolConfig": {
            "tools": [
                {
                    "systemTool": {
                        # Enables the model to search real-time information
                        "name": "nova_grounding"  
                    }
                }
            ]
        }
    }

    response = client.invoke_model_with_response_stream(
        modelId=model_id, body=json.dumps(request_body)
    )
    for chunk in response['body']:
        print(chunk)

except Exception as e:
    print(f"An error occurred: {e}")





