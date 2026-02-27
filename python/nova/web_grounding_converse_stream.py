import boto3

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
    response = client.converse_stream(
        modelId=model_id,
        messages=conversation,
        toolConfig={
            "tools": [
                {
                    "systemTool": {
                        # Enables the model to search real-time information
                        "name": "nova_grounding"  
                    }
                }
            ]
        }
    )
    
    for chunk in response['stream']:
        print(chunk)

except Exception as e:
    print(f"An error occurred: {e}")





