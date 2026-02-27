import boto3
import json

bedrock = boto3.client("bedrock-runtime", region_name="us-east-1")
model_ids = ["us.anthropic.claude-sonnet-4-20250514-v1:0", "global.anthropic.claude-sonnet-4-5-20250929-v1:0"]

for model_id in model_ids:
    print(f"Invoking model: {model_id}")
    
    response = bedrock.converse(
        modelId=model_id,
        messages=[
            {
                'role': 'user',
                'content': [
                    {
                        'text': 'capture the screen'
                    }
                ]
            }
        ],
        additionalModelRequestFields={
            "tools": [
                {
                    "type": "computer_20250124",
                    "name": "computer",
                    "display_height_px": 768,
                    "display_width_px": 1024,
                    "display_number": 1
                },
                # {
                #     "type": "bash_20241022",
                #     "name": "bash",

                # },
                # {
                #     "type": "text_editor_20241022",
                #     "name": "str_replace_editor",
                # }
            ],
            "anthropic_beta": ["computer-use-2025-01-24"]
        }
        )

    print(json.dumps(response, indent=4))
