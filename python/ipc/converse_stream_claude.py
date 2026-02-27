import boto3
import json
import os

from botocore.exceptions import ClientError

client = boto3.client("bedrock-runtime", region_name="us-west-2")
model_id = "us.anthropic.claude-sonnet-4-20250514-v1:0"

try:
    # Invoke the model with the request.
    response = client.converse_stream(
        modelId = model_id,
        inferenceConfig={
            'maxTokens': 1,
        },
        system = [
            {
                "text": "You're Bruce. " * 1
            },
            # {
            #     "cachePoint": {
            #         "type": "default"
            #     }
            # }
        ],
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "text": "查看当前时间" * 300
                    },
                    # {
                    #     "cachePoint": {
                    #         "type": "default",
                    #     }
                    # }
                ]
            },
            {
                "role": "assistant",
                "content": [
                    {
                        "text": "我需要查看当前系统时间，让我通过执行系统命令来获取。"
                    },
                    {
                        "toolUse": {
                            "input": {
                                "cmd": "date"
                            },
                            "name": "tool_system_py___exec_cmd",
                            "toolUseId": "toolu_bdrk_01CDmBeLRW25gAemM4iyRYdg",
                        }
                    }
                ]
            },
            {
                "role": "user",
                "content": [
                    {
                        "toolResult": {
                            "toolUseId": "toolu_bdrk_01CDmBeLRW25gAemM4iyRYdg",
                            "content": [{
                                "text": "Sun May 25 11:17:55 CST 2025\n"
                            }]
                        }
                    },
                    {
                        "cachePoint": {
                            "type": "default"
                        }
                    }
                ]
            }
        ],
        toolConfig = {
            "tools": [
                {
                    'toolSpec': {
                        'name': 'tool_system_py___exec_cmd',
                        'description': 'exec shell command',
                        'inputSchema': {
                            'json': {
                                "type": "object",
                                "properties": {
                                    "cmd": {
				                        "type": "string",
                                        "description": "the command to exec " * 200
                                    }
                                }
                            }
                        }
                    }
                },
                # {
                #     "cachePoint": {
                #         "type": "default"
                #     }
                # }
            ]
        }
    )

except (ClientError, Exception) as e:
    print(f"ERROR: Can't invoke '{model_id}'. Reason: {e}")
    exit(1)

for evt in response['stream']:
    if evt.get('metadata'):
        print(evt['metadata']['usage'])