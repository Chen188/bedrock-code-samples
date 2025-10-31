# AWS Bedrock InvokeModel - Go Examples

Go examples demonstrating how to invoke Amazon Bedrock models using the AWS SDK.

## Prerequisites

- AWS credentials configured (via AWS CLI, environment variables, or IAM role, or Bedrock API Key)
- Access to Amazon Bedrock models

## Installation

```bash
cd golang/invoke_model
go mod download
```

## Examples

### 1. Basic Usage (Streaming)

Invoke Claude with streaming responses using AWS credentials.

```bash
cd basic
go run .
```

**Options:**
```bash
go run . -region us-east-1 \
  --stream \
  --model "us.anthropic.claude-3-7-sonnet-20250219-v1:0" \
  --prompt "Explain quantum computing"
```

### 2. API Key Authentication

Invoke Claude using Bedrock API key authentication (non-streaming).

```bash
cd api-key
export AWS_BEARER_TOKEN_BEDROCK="your-api-key"
go run .
```

**Options:**
```bash
go run . -api-key "your-api-key" \
  -region us-east-1 \
  -model "us.anthropic.claude-3-7-sonnet-20250219-v1:0" \
  -prompt "What is machine learning?"
```

## Available Flags

| Flag | Description | Default |
|------|-------------|---------|
| `--stream` | Streaming response | `false` |
| `--region` | AWS region | `us-east-1` |
| `--model` | Model ID | `us.anthropic.claude-3-7-sonnet-20250219-v1:0` |
| `--prompt` | Input prompt | `"Hello, how are you today?"` |
| `--api-key` | API key (api-key example only) | `$AWS_BEARER_TOKEN_BEDROCK` |

## Project Structure

```
invoke_model/
├── types/           # Shared types and data structures
├── basic/           # Streaming example with AWS credentials
└── api-key/         # Non-streaming example with API key auth
```

## Documentation

- [AWS Bedrock Documentation](https://docs.aws.amazon.com/bedrock/)
- [Claude Model Parameters](https://docs.aws.amazon.com/bedrock/latest/userguide/model-parameters-claude.html)
- [AWS SDK for Go v2](https://aws.github.io/aws-sdk-go-v2/)