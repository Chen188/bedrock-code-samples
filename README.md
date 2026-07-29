# AWS Bedrock Demo Repository

This repository contains examples and demonstrations for working with AWS Bedrock models using both Python and Go programming languages.

## Repository Structure

### Python Examples (`python/`)

- **API Key Authentication** (`api-key/`) - Basic Bedrock usage with API key authentication
- **Computer Use** (`computer-use/`) - Examples using computer use capabilities
- **Interleaved Thinking** (`interleaved-thinking/`) - Multi-turn conversations with thinking capabilities
- **IPC** (`ipc/`) - Inter-process communication examples with Claude models
- **Nova Models** (`nova/`) - Examples using Amazon Nova models including:
  - Basic conversation
  - Image processing
  - Stream processing with priority
  - Cache and stop functionality
  - Web grounding capabilities
- **Token Counting** (`token-counting/`) - Examples for counting tokens in conversations
- **VPC Endpoint** (`vpc-endpoint/`) - Basic usage through VPC endpoints

### Go Examples (`golang/`)

- **Invoke Model** (`golang/invoke_model/`) - Complete Go SDK examples including:
  - Basic streaming and non-streaming invocation
  - API key authentication
  - Shared types and utilities

### GPT-5.6 Responses API Probes (`gpt-5.6-responses-api/`)

Reproducible SigV4 probes for the OpenAI **Responses API** surface of `openai.gpt-5.6-*`
on Amazon Bedrock (`bedrock-mantle`) — no `litellm`, raw HTTP so the exact wire
surface is exercised. Covers:
  - Responses API method / parameter / tool-type / structured-output / multimodal compatibility
  - Prompt caching: TTL behavior, the 4-breakpoint cap, and the 1024-token gate + increment threshold
  - Remote MCP via AgentCore Gateway / Lambda connectors (end-to-end verify + provisioning)

## Prerequisites

- AWS credentials configured (via AWS CLI, environment variables, or IAM role)
- Access to Amazon Bedrock models
- Python 3.x (for Python examples)
- Go 1.19+ (for Go examples)

## Quick Start

### Python Examples

```bash
# Install dependencies
pip install boto3

# Run basic API key example
cd python/api-key
python basic.py

# Run Nova model example
cd python/nova
python converse_baisc.py
```

### Go Examples

```bash
# Navigate to Go examples
cd golang/invoke_model

# Install dependencies
go mod download

# Run basic example
cd basic
go run .

# Run API key example
cd ../api-key
export AWS_BEARER_TOKEN_BEDROCK="your-api-key"
go run .
```

## Key Features Demonstrated

- **Multiple Authentication Methods**: AWS credentials and API key authentication
- **Streaming and Non-streaming**: Both response types supported
- **Multi-modal Capabilities**: Text, image, and web grounding examples
- **Advanced Features**: Token counting, caching, computer use, and thinking capabilities
- **Cross-language Support**: Both Python and Go implementations

## Model Support

Examples include support for:
- Claude models (Haiku, Sonnet)
- Amazon Nova models (Lite)
- OpenAI GPT-5.6 (`sol` / `terra` / `luna`) via the Bedrock Responses API
- Various model configurations and parameters

## Documentation

For detailed usage instructions, see the README files in individual example directories:
- [Go Invoke Model Examples](golang/invoke_model/README.md)
- [GPT-5.6 Responses API Probes](gpt-5.6-responses-api/README.md)