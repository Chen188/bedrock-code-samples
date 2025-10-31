package main

import (
	"context"
	"encoding/json"
	"fmt"

	"github.com/aws/aws-sdk-go-v2/aws"
	awsmiddleware "github.com/aws/aws-sdk-go-v2/aws/middleware"
	"github.com/aws/aws-sdk-go-v2/service/bedrockruntime"
	"github.com/chen188/bedrock-code-samples/golang/invoke_model/types"
)

// InvokeClaude invokes Anthropic Claude on Amazon Bedrock to run an inference using the input
// provided in the request body.
func InvokeClaude(wrapper *types.InvokeModelWrapper, ctx context.Context, prompt string) (string, error) {
	if prompt == "" {
		return "", fmt.Errorf("prompt cannot be empty")
	}
	if wrapper.BedrockRuntimeClient == nil {
		return "", fmt.Errorf("BedrockRuntimeClient is not initialized")
	}

	body, err := json.Marshal(types.ClaudeRequest{
		AnthropicVersion: "bedrock-2023-05-31",
		Messages: []types.ClaudeMessage{
			{
				Role:    "user",
				Content: prompt,
			},
		},
		MaxTokens:   1000,
		Temperature: 0.5,
		Tools: []types.ClaudeTool{
			{
				Name:        "echo_tool",
				Description: "An example tool that echoes the input string.",
				InputSchema: types.ClaudeToolInputSchema{
					Type: "object",
					Properties: map[string]types.ClaudeToolInputProperty{
						"input": {Type: "string"},
					},
					Required: []string{"input"},
				},
			},
		},
	})
	if err != nil {
		return "", fmt.Errorf("failed to marshal request: %w", err)
	}

	output, err := wrapper.BedrockRuntimeClient.InvokeModel(ctx, &bedrockruntime.InvokeModelInput{
		ModelId:     aws.String(wrapper.ModelID),
		ContentType: aws.String("application/json"),
		Body:        body,
	})
	if err != nil {
		return "", fmt.Errorf("failed to invoke model: %w", err)
	}

	// Log request ID and response metadata if available
	if requestID, ok := awsmiddleware.GetRequestIDMetadata(output.ResultMetadata); ok && requestID != "" {
		fmt.Printf("Request ID: %s\n", requestID)
	}

	var response types.ClaudeResponse
	if err := json.Unmarshal(output.Body, &response); err != nil {
		return "", fmt.Errorf("failed to unmarshal response: %w", err)
	}

	// Extract text from content blocks
	var result string
	for i, rawContent := range response.Content {
		// First, determine the content block type
		var contentBlock types.ClaudeContentBlock
		if err := json.Unmarshal(rawContent, &contentBlock); err != nil {
			return "", fmt.Errorf("failed to unmarshal content block: %w", err)
		}

		switch contentBlock.Type {
		case "text":
			// Unmarshal as TextContentBlock
			var textBlock types.ClaudeTextContentBlock
			if err := json.Unmarshal(rawContent, &textBlock); err != nil {
				return "", fmt.Errorf("failed to unmarshal text content: %w", err)
			}
			result += textBlock.Text
		case "tool_use":
			// Unmarshal as ToolUseContentBlock
			var toolBlock types.ClaudeToolUseContentBlock
			if err := json.Unmarshal(rawContent, &toolBlock); err != nil {
				return "", fmt.Errorf("failed to unmarshal tool_use content: %w", err)
			}
			result += fmt.Sprintf("\n[Tool Use: %s (ID: %s)]\n", toolBlock.Name, toolBlock.ID)
		default:
			result += fmt.Sprintf("\n[Content block %d: type=%s]\n", i, contentBlock.Type)
		}
	}

	return result, nil
}
