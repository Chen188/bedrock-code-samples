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
// provided in the request body. Returns the parsed response or an error.
func InvokeClaude(wrapper *types.InvokeModelWrapper, ctx context.Context, prompt string) (*types.ClaudeResponse, error) {
	// Validate input parameters
	if prompt == "" {
		return nil, fmt.Errorf("prompt cannot be empty")
	}
	if wrapper.BedrockRuntimeClient == nil {
		return nil, fmt.Errorf("BedrockRuntimeClient is not initialized")
	}

	// Build request body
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
	})
	if err != nil {
		return nil, fmt.Errorf("failed to marshal request: %w", err)
	}

	// Invoke the model
	output, err := wrapper.BedrockRuntimeClient.InvokeModel(ctx, &bedrockruntime.InvokeModelInput{
		ModelId:     aws.String(wrapper.ModelID),
		ContentType: aws.String("application/json"),
		Body:        body,
	})
	if err != nil {
		return nil, fmt.Errorf("failed to invoke model: %w", err)
	}

	// Log request ID if available
	if requestID, ok := awsmiddleware.GetRequestIDMetadata(output.ResultMetadata); ok && requestID != "" {
		fmt.Printf("Request ID: %s\n", requestID)
	}

	// Parse response body
	var response types.ClaudeResponse
	if err := json.Unmarshal(output.Body, &response); err != nil {
		return nil, fmt.Errorf("failed to unmarshal response: %w", err)
	}

	return &response, nil
}
