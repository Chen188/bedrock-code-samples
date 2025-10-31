package main

import (
	"context"
	"encoding/json"
	"fmt"

	"github.com/aws/aws-sdk-go-v2/aws"
	awsmiddleware "github.com/aws/aws-sdk-go-v2/aws/middleware"
	"github.com/aws/aws-sdk-go-v2/service/bedrockruntime"
	awstypes "github.com/aws/aws-sdk-go-v2/service/bedrockruntime/types"
	"github.com/chen188/bedrock-code-samples/golang/invoke_model/types"
)

// InvokeClaudeStream invokes Anthropic Claude on Amazon Bedrock with streaming enabled.
// It prints response chunks to stdout as they arrive.
func InvokeClaudeStream(wrapper *types.InvokeModelWrapper, ctx context.Context, prompt string) error {
	if prompt == "" {
		return fmt.Errorf("prompt cannot be empty")
	}
	if wrapper.BedrockRuntimeClient == nil {
		return fmt.Errorf("BedrockRuntimeClient is not initialized")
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
		return fmt.Errorf("failed to marshal request: %w", err)
	}

	output, err := wrapper.BedrockRuntimeClient.InvokeModelWithResponseStream(ctx,
		&bedrockruntime.InvokeModelWithResponseStreamInput{
			ModelId:     aws.String(wrapper.ModelID),
			ContentType: aws.String("application/json"),
			Body:        body,
		})
	if err != nil {
		return fmt.Errorf("failed to invoke model with streaming: %w", err)
	}

	// Log request ID and response metadata if available
	if requestID, ok := awsmiddleware.GetRequestIDMetadata(output.ResultMetadata); ok && requestID != "" {
		fmt.Printf("Request ID: %s\n", requestID)
	}

	// Process the stream
	stream := output.GetStream()
	defer stream.Close()

	for event := range stream.Events() {
		switch e := event.(type) {
		case *awstypes.ResponseStreamMemberChunk:
			// First, determine the event type
			var streamEvent types.ClaudeOutputStreamEvent
			if err := json.Unmarshal(e.Value.Bytes, &streamEvent); err != nil {
				return fmt.Errorf("failed to unmarshal stream event: %w", err)
			}

			// fmt.Printf("%s", e.Value.Bytes)

			// Handle each event type appropriately
			switch streamEvent.Type {
			case "message_start":
				var event types.ClaudeOutputMessageStartEvent
				if err := json.Unmarshal(e.Value.Bytes, &event); err != nil {
					return fmt.Errorf("failed to unmarshal message_start: %w", err)
				}
				fmt.Printf("[Message started, Model: %s]\n", event.Message.Model)

			case "content_block_start":
				// First unmarshal to get the type
				var rawEvent map[string]interface{}
				if err := json.Unmarshal(e.Value.Bytes, &rawEvent); err != nil {
					return fmt.Errorf("failed to unmarshal content_block_start: %w", err)
				}

				contentBlock := rawEvent["content_block"].(map[string]interface{})
				blockType := contentBlock["type"].(string)

				// Handle different content block types
				switch blockType {
				case "text":
					// Text block started
					fmt.Print(contentBlock["text"].(string))
				case "tool_use":
					// Re-marshal and unmarshal to get the full tool block
					blockBytes, _ := json.Marshal(contentBlock)
					var toolBlock types.ClaudeToolUseContentBlock
					if err := json.Unmarshal(blockBytes, &toolBlock); err != nil {
						return fmt.Errorf("failed to unmarshal tool_use block: %w", err)
					}
					fmt.Printf("\n[Tool use started: %s (ID: %s)]\n", toolBlock.Name, toolBlock.ID)
				}

			case "content_block_delta":
				var event types.ClaudeOutputContentBlockDeltaEvent
				if err := json.Unmarshal(e.Value.Bytes, &event); err != nil {
					return fmt.Errorf("failed to unmarshal content_block_delta: %w", err)
				}

				// Handle different delta types
				switch event.Delta.Type {
				case "text_delta":
					// Print the incremental text as it arrives
					fmt.Print(event.Delta.Text)

				case "input_json_delta":
					// Print the incremental JSON as it arrives
					fmt.Print(event.Delta.PartialJSON)
				}

			case "content_block_stop":
				var event types.ClaudeOutputContentBlockStopEvent
				if err := json.Unmarshal(e.Value.Bytes, &event); err != nil {
					return fmt.Errorf("failed to unmarshal content_block_stop: %w", err)
				}
				// Content block ended

			case "message_delta":
				var event types.ClaudeOutputMessageDeltaEvent
				if err := json.Unmarshal(e.Value.Bytes, &event); err != nil {
					return fmt.Errorf("failed to unmarshal message_delta: %w", err)
				}
				fmt.Printf("\n[Stop reason: %s, Output tokens: %d]\n", event.Delta.StopReason, event.Usage.OutputTokens)

			case "message_stop":
				var event types.ClaudeOutputMessageStopEvent
				if err := json.Unmarshal(e.Value.Bytes, &event); err != nil {
					return fmt.Errorf("failed to unmarshal message_stop: %w", err)
				}
				if event.Metrics != nil {
					fmt.Printf("[Metrics - Input: %d tokens, Output: %d tokens, Latency: %dms, First byte: %dms]\n",
						event.Metrics.InputTokenCount,
						event.Metrics.OutputTokenCount,
						event.Metrics.InvocationLatency,
						event.Metrics.FirstByteLatency)
				}

			default:
				fmt.Printf("[Unknown event type: %s]\n", streamEvent.Type)
			}

		default:
			// Handle other AWS event types if needed
			fmt.Printf("Received AWS event: %T\n", e)
		}
	}

	fmt.Println() // New line after streaming completes

	if err := stream.Err(); err != nil {
		return fmt.Errorf("stream error: %w", err)
	}

	return nil
}
