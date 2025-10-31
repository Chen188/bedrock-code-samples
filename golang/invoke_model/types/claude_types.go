package types

import (
	"encoding/json"

	"github.com/aws/aws-sdk-go-v2/service/bedrockruntime"
)

var ClaudeModelIDs = map[string]string{
	"claude-3.7-sonnet":        "us.anthropic.claude-3-7-sonnet-20250219-v1:0",
	"claude-4.1-opus":          "us.anthropic.claude-opus-4-1-20250805-v1:0",
	"claude-4.0-sonnet":        "us.anthropic.claude-sonnet-4-20250514-v1:0",
	"claude-4.5-haiku":         "us.anthropic.claude-haiku-4-5-20251001-v1:0",
	"claude-4.5-sonnet":        "us.anthropic.claude-sonnet-4-5-20250929-v1:0",
	"claude-4.5-sonnet-global": "global.anthropic.claude-sonnet-4-5-20250929-v1:0",
}

const DefaultRegion = "us-east-1"

// InvokeModelWrapper encapsulates Amazon Bedrock actions used in the examples.
// It contains a Bedrock Runtime client that is used to invoke foundation models.
type InvokeModelWrapper struct {
	BedrockRuntimeClient *bedrockruntime.Client
	ModelID              string
}

// NewInvokeModelWrapper creates a new InvokeModelWrapper with the given client and model ID.
func NewInvokeModelWrapper(client *bedrockruntime.Client, modelID string) *InvokeModelWrapper {
	if modelID == "" {
		modelID = ClaudeModelIDs["claude-4.5-haiku"]
	}
	return &InvokeModelWrapper{
		BedrockRuntimeClient: client,
		ModelID:              modelID,
	}
}

// Each model provider has their own individual request and response formats.
// For the format, ranges, and default values for Anthropic Claude, refer to:
// https://docs.aws.amazon.com/bedrock/latest/userguide/model-parameters-claude.html

type ClaudeRequest struct {
	AnthropicVersion string          `json:"anthropic_version"`
	Messages         []ClaudeMessage `json:"messages"`
	MaxTokens        int             `json:"max_tokens"`
	Temperature      float64         `json:"temperature,omitempty"`
	StopSequences    []string        `json:"stop_sequences,omitempty"`
	Thinking         *ClaudeThinking `json:"thinking,omitempty"`
	Tools            []ClaudeTool    `json:"tools,omitempty"`
	AnthropicBetas   []string        `json:"anthropic_betas,omitempty"`
}

type ClaudeMessage struct {
	Role    string      `json:"role"`
	Content interface{} `json:"content"`
}

// ClaudeContentBlock is a generic container for determining content block type
type ClaudeContentBlock struct {
	Type string `json:"type"`
}

// ClaudeTextContentBlock represents a text content block
type ClaudeTextContentBlock struct {
	Type string `json:"type"` // "text"
	Text string `json:"text"`
}

// ClaudeImageContentBlock represents an image content block
type ClaudeImageContentBlock struct {
	Type   string             `json:"type"` // "image"
	Source *ClaudeImageSource `json:"source"`
}

// ClaudeToolUseContentBlock represents a tool use content block
type ClaudeToolUseContentBlock struct {
	Type  string      `json:"type"` // "tool_use"
	ID    string      `json:"id"`
	Name  string      `json:"name"`
	Input interface{} `json:"input"`
}

type ClaudeImageSource struct {
	Type      string `json:"type"`
	MediaType string `json:"media_type"`
	Data      string `json:"data"`
}

type ClaudeThinking struct {
	Type         string `json:"type"`
	BudgetTokens int    `json:"budget_tokens"`
}

type ClaudeTool struct {
	Name        string                `json:"name"`
	Description string                `json:"description"`
	InputSchema ClaudeToolInputSchema `json:"input_schema"`
}

type ClaudeToolInputSchema struct {
	Type       string                             `json:"type"`
	Properties map[string]ClaudeToolInputProperty `json:"properties"`
	Required   []string                           `json:"required"`
}

type ClaudeToolInputProperty struct {
	Type string `json:"type"`
}

// ClaudeResponse represents a direct message response
type ClaudeResponse struct {
	ID           string            `json:"id"`
	Type         string            `json:"type"`
	Role         string            `json:"role"`
	Model        string            `json:"model"`
	Content      []json.RawMessage `json:"content"`
	StopReason   *string           `json:"stop_reason"`
	StopSequence *string           `json:"stop_sequence"`
	Usage        Usage             `json:"usage"`
}

// Streaming event types

// ClaudeOutputMessageStartEvent is sent at the beginning of a streaming response
type ClaudeOutputMessageStartEvent struct {
	Type    string          `json:"type"` // "message_start"
	Message *ClaudeResponse `json:"message"`
}

// ClaudeOutputContentBlockStartEvent is sent when a new content block begins
type ClaudeOutputContentBlockStartEvent struct {
	Type         string             `json:"type"` // "content_block_start"
	Index        int                `json:"index"`
	ContentBlock ClaudeContentBlock `json:"content_block"`
}

// ClaudeOutputContentBlockDeltaEvent contains incremental content updates
type ClaudeOutputContentBlockDeltaEvent struct {
	Type  string                        `json:"type"` // "content_block_delta"
	Index int                           `json:"index"`
	Delta ClaudeOutputContentBlockDelta `json:"delta"`
}

// ClaudeOutputContentBlockDelta is a generic container for determining delta type
type ClaudeOutputContentBlockDelta struct {
	Type        string `json:"type"`
	Text        string `json:"text,omitempty"`         // For text_delta
	PartialJSON string `json:"partial_json,omitempty"` // For input_json_delta
}

// ClaudeOutputTextDelta represents incremental text content
type ClaudeOutputTextDelta struct {
	Type string `json:"type"` // "text_delta"
	Text string `json:"text"`
}

// ClaudeOutputToolInputJSONDelta represents incremental tool input JSON
type ClaudeOutputToolInputJSONDelta struct {
	Type        string `json:"type"` // "input_json_delta"
	PartialJSON string `json:"partial_json"`
}

// ClaudeOutputContentBlockStopEvent is sent when a content block ends
type ClaudeOutputContentBlockStopEvent struct {
	Type  string `json:"type"` // "content_block_stop"
	Index int    `json:"index"`
}

// ClaudeOutputMessageDeltaEvent contains final message metadata
type ClaudeOutputMessageDeltaEvent struct {
	Type  string                   `json:"type"` // "message_delta"
	Delta ClaudeOutputMessageDelta `json:"delta"`
	Usage Usage                    `json:"usage"`
}

// ClaudeOutputMessageDelta contains the final stop reason
type ClaudeOutputMessageDelta struct {
	StopReason   string  `json:"stop_reason"`
	StopSequence *string `json:"stop_sequence"`
}

// ClaudeOutputMessageStopEvent is the final event with metrics
type ClaudeOutputMessageStopEvent struct {
	Type    string                         `json:"type"` // "message_stop"
	Metrics *ClaudeOutputInvocationMetrics `json:"amazon-bedrock-invocationMetrics,omitempty"`
}

// ClaudeOutputInvocationMetrics contains metrics from Amazon Bedrock
type ClaudeOutputInvocationMetrics struct {
	InputTokenCount   int `json:"inputTokenCount"`
	OutputTokenCount  int `json:"outputTokenCount"`
	InvocationLatency int `json:"invocationLatency"`
	FirstByteLatency  int `json:"firstByteLatency"`
}

// ClaudeOutputStreamEvent is a generic container for determining event type
type ClaudeOutputStreamEvent struct {
	Type string `json:"type"`
}

type Usage struct {
	InputTokens              int `json:"input_tokens"`
	CacheCreationInputTokens int `json:"cache_creation_input_tokens"`
	CacheReadInputTokens     int `json:"cache_read_input_tokens"`
	OutputTokens             int `json:"output_tokens"`
}
