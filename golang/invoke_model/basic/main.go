package main

import (
	"context"
	"flag"
	"fmt"
	"log"

	"github.com/aws/aws-sdk-go-v2/config"
	"github.com/aws/aws-sdk-go-v2/service/bedrockruntime"
	"github.com/chen188/bedrock-code-samples/golang/invoke_model/types"
)

func main() {
	// go run .
	stream := flag.Bool("stream", false, "Use streaming mode (optional)")
	region := flag.String("region", types.DefaultRegion, "AWS region (optional, defaults to us-east-1)")
	modelID := flag.String("model", types.ClaudeModelIDs["claude-4.5-haiku"], "Model ID to use (optional, defaults to Claude 3.7 Sonnet)")
	prompt := flag.String("prompt", "Hello, how are you today?", "Prompt to send to Claude (optional, uses default prompt if not provided)")
	flag.Parse()

	ctx := context.Background()
	cfg, err := config.LoadDefaultConfig(ctx, config.WithRegion(*region))
	if err != nil {
		log.Fatalf("failed to load AWS config: %v", err)
	}

	bedrockClient := bedrockruntime.NewFromConfig(cfg)
	wrapper := types.NewInvokeModelWrapper(bedrockClient, *modelID)

	if *stream {
		// Streaming mode
		log.Println("Using streaming mode...")
		if err := InvokeClaudeStream(wrapper, ctx, *prompt); err != nil {
			log.Fatalf("failed to invoke Claude with streaming: %v", err)
		}
	} else {
		// Non-streaming mode
		log.Println("Using non-streaming mode...")
		response, err := InvokeClaude(wrapper, ctx, *prompt)
		if err != nil {
			log.Fatalf("failed to invoke Claude: %v", err)
		}
		fmt.Println("Claude response:", response)
	}
}
