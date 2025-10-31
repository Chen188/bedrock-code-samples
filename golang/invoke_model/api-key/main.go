package main

import (
	"context"
	"flag"
	"fmt"
	"log"
	"os"

	"github.com/aws/aws-sdk-go-v2/config"
	"github.com/aws/aws-sdk-go-v2/service/bedrockruntime"
	"github.com/chen188/bedrock-code-samples/golang/invoke_model/types"
)

func main() {
	// go run .
	apiKey := flag.String("api-key", os.Getenv("AWS_BEARER_TOKEN_BEDROCK"), "AWS Bedrock API key (optional, defaults to AWS_BEARER_TOKEN_BEDROCK env var)")
	region := flag.String("region", types.DefaultRegion, "AWS region (optional, defaults to us-east-1)")
	modelID := flag.String("model", types.ClaudeModelIDs["claude-4.5-haiku"], "Model ID to use (optional, defaults to Claude 3.7 Sonnet)")
	prompt := flag.String("prompt", "Hello, how are you today?", "Prompt to send to Claude (optional, uses default prompt if not provided)")
	flag.Parse()

	// Set API key from flag
	if *apiKey != "" {
		os.Setenv("AWS_BEARER_TOKEN_BEDROCK", *apiKey)
	} else if os.Getenv("AWS_BEARER_TOKEN_BEDROCK") == "" {
		log.Fatal("API key required: use -api-key flag or set AWS_BEARER_TOKEN_BEDROCK environment variable")
	}

	ctx := context.Background()
	cfg, err := config.LoadDefaultConfig(ctx, config.WithRegion(*region))
	if err != nil {
		log.Fatalf("failed to load AWS config: %v", err)
	}

	bedrockClient := bedrockruntime.NewFromConfig(cfg)
	wrapper := types.NewInvokeModelWrapper(bedrockClient, *modelID)

	// Non-streaming mode
	log.Println("Using non-streaming mode...")
	response, err := InvokeClaude(wrapper, ctx, *prompt)
	if err != nil {
		log.Fatalf("failed to invoke Claude: %v", err)
	} else {
		fmt.Printf("Claude response: %s", response.Content)
	}
}
