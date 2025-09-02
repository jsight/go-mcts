package ai

import (
	"context"

	"google.golang.org/genai"
)

type GeminiAIBackend struct {
	model               string
	generateContentFunc func(ctx context.Context, modelName string, parts []*genai.Content) (string, error)
}

func (g *GeminiAIBackend) GetCompletion(prompt string) (string, error) {
	return g.GetCompletionWithImage(prompt, nil, "")
}

func (g *GeminiAIBackend) GetCompletionWithImage(prompt string, imagebytes []byte, imagetype string) (string, error) {
	ctx := context.Background()

	parts := make([]*genai.Part, 0)
	if imagebytes != nil {
		parts = append(parts, genai.NewPartFromBytes(imagebytes, imagetype))
	}
	parts = append(parts, genai.NewPartFromText(prompt))

	contents := []*genai.Content{
		genai.NewContentFromParts(parts, genai.RoleUser),
	}
	// result, err := models.GenerateContent(
	result, err := g.generateContentFunc(
		ctx,
		g.model,
		contents,
	)
	if err != nil {
		return "", err
	}
	return result, nil
}

func NewGeminiAIBackend(modelName string) AIBackend {
	if modelName == "" {
		modelName = "gemma-3n-e2b-it"
	}
	return &GeminiAIBackend{
		model: modelName,
		//"gemini-2.5-flash",
		generateContentFunc: func(ctx context.Context, modelName string, parts []*genai.Content) (string, error) {
			client, err := genai.NewClient(ctx, nil)
			if err != nil {
				return "", err
			}
			resp, err := client.Models.GenerateContent(ctx, modelName, parts, nil)
			if err != nil {
				return "", err
			}
			return resp.Text(), nil
		},
	}
}
