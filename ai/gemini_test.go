package ai

import (
	"context"
	"errors"
	"testing"

	"google.golang.org/genai"
)

type fakeGenerativeModel struct {
	generateContentResp *genai.GenerateContentResponse
	generateContentErr  error
}

func (f *fakeGenerativeModel) GenerateContent(_ context.Context, _ ...genai.Part) {
}

func TestNewGeminiAIBackend(t *testing.T) {
	backend := NewGeminiAIBackend().(*GeminiAIBackend)
	if backend.model != "gemma-3n-e2b-it" {
		t.Error("incorrect default model")
	}
	if backend.generateContentFunc == nil {
		t.Error("default generateContentFunc should be set")
	}
}

func TestGeminiAIBackend_GetCompletion(t *testing.T) {
	g := &GeminiAIBackend{
		model: "test-model",
		generateContentFunc: func(ctx context.Context, modelName string, parts []*genai.Content) (string, error) {
			return "test response", nil
		},
	}
	got, err := g.GetCompletion("test prompt")
	if err != nil {
		t.Fatal("completion should not have return err")
	}
	if got != "test response" {
		t.Fatalf("expected %s, received %s", "test response", got)
	}
}

func TestGeminiAIBackend_GetCompletionWithImage(t *testing.T) {
	tests := []struct {
		name                string
		prompt              string
		imageBytes          []byte
		imageType           string
		generateContendFunc func(ctx context.Context, modelName string, parts []*genai.Content) (string, error)
		wantText            string
		wantErr             bool
	}{
		{
			name:   "success without image",
			prompt: "Hello",
			generateContendFunc: func(ctx context.Context, modelName string, parts []*genai.Content) (string, error) {
				return "world", nil
			},
			wantText: "world",
			wantErr:  false,
		},
		{
			name:       "success with image",
			prompt:     "analyze this image",
			imageBytes: []byte{1, 2, 3},
			imageType:  "image/jpeg",
			generateContendFunc: func(ctx context.Context, modelName string, parts []*genai.Content) (string, error) {
				return "good image", nil
			},
			wantText: "good image",
			wantErr:  false,
		},
		{
			name:   "error on text generation",
			prompt: "should error",
			generateContendFunc: func(ctx context.Context, modelName string, parts []*genai.Content) (string, error) {
				return "", errors.New("failed")
			},
			wantText: "",
			wantErr:  true,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			g := &GeminiAIBackend{
				model:               "test-model",
				generateContentFunc: tt.generateContendFunc,
			}
			got, err := g.GetCompletionWithImage(tt.prompt, tt.imageBytes, tt.imageType)
			if (err != nil) != tt.wantErr {
				t.Errorf("GetCompletionWithImage() error = %v, wantErr %v", err, tt.wantErr)
				return
			}
			if got != tt.wantText {
				t.Errorf("expected %s, but received %s", tt.wantText, got)
			}
		})
	}
}
