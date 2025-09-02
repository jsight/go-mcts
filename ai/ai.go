package ai

type AIBackend interface {
	GetCompletion(prompt string) (string, error)
	GetCompletionWithImage(prompt string, imagebytes []byte, imagetype string) (string, error)
}
