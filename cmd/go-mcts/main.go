package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"go-mcts/ai"
	"go-mcts/boundingboxes"
	"go-mcts/boundingboxes/gemini"
	"go-mcts/mcts"
	"go-mcts/util"
	"os"
	"path/filepath"
	"strings"
)

func processImageTest() {
	question := `
Respond in the following format:
<alltext>
... in here, include all text that you were able to read in the image
</alltext>
<boundingBoxes>` +
		"\n```json\n" +
		`[{
        "box_2d": [532, 436, 780, 450],
        "label": "Autopilot Computer: Full self-driving computer"
    },
    {
        "box_2d": [532, 452, 780, 466],
        "label": "Additional Vehicle Vehicle Information Information"
    },
    {
        "box_2d": [532, 478, 780, 492],
        "label": "Full Self Driving Capability Included"
    },
    {
        "box_2d": [532, 492, 780, 506],
        "label": "Standard Connectivity"
    }]` +
		"\n```" +
		"\n</boundingBoxes>" + `

Give the bounding boxes for the objects. Never return masks. 
Output a JSON list of bounding boxes where each entry contains the 2D bounding box in the key "box_2d", 
and the text label in the key "label". 

Use descriptive labels. When a full self driving computer is mentioned, read the version at the end. If no version
is specified, assume version 2.5 or less.

Read the literal text and map it to a consistent label. Use these specific labels for the Autopilot computer or full self driving computer version:
	- Hardware version < 2.5 (this is the default if no number is present)
	- Full Self-Driving Computer 3
	- Full Self-Driving Computer 4

If you see "Full Self Driving Capability" make sure to label this section with the label "Full Self Driving Capability Included".

Be sure to include everything relevant to this and use the specific labels mentioned above.

Perform the following label translations as well:
	'Autopilot Computer: Full self-driving computer 3' -> 'Autopilot Computer: Full self-driving computer 3'
	'Autopilot Computer: Full self-driving computer 4' -> 'Autopilot Computer: Full self-driving computer 4'
	'Autopilot Computer: Full self-driving computer' -> 'Autopilot Computer: Full self-driving computer 2.5 or less'
`
	seedAnswer := "The moon is made of cheese"
	inputImageFilename := "examples/tesla_fsd.jpg"
	model := "gemini-2.0-flash-lite"
	geminiAI := ai.NewGeminiAIBackend(model)

	renderResponseFunc := func(responseText string, inputFilename string) (outputFilename string, err error) {
		aiJson, err := gemini.GetJsonFromGeminiResponse(responseText)
		if err != nil {
			return "", fmt.Errorf("failed to parse json from response: %s", responseText)
		}
		inputImage, _, err := util.LoadImage(inputFilename)
		if err != nil {
			return "", fmt.Errorf("failed to load image from filename %s, due to %w", inputFilename, err)
		}
		outputBoundingBoxes, err := gemini.GetBoundingBoxesFromGeminiJSON(aiJson, inputImage.Bounds().Dy(), inputImage.Bounds().Dx())
		if err != nil {
			fmt.Printf("failed to parse bounding boxes from response: %s\n", responseText)
			return inputFilename, nil
		}
		f, err := os.CreateTemp("", "*.jpeg")
		if err != nil {
			return "", err
		}
		outputFilename = f.Name()
		f.Close()
		fmt.Println("Rendered filename: " + outputFilename)
		boundingboxes.RenderBoundingBoxes(inputFilename, outputFilename, outputBoundingBoxes)
		return outputFilename, nil
	}

	result := mcts.RunMCTS(geminiAI, question, inputImageFilename, seedAnswer, renderResponseFunc)
	fmt.Println()
	fmt.Println()
	fmt.Println(result.FinalAnswer)
	fmt.Printf("Final filename: %s\n", result.FinalRenderedFilename)
}

func main() {
	var outputDir string
	var inputQuestion string
	var inputImageFilename string

	flag.StringVar(&outputDir, "outputDir", "", "Report directory")
	flag.StringVar(&inputQuestion, "inputQuestion", "", "Input Question")
	flag.StringVar(&inputImageFilename, "inputImageFilename", "", "Input Image Filename (optional)")
	flag.Parse()

	if strings.TrimSpace(inputQuestion) == "" {
		panic("inputQuestion is required")
	}

	outputDir = strings.TrimSpace(outputDir)
	if outputDir == "" {
		panic("outputDir is required")
	}

	geminiBackend := ai.NewGeminiAIBackend("")
	result := mcts.RunMCTS(geminiBackend, inputQuestion, inputImageFilename, "I think there are B Zs", nil)
	fmt.Println("-------------------")
	fmt.Println()
	fmt.Println()
	fmt.Println(result.FinalAnswer)

	outputJSONFilename := filepath.Join(outputDir, "report.json")
	outputJSON, err := os.Create(outputJSONFilename)
	if err != nil {
		panic(err)
	}
	defer outputJSON.Close()
	encoder := json.NewEncoder(outputJSON)
	err = encoder.Encode(result)
	if err != nil {
		panic(err)
	}
	fmt.Printf("Report generated at %s\n", outputJSONFilename)

	// mcts.Experiment2(gemini)
	// processImageTest()
}
