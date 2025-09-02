package main

import (
	"go-mcts/ai"
	"go-mcts/mcts"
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
	inputImage := "examples/tesla_fsd.jpg"
	gemini := ai.NewGeminiAIBackend()
	mcts.RunMCTS(gemini, question, inputImage, seedAnswer)
}

func main() {
	gemini := ai.NewGeminiAIBackend()
	mcts.Experiment2(gemini)
}
