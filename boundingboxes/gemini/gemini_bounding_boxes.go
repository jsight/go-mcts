package gemini

import (
	"encoding/json"
	"fmt"
	"go-mcts/boundingboxes"
	"regexp"
)

func GetJsonFromGeminiResponse(geminiResponse string) (string, error) {
	resultRegex, err := regexp.Compile("(?s)```.*?\n(.*)```")
	if err != nil {
		return "", err
	}
	matches := resultRegex.FindStringSubmatch(geminiResponse)
	if len(matches) == 0 {
		return "", fmt.Errorf("failed to detect json data in gemini response: %s", geminiResponse)
	}
	jsonText := matches[1]
	return jsonText, nil
}

type GeminiBoundingBox struct {
	Coords []int  `json:"box_2d"`
	Label  string `json:"label"`
}

func GetBoundingBoxesFromGeminiJSON(jsonText string, imageHeight int, imageWidth int) ([]boundingboxes.BoundingBox, error) {
	var boxes []GeminiBoundingBox
	if err := json.Unmarshal([]byte(jsonText), &boxes); err != nil {
		return nil, fmt.Errorf("failed to parse %s due to %v", jsonText, err)
	}
	outputBoxes := make([]boundingboxes.BoundingBox, len(boxes))
	for idx, box := range boxes {
		if len(box.Coords) != 4 {
			return nil, fmt.Errorf("failed to parse %s due to invalid number of box.Coords: %d", jsonText, len(box.Coords))
		}
		boxCoords := box.Coords
		yMin := int((float32(boxCoords[0]) / 1000) * float32(imageHeight))
		xMin := int((float32(boxCoords[1]) / 1000) * float32(imageWidth))
		yMax := int((float32(boxCoords[2]) / 1000) * float32(imageHeight))
		xMax := int((float32(boxCoords[3]) / 1000) * float32(imageWidth))

		modelAnn := boundingboxes.BoundingBox{
			Label: box.Label,
			TopLeft: boundingboxes.Point{
				X: xMin,
				Y: yMin,
			},
			BottomRight: boundingboxes.Point{
				X: xMax,
				Y: yMax,
			},
		}
		outputBoxes[idx] = modelAnn
	}
	return outputBoxes, nil
}
