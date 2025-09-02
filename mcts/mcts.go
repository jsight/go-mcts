package mcts

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"go-mcts/ai"
	"go-mcts/boundingboxes"
	"image"
	"image/jpeg"
	"math"
	"math/rand"
	"regexp"
	"strconv"
)

var maxChildren = 3

type Node struct {
	question            string
	inputImageFilename  string
	answer              string
	answerImageFilename string
	parent              *Node
	children            []*Node
	visits              int
	value               float64
}

func indexOfLargestNum(nums []float64) int {
	if len(nums) == 0 {
		return -1
	}
	maxVal := math.Inf(-1)
	maxIndex := 0
	for i, val := range nums {
		if val > maxVal {
			maxVal = val
			maxIndex = i
		}
	}
	return maxIndex
}

func (n *Node) isFullyExpanded() bool {
	return len(n.children) == maxChildren
}

func (n *Node) bestChild(explorationWeight float64) *Node {
	if explorationWeight == 0 {
		explorationWeight = 0.41
	}
	choicesWeights := make([]float64, len(n.children))
	for i, child := range n.children {
		weight := float64(0)
		if child.visits == 0 {
			weight = math.Inf(1)
		} else {
			weight = (float64(child.value) / float64(child.visits)) + float64(explorationWeight)*math.Sqrt(2*math.Log(float64(n.visits)/float64(child.visits)))
		}
		choicesWeights[i] = weight
	}
	return n.children[indexOfLargestNum(choicesWeights)]
}

func (n *Node) mostVisitedChild() *Node {
	var mostVisitedChild *Node
	for _, c := range n.children {
		if mostVisitedChild == nil || c.visits > mostVisitedChild.visits {
			mostVisitedChild = c
		}
	}
	return mostVisitedChild
}

func (n *Node) addChild(child *Node) {
	n.children = append(n.children, child)
}

type MCTS struct {
	aiClient           ai.AIBackend
	question           string
	inputImageFilename string
	seedAnswers        []string
	iterations         int
	root               *Node
}

func (mcts *MCTS) search() string {
	for i := range mcts.iterations {
		fmt.Printf("Iteration %d/%d\n", (i + 1), mcts.iterations)
		node := mcts.selectNode(mcts.root)
		fmt.Printf("Selected node: %v\n", node.answer)
		if !node.isFullyExpanded() {
			node = mcts.expand(node)
			fmt.Printf("Expanded node: %v\n", node.answer)
		}
		reward := mcts.simulate(node)
		fmt.Printf("Simulated Reward: %v\n", reward)
		mcts.backpropagate(node, reward)
	}
	fmt.Printf("Visits to most visited child: %d\n", mcts.root.mostVisitedChild().visits)
	return mcts.root.mostVisitedChild().answer
}

func (mcts *MCTS) simulate(node *Node) float64 {
	var ratingString string
	var err error
	if node.inputImageFilename != "" {
		ratingString, err = mcts.aiClient.GetCompletionWithImage(getRateAnswerPrompt(mcts.question, node.answer), nil, "")
	} else {
		ratingString, err = mcts.aiClient.GetCompletion(getRateAnswerPrompt(mcts.question, node.answer))
	}
	if err != nil {
		panic(err)
	}
	fmt.Printf("Rating result string: %s\n", ratingString)
	ratingInt, err := extractRatingFromAnswer(ratingString)
	if err != nil {
		panic(err)
	}
	return float64(ratingInt) / 100
}

func (mcts *MCTS) backpropagate(node *Node, reward float64) {
	for node != nil {
		node.visits++
		node.value += reward
		node = node.parent
	}
}

func (mcts *MCTS) selectNode(node *Node) *Node {
	for node.isFullyExpanded() && node.children != nil {
		node = node.bestChild(0)
	}
	return node
}

func getJsonFromGeminiResponse(geminiResponse string) (string, error) {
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

type boundingBox struct {
	Coords []int  `json:"box_2d"`
	Label  string `json:"label"`
}

func getBoundingBoxesFromGeminiJSON(jsonText string, imageHeight int, imageWidth int) ([]boundingboxes.BoundingBox, error) {
	var boxes []boundingBox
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

func (mcts *MCTS) expand(node *Node) *Node {
	for range maxChildren - len(node.children) {
		var err error
		childNode := &Node{
			question: mcts.question,
			answer:   node.answer,
			parent:   node,
			children: make([]*Node, 0),
		}
		node.addChild(childNode)

		var inputImage image.Image
		var imageBytes []byte
		var imageMimeType string
		if mcts.inputImageFilename != "" {
			var imageType string
			inputImage, imageType, err = boundingboxes.LoadImage(mcts.inputImageFilename)
			if err != nil {
				panic(err)
			}
			var buf bytes.Buffer
			err = jpeg.Encode(&buf, inputImage, nil)
			if err != nil {
				panic(err)
			}
			imageBytes = buf.Bytes()
			switch imageType {
			case "jpeg":
				imageMimeType = "image/jpeg"
			case "png":
				imageMimeType = "image/png"
			case "webp":
				imageMimeType = "image/webp"
			default:
				panic(fmt.Sprintf("unrecognized image type %v", imageType))
			}
		}

		var critique string
		if imageBytes != nil {
			critique, err = mcts.aiClient.GetCompletionWithImage(getCritiquePrompt(mcts.question, childNode.answer), imageBytes, imageMimeType)
		} else {
			critique, err = mcts.aiClient.GetCompletion(getCritiquePrompt(mcts.question, childNode.answer))
		}
		if err != nil {
			panic(err)
		}
		fmt.Printf("--Critique--\n%s\n", critique)

		var improvedAnswer string
		if imageBytes != nil {
			improvedAnswer, err = mcts.aiClient.GetCompletionWithImage(getImproveAnswerPrompt(mcts.question, childNode.answer, critique), imageBytes, imageMimeType)
		} else {
			improvedAnswer, err = mcts.aiClient.GetCompletion(getImproveAnswerPrompt(mcts.question, childNode.answer, critique))
		}
		if err != nil {
			panic(err)
		}
		fmt.Printf("--Improved Answer--\n%s\n", improvedAnswer)

		if imageBytes != nil {
			aiJson, err := getJsonFromGeminiResponse(improvedAnswer)
			if err != nil {
				fmt.Printf("WARNING: failed to parse json from response: %s\n", improvedAnswer)
			}
			outputBoundingBoxes, err := getBoundingBoxesFromGeminiJSON(aiJson, inputImage.Bounds().Dy(), inputImage.Bounds().Dx())
			if err != nil {
				fmt.Printf("WARNING: failed to parse bounding boxes from response: %s\n", improvedAnswer)
			} else {
				outputFilename := "examples/mcts.jpg"
				boundingboxes.RenderBoundingBoxes(mcts.inputImageFilename, outputFilename, outputBoundingBoxes)
				childNode.answerImageFilename = outputFilename
			}
		}

		childNode.answer = improvedAnswer
	}
	return node.children[rand.Intn(len(node.children))]
}

func getCritiquePrompt(question string, draft_answer string) string {
	return fmt.Sprintf(`
Question: %s
Draft Answer: %s
Please critique the draft answer.
Do a careful assessment of whether the answer is correct or not,
Consider multiple ways of verifying the correctness of the answer.
Do point out every flaw and hold the draft answer to a high standard.
Do provide specific recommendations to improve the answer.
Do think step by step.
Do no provide a revised answer.
`, question, draft_answer)
}

func getImproveAnswerPrompt(question string, draft_answer string, critique string) string {
	return fmt.Sprintf(`
Question: %s
Draft Answer: %s
Critique: %s
Please improve the draft answer based on the critique. Follow this format:
Reasoning Process: <step-by-step reasoning process>
Verification: <verification of the facts>
Final Answer: <the improved and verified answer>
`, question, draft_answer, critique)
}

func getRateAnswerPrompt(question, answer string) string {
	return fmt.Sprintf(`
Question: %s
Answer: %s
As an expert on this topic, please provide a detailed critique of the answer, pointing out every flaw.
Provide only a critique, not a suggested answer.
Then, rate the answer on a scale of 0 to 100.
The response should be in the following format:
Critique: <detailed critique>
Rating: <rating>
`, question, answer)
}

func extractRatingFromAnswer(answer string) (int, error) {
	re, err := regexp.Compile(`Rating:\s*(\d+)`)
	if err != nil {
		panic(err)
	}
	submatches := re.FindStringSubmatch(answer)
	if len(submatches) < 2 {
		return 0, errors.New("could not find rating")
	}
	rating, err := strconv.Atoi(submatches[1])
	if err != nil {
		return 0, err
	}
	if rating > 95 {
		rating = 95
	}
	return rating, nil
}

func RunMCTS(ai ai.AIBackend, question string, inputImageFilename string, seedAnswer string) string {
	mcts := &MCTS{
		aiClient:           ai,
		question:           question,
		inputImageFilename: inputImageFilename,
		seedAnswers:        []string{seedAnswer},
		iterations:         2,
		root: &Node{
			question:           question,
			inputImageFilename: inputImageFilename,
			answer:             seedAnswer,
		},
	}
	fmt.Printf("Initial question: %s\n", question)
	finalResult := mcts.search()
	fmt.Println()
	fmt.Println()
	fmt.Println()
	fmt.Printf("Final Result\n%s\n", finalResult)
	return finalResult
}

func Experiment2(ai ai.AIBackend) {
	question := "How many Rs are in Strawberry?"
	seedAnswer := "There are 42 Rs"
	mcts := &MCTS{
		aiClient:    ai,
		question:    question,
		seedAnswers: []string{seedAnswer},
		iterations:  2,
		root: &Node{
			question: question,
			answer:   seedAnswer,
		},
	}
	fmt.Printf("Initial question: %s\n", question)
	finalResult := mcts.search()
	fmt.Println()
	fmt.Println()
	fmt.Println()
	fmt.Printf("Final Result\n%s\n", finalResult)
}
