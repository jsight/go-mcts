package mcts

import (
	"errors"
	"fmt"
	"go-mcts/ai"
	"go-mcts/util"
	"image"
	"math"
	"math/rand"
	"regexp"
	"strconv"
)

var maxChildren = 4

type Node struct {
	Question               string  `json:"question"`
	InputImageFilename     string  `json:"inputImageFilename"`
	Answer                 string  `json:"answer"`
	CritiqueOfParentAnswer string  `json:"critiqueOfParentAnswer"`
	RatingAnswer           string  `json:"ratingAnswer"`
	AnswerImageFilename    string  `json:"answerImageFilename"`
	Parent                 *Node   `json:"-"`
	Children               []*Node `json:"children"`
	Visits                 int     `json:"visits"`
	Value                  float64 `json:"value"`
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
	return len(n.Children) == maxChildren
}

func (n *Node) bestChild(explorationWeight float64) *Node {
	if explorationWeight == 0 {
		explorationWeight = 0.41
	}
	choicesWeights := make([]float64, len(n.Children))
	for i, child := range n.Children {
		weight := float64(0)
		if child.Visits == 0 {
			weight = math.Inf(1)
		} else {
			weight = (float64(child.Value) / float64(child.Visits)) + float64(explorationWeight)*math.Sqrt(2*math.Log(float64(n.Visits)/float64(child.Visits)))
		}
		choicesWeights[i] = weight
	}
	return n.Children[indexOfLargestNum(choicesWeights)]
}

func (n *Node) mostVisitedChild() *Node {
	var mostVisitedChild *Node
	for _, c := range n.Children {
		if mostVisitedChild == nil || c.Visits > mostVisitedChild.Visits {
			mostVisitedChild = c
		}
	}
	return mostVisitedChild
}

func (n *Node) addChild(child *Node) {
	n.Children = append(n.Children, child)
}

type RenderResponse func(responseText string, inputFilename string) (outputFilename string, err error)

type MCTS struct {
	aiClient           ai.AIBackend
	Question           string         `json:"question"`
	InputImageFilename string         `json:"imageFilename"`
	SeedAnswers        []string       `json:"seedAnswers"`
	Iterations         int            `json:"iterations"`
	Root               *Node          `json:"root"`
	RenderResponse     RenderResponse `json:"-"`
}

func (mcts *MCTS) search() MCTSResult {
	for i := range mcts.Iterations {
		fmt.Printf("Iteration %d/%d\n", (i + 1), mcts.Iterations)
		node := mcts.selectNode(mcts.Root)
		fmt.Printf("Selected node: %v\n", node.Answer)
		if !node.isFullyExpanded() {
			node = mcts.expand(node)
		}
		reward := mcts.simulate(node)
		fmt.Printf("Simulated Reward: %v\n", reward)
		mcts.backpropagate(node, reward)
	}
	fmt.Printf("Visits to most visited child: %d\n", mcts.Root.mostVisitedChild().Visits)
	mostVisitedChild := mcts.Root.mostVisitedChild()
	return MCTSResult{
		MCTS:                  *mcts,
		FinalAnswer:           mostVisitedChild.Answer,
		FinalRenderedFilename: mostVisitedChild.AnswerImageFilename,
	}
}

func (mcts *MCTS) simulate(node *Node) float64 {
	var ratingString string
	var err error
	if node.AnswerImageFilename != "" {
		image, imageType, err := util.LoadImage(node.AnswerImageFilename)
		if err != nil {
			panic(err)
		}
		imageBytes, imageMimeType, err := util.ImageToBytesAndMimeType(image, imageType)
		if err != nil {
			panic(err)
		}

		ratingString, err = mcts.aiClient.
			GetCompletionWithImage(getRateAnswerPrompt(mcts.Question, node.Answer), imageBytes, imageMimeType)
		if err != nil {
			panic(err)
		}
		node.RatingAnswer = ratingString
	} else {
		ratingString, err = mcts.aiClient.GetCompletion(getRateAnswerPrompt(mcts.Question, node.Answer))
		if err != nil {
			panic(err)
		}
		node.RatingAnswer = ratingString
	}
	ratingInt, err := extractRatingFromAnswer(ratingString)
	if err != nil {
		panic(err)
	}
	return float64(ratingInt) / 100
}

func (mcts *MCTS) backpropagate(node *Node, reward float64) {
	for node != nil {
		node.Visits++
		node.Value += reward
		node = node.Parent
	}
}

func (mcts *MCTS) selectNode(node *Node) *Node {
	for node.isFullyExpanded() && node.Children != nil {
		node = node.bestChild(0)
	}
	return node
}

func (mcts *MCTS) expand(node *Node) *Node {
	for range maxChildren - len(node.Children) {
		var err error
		childNode := &Node{
			Question:           mcts.Question,
			Answer:             node.Answer,
			InputImageFilename: node.InputImageFilename,
			Parent:             node,
			Children:           make([]*Node, 0),
		}
		node.addChild(childNode)

		var inputImage image.Image
		var imageBytes []byte
		var imageMimeType string
		if mcts.InputImageFilename != "" {
			var imageType string
			inputImage, imageType, err = util.LoadImage(mcts.InputImageFilename)
			if err != nil {
				panic(err)
			}
			imageBytes, imageMimeType, err = util.ImageToBytesAndMimeType(inputImage, imageType)
			if err != nil {
				panic(err)
			}
		}

		var critique string
		if imageBytes != nil {
			critique, err = mcts.aiClient.GetCompletionWithImage(getCritiquePrompt(mcts.Question, childNode.Answer), imageBytes, imageMimeType)
		} else {
			critique, err = mcts.aiClient.GetCompletion(getCritiquePrompt(mcts.Question, childNode.Answer))
		}
		if err != nil {
			panic(err)
		}
		childNode.CritiqueOfParentAnswer = critique

		var improvedAnswer string
		if imageBytes != nil {
			improvedAnswer, err = mcts.aiClient.GetCompletionWithImage(getImproveAnswerPrompt(mcts.Question, childNode.Answer, critique), imageBytes, imageMimeType)
		} else {
			improvedAnswer, err = mcts.aiClient.GetCompletion(getImproveAnswerPrompt(mcts.Question, childNode.Answer, critique))
		}
		if err != nil {
			panic(err)
		}

		if imageBytes != nil {
			outputFilename, err := mcts.RenderResponse(improvedAnswer, node.InputImageFilename)
			if err != nil {
				panic(err)
			}
			childNode.AnswerImageFilename = outputFilename
		}

		childNode.Answer = improvedAnswer
	}
	return node.Children[rand.Intn(len(node.Children))]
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

type MCTSResult struct {
	MCTS                  MCTS   `json:"mcts"`
	FinalAnswer           string `json:"finalAnswer"`
	FinalRenderedFilename string `json:"finalRenderedFilename"`
}

func RunMCTS(ai ai.AIBackend, question string, inputImageFilename string, seedAnswer string, renderResponseFunc RenderResponse) MCTSResult {
	mcts := &MCTS{
		aiClient:           ai,
		Question:           question,
		InputImageFilename: inputImageFilename,
		SeedAnswers:        []string{seedAnswer},
		Iterations:         15,
		RenderResponse:     renderResponseFunc,
		Root: &Node{
			Question:           question,
			InputImageFilename: inputImageFilename,
			Answer:             seedAnswer,
		},
	}
	finalResult := mcts.search()
	return finalResult
}
