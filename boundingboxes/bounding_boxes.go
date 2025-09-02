package boundingboxes

import (
	"fmt"
	"image"
	"image/color"
	"image/jpeg"
	"image/png"
	"mime"
	"os"
	"path/filepath"

	"github.com/fogleman/gg"
	_ "golang.org/x/image/webp"
)

type Point struct {
	X int
	Y int
}

type BoundingBox struct {
	Label       string
	TopLeft     Point
	BottomRight Point
}

func LoadImage(imageFilename string) (image.Image, string, error) {
	imageReader, err := os.Open(imageFilename)
	if err != nil {
		return nil, "", err
	}
	image, imageType, err := image.Decode(imageReader)
	if err != nil {
		return nil, "", err
	}
	return image, imageType, nil
}

func drawBoundingBox(dc *gg.Context, box *BoundingBox) {
	dc.SetColor(color.RGBA{R: 255, A: 255})
	dc.SetLineWidth(3.0)

	w := float64(box.BottomRight.X - box.TopLeft.X)
	h := float64(box.BottomRight.Y - box.TopLeft.Y)
	dc.DrawRectangle(float64(box.TopLeft.X), float64(box.TopLeft.Y), w, h)
	dc.Stroke()

	textBgColor := color.RGBA{R: 255, A: 255}
	padding := 5.0
	textX, textY := float64(box.TopLeft.X), float64(box.TopLeft.Y)
	textWidth, textHeight := dc.MeasureString(box.Label)
	dc.SetColor(textBgColor)
	dc.DrawRectangle(textX, textY-textHeight-padding, textWidth+padding*2, textHeight+padding)
	dc.SetColor(color.RGBA{R: 255, A: 255})
	dc.DrawString(box.Label, textX+padding, textY-padding)
}

func RenderBoundingBoxes(inputImage string, outputImage string, boundingBoxes []BoundingBox) error {
	image, _, err := LoadImage(inputImage)
	if err != nil {
		return fmt.Errorf("error loading image: %w", err)
	}

	dc := gg.NewContextForImage(image)

	for _, box := range boundingBoxes {
		drawBoundingBox(dc, &box)
	}

	outputWriter, err := os.Create(outputImage)
	if err != nil {
		return fmt.Errorf("error creating output image: %w", err)
	}
	outputType := mime.TypeByExtension(filepath.Ext(outputImage))
	switch outputType {
	case "image/jpeg":
		if err := jpeg.Encode(outputWriter, dc.Image(), nil); err != nil {
			return err
		}
		return nil
	case "image/png":
		if err := png.Encode(outputWriter, dc.Image()); err != nil {
			return err
		}
		return nil
	default:
		return fmt.Errorf("unknown image type: %s", outputType)
	}
}
