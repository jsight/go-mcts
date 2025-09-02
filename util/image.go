package util

import (
	"bytes"
	"fmt"
	"image"
	"image/jpeg"
	_ "image/jpeg"
	_ "image/png"
	"os"

	_ "golang.org/x/image/webp"
)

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

func ImageToBytesAndMimeType(image image.Image, imageType string) ([]byte, string, error) {
	var buf bytes.Buffer
	err := jpeg.Encode(&buf, image, nil)
	if err != nil {
		return nil, "", err
	}
	imageBytes := buf.Bytes()
	var imageMimeType string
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
	return imageBytes, imageMimeType, nil
}
