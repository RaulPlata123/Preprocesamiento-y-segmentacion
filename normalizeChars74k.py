import cv2
import numpy as np
import os

# Original images
imageRoot = r"C:\Users\revan\Desktop\ocr\EnglishImg\English\Img\GoodImg\Bmp"

# Binary masks
maskRoot = r"C:\Users\revan\Desktop\ocr\EnglishImg\English\Img\GoodImg\Msk"

# Output processed dataset
outputRoot = r"C:\Users\revan\Desktop\ocr\ProcessedDataset"

for folderPath, folderNames, fileNames in os.walk(imageRoot):

    # Preserve folder structure
    relativePath = os.path.relpath(folderPath, imageRoot)

    outputFolder = os.path.join(outputRoot, relativePath)

    os.makedirs(outputFolder, exist_ok=True)

    for fileName in fileNames:

        imagePath = os.path.join(folderPath, fileName)

        # Corresponding mask path
        maskPath = os.path.join(maskRoot, relativePath, fileName)

        # Read original image
        rawImage = cv2.imread(imagePath)

        # Read binary mask
        mask = cv2.imread(maskPath, cv2.IMREAD_GRAYSCALE)

        if rawImage is None:
            print(f"Could not read image: {imagePath}")
            continue

        if mask is None:
            print(f"Could not read mask: {maskPath}")
            continue

        grayPlate = cv2.cvtColor(rawImage, cv2.COLOR_BGR2GRAY)

        clahe = cv2.createCLAHE(
            clipLimit=2.0,
            tileGridSize=(8, 8)
        )

        enhanced = clahe.apply(grayPlate)

        blurPlate = cv2.bilateralFilter(
            enhanced,
            d=-1,
            sigmaColor=30,
            sigmaSpace=30
        )

        resizedImg = cv2.resize(
            blurPlate,
            (24, 48),
            interpolation=cv2.INTER_CUBIC
        )

        thresholdImage = cv2.adaptiveThreshold(
            resizedImg,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            25,
            5
        )

        erosionKernel = np.ones((2, 2), np.uint8)
        dilationKernel = np.ones((2, 2), np.uint8)

        erosion = cv2.erode(
            thresholdImage,
            erosionKernel,
            iterations=2
        )

        dilation = cv2.dilate(
            erosion,
            dilationKernel,
            iterations=2
        )

        # Resize mask to match processed image
        mask = cv2.resize(
            mask,
            (24, 48),
            interpolation=cv2.INTER_NEAREST
        )

        # Extract ONLY character pixels
        characterPixels = dilation[mask == 255]

        if len(characterPixels) == 0:
            print(f"Empty mask: {fileName}")
            continue

        meanCharacter = np.mean(characterPixels)

        # Final format:
        # black character on white background
        if meanCharacter > 127:
            dilation = cv2.bitwise_not(dilation)

        postProcess = dilation

        outputPath = os.path.join(outputFolder, fileName)

        cv2.imwrite(outputPath, postProcess)

        print(f"Saved: {outputPath}")

print("Done.")