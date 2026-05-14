import cv2
import numpy as np
import os

# Original character images
imageRoot = r"C:\Users\revan\Desktop\ocr\EnglishImg\English\Img\GoodImg\Bmp"

# Original binary masks
maskRoot = r"C:\Users\revan\Desktop\ocr\EnglishImg\English\Img\GoodImg\Msk"

outputRoot = r"C:\Users\revan\Desktop\ocr\ProcessedDataset"

# Processed images folder
processedImagesRoot = os.path.join(outputRoot, "Images")

# Processed masks folder
processedMasksRoot = os.path.join(outputRoot, "Masks")

for folderPath, folderNames, fileNames in os.walk(imageRoot):

    # Relative class folder
    relativePath = os.path.relpath(folderPath, imageRoot)

    # Output folders
    outputImageFolder = os.path.join( processedImagesRoot, relativePath)

    outputMaskFolder = os.path.join( processedMasksRoot, relativePath)

    os.makedirs(outputImageFolder, exist_ok=True)
    os.makedirs(outputMaskFolder, exist_ok=True)

    for fileName in fileNames:

        imagePath = os.path.join(folderPath, fileName)

        maskPath = os.path.join( maskRoot, relativePath, fileName)

        rawImage = cv2.imread(imagePath)

        mask = cv2.imread( maskPath, cv2.IMREAD_GRAYSCALE)

        grayPlate = cv2.cvtColor( rawImage, cv2.COLOR_BGR2GRAY)

        clahe = cv2.createCLAHE( clipLimit=2.0, tileGridSize=(8, 8))

        enhanced = clahe.apply(grayPlate)

        blurPlate = cv2.bilateralFilter( enhanced, d=-1, sigmaColor=30, sigmaSpace=30)

        resizedImg = cv2.resize( blurPlate, (24, 48), interpolation=cv2.INTER_CUBIC)

        thresholdImage = cv2.adaptiveThreshold( resizedImg, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 25, 5)

        closeKernel = np.ones((2, 2), np.uint8)

        closed = cv2.morphologyEx( thresholdImage, cv2.MORPH_CLOSE, closeKernel)

        resizedMask = cv2.resize( mask, (24, 48), interpolation=cv2.INTER_NEAREST)

        # White region in mask = character
        characterPixels = closed[resizedMask == 255]

        if len(characterPixels) == 0:
            print(f"Empty mask: {fileName}")
            continue

        whiteCount = np.count_nonzero(
            characterPixels == 255
        )

        blackCount = np.count_nonzero(
            characterPixels == 0
        )

        if whiteCount > blackCount:
            closed = cv2.bitwise_not(closed)

        outputImagePath = os.path.join( outputImageFolder, fileName)

        cv2.imwrite( outputImagePath, closed)

        outputMaskPath = os.path.join( outputMaskFolder, fileName)

        cv2.imwrite( outputMaskPath, resizedMask)

        print(f"Saved: {fileName}")

print("Done.")