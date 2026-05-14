import os
import random
import shutil

# =========================
# INPUT DATASET
# =========================

imagesRoot = r"C:\Users\revan\Desktop\ocr\ProcessedDataset\Images"

masksRoot = r"C:\Users\revan\Desktop\ocr\ProcessedDataset\Masks"

# =========================
# OUTPUT DATASET
# =========================

outputRoot = r"C:\Users\revan\Desktop\ocr\FinalDataset"

# =========================
# SPLIT RATIOS
# =========================

trainRatio = 0.7
validRatio = 0.2
testRatio = 0.1

random.seed(42)

# =========================
# PROCESS EACH CLASS
# =========================

for className in os.listdir(imagesRoot):

    imageClassPath = os.path.join(
        imagesRoot,
        className
    )

    maskClassPath = os.path.join(
        masksRoot,
        className
    )

    if not os.path.isdir(imageClassPath):
        continue

    # =========================
    # GET IMAGE FILES
    # =========================

    imageFiles = os.listdir(imageClassPath)

    random.shuffle(imageFiles)

    totalImages = len(imageFiles)

    trainCount = int(totalImages * trainRatio)
    validCount = int(totalImages * validRatio)

    testCount = (
        totalImages
        - trainCount
        - validCount
    )

    trainFiles = imageFiles[:trainCount]

    validFiles = imageFiles[
        trainCount:trainCount + validCount
    ]

    testFiles = imageFiles[
        trainCount + validCount:
    ]

    # =========================
    # FUNCTION TO COPY FILES
    # =========================

    def copySplit(files, splitName):

        imageOutputFolder = os.path.join(
            outputRoot,
            splitName,
            "Images",
            className
        )

        maskOutputFolder = os.path.join(
            outputRoot,
            splitName,
            "Masks",
            className
        )

        os.makedirs(
            imageOutputFolder,
            exist_ok=True
        )

        os.makedirs(
            maskOutputFolder,
            exist_ok=True
        )

        for fileName in files:

            # IMAGE
            srcImage = os.path.join(
                imageClassPath,
                fileName
            )

            dstImage = os.path.join(
                imageOutputFolder,
                fileName
            )

            shutil.copy2(
                srcImage,
                dstImage
            )

            # MASK
            srcMask = os.path.join(
                maskClassPath,
                fileName
            )

            dstMask = os.path.join(
                maskOutputFolder,
                fileName
            )

            shutil.copy2(
                srcMask,
                dstMask
            )

    # =========================
    # COPY SPLITS
    # =========================

    copySplit(trainFiles, "train")
    copySplit(validFiles, "valid")
    copySplit(testFiles, "test")

    print(
        f"{className}: "
        f"{trainCount} train, "
        f"{validCount} valid, "
        f"{testCount} test"
    )

print("Dataset split complete.")