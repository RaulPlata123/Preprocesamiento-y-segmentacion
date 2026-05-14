import cv2
import numpy as np

imagePath = r"C:\Users\revan\Desktop\ocr\dataset\202504294640MXPOLA00012.jpg"

binary = cv2.imread(
    imagePath,
    cv2.IMREAD_GRAYSCALE
)


if np.mean(binary) > 127:

    binary = cv2.bitwise_not(binary)

kernel = np.ones((2,2), np.uint8)

binary = cv2.morphologyEx(
    binary,
    cv2.MORPH_OPEN,
    kernel
)

binary = cv2.morphologyEx(
    binary,
    cv2.MORPH_CLOSE,
    kernel
)

numLabels, labels, stats, centroids = \
    cv2.connectedComponentsWithStats(
        binary,
        connectivity=8
    )

outputImage = cv2.cvtColor(
    binary,
    cv2.COLOR_GRAY2BGR
)


characterROIs = []

for i in range(1, numLabels):

    x = stats[i, cv2.CC_STAT_LEFT]
    y = stats[i, cv2.CC_STAT_TOP]
    w = stats[i, cv2.CC_STAT_WIDTH]
    h = stats[i, cv2.CC_STAT_HEIGHT]
    area = stats[i, cv2.CC_STAT_AREA]

    aspectRatio = w / float(h)



    if area < 50:
        continue

    if h < 15:
        continue

    if w < 3:
        continue

    if aspectRatio < 0.1:
        continue

    if aspectRatio > 1.0:
        continue


    roi = binary[y:y+h, x:x+w]

    resizedROI = cv2.resize(
        roi,
        (24,48),
        interpolation=cv2.INTER_CUBIC
    )

    characterROIs.append({

        "x": x,
        "roi": resizedROI
    })


    cv2.rectangle(
        outputImage,
        (x,y),
        (x+w,y+h),
        (0,255,0),
        2
    )


characterROIs = sorted(
    characterROIs,
    key=lambda c: c["x"]
)


cv2.imshow(
    "Binary",
    binary
)

cv2.imshow(
    "Detected Characters",
    outputImage
)


for i, charData in enumerate(characterROIs):

    cv2.imshow(
        f"Character {i}",
        charData["roi"]
    )

cv2.waitKey(0)

cv2.destroyAllWindows()