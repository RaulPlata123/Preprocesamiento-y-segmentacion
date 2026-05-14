import os
import pandas
import cv2
import numpy as np
from ultralytics import YOLO

folderPath = r"C:\Users\revan\Desktop\ocr\Pics";

files = os.listdir(folderPath);

model = YOLO("yolo.pt");

sharppeningKernel = np.array([
                    [-1,-1,-1],
                    [-1, 9,-1],
                    [-1,-1,-1]
                ])

outputFolder = r"C:\Users\revan\Desktop\ocr\dataset"

imgNames = []

def detectPlate(croppResult, img):

    plateExists = True; #If theres no plate, we need to skip some steps 

    for result in croppResult:

        if result.boxes is None or len(result.boxes) == 0:

            plateExists = False;
        
            return None, plateExists;

        interestZone = result.boxes.xyxy[0].squeeze().tolist();

        x1, y1 = int(interestZone[0]), int(interestZone[1]);

        x2, y2 = int(interestZone[2]), int(interestZone[3]);

        pad = 10

        h, w = img.shape[:2]

        x1 = max(0, x1 - pad)
        y1 = max(0, y1 - pad)

        x2 = min(w, x2 + pad)
        y2 = min(h, y2 + pad)

        croppedPlate = img[y1:y2, x1:x2]

        return croppedPlate, plateExists # the crop result and a flag

def preprocess(rawPlate):

    grayPlate = cv2.cvtColor(rawPlate, cv2.COLOR_BGR2GRAY);

    resizedPlate = cv2.resize(grayPlate, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC); # Upscale the resolution to work better 

    brightnessLevel = np.mean(resizedPlate); # Mean 

    contrastLevel = np.std(resizedPlate); # standard deviation

    blurLevel = cv2.Laplacian(resizedPlate, cv2.CV_64F).var();

    enhanced = resizedPlate

    if brightnessLevel < 80:

        enhanced = np.clip(enhanced + 40, 0, 255).astype(np.uint8);

    if contrastLevel < 40:

        clahe = cv2.createCLAHE(
            clipLimit= 2.0,
            tileGridSize=(8,8));
    
        enhanced = clahe.apply(enhanced)

    if blurLevel < 80:

        enhanced = cv2.filter2D(enhanced, -1, sharppeningKernel)
    
    blurPlate = cv2.bilateralFilter(enhanced, d=-1, sigmaColor=30, sigmaSpace=30);

    thresholdPlate = cv2.adaptiveThreshold(blurPlate, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY,21,3);

    dilationKernel = np.ones((2,2),np.uint8);

    erosionKernel = np.ones((2,2),np.uint8);

    erosionPlate = cv2.erode(thresholdPlate, erosionKernel,iterations = 1); # thick characters

    dilationPlate = cv2.dilate(erosionPlate, dilationKernel,iterations = 1); #remove noise 

    postProcess = dilationPlate

    return postProcess

for image in files:

    fullPath = os.path.join(folderPath, image);
    
    sourceImage = cv2.imread(fullPath);

    croppedImage = sourceImage[20 : 440, 0 : 640]; #Take of the "metadata"

    plate = model(croppedImage, conf = 0.3);

    plateImage, plateWasFound =  detectPlate(plate, croppedImage);

    if not plateWasFound or plateImage is None:

        continue

    filteredPlate = preprocess(plateImage);

    outputPath = os.path.join(outputFolder, image);

    cv2.imwrite(outputPath, filteredPlate);

    imgNames.append({"image": image})

df = pandas.DataFrame(imgNames)

excelPath = os.path.join(outputFolder, "dataset.xlsx")

df.to_excel(excelPath, index=False)

"""    
cv2.imshow(image, filteredPlate);

    cv2.waitKey(0)

    cv2.destroyAllWindows()
"""