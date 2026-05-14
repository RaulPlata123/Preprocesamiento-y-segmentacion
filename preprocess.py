import cv2
from ultralytics import YOLO
import numpy as np
#from paddleocr import PaddleOCR

testImage = r"C:\Users\revan\Desktop\Personal\ServicioSocial\04-29-25_4640\Pics\202504294640MXPOLA00001.jpg"

model = YOLO("yolo.pt");

sourceImage = cv2.imread(testImage); #Read the image

croppedImage = sourceImage[20 : 440, 0 : 640]; #Cut the part of the image that shows the camera metadata and that stuff

plate = model(croppedImage, conf = 0.3); #conf = confidence threshold

for result in plate:

    plateConfidence = result.boxes.conf[0].item();

    interestZone = result.boxes.xyxy[0].squeeze().tolist();

    x1, y1 = int(interestZone[0]), int(interestZone[1]);

    x2, y2 = int(interestZone[2]), int(interestZone[3]);

    croppedPlate = croppedImage[y1 : y2, x1 + 7 : x2 - 8]; #Only keep the text information in the plate

"""" preprocess """

resizedPlate = cv2.resize(croppedPlate, None, fx=10, fy=10, interpolation=cv2.INTER_CUBIC); # Upscale the resolution to work better 

grayPlate = cv2.cvtColor(resizedPlate, cv2.COLOR_BGR2GRAY);

blurPlate = cv2.bilateralFilter(grayPlate, d=-1, sigmaColor=40, sigmaSpace=40);

thresholdPlate = cv2.adaptiveThreshold(blurPlate, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY,121,6);

dilationKernel = np.ones((5,5),np.uint8);

erosionKernel = np.ones((5,5),np.uint8);

erosionPlate = cv2.erode(thresholdPlate, erosionKernel,iterations = 3); # thick characters

dilationPlate = cv2.dilate(erosionPlate, dilationKernel,iterations = 1); #remove noise 

postProcess = cv2.resize(dilationPlate, (480, 480), interpolation=cv2.INTER_LINEAR);

postProcess = cv2.cvtColor(postProcess, cv2.COLOR_GRAY2BGR);

cv2.imshow("final",postProcess);
cv2.waitKey(0);


