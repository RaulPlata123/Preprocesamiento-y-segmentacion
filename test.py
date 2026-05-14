from paddleocr import PaddleOCR
import pandas as pd
import os

# Paths
csvPath = r"C:\Users\revan\Desktop\licensePlate\ZOOTECH01.v5i.coco\test\labels.csv"
imagesFolder = r"C:\Users\revan\Desktop\licensePlate\ZOOTECH01.v5i.coco\test"

modelPath = r"C:\Users\revan\Desktop\licensePlate\output\inference"
dictPath = r"C:\Users\revan\Desktop\ocr\dict.txt"

ocr = PaddleOCR(
    #rec_model_dir=modelPath,
    #rec_char_dict_path=dictPath,
    use_angle_cls=False,
    lang="en",
    use_gpu=True,
    use_det=False
)

df = pd.read_csv(csvPath, header=None);
df.columns = ["image", "text"];

results = [];
errors = [];

correct = 0;
total = len(df);

for row in range(len(df)):
    imageName = df.iloc[row,0];
    imageText = df.iloc[row,1];

    imagePath = os.path.join(imagesFolder, imageName);

    prediction = ocr.ocr(imagePath, det=False);

    predictionOutput = prediction[0][0]

    predictionText = predictionOutput[0]

    if predictionText == imageText:
        correct = correct + 1;
    
    else:
        errors.append(predictionText);
        results.append(imageText);
    

    #print(predictionText)

print("Aciertos totales -> ",correct)
print("Errores totales -> ",total - correct)


for error in range(len(errors)):
    print("Prediccion erronea -> ",errors[error],"Texto real -> ",results[error]);