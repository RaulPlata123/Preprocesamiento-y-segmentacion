import torch
import torch.nn as nn
import torch.optim as optim

from torchvision import datasets
from torchvision import transforms

from torch.utils.data import DataLoader

from sklearn.metrics import confusion_matrix
from sklearn.metrics import ConfusionMatrixDisplay

import matplotlib.pyplot as plt
import numpy as np


trainPath = r"C:\Users\revan\Desktop\ocr\FinalDataset\train\Images"

validPath = r"C:\Users\revan\Desktop\ocr\FinalDataset\valid\Images"

testPath = r"C:\Users\revan\Desktop\ocr\FinalDataset\test\Images"

batchSize = 64
epochs = 50
learningRate = 0.001

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print(f"Using device: {device}")

trainTransforms = transforms.Compose([

    transforms.Grayscale(),

    transforms.RandomAffine(
        degrees=5,
        translate=(0.1, 0.1),
        scale=(0.9, 1.1)
    ),

    transforms.ToTensor()
])

validTransforms = transforms.Compose([

    transforms.Grayscale(),

    transforms.ToTensor()
])

trainDataset = datasets.ImageFolder(
    root=trainPath,
    transform=trainTransforms
)

validDataset = datasets.ImageFolder(
    root=validPath,
    transform=validTransforms
)

testDataset = datasets.ImageFolder(
    root=testPath,
    transform=validTransforms
)

trainLoader = DataLoader(
    trainDataset,
    batch_size=batchSize,
    shuffle=True
)

validLoader = DataLoader(
    validDataset,
    batch_size=batchSize,
    shuffle=False
)

testLoader = DataLoader(
    testDataset,
    batch_size=batchSize,
    shuffle=False
)

print("\nClass mapping:")

print(trainDataset.class_to_idx)

numClasses = len(trainDataset.classes)

print(f"\nNumber of classes: {numClasses}")

class OCRNet(nn.Module):

    def __init__(self, numClasses):

        super(OCRNet, self).__init__()

        self.features = nn.Sequential(

            nn.Conv2d(
                1,
                32,
                kernel_size=3,
                padding=1
            ),

            nn.ReLU(),

            nn.MaxPool2d(2),

            nn.Conv2d(
                32,
                64,
                kernel_size=3,
                padding=1
            ),

            nn.ReLU(),

            nn.MaxPool2d(2)
        )

        self.classifier = nn.Sequential(

            nn.Flatten(),

            nn.Linear(
                64 * 12 * 6,
                128
            ),

            nn.ReLU(),

            nn.Dropout(0.3),

            nn.Linear(
                128,
                numClasses
            )
        )

    def forward(self, x):

        x = self.features(x)

        x = self.classifier(x)

        return x


model = OCRNet(numClasses).to(device)

criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(
    model.parameters(),
    lr=learningRate
)


bestValidAccuracy = 0.0

for epoch in range(epochs):

    model.train()

    runningLoss = 0.0

    trainCorrect = 0
    trainTotal = 0

    for images, labels in trainLoader:

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        runningLoss += loss.item()

        _, predicted = torch.max(outputs, 1)

        trainTotal += labels.size(0)

        trainCorrect += (
            predicted == labels
        ).sum().item()

    trainAccuracy = (
        100 * trainCorrect / trainTotal
    )

    model.eval()

    validCorrect = 0
    validTotal = 0

    with torch.no_grad():

        for images, labels in validLoader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            _, predicted = torch.max(outputs, 1)

            validTotal += labels.size(0)

            validCorrect += (
                predicted == labels
            ).sum().item()

    validAccuracy = (
        100 * validCorrect / validTotal
    )

    if validAccuracy > bestValidAccuracy:

        bestValidAccuracy = validAccuracy

        torch.save(
            model.state_dict(),
            "best_ocr_model.pth"
        )

    print(
        f"\nEpoch [{epoch+1}/{epochs}]"
    )

    print(
        f"Loss: {runningLoss:.4f}"
    )

    print(
        f"Train Accuracy: "
        f"{trainAccuracy:.2f}%"
    )

    print(
        f"Validation Accuracy: "
        f"{validAccuracy:.2f}%"
    )

print("\nEvaluating on test set...")

model.load_state_dict(
    torch.load("best_ocr_model.pth")
)

model.eval()

testCorrect = 0
testTotal = 0

with torch.no_grad():

    for images, labels in testLoader:

        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)

        _, predicted = torch.max(outputs, 1)

        testTotal += labels.size(0)

        testCorrect += (
            predicted == labels
        ).sum().item()

testAccuracy = (
    100 * testCorrect / testTotal
)

print(
    f"\nFinal Test Accuracy: "
    f"{testAccuracy:.2f}%"
)

print("\nTraining complete.")

print(f"\nFinal Test Accuracy: {testAccuracy:.2f}%")


allPredictions = []
allLabels = []

model.eval()

with torch.no_grad():

    for images, labels in testLoader:

        images = images.to(device)

        outputs = model(images)

        _, predicted = torch.max(outputs, 1)

        allPredictions.extend(
            predicted.cpu().numpy()
        )

        allLabels.extend(
            labels.numpy()
        )



cm = confusion_matrix(
    allLabels,
    allPredictions
)

classNames = [
    "0","1","2","3","4","5","6","7","8","9",
    "A","B","C","D","E","F","G","H",
    "J","K","L","M","N",
    "P",
    "R","S","T","U","V","W","X","Y","Z"
]


fig, ax = plt.subplots(figsize=(14,14))

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=classNames
)

display.plot(
    ax=ax,
    xticks_rotation=90
)

plt.title("Matriz de confusion")

plt.show()