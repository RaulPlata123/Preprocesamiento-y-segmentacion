import cv2
import numpy as np
import torch
import torch.nn as nn
import os
import pandas as pd


# =========================
# MODEL
# =========================
class OCRNet(nn.Module):
    def __init__(self, numClasses):
        super(OCRNet, self).__init__()

        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 12 * 6, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, numClasses)
        )

    def forward(self, x):
        return self.classifier(self.features(x))


classNames = [
    "0","1","2","3","4","5","6","7","8","9",
    "A","B","C","D","E","F","G","H",
    "J","K","L","M","N",
    "P",
    "R","S","T","U","V","W","X","Y","Z"
]


# =========================
# CONFIG
# =========================
THRESHOLD = 0.60

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = OCRNet(len(classNames)).to(device)
model.load_state_dict(torch.load("best_ocr_model.pth", map_location=device))
model.eval()


# =========================
# IMAGE PREPROCESSING
# =========================
def resize_with_padding(img, size=(24, 48)):
    target_w, target_h = size
    h, w = img.shape

    if h == 0 or w == 0:
        return np.zeros((target_h, target_w), dtype=np.uint8)

    scale = min(target_w / w, target_h / h)
    nw, nh = int(w * scale), int(h * scale)

    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_CUBIC)

    canvas = np.zeros((target_h, target_w), dtype=np.uint8)

    x_offset = (target_w - nw) // 2
    y_offset = (target_h - nh) // 2

    canvas[y_offset:y_offset+nh, x_offset:x_offset+nw] = resized

    return canvas


def preprocess_roi(roi):
    roi = roi.astype(np.float32) / 255.0
    tensor = torch.from_numpy(roi)
    tensor = tensor.unsqueeze(0).unsqueeze(0)
    return tensor.to(device)


# =========================
# PREDICTION (TOP-1 + TOP-2 + MARGIN)
# =========================
def predict_char_full(roi):
    x = preprocess_roi(roi)

    with torch.no_grad():
        out = model(x)
        probs = torch.softmax(out, dim=1)

        top2_vals, top2_idx = torch.topk(probs, k=2, dim=1)

        top1_prob = top2_vals[0][0].item()
        top2_prob = top2_vals[0][1].item()

        top1_class = classNames[top2_idx[0][0].item()]
        top2_class = classNames[top2_idx[0][1].item()]

        margin = top1_prob - top2_prob

    if top1_prob < THRESHOLD:
        return "?", top1_prob, top2_class, top2_prob, margin

    return top1_class, top1_prob, top2_class, top2_prob, margin


# =========================
# SEGMENTATION
# =========================
def extract_characters(image_path):
    binary = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

    if binary is None:
        return []

    _, binary = cv2.threshold(binary, 127, 255, cv2.THRESH_BINARY)

    if np.mean(binary) > 127:
        binary = cv2.bitwise_not(binary)

    kernel = np.ones((2,2), np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

    numLabels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)

    rois = []

    for i in range(1, numLabels):
        x = stats[i, cv2.CC_STAT_LEFT]
        y = stats[i, cv2.CC_STAT_TOP]
        w = stats[i, cv2.CC_STAT_WIDTH]
        h = stats[i, cv2.CC_STAT_HEIGHT]
        area = stats[i, cv2.CC_STAT_AREA]

        if area < 50 or h < 15 or w < 3:
            continue

        aspect = w / float(h)
        if aspect < 0.1 or aspect > 1.0:
            continue

        roi = binary[y:y+h, x:x+w]
        roi = resize_with_padding(roi, (24, 48))

        rois.append((x, roi))

    rois.sort(key=lambda item: item[0])

    return [r[1] for r in rois]


# =========================
# OCR PER IMAGE
# =========================
def recognize_plate(image_path, max_chars=7):

    crops = extract_characters(image_path)

    plate = ""
    question_count = 0

    data = {}

    for i in range(max_chars):

        if i < len(crops):
            roi = crops[i]
            char, p1, second_char, p2, margin = predict_char_full(roi)
        else:
            char, p1, second_char, p2, margin = "_", 0.0, "_", 0.0, 0.0

        if char == "?":
            question_count += 1

        plate += char

        data[f"c{i+1}_char"] = char
        data[f"c{i+1}_conf"] = p1
        data[f"c{i+1}_second"] = second_char
        data[f"c{i+1}_second_conf"] = p2
        data[f"c{i+1}_margin"] = margin

    return plate, question_count, data


# =========================
# PROCESS FOLDER
# =========================
def process_folder(folder_path):

    results = []

    total_questions = 0
    total_chars = 0

    for root, _, files in os.walk(folder_path):
        for file in files:
            if not file.lower().endswith((".png", ".jpg", ".jpeg")):
                continue

            path = os.path.join(root, file)

            plate, q_count, data = recognize_plate(path)

            total_questions += q_count
            total_chars += 7

            row = {
                "image": file,
                "path": path,
                "predicted_plate": plate,
                "question_marks": q_count
            }

            row.update(data)
            results.append(row)

            print(f"{file} -> {plate}")

    print("\n===== DATASET STATS =====")
    print("Total chars:", total_chars)
    print("Total '?':", total_questions)
    print("Question rate:", round(total_questions / total_chars, 4))

    return results


# =========================
# SAVE EXCEL
# =========================
def save_to_excel(results, output="ocr_results.xlsx"):
    df = pd.DataFrame(results)
    df.to_excel(output, index=False)
    print(f"\nSaved: {output}")


# =========================
# MAIN
# =========================
if __name__ == "__main__":
    folder = r"C:\Users\revan\Desktop\ocr\dataset"

    results = process_folder(folder)

    save_to_excel(results)