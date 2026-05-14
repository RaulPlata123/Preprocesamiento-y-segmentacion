import pandas as pd
import matplotlib.pyplot as plt
import numpy as np


# =========================
# LOAD EXCEL
# =========================
file_path = "ocr_results.xlsx"
df = pd.read_excel(file_path)


# =========================
# 1. CONFIDENCE DISTRIBUTION
# =========================
all_conf = []

for i in range(1, 8):
    all_conf.extend(df[f"c{i}_conf"].values)

plt.figure()
plt.hist(all_conf, bins=30)
plt.title("Confidence Distribution (All Characters)")
plt.xlabel("Confidence")
plt.ylabel("Frequency")
plt.show()


# =========================
# 2. MARGIN DISTRIBUTION
# =========================
all_margin = []

for i in range(1, 8):
    all_margin.extend(df[f"c{i}_margin"].values)

plt.figure()
plt.hist(all_margin, bins=30)
plt.title("Confidence Margin Distribution (Top1 - Top2)")
plt.xlabel("Margin")
plt.ylabel("Frequency")
plt.show()


# =========================
# 3. '?' PER POSITION
# =========================
question_rates = []

for i in range(1, 8):
    col = f"c{i}_char"
    rate = (df[col] == "?").mean()
    question_rates.append(rate)

plt.figure()
plt.bar(range(1, 8), question_rates)
plt.title("Question Mark Rate per Character Position")
plt.xlabel("Position")
plt.ylabel("Rate of '?'")
plt.xticks(range(1, 8))
plt.show()


# =========================
# 4. OVERALL '?' RATE
# =========================
total_questions = 0
total_chars = 0

for i in range(1, 8):
    total_questions += (df[f"c{i}_char"] == "?").sum()
    total_chars += len(df)

overall_rate = total_questions / total_chars

plt.figure()
plt.bar(["Valid", "Uncertain"], [1-overall_rate, overall_rate])
plt.title("Overall OCR Uncertainty Rate")
plt.ylabel("Proportion")
plt.show()


print("Overall '?' rate:", round(overall_rate, 4))