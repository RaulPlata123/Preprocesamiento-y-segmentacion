import json

classes = [
    "0","1","2","3","4","5","6","7","8","9",
    "A","B","C","D","E","F","G","H",
    "J","K","L","M","N",
    "P",
    "R","S","T","U","V","W","X","Y","Z"
]

idxToChar = {}

for i, char in enumerate(classes):

    idxToChar[i] = char

with open("classMap.json", "w") as f:

    json.dump(idxToChar, f, indent=4)

print("Saved class map.")