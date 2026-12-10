
from sklearn.model_selection import train_test_split

# Read training data
with open("MSA_TRAIN.txt", "r", encoding="utf-8") as f:
    data = [line.strip() for line in f if line.strip()]

# Remove duplicates
data = list(dict.fromkeys(data))

# Split: 90% Train, 10% Validation
train, validation = train_test_split(
    data,
    test_size=0.10,
    random_state=42
)

# Save new files
with open("MSA_TRAIN_SPLIT.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(train))

with open("MSA_VALIDATION.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(validation))

print("DATA SPLIT COMPLETED")
print("Train:", len(train))
print("Validation:", len(validation))
print("Total:", len(train) + len(validation))
print("Test files preserved: MSA_TEST.txt, EGY_TEST.txt")
