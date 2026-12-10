
import pandas as pd
import re

# -------------------------
# 1. Clean MSA Dataset
# -------------------------

with open("MSA_TRAIN.txt", "r", encoding="utf-8") as file:
    msa_data = file.readlines()

msa_cleaned = []

for text in msa_data:
    text = text.strip()
    text = re.sub(r"\s+", " ", text)

    if text:
        msa_cleaned.append(text)

# Remove duplicates
msa_cleaned = list(dict.fromkeys(msa_cleaned))

# Save cleaned data
pd.DataFrame({"Text": msa_cleaned}).to_csv(
    "MSA_CLEANED.csv", index=False, encoding="utf-8-sig"
)


# -------------------------
# 2. Clean Egyptian Tweets
# -------------------------

df = pd.read_excel("2.Egyptian Tweets.xlsx")

# Remove empty text
df = df.dropna(subset=["Text"])

# Normalize extra spaces
df["Text"] = df["Text"].astype(str).str.strip()
df["Text"] = df["Text"].apply(
    lambda x: re.sub(r"\s+", " ", x)
)

# Remove empty strings
df = df[df["Text"] != ""]

# Remove duplicate tweets
df = df.drop_duplicates(subset=["Text"])

# Save cleaned data
df.to_csv(
    "EGYPTIAN_CLEANED.csv", index=False, encoding="utf-8-sig"
)


# -------------------------
# 3. Cleaning Report
# -------------------------

print("CLEANING COMPLETED")
print("------------------")

print("MSA samples before:", len(msa_data))
print("MSA samples after:", len(msa_cleaned))

print("Egyptian tweets before: 40001")
print("Egyptian tweets after:", len(df))

print("\nCleaned files saved successfully.")
