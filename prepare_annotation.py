
import pandas as pd
import re

# Load cleaned and normalized Egyptian tweets
df = pd.read_csv("EGYPTIAN_NORMALIZED.csv")

# Detect language type
def detect_language(text):
    has_arabic = bool(re.search(r'[\u0600-\u06FF]', str(text)))
    has_english = bool(re.search(r'[a-zA-Z]', str(text)))

    if has_arabic and has_english:
        return "Mixed"
    elif has_arabic:
        return "Arabic Only"
    elif has_english:
        return "English Only"
    return "Other"


df["Language_Type"] = df["Normalized_Text"].apply(detect_language)

# Select all mixed samples
mixed = df[df["Language_Type"] == "Mixed"]

# Select 204 Arabic-only samples
arabic = df[df["Language_Type"] == "Arabic Only"]

arabic_sample = arabic.sample(n=204, random_state=42)

# Combine samples
annotation = pd.concat(
    [mixed, arabic_sample],
    ignore_index=True
)

# Shuffle samples
annotation = annotation.sample(
    frac=1, random_state=42
).reset_index(drop=True)

# Create annotation columns
annotation.insert(0, "Sample_ID", range(1, len(annotation) + 1))

annotation["Sentiment"] = ""
annotation["Tokens"] = ""
annotation["LID_Tags"] = ""

# Save Excel file
annotation[
    ["Sample_ID", "Text", "Normalized_Text",
     "Sentiment", "Tokens", "LID_Tags"]
].to_excel("ANNOTATION_250.xlsx", index=False)

print("Annotation file created successfully!")
print("Total samples:", len(annotation))
print(annotation["Language_Type"].value_counts())
