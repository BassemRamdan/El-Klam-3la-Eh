
import pandas as pd

# Load normalized datasets
msa = pd.read_csv("MSA_NORMALIZED.csv")
egyptian = pd.read_csv("EGYPTIAN_NORMALIZED.csv")

# Function to analyze each dataset
def analyze_dataset(df, name):
    texts = df["Normalized_Text"].dropna()

    word_counts = texts.apply(lambda text: len(text.split()))
    char_counts = texts.apply(len)

    print(f"\n===== {name} =====")
    print("Total samples:", len(texts))
    print("Average words per sample:", round(word_counts.mean(), 2))
    print("Average characters per sample:", round(char_counts.mean(), 2))
    print("Shortest sample (words):", word_counts.min())
    print("Longest sample (words):", word_counts.max())

    print("\nMost common sample lengths:")
    print(word_counts.value_counts().head(10))


# Analyze both datasets
analyze_dataset(msa, "MSA DATASET")
analyze_dataset(egyptian, "EGYPTIAN TWEETS DATASET")




import re

def detect_language(text):
    has_arabic = bool(re.search(r'[\u0600-\u06FF]', text))
    has_english = bool(re.search(r'[a-zA-Z]', text))

    if has_arabic and has_english:
        return "Mixed"
    elif has_arabic:
        return "Arabic Only"
    elif has_english:
        return "English Only"
    else:
        return "Other"


def language_analysis(df, name):
    results = df["Normalized_Text"].dropna().apply(detect_language)

    print(f"\n===== LANGUAGE ANALYSIS: {name} =====")
    print(results.value_counts())
    print("\nPercentages:")
    print((results.value_counts(normalize=True) * 100).round(2))


language_analysis(msa, "MSA")
language_analysis(egyptian, "Egyptian Tweets")





import matplotlib.pyplot as plt

# -------------------------
# 1. Sample Length Distribution
# -------------------------

plt.figure(figsize=(10, 5))

msa_lengths = msa["Normalized_Text"].dropna().apply(
    lambda x: len(x.split())
)

egy_lengths = egyptian["Normalized_Text"].dropna().apply(
    lambda x: len(x.split())
)

plt.hist(msa_lengths, bins=30, alpha=0.6, label="MSA")
plt.hist(egy_lengths, bins=30, alpha=0.6, label="Egyptian Tweets")

plt.title("Distribution of Sample Lengths")
plt.xlabel("Number of Words")
plt.ylabel("Frequency")
plt.legend()
plt.savefig("sample_length_distribution.png")
plt.show()


# -------------------------
# 2. Language Distribution
# -------------------------

for df, name in [
    (msa, "MSA"),
    (egyptian, "Egyptian Tweets")
]:
    language_counts = df["Normalized_Text"].dropna().apply(
        detect_language
    ).value_counts()

    plt.figure(figsize=(7, 5))
    language_counts.plot(kind="bar")

    plt.title(f"Language Distribution - {name}")
    plt.xlabel("Language Type")
    plt.ylabel("Number of Samples")
    plt.xticks(rotation=0)

    plt.tight_layout()
    plt.savefig(f"{name.replace(' ', '_')}_language_distribution.png")
    plt.show()

print("EDA charts saved successfully!")
