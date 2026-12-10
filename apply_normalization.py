
import pandas as pd
from normalizer import normalize_arabic

# Load cleaned datasets
msa = pd.read_csv("MSA_CLEANED.csv")
egyptian = pd.read_csv("EGYPTIAN_CLEANED.csv")

# Keep original text and create normalized copies
msa["Normalized_Text"] = msa["Text"].apply(normalize_arabic)
egyptian["Normalized_Text"] = egyptian["Text"].apply(normalize_arabic)

# Save normalized datasets
msa.to_csv("MSA_NORMALIZED.csv", index=False, encoding="utf-8-sig")
egyptian.to_csv("EGYPTIAN_NORMALIZED.csv", index=False, encoding="utf-8-sig")

print("NORMALIZATION COMPLETED")
print("MSA samples:", len(msa))
print("Egyptian samples:", len(egyptian))

print("\nBefore:", msa["Text"].iloc[0])
print("After: ", msa["Normalized_Text"].iloc[0])
