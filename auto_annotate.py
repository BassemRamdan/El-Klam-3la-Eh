
import pandas as pd
import re

df = pd.read_excel("ANNOTATION_250.xlsx")

# Force annotation columns to accept text
df["Tokens"] = ""
df["LID_Tags"] = ""

def tokenize(text):
    text = str(text)
    pattern = r"[\u0600-\u06FF]+|[a-zA-Z]+(?:'[a-zA-Z]+)?|\d+|[^\w\s]"
    return re.findall(pattern, text)

def identify_language(token):
    if re.search(r"[\u0600-\u06FF]", token):
        return "AR"
    elif re.search(r"[a-zA-Z]", token):
        return "EN"
    else:
        return "OTHER_NE"

for index, row in df.iterrows():
    tokens = tokenize(row["Text"])
    tags = [identify_language(token) for token in tokens]

    df.at[index, "Tokens"] = " | ".join(tokens)
    df.at[index, "LID_Tags"] = " | ".join(tags)

df.to_excel("ANNOTATION_250_AUTO.xlsx", index=False)

print("AUTOMATIC ANNOTATION COMPLETED")
print("Total samples:", len(df))
print("\nExample:")
print("Text:", df.loc[0, "Text"])
print("Tokens:", df.loc[0, "Tokens"])
print("LID Tags:", df.loc[0, "LID_Tags"])
