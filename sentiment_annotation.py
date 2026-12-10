
import pandas as pd
import re

import torch
from torch.utils.data import Dataset, DataLoader, random_split

df = pd.read_excel("ANNOTATION_250_AUTO.xlsx")

positive_words = {
    "جميل", "رائع", "ممتاز", "سعيد", "مبسوط", "احب",
    "حلو", "فرح", "نجاح", "مميز", "ممتعة", "مفيد",
    "فرحة", "الفرح", "بحب", "عظيم", "مبهج", "راحة",
    "ثقة", "اثق", "متحمس", "مبسوطه", "حلوة",
    "happy", "good", "great", "love", "excellent",
    "amazing", "wonderful", "best"
}

negative_words = {
    "سيء", "وحش", "حزين", "زعلان", "اكره", "كره",
    "فشل", "صعب", "الاصعب", "مشكلة", "تعب", "متضايق",
    "اسوء", "الوحده", "وحدة", "يطاردك", "اذتني",
    "اذاني", "خايف", "خوف", "وجع", "الم", "ندم",
    "اكتئاب", "انقرض", "كرهت", "مؤلم", "حزن",
    "bad", "sad", "hate", "worst", "terrible",
    "awful", "angry", "disappointed"
}

negation_words = {"مش", "ليس", "لا", "لم", "لن", "ما"}

def analyze_sentiment(text):
    words = re.findall(
        r'[\u0600-\u06FF]+|[a-zA-Z]+',
        str(text).lower()
    )

    positive = 0
    negative = 0

    for i, word in enumerate(words):
        is_negated = (
            i > 0 and words[i - 1] in negation_words
        )

        if word in positive_words:
            if is_negated:
                negative += 1
            else:
                positive += 1

        elif word in negative_words:
            if is_negated:
                positive += 1
            else:
                negative += 1

    if positive > negative:
        return "Positive"
    elif negative > positive:
        return "Negative"
    return "Neutral"


df["Sentiment"] = df["Text"].apply(analyze_sentiment)

df.to_excel("ANNOTATION_250_COMPLETE.xlsx", index=False)

print("SENTIMENT ANNOTATION COMPLETED")
print(df["Sentiment"].value_counts())

print("\nExamples:")
print(df[["Text", "Sentiment"]].head(10))
## data loadeers



# Load annotation data
df = pd.read_excel("ANNOTATION_250_COMPLETE.xlsx")

# Load vocabularies
def load_vocab(file_path):
    vocab = {}
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            token, idx = line.rstrip("\n").split("\t")
            vocab[token] = int(idx)
    return vocab

word_vocab = load_vocab("word_vocabulary.txt")
char_vocab = load_vocab("character_vocabulary.txt")

# Label mappings
sentiment_labels = {
    "Positive": 0,
    "Negative": 1,
    "Neutral": 2
}

lid_labels = {
    "AR": 0,
    "EN": 1,
    "OTHER_NE": 2
}

class NLPDataset(Dataset):
    def __init__(self, dataframe, word_vocab, char_vocab):
        self.data = dataframe.reset_index(drop=True)
        self.word_vocab = word_vocab
        self.char_vocab = char_vocab

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        row = self.data.iloc[index]

        tokens = str(row["Tokens"]).split("|")
        tags = str(row["LID_Tags"]).split("|")

        tokens = [token.strip() for token in tokens if token.strip()]
        tags = [tag.strip() for tag in tags if tag.strip()]

        # Word-level encoding
        word_ids = [
            self.word_vocab.get(token.lower(), self.word_vocab["<UNK>"])
            for token in tokens
        ]

        # Character-level encoding
        text = str(row["Normalized_Text"])
        char_ids = [
            self.char_vocab.get(char, self.char_vocab["<UNK>"])
            for char in text
        ]

        # LID labels
        lid_ids = [
            lid_labels.get(tag, lid_labels["OTHER_NE"])
            for tag in tags
        ]

        # Keep LID labels aligned with tokens
        length = min(len(word_ids), len(lid_ids))
        word_ids = word_ids[:length]
        lid_ids = lid_ids[:length]

        sentiment_id = sentiment_labels.get(
            str(row["Sentiment"]).strip(), 2
        )

        return {
            "word_ids": torch.tensor(word_ids, dtype=torch.long),
            "char_ids": torch.tensor(char_ids, dtype=torch.long),
            "lid_ids": torch.tensor(lid_ids, dtype=torch.long),
            "sentiment": torch.tensor(sentiment_id, dtype=torch.long)
        }


# Create dataset
dataset = NLPDataset(df, word_vocab, char_vocab)

# Split annotated samples into train and validation
train_size = int(0.8 * len(dataset))
val_size = len(dataset) - train_size

generator = torch.Generator().manual_seed(42)
train_dataset, val_dataset = random_split(
    dataset, [train_size, val_size], generator=generator
)

# Create loaders
train_loader = DataLoader(
    train_dataset, batch_size=16, shuffle=True, collate_fn=lambda x: x
)

val_loader = DataLoader(
    val_dataset, batch_size=16, shuffle=False, collate_fn=lambda x: x
)

print("\nDATA LOADERS CREATED")
print("Training samples:", len(train_dataset))
print("Validation samples:", len(val_dataset))
print("Training batches:", len(train_loader))
print("Validation batches:", len(val_loader))
print("Tasks: LID, Sentiment, Multitask")
print("Representations: Word-level and Character-level")
