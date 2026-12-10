
import re
from collections import Counter

# Use training data only
with open("MSA_TRAIN_SPLIT.txt", "r", encoding="utf-8") as f:
    texts = [line.strip() for line in f if line.strip()]

MIN_FREQ = 2

# Word vocabulary
word_counts = Counter()

for text in texts:
    words = re.findall(
        r'[\u0600-\u06FF]+|[a-zA-Z]+|\d+',
        text.lower()
    )
    word_counts.update(words)

word_vocab = ["<PAD>", "<UNK>"]
word_vocab += sorted(
    word for word, count in word_counts.items()
    if count >= MIN_FREQ
)

word_to_id = {word: idx for idx, word in enumerate(word_vocab)}

# Character vocabulary
char_counts = Counter()

for text in texts:
    char_counts.update(text)

char_vocab = ["<PAD>", "<UNK>"]
char_vocab += sorted(
    char for char, count in char_counts.items()
    if count >= MIN_FREQ and char not in ["<PAD>", "<UNK>"]
)

char_to_id = {char: idx for idx, char in enumerate(char_vocab)}

# Save word vocabulary with IDs
with open("word_vocabulary.txt", "w", encoding="utf-8") as f:
    for word, idx in word_to_id.items():
        f.write(f"{word}\t{idx}\n")

# Save character vocabulary with IDs
with open("character_vocabulary.txt", "w", encoding="utf-8") as f:
    for char, idx in char_to_id.items():
        f.write(f"{char}\t{idx}\n")

print("VOCABULARY CREATED")
print("Word Vocabulary Size:", len(word_vocab))
print("Character Vocabulary Size:", len(char_vocab))
print("Minimum Frequency:", MIN_FREQ)
print("Special tokens: <PAD>, <UNK>")
