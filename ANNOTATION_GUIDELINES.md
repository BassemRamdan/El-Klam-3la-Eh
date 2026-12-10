
# Annotation Guidelines

## 1. Sentiment Labels

- Positive: The text expresses happiness, satisfaction, or positive feelings.
- Negative: The text expresses sadness, anger, dissatisfaction, or negative feelings.
- Neutral: The text expresses information without clear positive or negative emotion.

## 2. Language Identification (LID)

Each token must have one language label:

- AR: Arabic words.
- EN: English words.
- OTHER_NE: Punctuation, emojis, numbers, URLs, and special symbols.

## 3. Tokenization

- Split each sentence into individual words.
- Keep the original word order.
- Do not remove meaningful words.
- Separate punctuation from words when possible.

## 4. Annotation Rules

- Read the full sentence before assigning sentiment.
- Assign sentiment based on sentence meaning, not individual words.
- Do not guess unclear meanings.
- Use Neutral when sentiment is not clear.
- Apply the same rules to all samples.
