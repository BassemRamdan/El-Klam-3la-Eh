
import re

def normalize_arabic(text):
    # Remove Arabic diacritics (Tashkeel)
    text = re.sub(r'[\u064B-\u065F\u0670]', '', text)

    # Remove Tatweel
    text = text.replace('ـ', '')

    # Normalize Arabic letters
    text = re.sub('[أإآ]', 'ا', text)
    text = text.replace('ى', 'ي')

    # Remove extra spaces
    text = re.sub(r'\s+', ' ', text).strip()

    return text


# Test normalization
samples = [
    "أحمد يقرأ القرآن الكريم",
    "إِنَّ الطَّالِبَ مُجْتَهِدٌ",
    "أنا أحب البرمجةـ",
    "فتى جميل"
]

for sample in samples:
    print("Original:  ", sample)
    print("Normalized:", normalize_arabic(sample))
    print("-" * 40)



print("\nEnglish Preservation Test")

test_text = "أنا أحب reading books و learning new skills"

result = normalize_arabic(test_text)

print("Original:  ", test_text)
print("Normalized:", result)
