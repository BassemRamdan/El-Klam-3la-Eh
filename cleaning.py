"""Non-destructive text cleaning helpers; source files are never overwritten."""
import re

def clean_text(text):
    if text is None: return ''
    return re.sub(r'\s+', ' ', str(text)).strip()

def remove_empty_and_duplicates(texts):
    seen=set(); result=[]
    for value in texts:
        text=clean_text(value)
        if text and text not in seen:
            seen.add(text); result.append(text)
    return result
