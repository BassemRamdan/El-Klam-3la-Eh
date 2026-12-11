import re
TOKEN_PATTERN = re.compile(r'[\u0600-\u06FF]+|[A-Za-z]+(?:\'[A-Za-z]+)?|\d+|[^\w\s]', re.UNICODE)

def tokenize(text):
    return TOKEN_PATTERN.findall(str(text))

def identify_language(token):
    if re.search(r'[\u0600-\u06FF]', token): return 'AR'
    if re.search(r'[A-Za-z]', token): return 'EN'
    return 'OTHER_NE'

def tag_tokens(tokens):
    return [identify_language(t) for t in tokens]
