import re


def normalize(text):
    text = text.replace("أ", "ا")
    text = text.replace("إ", "ا")
    text = text.replace("آ", "ا")
    text = text.replace("ة", "ه")
    return text


def advanced_legal_clean(text):
    text = re.sub(r"\d{7,}", "", text)
    text = re.sub(r"[a-zA-Z]", "", text)

    text = re.sub(r"الماده", "المادة", text)
    text = re.sub(r"المادة\s*\n\s*(\d+)", r"المادة \1", text)

    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n+", "\n", text)

    return text.strip()
