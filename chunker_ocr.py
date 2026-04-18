import re


def split_into_articles(text):
    pattern = r"(المادة\s+[0-9]+)"
    parts = re.split(pattern, text)

    chunks = []

    for i in range(1, len(parts), 2):
        title = parts[i]
        content = parts[i + 1] if i + 1 < len(parts) else ""
        chunk = title + "\n" + content
        chunks.append(chunk.strip())

    return chunks
