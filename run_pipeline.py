import json
from ocr_extractor import extract_text_ocr
from text_cleaner import normalize, advanced_legal_clean
from chunker import split_into_articles
from dataset_builder import build_dataset

pdf_files = [
    "civil_law.pdf",
    "personal_status_law.pdf",
    "penal_code.pdf"
]

all_text = ""

# 1. OCR
for pdf in pdf_files:
    text = extract_text_ocr(pdf)

    text = normalize(text)
    text = advanced_legal_clean(text)

    all_text += text + "\n"

# 2. Chunking
chunks = split_into_articles(all_text)

# 3. Dataset
dataset = build_dataset(chunks)

# 4. Save
with open("dataset.json", "w", encoding="utf-8") as f:
    json.dump(dataset, f, ensure_ascii=False, indent=2)

print("✅ Dataset Ready!")