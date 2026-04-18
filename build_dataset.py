import json
import re
from pathlib import Path

from chunker_ocr import split_into_articles
from ocr_extractor import extract_text_ocr
from text_cleaner import advanced_legal_clean, normalize

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR.parent / "data"
OUTPUT_DATASET = BASE_DIR.parent / "dataset" / "dataset.json"

PDF_SOURCES = [
    {
        "file_name": "civil_law.pdf",
        "law_id": "civil_law",
        "law_name_ar": "القانون المدني السوري",
        "law_name_en": "Syrian Civil Law",
    },
    {
        "file_name": "personal_status_law.pdf",
        "law_id": "personal_status_law",
        "law_name_ar": "قانون الأحوال الشخصية السوري",
        "law_name_en": "Syrian Personal Status Law",
    },
    {
        "file_name": "penal_code.pdf",
        "law_id": "penal_code",
        "law_name_ar": "قانون العقوبات السوري",
        "law_name_en": "Syrian Penal Code",
    },
]


def _extract_article_number(chunk: str) -> str:
    match = re.search(r"المادة\s+(\d+)", chunk)
    return match.group(1) if match else "0"


def build_dataset() -> list[dict]:
    dataset: list[dict] = []

    for source in PDF_SOURCES:
        pdf_path = DATA_DIR / source["file_name"]
        if not pdf_path.exists():
            print(f"Skipping missing file: {pdf_path}")
            continue

        text = extract_text_ocr(str(pdf_path))
        text = normalize(text)
        text = advanced_legal_clean(text)
        chunks = split_into_articles(text)

        for chunk in chunks:
            dataset.append(
                {
                    "text": chunk,
                    "article": _extract_article_number(chunk),
                    "law": source["law_id"],
                    "law_name_ar": source["law_name_ar"],
                    "law_name_en": source["law_name_en"],
                    "jurisdiction": "SY",
                    "source_file": source["file_name"],
                }
            )

    return dataset


if __name__ == "__main__":
    OUTPUT_DATASET.parent.mkdir(parents=True, exist_ok=True)
    dataset = build_dataset()
    with OUTPUT_DATASET.open("w", encoding="utf-8") as file:
        json.dump(dataset, file, ensure_ascii=False, indent=2)
    print(f"Dataset created successfully: {len(dataset)} articles")
