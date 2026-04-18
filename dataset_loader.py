import json
from pathlib import Path
from typing import Any

LAW_CATALOG: dict[str, dict[str, str]] = {
    "combined_laws": {
        "law_name_ar": "القوانين السورية المجمعة",
        "law_name_en": "Combined Syrian Laws",
        "source_file": "combined_laws.pdf",
    },
    "civil_law": {
        "law_name_ar": "القانون المدني السوري",
        "law_name_en": "Syrian Civil Law",
        "source_file": "civil_law.pdf",
    },
    "penal_code": {
        "law_name_ar": "قانون العقوبات السوري",
        "law_name_en": "Syrian Penal Code",
        "source_file": "penal_code.pdf",
    },
    "personal_status_law": {
        "law_name_ar": "قانون الأحوال الشخصية السوري",
        "law_name_en": "Syrian Personal Status Law",
        "source_file": "personal_status_law.pdf",
    },
}


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _build_metadata(item: dict[str, Any]) -> dict[str, Any]:
    law_id = str(item.get("law", "combined_laws")).strip() or "combined_laws"
    catalog_entry = LAW_CATALOG.get(
        law_id,
        {
            "law_name_ar": "قانون سوري",
            "law_name_en": "Syrian Law",
            "source_file": item.get("source_file", ""),
        },
    )
    article_number = _safe_int(item.get("article"), default=0)

    return {
        "article_number": article_number,
        "article_label": f"المادة {article_number}",
        "law": law_id,
        "law_id": law_id,
        "law_name_ar": item.get("law_name_ar") or catalog_entry["law_name_ar"],
        "law_name_en": item.get("law_name_en") or catalog_entry["law_name_en"],
        "jurisdiction": item.get("jurisdiction", "SY"),
        "source_file": item.get("source_file") or catalog_entry["source_file"],
    }


def load_dataset(path: str | Path) -> list[dict[str, Any]]:
    dataset_path = Path(path)
    with dataset_path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    chunks: list[dict[str, Any]] = []
    for item in data:
        text = str(item.get("text", "")).strip()
        if not text:
            continue
        chunks.append({"text": text, "metadata": _build_metadata(item)})

    return chunks
