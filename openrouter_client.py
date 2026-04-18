"""
OpenRouter API client for LLM chat completions.
Uses OpenAI SDK with OpenRouter base URL.
"""

import os
import re
from typing import Optional

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

from config import OPENROUTER_API_BASE, OPENROUTER_API_KEY, OPENROUTER_MODEL

MOJIBAKE_INDICATORS = ("Ø", "Ù", "Ã", "â")


def _contains_arabic(text: str) -> bool:
    return bool(re.search(r"[\u0600-\u06FF]", text))


def _repair_mojibake(text: str) -> str:
    if not text:
        return ""
    if _contains_arabic(text):
        return text
    if not any(token in text for token in MOJIBAKE_INDICATORS):
        return text

    for encoding in ("latin1", "cp1252"):
        try:
            repaired = text.encode(encoding).decode("utf-8")
        except UnicodeError:
            continue
        if _contains_arabic(repaired):
            return repaired
    return text


def chat_completion(
    messages: list[dict[str, str]],
    api_key: Optional[str] = None,
    model: Optional[str] = None,
    temperature: float = 0.3,
    max_tokens: int = 1200,
    stream: bool = False,
) -> str:
    """
    Call OpenRouter chat completion API via OpenAI-compatible client.
    """
    key = api_key or OPENROUTER_API_KEY or os.getenv("OPENROUTER_API_KEY")
    if not key:
        raise ValueError("OPENROUTER_API_KEY not set. Add it to .env or pass api_key.")

    model_name = model or OPENROUTER_MODEL or os.getenv("OPENROUTER_MODEL", "deepseek/deepseek-chat")
    client = OpenAI(base_url=OPENROUTER_API_BASE, api_key=key)

    response = client.chat.completions.create(
        model=model_name,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
        stream=stream,
        extra_headers={
            "HTTP-Referer": "http://localhost",
            "X-OpenRouter-Title": "Legal-RAG",
        },
    )

    if stream:
        content = "".join(chunk.choices[0].delta.content or "" for chunk in response)
        return _repair_mojibake(content)

    content = response.choices[0].message.content or ""
    return _repair_mojibake(content)
