import re
from typing import Any

from bm25_search import BM25Index
from config import TOP_K_RERANK
from embeddings import ArabicEmbedder
from openrouter_client import chat_completion
from reranker import LegalReranker
from retriever import HybridRetriever

QUERY_REFINER_PROMPT = """أنت مساعد قانوني سوري.
أعد صياغة سؤال المستخدم في جملة واحدة قانونية واضحة وصالحة للبحث في القوانين السورية.
لا تُجب على السؤال ولا تضف أي شرح.

السؤال الأصلي:
{original_question}
"""

LEGAL_CONSULTANT_PROMPT = """أنت محام سوري خبير في القانون المدني والأحوال الشخصية والعقوبات.

قواعد إلزامية:
1) استخدم فقط النصوص القانونية الموجودة في السياق أدناه.
2) لا تذكر أي مادة غير موجودة في السياق.
3) لا تكرر الجمل أو الفقرات.
4) إذا كان السياق غير كافٍ، صرّح بذلك بوضوح.

السياق القانوني:
{retrieved_articles}

سؤال المستخدم:
{user_question}

صيغة الجواب:
- فهم الوقائع
- التكييف القانوني
- تطبيق المواد على الحالة
- النتيجة العملية
"""

SAFE_NO_ANSWER_MESSAGE = (
    "النصوص القانونية المسترجعة غير كافية لإعطاء جواب دقيق. "
    "يرجى توضيح الوقائع أكثر أو استشارة محام مختص."
)

ARTICLE_CITATION_REGEX = re.compile(r"(?:المادة|مادة)\s*(\d+)")
MOJIBAKE_INDICATORS = ("Ø", "Ù", "Ã", "â")


def _contains_arabic(text: str) -> bool:
    return bool(re.search(r"[\u0600-\u06FF]", text))


def repair_mojibake(text: str) -> str:
    """Attempt to repair common UTF-8->Latin-1 mojibake."""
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


def dedupe_repeated_sentences(text: str) -> str:
    """Remove exact repeated sentences to avoid degenerate loops from model output."""
    if not text:
        return text

    chunks = re.split(r"(?<=[\.\!\؟\n])\s+", text.strip())
    seen: set[str] = set()
    filtered: list[str] = []
    for chunk in chunks:
        normalized = re.sub(r"\s+", " ", chunk).strip()
        if not normalized:
            continue
        if normalized in seen:
            continue
        seen.add(normalized)
        filtered.append(chunk.strip())
    return " ".join(filtered).strip()


def expand_query(query: str) -> str:
    return f"{query} قانون سوري"


def refine_query(original_question: str, temperature: float = 0.1) -> str:
    prompt = QUERY_REFINER_PROMPT.format(original_question=original_question)
    messages = [
        {"role": "system", "content": "أنت مساعد لصياغة الأسئلة القانونية السورية."},
        {"role": "user", "content": prompt},
    ]
    refined = chat_completion(messages, temperature=temperature, max_tokens=120)
    refined_text = repair_mojibake((refined or "").strip())
    if not refined_text:
        return original_question
    if original_question and len(refined_text) > (2 * len(original_question)):
        return original_question
    return refined_text


def normalize_query(query: str) -> str:
    return (
        query.replace("أ", "ا")
        .replace("إ", "ا")
        .replace("آ", "ا")
        .replace("ى", "ي")
        .replace("ـ", "")
    )


def filter_relevant_chunks(
    chunks: list[dict[str, Any]],
    limit: int = TOP_K_RERANK,
) -> list[dict[str, Any]]:
    seen: set[tuple[str, int | None]] = set()
    result: list[dict[str, Any]] = []

    for chunk in chunks:
        metadata = chunk.get("metadata", {})
        law_key = str(metadata.get("law_id") or metadata.get("law") or metadata.get("source_file") or "")
        article_number = metadata.get("article_number")
        dedupe_key = (law_key, article_number)
        if dedupe_key in seen:
            continue
        seen.add(dedupe_key)
        result.append(chunk)
        if len(result) >= max(1, limit):
            break
    return result


class RAGPipeline:
    def __init__(self, retriever: HybridRetriever, reranker: LegalReranker):
        self.retriever = retriever
        self.reranker = reranker

    def _format_context(self, chunks: list[dict[str, Any]]) -> str:
        parts: list[str] = []
        for chunk in chunks:
            metadata = chunk.get("metadata", {})
            article_number = metadata.get("article_number", "?")
            law_name = metadata.get("law_name_ar") or metadata.get("law") or "القانون السوري"
            law_id = metadata.get("law_id", "unknown_law")
            source_file = metadata.get("source_file", "غير محدد")
            parts.append(
                "\n".join(
                    [
                        f"القانون: {law_name}",
                        f"معرف القانون: {law_id}",
                        f"المادة: {article_number}",
                        f"المصدر: {source_file}",
                        "النص:",
                        chunk.get("text", ""),
                    ]
                )
            )
        return "\n\n".join(parts)

    def step_retrieve(self, question: str) -> list[dict[str, Any]]:
        normalized_question = normalize_query(question)
        expanded_query = expand_query(normalized_question)
        return self.retriever.retrieve(expanded_query)

    def step_rerank(self, question: str, candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return self.reranker.rerank(question, candidates)

    def step_generate(
        self,
        question: str,
        relevant: list[dict[str, Any]],
        temperature: float = 0.2,
    ) -> tuple[str, list[int]]:
        if not relevant:
            return SAFE_NO_ANSWER_MESSAGE, []

        context_chunks = filter_relevant_chunks(relevant, limit=TOP_K_RERANK)
        if not context_chunks:
            return SAFE_NO_ANSWER_MESSAGE, []

        context = self._format_context(context_chunks)
        prompt = LEGAL_CONSULTANT_PROMPT.format(
            retrieved_articles=context,
            user_question=question,
        )

        messages = [
            {
                "role": "system",
                "content": "أنت مستشار قانوني سوري دقيق. لا تذكر مواد غير موجودة في السياق.",
            },
            {"role": "user", "content": prompt},
        ]

        raw_answer = chat_completion(
            messages,
            temperature=temperature,
            max_tokens=900,
        )
        answer = dedupe_repeated_sentences(repair_mojibake(raw_answer or "").strip())
        if not answer:
            answer = SAFE_NO_ANSWER_MESSAGE

        valid_articles: set[int] = set()
        for chunk in context_chunks:
            article_number = chunk.get("metadata", {}).get("article_number")
            if article_number is None:
                continue
            try:
                valid_articles.add(int(article_number))
            except (TypeError, ValueError):
                continue

        cited = sorted(
            {
                int(match.group(1))
                for match in ARTICLE_CITATION_REGEX.finditer(answer)
                if int(match.group(1)) in valid_articles
            }
        )
        return answer, cited

    def run(
        self,
        question: str,
        refined_question: str | None = None,
        temperature: float = 0.2,
    ) -> dict[str, Any]:
        final_question = refined_question if refined_question is not None else question
        candidates = self.step_retrieve(final_question)

        if not candidates:
            return {
                "answer": "لم أتمكن من العثور على مواد قانونية ذات صلة في قاعدة المعرفة الحالية.",
                "relevant_articles": [],
                "retrieved_articles": [],
                "citations": [],
            }

        relevant = self.step_rerank(final_question, candidates)
        if not relevant:
            return {
                "answer": SAFE_NO_ANSWER_MESSAGE,
                "relevant_articles": [],
                "retrieved_articles": candidates,
                "citations": [],
            }
        answer, cited = self.step_generate(final_question, relevant, temperature)
        return {
            "answer": answer,
            "relevant_articles": relevant,
            "retrieved_articles": candidates,
            "citations": cited,
        }


def create_rag_pipeline() -> RAGPipeline:
    embedder = ArabicEmbedder()
    bm25 = BM25Index()
    from ingest import load_bm25_index

    load_bm25_index(bm25)
    retriever = HybridRetriever(embedder, bm25)
    reranker = LegalReranker()
    return RAGPipeline(retriever, reranker)
