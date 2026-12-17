from collections import OrderedDict
from pydantic import BaseModel
from core.vector_store import HybridStudyStore
from core.llm_utils import generate_with_retry

_MAX_SESSION_CACHE = 100


class SyllabusDecision(BaseModel):
    in_syllabus: bool
    matched_topic: str
    reason: str


def _extract_topic_label(syllabus_text: str) -> str:
    first_line = syllabus_text.strip().splitlines()[0] if syllabus_text.strip() else "Course Syllabus"
    return first_line.lstrip("#").strip()[:80]


def _get_store_cache(store: HybridStudyStore) -> OrderedDict[tuple[tuple[int, int], str], "SyllabusDecision"]:
    cache = getattr(store, "_gate_cache", None)
    if cache is None:
        cache = OrderedDict()
        setattr(store, "_gate_cache", cache)
    return cache


def _get_store_version(store: HybridStudyStore) -> tuple[int, int]:
    """Changes whenever chunks are added, overwritten, or cleared so syllabi never hit stale cache."""
    mutation_ver = int(getattr(store, "_version", 0))
    try:
        if hasattr(store, "collection") and store.collection is not None:
            return (mutation_ver, int(store.collection.count()))
    except Exception:
        pass
    return (mutation_ver, len(getattr(store, "notes_docs", ())))


def _cache_put(
    cache: OrderedDict[tuple[tuple[int, int], str], "SyllabusDecision"],
    key: tuple[tuple[int, int], str],
    value: "SyllabusDecision",
) -> None:
    cache[key] = value
    cache.move_to_end(key)
    if len(cache) > _MAX_SESSION_CACHE:
        cache.popitem(last=False)


def check_syllabus_boundary(query: str, store: HybridStudyStore) -> SyllabusDecision:
    """Stage 1 Gate: Uses per-session cache + embedding thresholds before invoking an LLM judge."""
    cache = _get_store_cache(store)
    cache_key = (_get_store_version(store), query.strip().lower())
    if cache_key in cache:
        cache.move_to_end(cache_key)
        return cache[cache_key]

    syllabus_hits = store.search_syllabus(query, top_k=3)
    if not syllabus_hits:
        return SyllabusDecision(
            in_syllabus=False,
            matched_topic="None",
            reason="No syllabus has been uploaded yet.",
        )

    top_hit = syllabus_hits[0]
    top_score = top_hit["score"]

    # Fast-path 1: High semantic similarity -> unambiguously in syllabus (0 LLM calls)
    if top_score >= 0.56:
        decision = SyllabusDecision(
            in_syllabus=True,
            matched_topic=_extract_topic_label(top_hit["text"]),
            reason=f"High syllabus alignment (similarity {top_score:.2f}).",
        )
        _cache_put(cache, cache_key, decision)
        return decision

    # Fast-path 2: Low semantic similarity -> clearly out of syllabus (0 LLM calls)
    if top_score < 0.34:
        decision = SyllabusDecision(
            in_syllabus=False,
            matched_topic="None",
            reason=f"Topic does not match your uploaded syllabus (similarity {top_score:.2f}).",
        )
        _cache_put(cache, cache_key, decision)
        return decision

    # Borderline zone (0.34 <= score < 0.56): use LLM judge
    syllabus_context = "\n".join([f"- {h['text']}" for h in syllabus_hits])
    prompt = f"""You are a strict academic syllabus boundary validator.
Determine if the student's question falls within the topics listed in the syllabus excerpts below.

Syllabus Excerpts:
{syllabus_context}

Student Question: "{query}"

Rules:
- If the core concept of the question is covered or directly implied by the syllabus excerpts, set in_syllabus=True and identify the closest matched_topic.
- If the question asks about an unrelated subject, external domain, or topic clearly absent from the syllabus, set in_syllabus=False.
"""
    from google.genai import types

    res = generate_with_retry(
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=0.0,
            response_mime_type="application/json",
            response_schema=SyllabusDecision,
        ),
    )
    if not res or not res.text:
        return SyllabusDecision(
            in_syllabus=False,
            matched_topic="None",
            reason="Could not verify syllabus alignment (empty model response).",
        )
    decision = SyllabusDecision.model_validate_json(res.text)
    _cache_put(cache, cache_key, decision)
    return decision