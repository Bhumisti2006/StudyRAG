from google.genai import types
from pydantic import BaseModel
from core.vector_store import HybridStudyStore
from core.llm_utils import generate_with_retry

_GATE_CACHE: dict[str, "SyllabusDecision"] = {}


class SyllabusDecision(BaseModel):
    in_syllabus: bool
    matched_topic: str
    reason: str


def _extract_topic_label(syllabus_text: str) -> str:
    first_line = syllabus_text.strip().splitlines()[0] if syllabus_text.strip() else "Course Syllabus"
    return first_line.lstrip("#").strip()[:80]


def check_syllabus_boundary(query: str, store: HybridStudyStore) -> SyllabusDecision:
    """Stage 1 Gate: Uses query cache + embedding thresholds before invoking an LLM judge."""
    cache_key = query.strip().lower()
    if cache_key in _GATE_CACHE:
        return _GATE_CACHE[cache_key]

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
        _GATE_CACHE[cache_key] = decision
        return decision

    # Fast-path 2: Low semantic similarity -> clearly out of syllabus (0 LLM calls)
    if top_score < 0.34:
        decision = SyllabusDecision(
            in_syllabus=False,
            matched_topic="None",
            reason=f"Topic does not match your uploaded syllabus (similarity {top_score:.2f}).",
        )
        _GATE_CACHE[cache_key] = decision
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
    res = generate_with_retry(
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=0.0,
            response_mime_type="application/json",
            response_schema=SyllabusDecision,
        ),
    )
    decision = SyllabusDecision.model_validate_json(res.text)
    _GATE_CACHE[cache_key] = decision
    return decision