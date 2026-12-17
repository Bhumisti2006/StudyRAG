from collections import OrderedDict
import hashlib
import re
import threading
from core.llm_utils import generate_with_retry, generate_stream_with_retry

CITATION_PATTERN = re.compile(r"\[([^\[\]]+?),\s*Page\s*(\d+)\]", re.IGNORECASE)
_ANSWER_CACHE: OrderedDict[str, str] = OrderedDict()
_ANSWER_CACHE_LOCK = threading.Lock()
_MAX_ANSWER_CACHE = 200


def _build_answer_cache_key(query: str, chunks: list[dict]) -> str:
    """Hashes query + exact chunk source/page/text so different users' files never collide."""
    h = hashlib.sha256()
    h.update(query.strip().lower().encode("utf-8"))
    for ch in chunks:
        meta = ch.get("metadata", {})
        h.update(b"\x00")
        h.update(str(meta.get("source", "")).encode("utf-8"))
        h.update(b":")
        h.update(str(meta.get("page", "")).encode("utf-8"))
        h.update(b":")
        h.update(ch.get("text", "").encode("utf-8"))
    return h.hexdigest()


def _answer_cache_get(
    key: str,
    cache: OrderedDict[str, str] | None = None,
) -> str | None:
    if cache is not None:
        if key in cache:
            cache.move_to_end(key)
            return cache[key]
        return None
    with _ANSWER_CACHE_LOCK:
        if key in _ANSWER_CACHE:
            _ANSWER_CACHE.move_to_end(key)
            return _ANSWER_CACHE[key]
    return None


def _answer_cache_put(
    key: str,
    value: str,
    cache: OrderedDict[str, str] | None = None,
) -> None:
    if cache is not None:
        cache[key] = value
        cache.move_to_end(key)
        if len(cache) > _MAX_ANSWER_CACHE:
            cache.popitem(last=False)
        return
    with _ANSWER_CACHE_LOCK:
        _ANSWER_CACHE[key] = value
        _ANSWER_CACHE.move_to_end(key)
        if len(_ANSWER_CACHE) > _MAX_ANSWER_CACHE:
            _ANSWER_CACHE.popitem(last=False)


def format_context(chunks: list[dict], max_chars_per_chunk: int = 900) -> str:
    formatted = []
    for ch in chunks:
        meta = ch["metadata"]
        cite_tag = f"[{meta['source']}, Page {meta['page']}]"
        snippet = ch["text"][:max_chars_per_chunk]
        formatted.append(
            f"Citation Tag: {cite_tag} | Section: {meta.get('section', 'General')}\n{snippet}"
        )
    return "\n\n---\n\n".join(formatted)


def _best_matching_tag(sentence: str, chunks: list[dict]) -> str:
    """Finds the retrieved chunk with highest token overlap to attach its verified [source, Page X]."""
    s_tokens = set(re.findall(r"[a-zA-Z0-9]{3,}", sentence.lower()))
    best_meta = chunks[0]["metadata"]
    best_overlap = -1
    for ch in chunks:
        c_tokens = set(re.findall(r"[a-zA-Z0-9]{3,}", ch["text"].lower()))
        overlap = len(s_tokens & c_tokens)
        if overlap > best_overlap:
            best_overlap = overlap
            best_meta = ch["metadata"]
    return f"[{best_meta['source']}, Page {best_meta['page']}]"


def validate_and_fix_citations(
    answer: str,
    chunks: list[dict],
    strict_line_citations: bool = True,
) -> str:
    """
    1. Normalizes citation variants into exact [SourceFilename, Page X].
    2. Verifies every cited (source, page) points to an actual retrieved chunk.
    3. When strict_line_citations=True (RAG mode), guarantees every factual line has a citation.
    """
    if not answer or not chunks:
        return answer
    if "insufficient detail in the uploaded notes" in answer.lower():
        return answer

    valid_pairs = {
        (ch["metadata"]["source"], int(ch["metadata"]["page"]))
        for ch in chunks
    }
    source_to_page = {
        ch["metadata"]["source"].lower(): (ch["metadata"]["source"], int(ch["metadata"]["page"]))
        for ch in reversed(chunks)
    }
    default_meta = chunks[0]["metadata"]
    default_tag = f"[{default_meta['source']}, Page {default_meta['page']}]"

    # Normalize bracketed and parenthesized citations, "Source:" prefixes, or "p." abbreviations
    # Supports filenames containing commas and balanced parentheses (e.g., "GT (ch-5,8).pdf")
    cleaned = re.sub(
        r"\[\s*(?:Source:\s*)?([^\[\]]+?)\s*[,|]\s*(?:Page|p\.?)\s*(\d+)\s*\]",
        r"[\1, Page \2]",
        answer,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(
        r"\(\s*(?:Source:\s*)?((?:[^\[\]\(\)]|\([^\[\]\(\)]*\))+?)\s*[,|]\s*(?:Page|p\.?)\s*(\d+)\s*\)",
        r"[\1, Page \2]",
        cleaned,
        flags=re.IGNORECASE,
    )

    # Verify cited source & page against retrieved chunks
    def _verify_match(match: re.Match) -> str:
        src = match.group(1).strip()
        pg = int(match.group(2))
        if (src, pg) in valid_pairs:
            return f"[{src}, Page {pg}]"
        if src.lower() in source_to_page:
            true_src, true_pg = source_to_page[src.lower()]
            return f"[{true_src}, Page {true_pg}]"
        return default_tag

    cleaned = CITATION_PATTERN.sub(_verify_match, cleaned)

    if not strict_line_citations:
        return cleaned

    # Enforce sentence/line-level citation coverage for strict RAG answers
    fixed_lines: list[str] = []
    for line in cleaned.splitlines():
        stripped = line.strip()
        if (
            not stripped
            or stripped.startswith("#")
            or stripped.startswith("$$")
            or (stripped.endswith(":") and len(stripped) < 60)
        ):
            fixed_lines.append(line)
            continue

        if not CITATION_PATTERN.search(stripped):
            tag = _best_matching_tag(stripped, chunks)
            if stripped.endswith("."):
                line = f"{line.rstrip()[:-1]} {tag}."
            else:
                line = f"{line.rstrip()} {tag}"
        fixed_lines.append(line)

    return "\n".join(fixed_lines)


def generate_grounded_answer(
    query: str,
    chunks: list[dict],
    use_cache: bool = True,
    cache: OrderedDict[str, str] | None = None,
) -> str:
    """Strict RAG: Answers student query strictly from retrieved note chunks with verified citations."""
    cache_key = _build_answer_cache_key(query, chunks)
    if use_cache:
        cached = _answer_cache_get(cache_key, cache=cache)
        if cached is not None:
            return cached

    from google.genai import types

    context_block = format_context(chunks)
    system_instruction = (
        "You are StudyRAG, a strict, verifiable academic study assistant. "
        "Answer the student's question USING ONLY the provided context chunks. "
        "Every single sentence or bullet point MUST include the exact Citation Tag from the chunk header, "
        "for example: 'A simple graph with n >= 3 vertices and minimum degree >= n/2 has a Hamilton circuit [notes.pdf, Page 2].' "
        "Do NOT omit the citation even for a 1-sentence answer. "
        "Do NOT use outside knowledge. If the provided chunks do not contain enough detail to answer, "
        "explicitly state: 'Insufficient detail in the uploaded notes to answer this completely.'"
    )
    prompt = f"Context Chunks:\n{context_block}\n\nStudent Question: {query}"
    res = generate_with_retry(
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=0.0,
        ),
    )
    verified = validate_and_fix_citations(res.text or "", chunks, strict_line_citations=True)
    if use_cache:
        _answer_cache_put(cache_key, verified, cache=cache)
    return verified


def generate_grounded_answer_stream(
    query: str,
    chunks: list[dict],
    cache: OrderedDict[str, str] | None = None,
):
    """Streams strict RAG tokens in real time and caches the citation-verified answer."""
    cache_key = _build_answer_cache_key(query, chunks)
    cached = _answer_cache_get(cache_key, cache=cache)
    if cached is not None:
        yield cached
        return

    from google.genai import types

    context_block = format_context(chunks)
    system_instruction = (
        "You are StudyRAG, a strict, verifiable academic study assistant. "
        "Answer the student's question USING ONLY the provided context chunks. "
        "Every single sentence or bullet point MUST include the exact Citation Tag from the chunk header, e.g. [notes.pdf, Page 2]. "
        "Do NOT use outside knowledge."
    )
    prompt = f"Context Chunks:\n{context_block}\n\nStudent Question: {query}"
    collected: list[str] = []
    for token in generate_stream_with_retry(
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=0.0,
        ),
    ):
        collected.append(token)
        yield token

    full_text = "".join(collected)
    verified = validate_and_fix_citations(full_text, chunks, strict_line_citations=True)
    _answer_cache_put(cache_key, verified, cache=cache)


def generate_marks_model_answer(
    question: str,
    marks: int,
    chunks: list[dict] | None = None,
) -> str:
    """
    Generates a complete, exam-ready model answer tailored to 2, 5, or 10 marks using Gemini.
    If matching note chunks exist, incorporates and cites them; otherwise drafts a full answer from LLM knowledge.
    """
    if marks <= 2:
        rubric = (
            "Write a crisp, high-scoring 2-Mark university exam answer (3-4 sentences max, ~50-70 words). "
            "Include the exact formal definition and primary theorem/formula."
        )
    elif marks <= 5:
        rubric = (
            "Write a structured 5-Mark university exam answer (~150-220 words). "
            "Format clearly with:\n"
            "1. **Definition / Statement**\n"
            "2. **Key Properties / Steps** (4-5 crisp bullet points)\n"
            "3. **Example or Application**"
        )
    else:
        rubric = (
            f"Write a comprehensive, full-marks {marks}-Mark university exam answer (~350-450 words). "
            "Format clearly with:\n"
            "1. **Introduction & Formal Definition**\n"
            "2. **Theorem Statement & Detailed Proof / Derivation** (step-by-step)\n"
            "3. **Worked Example** (with clear vertex/edge or step breakdown)\n"
            "4. **Key Properties & Exam Takeaways**"
        )

    if chunks:
        context_block = format_context(chunks)
        system_instruction = (
            "You are an expert university exam tutor. Draft a complete, high-scoring model answer tailored "
            "to the specified marks rubric. Prioritize terminology, definitions, and proofs from the student's "
            "Course Notes Context below and attach the exact Citation Tag [SourceFilename, Page X] to points "
            "drawn from those notes. Where the notes are brief, use your academic expertise to complete "
            "derivations, steps, and examples so the student receives a full-marks answer."
        )
        prompt = (
            f"Exam Question ({marks} Marks): {question}\n\n"
            f"Formatting Rubric:\n{rubric}\n\n"
            f"Course Notes Context (Reference):\n{context_block}"
        )
    else:
        system_instruction = (
            "You are an expert university exam tutor. Draft a complete, accurate, high-scoring model exam answer "
            "strictly following the requested marks rubric. Use clear headings, bullet points, and LaTeX math ($...$ / $$...$$). "
            "Do NOT invent fake file or page citations."
        )
        prompt = (
            f"Exam Question ({marks} Marks): {question}\n\n"
            f"Formatting Rubric:\n{rubric}"
        )

    from google.genai import types

    res = generate_with_retry(
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=0.2,
        ),
    )
    raw_text = res.text or ""
    if chunks:
        return validate_and_fix_citations(raw_text, chunks, strict_line_citations=False)
    return raw_text

