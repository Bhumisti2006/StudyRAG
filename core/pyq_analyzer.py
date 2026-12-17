from functools import lru_cache
import os
import re
import sqlite3
import threading
from typing import Callable
from core.llm_utils import generate_with_retry


@lru_cache(maxsize=1)
def _get_schemas():
    from pydantic import BaseModel

    class SyllabusTopicList(BaseModel):
        topics: list[str]

    class ParsedQuestion(BaseModel):
        year: int
        question_text: str
        marks: int
        syllabus_topic: str

    class PYQPaperExtraction(BaseModel):
        questions: list[ParsedQuestion]

    class RelevantPageSelection(BaseModel):
        relevant_pages: list[int]
        skipped_unrelated_pages: list[int] = []

    return SyllabusTopicList, PYQPaperExtraction, RelevantPageSelection


class PYQDatabase:
    def __init__(self, db_path: str = "./studyrag_pyq.db"):
        db_dir = os.path.dirname(db_path)
        if db_dir:
            os.makedirs(db_dir, exist_ok=True)
        self.db_path = db_path
        self._lock = threading.RLock()
        self._closed = False
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        self._init_tables()

    def _init_tables(self):
        with self._lock:
            cur = self.conn.cursor()
            cur.execute("""
                CREATE TABLE IF NOT EXISTS syllabus_topics (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    topic TEXT UNIQUE
                )
            """)
            cur.execute("""
                CREATE TABLE IF NOT EXISTS pyq_bank (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    year INTEGER,
                    question_text TEXT,
                    marks INTEGER,
                    syllabus_topic TEXT,
                    UNIQUE(year, question_text, syllabus_topic)
                )
            """)
            self.conn.commit()

    def reset(self):
        with self._lock:
            if self._closed:
                return
            cur = self.conn.cursor()
            cur.execute("DELETE FROM syllabus_topics")
            cur.execute("DELETE FROM pyq_bank")
            self.conn.commit()

    def close(self):
        with self._lock:
            self._closed = True
            try:
                self.conn.close()
            except Exception:
                pass

    def extract_and_save_syllabus_topics(self, raw_syllabus_text: str) -> list[str]:
        if not raw_syllabus_text or not raw_syllabus_text.strip():
            return []
        from google.genai import types

        SyllabusTopicList, _, _ = _get_schemas()
        prompt = (
            "Extract a clean, deduplicated list of distinct academic topics from this course syllabus.\n\n"
            f"{raw_syllabus_text[:15000]}"
        )
        res = generate_with_retry(
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0.0,
                response_mime_type="application/json",
                response_schema=SyllabusTopicList,
            ),
        )
        if not res or not res.text:
            raise ValueError("Gemini returned an empty response while extracting syllabus topics.")
        parsed = SyllabusTopicList.model_validate_json(res.text)
        with self._lock:
            if self._closed:
                return parsed.topics
            cur = self.conn.cursor()
            for t in parsed.topics:
                cleaned = t.strip()
                if cleaned:
                    cur.execute("INSERT OR IGNORE INTO syllabus_topics (topic) VALUES (?)", (cleaned,))
            self.conn.commit()
        return parsed.topics

    def get_all_topics(self) -> list[str]:
        with self._lock:
            if self._closed:
                return []
            cur = self.conn.cursor()
            cur.execute("SELECT topic FROM syllabus_topics ORDER BY id ASC")
            return [row[0] for row in cur.fetchall()]

    def _build_pyq_prompt(self, topic_list_str: str, default_year: int, text_body: str | None = None) -> str:
        header = (
            "Extract exam questions from this Past Year Question Paper.\n"
            f"IMPORTANT FILTER: Only extract questions that belong to the course covered by this Syllabus Topic List:\n"
            f"{topic_list_str}\n\n"
            "Skip any exam sections, cover pages, or questions from unrelated subjects if the syllabus specifies a single course.\n"
            "If no matching questions appear on these pages, return an empty questions list.\n\n"
            "For each matching question:\n"
            f"1. Identify the exam year (use {default_year} if not explicitly printed on that paper).\n"
            "2. Extract the full question text cleanly.\n"
            "3. Extract the marks allocated (default to 5 if not specified).\n"
            "4. Map it to the single closest matching topic from the Syllabus Topic List above.\n"
        )
        if text_body is not None:
            return f"{header}\nPaper Text:\n{text_body}\n"
        return header

    def _insert_questions(self, questions) -> int:
        with self._lock:
            if self._closed:
                return 0
            cur = self.conn.cursor()
            inserted = 0
            for q in questions:
                q_text = q.question_text.strip()
                q_topic = q.syllabus_topic.strip()
                if not q_text:
                    continue
                cur.execute(
                    """
                    SELECT 1 FROM pyq_bank
                    WHERE year = ? AND LOWER(TRIM(question_text)) = LOWER(?) AND LOWER(TRIM(syllabus_topic)) = LOWER(?)
                    LIMIT 1
                    """,
                    (q.year, q_text, q_topic),
                )
                if cur.fetchone():
                    continue
                cur.execute(
                    "INSERT OR IGNORE INTO pyq_bank (year, question_text, marks, syllabus_topic) VALUES (?, ?, ?, ?)",
                    (q.year, q_text, q.marks, q_topic),
                )
                if cur.rowcount > 0:
                    inserted += 1
            self.conn.commit()
            return inserted

    def _triage_scanned_pages(
        self,
        doc,
        scanned_indices: list[int],
        topic_list_str: str,
        filename: str,
        progress_cb: Callable[[str], None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> list[int]:
        """
        Stage 1 (Contact-Sheet Triage):
        Renders scanned pages into compact 4x4 labeled JPEG contact sheets (16 pages/sheet)
        and asks Gemini in 1 fast call which page numbers belong to the course syllabus.
        Falls back safely to all scanned_indices if triage fails or thumbnails are unreadable.
        """
        import pymupdf
        from google.genai import types

        if cancel_event and cancel_event.is_set():
            return []

        _, _, RelevantPageSelection = _get_schemas()
        cols, rows = 4, 4
        per_sheet = cols * rows
        tile_w, tile_h = 260, 350

        if progress_cb:
            progress_cb(
                f"Triaging {len(scanned_indices)} scanned pages in `{filename}` via thumbnail sheets..."
            )

        sheet_parts = []
        for start in range(0, len(scanned_indices), per_sheet):
            if cancel_event and cancel_event.is_set():
                return []
            group = scanned_indices[start : start + per_sheet]
            sdoc = pymupdf.open()
            try:
                sp = sdoc.new_page(width=cols * tile_w, height=rows * tile_h)
                for k, p_idx in enumerate(group):
                    r, c = divmod(k, cols)
                    sp.draw_rect(
                        pymupdf.Rect(c * tile_w, r * tile_h, (c + 1) * tile_w, r * tile_h + 22),
                        fill=(0, 0, 0),
                    )
                    sp.insert_text(
                        (c * tile_w + 8, r * tile_h + 16),
                        f"PAGE {p_idx + 1}",
                        fontsize=14,
                        color=(1, 1, 0),
                    )
                    tile_rect = pymupdf.Rect(
                        c * tile_w + 4,
                        r * tile_h + 24,
                        (c + 1) * tile_w - 4,
                        (r + 1) * tile_h - 4,
                    )
                    sp.show_pdf_page(tile_rect, doc, p_idx)
                jpg_bytes = sp.get_pixmap(dpi=72).tobytes("jpeg", jpg_quality=72)
                sheet_parts.append(types.Part.from_bytes(data=jpg_bytes, mime_type="image/jpeg"))
            finally:
                sdoc.close()

        prompt = (
            "These contact-sheet images show thumbnails of pages from a Past Year Question Paper booklet. "
            "Each tile has a yellow label `PAGE N` at the top.\n\n"
            f"Course Syllabus Topics:\n{topic_list_str}\n\n"
            "Return `relevant_pages`: the integer page numbers (N) that contain exam questions belonging to "
            "this course's syllabus topics.\n"
            "Return `skipped_unrelated_pages`: page numbers that are clearly cover pages, blank pages, "
            "or exams for unrelated subjects.\n"
            "Rules:\n"
            "- If a page clearly belongs to an unrelated subject or is blank/instructions-only, exclude it.\n"
            "- If a page looks relevant OR is ambiguous/hard to read at thumbnail resolution, INCLUDE it in `relevant_pages` so no exam questions are missed."
        )

        try:
            res = generate_with_retry(
                contents=[*sheet_parts, prompt],
                config=types.GenerateContentConfig(
                    temperature=0.0,
                    response_mime_type="application/json",
                    response_schema=RelevantPageSelection,
                ),
            )
            if not res or not res.text:
                return scanned_indices
            parsed = RelevantPageSelection.model_validate_json(res.text)
            valid_1based = {p + 1 for p in scanned_indices}
            selected = sorted({p - 1 for p in parsed.relevant_pages if p in valid_1based})
            skipped = [p for p in parsed.skipped_unrelated_pages if p in valid_1based]

            if selected:
                if progress_cb:
                    progress_cb(
                        f"Triage kept {len(selected)}/{len(scanned_indices)} relevant page(s) from `{filename}`."
                    )
                return selected
            if skipped:
                if progress_cb:
                    progress_cb(
                        f"Triage found no pages matching your syllabus in `{filename}` (skipped {len(skipped)} unrelated page(s))."
                    )
                return []
            # Neither relevant nor explicitly skipped -> uncertain, fall back to full extraction
            return scanned_indices
        except Exception:
            return scanned_indices

    def parse_and_store_pyq(self, raw_pyq_text: str, default_year: int = 2025) -> int:
        if not raw_pyq_text or not raw_pyq_text.strip():
            return 0
        from google.genai import types

        _, PYQPaperExtraction, _ = _get_schemas()
        topics = self.get_all_topics()
        topic_list_str = "\n".join([f"- {t}" for t in topics]) if topics else "General"

        chunk_size = 15000
        text_chunks = [
            raw_pyq_text[i : i + chunk_size]
            for i in range(0, len(raw_pyq_text), chunk_size)
        ]

        total_inserted = 0
        for chunk in text_chunks:
            prompt = self._build_pyq_prompt(topic_list_str, default_year, text_body=chunk)
            res = generate_with_retry(
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=0.0,
                    response_mime_type="application/json",
                    response_schema=PYQPaperExtraction,
                ),
            )
            if not res or not res.text:
                continue
            extracted = PYQPaperExtraction.model_validate_json(res.text)
            total_inserted += self._insert_questions(extracted.questions)
        return total_inserted

    def extract_pyqs_from_file(
        self,
        file_bytes: bytes,
        filename: str,
        default_year: int = 2025,
        pages_per_batch: int = 12,
        enable_triage: bool = True,
        progress_cb: Callable[[str], None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> int:
        """
        2-Stage Fast PYQ Extractor:
        - Embedded-text PDF pages: extracted locally via PyMuPDF + keyword-filtered, then parsed in text chunks.
        - Large scanned PDFs (> pages_per_batch pages with syllabus topics):
          Stage 1 sends compact 4x4 thumbnail contact sheets (1 call) to skip unrelated subjects/blank pages.
          Stage 2 slices ONLY relevant pages into compact sub-PDFs (12 pages/call) for direct Vision -> JSON extraction.
        - Small scanned PDFs & image uploads: direct single-pass Vision -> JSON extraction.
        """
        if cancel_event and cancel_event.is_set():
            return 0

        from google.genai import types

        _, PYQPaperExtraction, _ = _get_schemas()
        ext = os.path.splitext(filename)[1].lower()
        topics = self.get_all_topics()
        topic_list_str = "\n".join([f"- {t}" for t in topics]) if topics else "General"

        if ext in (".png", ".jpg", ".jpeg", ".webp"):
            mime = "image/jpeg" if ext in (".jpg", ".jpeg") else f"image/{ext.lstrip('.')}"
            prompt = self._build_pyq_prompt(topic_list_str, default_year)
            res = generate_with_retry(
                contents=[types.Part.from_bytes(data=file_bytes, mime_type=mime), prompt],
                config=types.GenerateContentConfig(
                    temperature=0.0,
                    response_mime_type="application/json",
                    response_schema=PYQPaperExtraction,
                ),
            )
            if not res or not res.text or (cancel_event and cancel_event.is_set()):
                return 0
            extracted = PYQPaperExtraction.model_validate_json(res.text)
            return self._insert_questions(extracted.questions)

        if ext != ".pdf":
            return 0

        import pymupdf
        from core.ingestion import extract_structured_markdown_from_page

        topic_words = {
            w.lower()
            for t in topics
            for w in re.findall(r"[a-zA-Z]{4,}", t)
        }

        text_segments: list[str] = []
        scanned_indices: list[int] = []
        total_inserted = 0

        with pymupdf.open(stream=file_bytes, filetype="pdf") as doc:
            total_pages = len(doc)
            for page_idx in range(total_pages):
                if cancel_event and cancel_event.is_set():
                    return total_inserted
                structured_md = extract_structured_markdown_from_page(doc[page_idx])
                if len(structured_md) >= 60:
                    if topic_words:
                        page_lower = structured_md.lower()
                        if not any(w in page_lower for w in topic_words):
                            continue
                    text_segments.append(structured_md)
                else:
                    scanned_indices.append(page_idx)

            if text_segments:
                if progress_cb:
                    progress_cb(
                        f"Parsing {len(text_segments)} text page(s) from `{filename}`..."
                    )
                total_inserted += self.parse_and_store_pyq(
                    "\n\n".join(text_segments),
                    default_year=default_year,
                )

            if scanned_indices:
                target_indices = scanned_indices
                if enable_triage and topics and len(scanned_indices) > pages_per_batch:
                    target_indices = self._triage_scanned_pages(
                        doc=doc,
                        scanned_indices=scanned_indices,
                        topic_list_str=topic_list_str,
                        filename=filename,
                        progress_cb=progress_cb,
                        cancel_event=cancel_event,
                    )

                if not target_indices:
                    return total_inserted

                batches = [
                    target_indices[i : i + pages_per_batch]
                    for i in range(0, len(target_indices), pages_per_batch)
                ]
                prompt = self._build_pyq_prompt(topic_list_str, default_year)

                for b_idx, batch_pages in enumerate(batches, 1):
                    if cancel_event and cancel_event.is_set():
                        return total_inserted
                    if progress_cb:
                        progress_cb(
                            f"Extracting PYQs from `{filename}` — "
                            f"batch {b_idx}/{len(batches)} (pages {batch_pages[0] + 1}–{batch_pages[-1] + 1} of {total_pages})..."
                        )

                    # Coalesce contiguous page indices for fast zero-reencode sub-PDF slicing
                    sub_doc = pymupdf.open()
                    try:
                        run_start = batch_pages[0]
                        run_end = batch_pages[0]
                        for p_idx in batch_pages[1:]:
                            if p_idx == run_end + 1:
                                run_end = p_idx
                            else:
                                sub_doc.insert_pdf(doc, from_page=run_start, to_page=run_end)
                                run_start = run_end = p_idx
                        sub_doc.insert_pdf(doc, from_page=run_start, to_page=run_end)
                        sub_bytes = sub_doc.tobytes(deflate=True)
                    finally:
                        sub_doc.close()

                    if len(sub_bytes) <= 12 * 1024 * 1024:
                        contents = [
                            types.Part.from_bytes(data=sub_bytes, mime_type="application/pdf"),
                            prompt,
                        ]
                    else:
                        parts = [
                            types.Part.from_bytes(
                                data=doc[p_idx].get_pixmap(dpi=90).tobytes("jpeg", jpg_quality=70),
                                mime_type="image/jpeg",
                            )
                            for p_idx in batch_pages
                        ]
                        contents = [*parts, prompt]

                    res = generate_with_retry(
                        contents=contents,
                        config=types.GenerateContentConfig(
                            temperature=0.0,
                            response_mime_type="application/json",
                            response_schema=PYQPaperExtraction,
                        ),
                    )
                    if not res or not res.text or (cancel_event and cancel_event.is_set()):
                        continue
                    extracted = PYQPaperExtraction.model_validate_json(res.text)
                    total_inserted += self._insert_questions(extracted.questions)

        return total_inserted

    def get_topic_frequencies(self) -> list[dict]:
        with self._lock:
            if self._closed:
                return []
            cur = self.conn.cursor()
            cur.execute("""
                SELECT syllabus_topic, COUNT(*) as freq, GROUP_CONCAT(DISTINCT year) as years
                FROM pyq_bank
                GROUP BY syllabus_topic
                ORDER BY freq DESC
            """)
            return [
                {"topic": row[0], "frequency": row[1], "years": row[2]}
                for row in cur.fetchall()
            ]

    def get_questions_for_topic(self, topic: str) -> list[dict]:
        with self._lock:
            if self._closed:
                return []
            cur = self.conn.cursor()
            cur.execute(
                "SELECT id, year, question_text, marks FROM pyq_bank WHERE LOWER(TRIM(syllabus_topic)) = LOWER(TRIM(?)) ORDER BY year DESC",
                (topic,),
            )
            return [
                {"id": r[0], "year": r[1], "question": r[2], "marks": r[3]}
                for r in cur.fetchall()
            ]

    def search_pyqs_around_topic(self, query: str, matched_syllabus_topic: str = "", limit: int = 8) -> dict:
        """
        Finds past exam questions in pyq_bank matching keywords from the user's query
        (prioritized first so long syllabus headers never truncate query terms)
        and/or the matched syllabus topic, returning frequency stats + matching questions.
        """
        cur = self.conn.cursor()

        base_stopwords = {
            "what", "explain", "prove", "state", "define", "with", "from",
            "that", "this", "have", "between", "using", "show", "find", "give",
            "graph", "graphs", "theorem", "number", "about", "write", "short",
            "note", "notes", "describe", "discuss", "difference", "differentiate",
            "method", "problem", "question", "example", "examples", "properties",
        }
        generic_terms = {"algorithm", "algorithms", "formula", "theory", "concept", "concepts"}

        raw_query_tokens = [
            w.lower()
            for w in re.findall(r"[a-zA-Z0-9]+", query or "")
            if len(w) > 3 and w.lower() not in base_stopwords
        ]
        # Prefer specific query terms (e.g. "kruskal") over generic terms (e.g. "algorithm")
        specific_query_tokens = [w for w in raw_query_tokens if w not in generic_terms]
        query_keywords = list(dict.fromkeys(specific_query_tokens or raw_query_tokens))[:6]

        # Only use matched_syllabus_topic if it looks like a real syllabus topic (not a long PDF header)
        clean_topic = (matched_syllabus_topic or "").strip()
        if clean_topic.lower() in ("none", "course syllabus", "general") or len(clean_topic) > 65:
            clean_topic = ""

        # Check if clean_topic matches any known topic in pyq_bank / syllabus_topics
        topic_keywords: list[str] = []
        if clean_topic:
            topic_keywords = list(
                dict.fromkeys(
                    w.lower()
                    for w in re.findall(r"[a-zA-Z0-9]+", clean_topic)
                    if len(w) > 3 and w.lower() not in base_stopwords and w.lower() not in generic_terms
                )
            )[:4]

        conditions = []
        params = []
        score_parts = []
        score_params = []

        for kw in query_keywords:
            conditions.append("(LOWER(question_text) LIKE ? OR LOWER(syllabus_topic) LIKE ?)")
            params.extend([f"%{kw}%", f"%{kw}%"])
            score_parts.append("(CASE WHEN LOWER(question_text) LIKE ? THEN 3 WHEN LOWER(syllabus_topic) LIKE ? THEN 2 ELSE 0 END)")
            score_params.extend([f"%{kw}%", f"%{kw}%"])

        if clean_topic:
            conditions.append("LOWER(syllabus_topic) LIKE ?")
            params.append(f"%{clean_topic.lower()}%")
            score_parts.append("(CASE WHEN LOWER(syllabus_topic) LIKE ? THEN 2 ELSE 0 END)")
            score_params.append(f"%{clean_topic.lower()}%")

        # Only broaden to topic keywords if query itself had no specific keywords
        if not query_keywords:
            for kw in topic_keywords:
                conditions.append("(LOWER(question_text) LIKE ? OR LOWER(syllabus_topic) LIKE ?)")
                params.extend([f"%{kw}%", f"%{kw}%"])
                score_parts.append("(CASE WHEN LOWER(syllabus_topic) LIKE ? OR LOWER(question_text) LIKE ? THEN 1 ELSE 0 END)")
                score_params.extend([f"%{kw}%", f"%{kw}%"])

        if not conditions:
            return {"count": 0, "years": [], "total_marks": 0, "questions": []}

        where_clause = " OR ".join(conditions)
        relevance_expr = " + ".join(score_parts) if score_parts else "0"

        sql = f"""
            SELECT id, year, marks, syllabus_topic, question_text,
                   ({relevance_expr}) AS relevance_score
            FROM pyq_bank
            WHERE {where_clause}
            ORDER BY relevance_score DESC, year DESC, marks DESC
        """
        with self._lock:
            if self._closed:
                return {"count": 0, "years": [], "total_marks": 0, "questions": []}
            cur = self.conn.cursor()
            cur.execute(sql, score_params + params)
            rows = [
                {
                    "id": r[0],
                    "year": r[1],
                    "marks": r[2],
                    "topic": r[3],
                    "question": r[4],
                }
                for r in cur.fetchall()
            ]

        years = sorted({str(r["year"]) for r in rows if r.get("year")}, reverse=True)
        total_marks = sum(int(r["marks"] or 0) for r in rows)

        return {
            "count": len(rows),
            "years": years,
            "total_marks": total_marks,
            "questions": rows[:limit],
        }
