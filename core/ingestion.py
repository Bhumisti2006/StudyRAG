from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import os
import re
import sqlite3
from statistics import median
import threading
from typing import TYPE_CHECKING, Callable
from core.llm_utils import generate_with_retry

if TYPE_CHECKING:
    import pymupdf

UPLOAD_DIR = "./uploaded_pdfs"


@dataclass
class ChunkRecord:
    chunk_id: str
    text: str
    doc_type: str  # "notes" | "syllabus" | "pyq_temp"
    source: str
    page: int
    section: str = "General"


class LazyPageQueue:
    """Tracks scanned/handwritten pages saved inside a session directory waiting for Vision OCR."""

    def __init__(self, db_path: str = "./studyrag_pyq.db", upload_dir: str | None = None):
        db_dir = os.path.dirname(db_path)
        if db_dir:
            os.makedirs(db_dir, exist_ok=True)
        self.db_path = db_path
        self.upload_dir = upload_dir
        self._lock = threading.RLock()
        self._sheet_cache_key: tuple[int, ...] | None = None
        self._sheet_cache_bytes: list[bytes] = []
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS pending_ocr_pages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                source TEXT,
                pdf_path TEXT,
                page_num INTEGER,
                doc_type TEXT,
                UNIQUE(source, page_num, doc_type)
            )
        """)
        self.conn.commit()

    def add_page(self, source: str, pdf_path: str, page_num: int, doc_type: str):
        with self._lock:
            self.conn.execute(
                "INSERT OR IGNORE INTO pending_ocr_pages (source, pdf_path, page_num, doc_type) VALUES (?, ?, ?, ?)",
                (source, pdf_path, page_num, doc_type),
            )
            self.conn.commit()
            self._sheet_cache_key = None

    def get_pending_count(self) -> int:
        with self._lock:
            cur = self.conn.cursor()
            cur.execute("SELECT COUNT(*) FROM pending_ocr_pages")
            return cur.fetchone()[0]

    def get_all_pending(self, limit: int = 64) -> list[dict]:
        with self._lock:
            cur = self.conn.cursor()
            cur.execute(
                "SELECT id, source, pdf_path, page_num, doc_type FROM pending_ocr_pages ORDER BY id ASC LIMIT ?",
                (limit,),
            )
            return [
                {"id": r[0], "source": r[1], "pdf_path": r[2], "page_num": r[3], "doc_type": r[4]}
                for r in cur.fetchall()
            ]

    def peek_next_batch(self, batch_size: int = 4) -> list[dict]:
        return self.get_all_pending(limit=batch_size)

    def remove_page(self, page_id: int):
        self.remove_pages([page_id])

    def remove_pages(self, page_ids: list[int]):
        if not page_ids:
            return
        with self._lock:
            placeholders = ",".join("?" for _ in page_ids)
            self.conn.execute(
                f"DELETE FROM pending_ocr_pages WHERE id IN ({placeholders})",
                page_ids,
            )
            self.conn.commit()
            self._sheet_cache_key = None

    def pop_next_batch(self, batch_size: int = 4) -> list[dict]:
        with self._lock:
            rows = self.peek_next_batch(batch_size=batch_size)
            if rows:
                self.remove_pages([r["id"] for r in rows])
            return rows

    def clear(self):
        with self._lock:
            self.conn.execute("DELETE FROM pending_ocr_pages")
            self.conn.commit()
            self._sheet_cache_key = None

    def close(self):
        with self._lock:
            try:
                self.conn.close()
            except Exception:
                pass


def extract_structured_markdown_from_page(page: pymupdf.Page) -> str:
    page_dict = page.get_text("dict")
    blocks = page_dict.get("blocks", [])

    font_sizes: list[float] = []
    for block in blocks:
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            for span in line.get("spans", []):
                if span.get("text", "").strip():
                    font_sizes.append(round(span["size"], 1))

    if not font_sizes:
        return ""

    body_size = median(font_sizes)
    markdown_lines: list[str] = []

    for block in blocks:
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            spans = [s for s in line.get("spans", []) if s.get("text", "").strip()]
            if not spans:
                continue

            line_text = " ".join(s["text"].strip() for s in spans).strip()
            max_span_size = max(round(s["size"], 1) for s in spans)
            is_bold = any(bool(s.get("flags", 0) & 16) for s in spans)
            is_short_line = len(line_text) <= 120

            if is_short_line and max_span_size >= body_size * 1.45:
                markdown_lines.append(f"\n# {line_text}\n")
            elif is_short_line and max_span_size >= body_size * 1.25:
                markdown_lines.append(f"\n## {line_text}\n")
            elif is_short_line and (max_span_size >= body_size * 1.12 or (is_bold and max_span_size > body_size)):
                markdown_lines.append(f"\n### {line_text}\n")
            else:
                markdown_lines.append(line_text)

    return "\n".join(markdown_lines).strip()


def structure_aware_chunk(text: str, max_chunk_size: int = 1200, overlap: int = 150) -> list[dict]:
    if not text.strip():
        return []

    sections = re.split(r"(?m)(?=^#{1,3}\s+)", text.strip())
    final_chunks: list[dict] = []

    for sec in sections:
        sec = sec.strip()
        if not sec:
            continue

        lines = sec.splitlines()
        if lines[0].startswith("#"):
            heading = lines[0].lstrip("#").strip()
            body = "\n".join(lines[1:]).strip()
        else:
            heading = "General"
            body = sec

        if len(sec) <= max_chunk_size:
            final_chunks.append({"section": heading, "text": sec})
        else:
            target = body if body else sec
            start = 0
            while start < len(target):
                end = start + max_chunk_size
                if end < len(target):
                    snap = max(target.rfind("\n", start, end), target.rfind(". ", start, end))
                    if snap > start + int(max_chunk_size * 0.5):
                        end = snap + 1

                slice_text = target[start:end].strip()
                if slice_text:
                    prefixed_text = f"[{heading}]\n{slice_text}" if heading != "General" else slice_text
                    final_chunks.append({"section": heading, "text": prefixed_text})

                if end >= len(target):
                    break
                start = max(start + 1, end - overlap)

    return final_chunks


def transcribe_image_bytes(image_bytes: bytes, mime_type: str = "image/png") -> str:
    from google.genai import types

    prompt = (
        "Transcribe all handwritten or printed text in this image verbatim into clean Markdown. "
        "Use Markdown headings (#, ##, ###) for slide titles, topic headers, and subheaders. "
        "Convert mathematical formulas into clean LaTeX. "
        "If there are diagrams, charts, or flowcharts, describe their labels and structure clearly."
    )
    response = generate_with_retry(
        contents=[
            types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
            prompt,
        ],
        config=types.GenerateContentConfig(temperature=0.0),
    )
    return response.text or ""


def process_study_file(
    file_bytes: bytes,
    filename: str,
    doc_type: str = "notes",
    lazy_queue: LazyPageQueue | None = None,
    course_keywords: list[str] | None = None,
    upload_dir: str | None = None,
) -> list[ChunkRecord]:
    ext = os.path.splitext(filename)[1].lower()
    records: list[ChunkRecord] = []

    if ext in [".png", ".jpg", ".jpeg", ".webp"]:
        mime = "image/jpeg" if ext in [".jpg", ".jpeg"] else f"image/{ext.lstrip('.')}"
        extracted_md = transcribe_image_bytes(file_bytes, mime_type=mime)
        for idx, ch in enumerate(structure_aware_chunk(extracted_md)):
            records.append(
                ChunkRecord(
                    chunk_id=f"{doc_type}_{filename}_p1_c{idx}",
                    text=ch["text"],
                    doc_type=doc_type,
                    source=filename,
                    page=1,
                    section=ch["section"],
                )
            )
        return records

    if ext == ".pdf":
        import pymupdf

        saved_path: str | None = None
        topic_words: set[str] = set()
        if doc_type == "pyq_temp" and course_keywords:
            topic_words = {
                w.lower()
                for t in course_keywords
                for w in re.findall(r"[a-zA-Z]{4,}", t)
            }

        with pymupdf.open(stream=file_bytes, filetype="pdf") as doc:
            for page_idx in range(len(doc)):
                page = doc[page_idx]
                page_num = page_idx + 1
                structured_md = extract_structured_markdown_from_page(page)

                if len(structured_md) >= 60:
                    if topic_words:
                        page_lower = structured_md.lower()
                        if not any(w in page_lower for w in topic_words):
                            continue

                    for c_idx, ch in enumerate(structure_aware_chunk(structured_md)):
                        records.append(
                            ChunkRecord(
                                chunk_id=f"{doc_type}_{filename}_p{page_num}_c{c_idx}",
                                text=ch["text"],
                                doc_type=doc_type,
                                source=filename,
                                page=page_num,
                                section=ch["section"],
                            )
                        )
                else:
                    if lazy_queue is not None and doc_type == "notes":
                        if saved_path is None:
                            target_dir = upload_dir or lazy_queue.upload_dir or UPLOAD_DIR
                            os.makedirs(target_dir, exist_ok=True)
                            safe_name = os.path.basename(filename.replace("\\", "/")) or "document.pdf"
                            saved_path = os.path.join(target_dir, safe_name)
                            with open(saved_path, "wb") as f:
                                f.write(file_bytes)
                        lazy_queue.add_page(filename, saved_path, page_num, doc_type)
                    else:
                        pix = page.get_pixmap(dpi=110)
                        md_text = transcribe_image_bytes(pix.tobytes("png"), mime_type="image/png")
                        for c_idx, ch in enumerate(structure_aware_chunk(md_text)):
                            records.append(
                                ChunkRecord(
                                    chunk_id=f"{doc_type}_{filename}_p{page_num}_c{c_idx}",
                                    text=ch["text"],
                                    doc_type=doc_type,
                                    source=filename,
                                    page=page_num,
                                    section=ch["section"],
                                )
                            )
    return records


def process_pending_pages_batch(
    lazy_queue: LazyPageQueue,
    batch_size: int = 4,
    on_page_records: Callable[[list[ChunkRecord]], None] | None = None,
) -> list[ChunkRecord]:
    """OCRs the next small batch of deferred scanned pages safely (removing each page only after success)."""
    batch = lazy_queue.peek_next_batch(batch_size=batch_size)
    if not batch:
        return []

    import pymupdf

    records: list[ChunkRecord] = []
    allowed_dir = os.path.abspath(lazy_queue.upload_dir) if lazy_queue.upload_dir else None

    for item in batch:
        pdf_path = item["pdf_path"]
        if not pdf_path or not os.path.exists(pdf_path):
            lazy_queue.remove_page(item["id"])
            continue
        if allowed_dir:
            try:
                if os.path.commonpath([allowed_dir, os.path.abspath(pdf_path)]) != allowed_dir:
                    lazy_queue.remove_page(item["id"])
                    continue
            except ValueError:
                lazy_queue.remove_page(item["id"])
                continue

        with pymupdf.open(pdf_path) as doc:
            page_index = item["page_num"] - 1
            if not (0 <= page_index < len(doc)):
                lazy_queue.remove_page(item["id"])
                continue
            pix = doc[page_index].get_pixmap(dpi=110)
            md_text = transcribe_image_bytes(pix.tobytes("png"), mime_type="image/png")

        page_records = [
            ChunkRecord(
                chunk_id=f"{item['doc_type']}_{item['source']}_p{item['page_num']}_c{c_idx}",
                text=ch["text"],
                doc_type=item["doc_type"],
                source=item["source"],
                page=item["page_num"],
                section=ch["section"],
            )
            for c_idx, ch in enumerate(structure_aware_chunk(md_text))
        ]
        if on_page_records is not None and page_records:
            on_page_records(page_records)
        lazy_queue.remove_page(item["id"])
        records.extend(page_records)
    return records


@lru_cache(maxsize=1)
def _get_ocr_schemas():
    from pydantic import BaseModel

    class NoteTriageSelection(BaseModel):
        relevant_item_ids: list[int]
        found_in_notes: bool = True

    class TranscribedPage(BaseModel):
        item_id: int
        markdown: str

    class BatchTranscription(BaseModel):
        pages: list[TranscribedPage]

    return NoteTriageSelection, BatchTranscription


def _build_pending_contact_sheets(lazy_queue: LazyPageQueue, valid_items: list[dict]) -> list[bytes]:
    """Builds and caches 4x4 labeled JPEG contact sheets for queued handwritten note pages."""
    cache_key = tuple(item["id"] for item in valid_items)
    if lazy_queue._sheet_cache_key == cache_key and lazy_queue._sheet_cache_bytes:
        return lazy_queue._sheet_cache_bytes

    import pymupdf

    cols, rows = 4, 4
    per_sheet = cols * rows
    tile_w, tile_h = 260, 350
    sheets: list[bytes] = []

    open_docs: dict[str, pymupdf.Document] = {}
    try:
        for item in valid_items:
            p = item["pdf_path"]
            if p not in open_docs:
                open_docs[p] = pymupdf.open(p)

        for start in range(0, len(valid_items), per_sheet):
            group = valid_items[start : start + per_sheet]
            sdoc = pymupdf.open()
            try:
                sp = sdoc.new_page(width=cols * tile_w, height=rows * tile_h)
                for k, item in enumerate(group):
                    r, c = divmod(k, cols)
                    sp.draw_rect(
                        pymupdf.Rect(c * tile_w, r * tile_h, (c + 1) * tile_w, r * tile_h + 22),
                        fill=(0, 0, 0),
                    )
                    sp.insert_text(
                        (c * tile_w + 8, r * tile_h + 16),
                        f"ID {item['id']} | p.{item['page_num']}",
                        fontsize=13,
                        color=(1, 1, 0),
                    )
                    tile_rect = pymupdf.Rect(
                        c * tile_w + 4,
                        r * tile_h + 24,
                        (c + 1) * tile_w - 4,
                        (r + 1) * tile_h - 4,
                    )
                    src_doc = open_docs[item["pdf_path"]]
                    page_idx = item["page_num"] - 1
                    if 0 <= page_idx < len(src_doc):
                        sp.show_pdf_page(tile_rect, src_doc, page_idx)
                sheets.append(sp.get_pixmap(dpi=72).tobytes("jpeg", jpg_quality=72))
            finally:
                sdoc.close()
    finally:
        for d in open_docs.values():
            d.close()

    lazy_queue._sheet_cache_key = cache_key
    lazy_queue._sheet_cache_bytes = sheets
    return sheets


def transcribe_pages_batch(page_images: list[tuple[int, bytes]]) -> dict[int, str]:
    """Transcribes up to several handwritten/scanned pages in ONE single Gemini Vision call."""
    if not page_images:
        return {}
    if len(page_images) == 1:
        item_id, img_bytes = page_images[0]
        return {item_id: transcribe_image_bytes(img_bytes, mime_type="image/jpeg")}

    from google.genai import types

    _, BatchTranscription = _get_ocr_schemas()
    parts: list = []
    for item_id, img_bytes in page_images:
        parts.append(f"--- ITEM_ID: {item_id} ---")
        parts.append(types.Part.from_bytes(data=img_bytes, mime_type="image/jpeg"))

    parts.append(
        "Transcribe ALL handwritten or printed text from each labeled page image above verbatim into clean Markdown. "
        "Use Markdown headings (#, ##, ###) for titles and topic headers, convert math formulas to LaTeX, "
        "and describe diagram labels clearly. Return one entry per ITEM_ID in the JSON response."
    )

    res = generate_with_retry(
        contents=parts,
        config=types.GenerateContentConfig(
            temperature=0.0,
            response_mime_type="application/json",
            response_schema=BatchTranscription,
        ),
    )
    if not res or not res.text:
        return {}
    parsed = BatchTranscription.model_validate_json(res.text)
    return {p.item_id: p.markdown for p in parsed.pages if p.markdown and p.markdown.strip()}


def triage_and_ocr_relevant_pages(
    lazy_queue: LazyPageQueue,
    query_text: str,
    max_pages: int = 4,
    on_page_records: Callable[[list[ChunkRecord]], None] | None = None,
) -> tuple[list[ChunkRecord], bool]:
    """
    Fast query-targeted lazy OCR for scanned/handwritten notes:
    1. If > max_pages are pending, sends compact cached 4x4 thumbnail contact sheets (1 Gemini call)
       to locate ONLY the up to `max_pages` pages relevant to `query_text`.
       If the topic is absent from the notes (e.g. Kruskal in a Planar Graphs PDF), exits in 1 call (~3-4s)
       without wasting OCR on 30+ irrelevant pages!
    2. Transcribes ONLY the selected pages together in 1 single batched Vision call, indexes them,
       and removes only those pages from the queue.
    Returns (new_chunk_records, found_relevant_pages).
    """
    pending = lazy_queue.get_all_pending(limit=64)
    if not pending:
        return [], False

    import pymupdf
    from google.genai import types

    allowed_dir = os.path.abspath(lazy_queue.upload_dir) if lazy_queue.upload_dir else None
    valid_items: list[dict] = []
    invalid_ids: list[int] = []

    for item in pending:
        pdf_path = item["pdf_path"]
        if not pdf_path or not os.path.exists(pdf_path):
            invalid_ids.append(item["id"])
            continue
        if allowed_dir:
            try:
                if os.path.commonpath([allowed_dir, os.path.abspath(pdf_path)]) != allowed_dir:
                    invalid_ids.append(item["id"])
                    continue
            except ValueError:
                invalid_ids.append(item["id"])
                continue
        valid_items.append(item)

    if invalid_ids:
        lazy_queue.remove_pages(invalid_ids)
    if not valid_items:
        return [], False

    # Select target pages via 1-call contact-sheet triage when many pages are queued
    if len(valid_items) <= max_pages:
        selected_items = valid_items
    else:
        NoteTriageSelection, _ = _get_ocr_schemas()
        sheets = _build_pending_contact_sheets(lazy_queue, valid_items)
        sheet_parts = [types.Part.from_bytes(data=s, mime_type="image/jpeg") for s in sheets]
        triage_prompt = (
            "These contact-sheet images show thumbnails of handwritten/scanned student course notes. "
            "Each tile has a yellow label `ID N | p.X` at the top.\n\n"
            f'Student Question: "{query_text}"\n\n'
            f"Return up to {max_pages} integer tile IDs (`N` from `ID N`) that contain headings, definitions, "
            "theorems, proofs, formulas, or examples relevant to answering this question.\n"
            "Rules:\n"
            "- If NONE of these note pages cover the requested topic, set `found_in_notes=false` and return `relevant_item_ids=[]`.\n"
            "- Only return IDs that appear in the yellow labels."
        )
        res = generate_with_retry(
            contents=[*sheet_parts, triage_prompt],
            config=types.GenerateContentConfig(
                temperature=0.0,
                response_mime_type="application/json",
                response_schema=NoteTriageSelection,
            ),
        )
        if not res or not res.text:
            return [], False
        parsed = NoteTriageSelection.model_validate_json(res.text)
        item_by_id = {item["id"]: item for item in valid_items}
        selected_items = [
            item_by_id[iid]
            for iid in dict.fromkeys(parsed.relevant_item_ids)
            if iid in item_by_id
        ][:max_pages]

        if not selected_items:
            return [], False

    # Render selected pages and transcribe ALL of them in ONE single Vision call
    page_images: list[tuple[int, bytes]] = []
    open_docs: dict[str, pymupdf.Document] = {}
    bad_page_ids: list[int] = []
    try:
        for item in selected_items:
            p = item["pdf_path"]
            if p not in open_docs:
                open_docs[p] = pymupdf.open(p)
            doc = open_docs[p]
            page_idx = item["page_num"] - 1
            if not (0 <= page_idx < len(doc)):
                bad_page_ids.append(item["id"])
                continue
            jpg = doc[page_idx].get_pixmap(dpi=110).tobytes("jpeg", jpg_quality=80)
            page_images.append((item["id"], jpg))
    finally:
        for d in open_docs.values():
            d.close()

    if bad_page_ids:
        lazy_queue.remove_pages(bad_page_ids)
    if not page_images:
        return [], False

    md_by_id = transcribe_pages_batch(page_images)

    records: list[ChunkRecord] = []
    done_ids: list[int] = []
    item_by_id = {item["id"]: item for item in selected_items}
    for item_id, _ in page_images:
        item = item_by_id[item_id]
        md_text = md_by_id.get(item_id, "")
        for c_idx, ch in enumerate(structure_aware_chunk(md_text)):
            records.append(
                ChunkRecord(
                    chunk_id=f"{item['doc_type']}_{item['source']}_p{item['page_num']}_c{c_idx}",
                    text=ch["text"],
                    doc_type=item["doc_type"],
                    source=item["source"],
                    page=item["page_num"],
                    section=ch["section"],
                )
            )
        done_ids.append(item_id)

    if on_page_records is not None and records:
        on_page_records(records)
    if done_ids:
        lazy_queue.remove_pages(done_ids)

    return records, bool(records)