from __future__ import annotations

from dataclasses import dataclass
import os
import re
import sqlite3
from statistics import median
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
        self.conn.execute(
            "INSERT OR IGNORE INTO pending_ocr_pages (source, pdf_path, page_num, doc_type) VALUES (?, ?, ?, ?)",
            (source, pdf_path, page_num, doc_type),
        )
        self.conn.commit()

    def get_pending_count(self) -> int:
        cur = self.conn.cursor()
        cur.execute("SELECT COUNT(*) FROM pending_ocr_pages")
        return cur.fetchone()[0]

    def peek_next_batch(self, batch_size: int = 4) -> list[dict]:
        cur = self.conn.cursor()
        cur.execute(
            "SELECT id, source, pdf_path, page_num, doc_type FROM pending_ocr_pages ORDER BY id ASC LIMIT ?",
            (batch_size,),
        )
        return [
            {"id": r[0], "source": r[1], "pdf_path": r[2], "page_num": r[3], "doc_type": r[4]}
            for r in cur.fetchall()
        ]

    def remove_page(self, page_id: int):
        self.conn.execute("DELETE FROM pending_ocr_pages WHERE id = ?", (page_id,))
        self.conn.commit()

    def pop_next_batch(self, batch_size: int = 4) -> list[dict]:
        rows = self.peek_next_batch(batch_size=batch_size)
        if rows:
            ids = [r["id"] for r in rows]
            placeholders = ",".join("?" for _ in ids)
            self.conn.execute(
                f"DELETE FROM pending_ocr_pages WHERE id IN ({placeholders})",
                ids,
            )
            self.conn.commit()
        return rows

    def clear(self):
        self.conn.execute("DELETE FROM pending_ocr_pages")
        self.conn.commit()

    def close(self):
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