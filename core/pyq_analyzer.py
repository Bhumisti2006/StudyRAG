from functools import lru_cache
import os
import re
import sqlite3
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

    return SyllabusTopicList, PYQPaperExtraction


class PYQDatabase:
    def __init__(self, db_path: str = "./studyrag_pyq.db"):
        db_dir = os.path.dirname(db_path)
        if db_dir:
            os.makedirs(db_dir, exist_ok=True)
        self.db_path = db_path
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        self._init_tables()

    def _init_tables(self):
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
        cur = self.conn.cursor()
        cur.execute("DELETE FROM syllabus_topics")
        cur.execute("DELETE FROM pyq_bank")
        self.conn.commit()

    def close(self):
        try:
            self.conn.close()
        except Exception:
            pass

    def extract_and_save_syllabus_topics(self, raw_syllabus_text: str) -> list[str]:
        if not raw_syllabus_text or not raw_syllabus_text.strip():
            return []
        from google.genai import types

        SyllabusTopicList, _ = _get_schemas()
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
        cur = self.conn.cursor()
        for t in parsed.topics:
            cleaned = t.strip()
            if cleaned:
                cur.execute("INSERT OR IGNORE INTO syllabus_topics (topic) VALUES (?)", (cleaned,))
        self.conn.commit()
        return parsed.topics

    def get_all_topics(self) -> list[str]:
        cur = self.conn.cursor()
        cur.execute("SELECT topic FROM syllabus_topics ORDER BY id ASC")
        return [row[0] for row in cur.fetchall()]

    def parse_and_store_pyq(self, raw_pyq_text: str, default_year: int = 2025):
        if not raw_pyq_text or not raw_pyq_text.strip():
            return
        from google.genai import types

        _, PYQPaperExtraction = _get_schemas()
        topics = self.get_all_topics()
        topic_list_str = "\n".join([f"- {t}" for t in topics]) if topics else "General"

        chunk_size = 15000
        text_chunks = [
            raw_pyq_text[i : i + chunk_size]
            for i in range(0, len(raw_pyq_text), chunk_size)
        ]

        cur = self.conn.cursor()
        for chunk in text_chunks:
            prompt = f"""Extract exam questions from this Past Year Question Paper text.
IMPORTANT FILTER: Only extract questions that belong to the course covered by this Syllabus Topic List:
{topic_list_str}

Skip any exam sections or questions from unrelated subjects if the syllabus specifies a single course.

For each matching question:
1. Identify the exam year (use {default_year} if not explicitly printed on that paper).
2. Extract the full question text cleanly.
3. Extract the marks allocated (default to 5 if not specified).
4. Map it to the single closest matching topic from the Syllabus Topic List above.

Paper Text:
{chunk}
"""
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
            for q in extracted.questions:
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
        self.conn.commit()

    def get_topic_frequencies(self) -> list[dict]:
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
        Finds past exam questions in pyq_bank matching either the matched syllabus topic
        OR keywords from the user's query, returning frequency stats + matching questions.
        """
        cur = self.conn.cursor()

        stopwords = {
            "what", "explain", "prove", "state", "define", "with", "from",
            "that", "this", "have", "between", "using", "show", "find", "give",
            "graph", "graphs", "theorem", "number"
        }
        tokens = [
            w.lower() for w in re.findall(r"[a-zA-Z0-9]+", f"{matched_syllabus_topic} {query}")
            if len(w) > 3 and w.lower() not in stopwords
        ]
        keywords = list(dict.fromkeys(tokens))[:6]

        conditions = []
        params = []

        if matched_syllabus_topic:
            conditions.append("LOWER(syllabus_topic) LIKE ?")
            params.append(f"%{matched_syllabus_topic.lower()}%")

        for kw in keywords:
            conditions.append("(LOWER(question_text) LIKE ? OR LOWER(syllabus_topic) LIKE ?)")
            params.extend([f"%{kw}%", f"%{kw}%"])

        if not conditions:
            return {"count": 0, "years": [], "total_marks": 0, "questions": []}

        where_clause = " OR ".join(conditions)
        priority_param = f"%{matched_syllabus_topic.lower()}%" if matched_syllabus_topic else "%"

        sql = f"""
            SELECT id, year, marks, syllabus_topic, question_text,
                   CASE WHEN LOWER(syllabus_topic) LIKE ? THEN 1 ELSE 0 END AS topic_priority
            FROM pyq_bank
            WHERE {where_clause}
            ORDER BY topic_priority DESC, year DESC, marks DESC
        """
        cur.execute(sql, [priority_param] + params)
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
