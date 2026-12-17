from dataclasses import dataclass
from core.ingestion import process_study_file
from core.vector_store import HybridStudyStore
from core.guardrails import check_syllabus_boundary
from core.pyq_analyzer import PYQDatabase
from core.generator import generate_grounded_answer


@dataclass
class RAGResponse:
    status: str                  # "SUCCESS" | "OUT_OF_SYLLABUS" | "NOT_IN_NOTES"
    answer: str
    matched_topic: str | None
    retrieved_chunks: list[dict]
    related_pyqs: list[dict]


class StudyRAGPipeline:
    """Unified Ingestion + Hybrid Retrieval + Guardrailed Generation Pipeline."""

    def __init__(
        self,
        similarity_threshold: float = 0.28,
        persist_dir: str = "./study_chroma_db",
        pyq_db_path: str = "./studyrag_pyq.db",
    ):
        self.store = HybridStudyStore(persist_dir=persist_dir)
        self.pyq_db = PYQDatabase(db_path=pyq_db_path)
        self.similarity_threshold = similarity_threshold

    # --- OFFLINE INGESTION PIPELINE ---
    def ingest_syllabus(self, file_bytes: bytes, filename: str):
        chunks = process_study_file(file_bytes, filename, doc_type="syllabus")
        self.store.add_chunks(chunks)
        full_text = "\n".join(c.text for c in chunks)
        return self.pyq_db.extract_and_save_syllabus_topics(full_text)

    def ingest_notes(self, file_bytes: bytes, filename: str) -> int:
        chunks = process_study_file(file_bytes, filename, doc_type="notes")
        self.store.add_chunks(chunks)
        return len(chunks)

    def ingest_pyq(self, file_bytes: bytes, filename: str, default_year: int = 2024):
        chunks = process_study_file(file_bytes, filename, doc_type="pyq_temp")
        full_text = "\n".join(c.text for c in chunks)
        self.pyq_db.parse_and_store_pyq(full_text, default_year=default_year)

    # --- ONLINE RETRIEVAL & GENERATION PIPELINE ---
    def run_query(self, query: str, top_k: int = 5) -> RAGResponse:
        # Step 1: Syllabus Boundary Gate
        gate = check_syllabus_boundary(query, self.store)
        if not gate.in_syllabus:
            return RAGResponse(
                status="OUT_OF_SYLLABUS",
                answer=f"Out of Syllabus: {gate.reason}",
                matched_topic=None,
                retrieved_chunks=[],
                related_pyqs=[],
            )

        # Step 2: Hybrid Retrieval (Dense + BM25 + RRF)
        chunks, best_sim = self.store.hybrid_search_notes(query, top_k=top_k)
        related_pyqs = self.pyq_db.get_questions_for_topic(gate.matched_topic)

        # Step 3: Evidence Confidence Gate
        if not chunks or best_sim < self.similarity_threshold:
            return RAGResponse(
                status="NOT_IN_NOTES",
                answer="This topic is in your syllabus, but none of your uploaded notes cover it.",
                matched_topic=gate.matched_topic,
                retrieved_chunks=[],
                related_pyqs=related_pyqs,
            )

        # Step 4: Grounded Answer Synthesis
        answer = generate_grounded_answer(query, chunks)
        return RAGResponse(
            status="SUCCESS",
            answer=answer,
            matched_topic=gate.matched_topic,
            retrieved_chunks=chunks,
            related_pyqs=related_pyqs,
        )

    def reset_workspace(self):
        self.store.clear_all()
        self.pyq_db.reset()
