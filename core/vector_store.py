from collections import OrderedDict
import os
import threading
import time
from core.ingestion import ChunkRecord
from core.llm_utils import get_genai_client

EMBED_MODEL = "gemini-embedding-001"

_QUERY_EMB_CACHE: OrderedDict[str, list[float]] = OrderedDict()
_EMB_CACHE_LOCK = threading.Lock()
_MAX_EMB_CACHE = 500


def get_embeddings(texts: list[str], task_type: str = "RETRIEVAL_DOCUMENT") -> list[list[float]]:
    """Generates embeddings in batches with query caching and retry on 429/503 spikes."""
    if not texts:
        return []

    if task_type == "RETRIEVAL_QUERY" and len(texts) == 1:
        key = texts[0].strip().lower()
        with _EMB_CACHE_LOCK:
            if key in _QUERY_EMB_CACHE:
                _QUERY_EMB_CACHE.move_to_end(key)
                return [_QUERY_EMB_CACHE[key]]

    from google.genai import types
    from google.genai.errors import ServerError, ClientError

    vectors: list[list[float]] = []
    batch_size = 50
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        for attempt in range(4):
            try:
                res = get_genai_client().models.embed_content(
                    model=EMBED_MODEL,
                    contents=batch,
                    config=types.EmbedContentConfig(task_type=task_type, output_dimensionality=768),
                )
                vectors.extend([emb.values for emb in res.embeddings])
                break
            except (ServerError, ClientError) as e:
                status = getattr(e, "code", None)
                if status in (429, 500, 503, 504) and attempt < 3:
                    time.sleep(2 ** (attempt + 1))
                    continue
                raise

    if task_type == "RETRIEVAL_QUERY" and len(texts) == 1 and vectors:
        key = texts[0].strip().lower()
        with _EMB_CACHE_LOCK:
            _QUERY_EMB_CACHE[key] = vectors[0]
            _QUERY_EMB_CACHE.move_to_end(key)
            if len(_QUERY_EMB_CACHE) > _MAX_EMB_CACHE:
                _QUERY_EMB_CACHE.popitem(last=False)

    return vectors


class HybridStudyStore:
    def __init__(self, persist_dir: str = "./study_chroma_db"):
        self.persist_dir = persist_dir
        self.chroma = None
        self.collection = None
        self.notes_docs: list[dict] = []
        self.bm25 = None
        self._version: int = 0
        # Defer ChromaDB startup for brand-new empty workspaces; load immediately if DB already exists
        if os.path.exists(os.path.join(persist_dir, "chroma.sqlite3")):
            self._ensure_chroma()
            self._rebuild_bm25()

    def _ensure_chroma(self):
        if self.chroma is None:
            import chromadb
            from chromadb.config import Settings

            os.makedirs(self.persist_dir, exist_ok=True)
            self.chroma = chromadb.PersistentClient(
                path=self.persist_dir,
                settings=Settings(allow_reset=True),
            )
            self.collection = self.chroma.get_or_create_collection(
                name="studyrag_docs",
                metadata={"hnsw:space": "cosine"},
            )
        return self.collection

    def clear_all(self):
        if self.chroma is not None:
            try:
                self.chroma.delete_collection("studyrag_docs")
            except Exception:
                self.chroma.reset()
            self.collection = self.chroma.get_or_create_collection(
                name="studyrag_docs",
                metadata={"hnsw:space": "cosine"},
            )
        self.notes_docs = []
        self.bm25 = None
        self._version += 1

    def reset(self):
        self.clear_all()

    def add_chunks(self, records: list[ChunkRecord]):
        if not records:
            return
        collection = self._ensure_chroma()
        texts = [r.text for r in records]
        embeddings = get_embeddings(texts, task_type="RETRIEVAL_DOCUMENT")
        collection.upsert(
            ids=[r.chunk_id for r in records],
            documents=texts,
            embeddings=embeddings,
            metadatas=[
                {"doc_type": r.doc_type, "source": r.source, "page": r.page, "section": r.section}
                for r in records
            ],
        )
        self._version += 1
        self._rebuild_bm25()

    def _rebuild_bm25(self):
        if self.collection is None:
            self.notes_docs = []
            self.bm25 = None
            return
        existing = self.collection.get(where={"doc_type": "notes"})
        self.notes_docs = []
        if existing and existing["ids"]:
            from rank_bm25 import BM25Okapi

            for i in range(len(existing["ids"])):
                self.notes_docs.append(
                    {
                        "id": existing["ids"][i],
                        "text": existing["documents"][i],
                        "metadata": existing["metadatas"][i],
                    }
                )
            tokenized = [doc["text"].lower().split() for doc in self.notes_docs]
            self.bm25 = BM25Okapi(tokenized)
        else:
            self.bm25 = None

    def search_syllabus(self, query: str, top_k: int = 3) -> list[dict]:
        if self.collection is None:
            return []
        existing = self.collection.get(where={"doc_type": "syllabus"})
        syl_count = len(existing["ids"]) if existing and existing["ids"] else 0
        if syl_count == 0:
            return []

        q_emb = get_embeddings([query], task_type="RETRIEVAL_QUERY")[0]
        res = self.collection.query(
            query_embeddings=[q_emb],
            n_results=min(top_k, syl_count),
            where={"doc_type": "syllabus"},
        )
        results = []
        if res["ids"] and res["ids"][0]:
            for i in range(len(res["ids"][0])):
                similarity = 1.0 - res["distances"][0][i]
                results.append(
                    {
                        "text": res["documents"][0][i],
                        "metadata": res["metadatas"][0][i],
                        "score": round(similarity, 4),
                    }
                )
        return results

    def hybrid_search_notes(self, query: str, top_k: int = 3) -> tuple[list[dict], float]:
        """Runs Dense Vector + BM25 search and merges via Reciprocal Rank Fusion (RRF)."""
        if not self.notes_docs or self.collection is None:
            return [], 0.0

        q_emb = get_embeddings([query], task_type="RETRIEVAL_QUERY")[0]
        dense_res = self.collection.query(
            query_embeddings=[q_emb],
            n_results=min(6, len(self.notes_docs)),
            where={"doc_type": "notes"},
        )

        rrf_scores: dict[str, float] = {}
        doc_lookup: dict[str, dict] = {}
        best_dense_sim = 0.0

        if dense_res["ids"] and dense_res["ids"][0]:
            for rank, doc_id in enumerate(dense_res["ids"][0]):
                sim = 1.0 - dense_res["distances"][0][rank]
                if rank == 0:
                    best_dense_sim = sim
                rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + 1.0 / (60 + rank + 1)
                doc_lookup[doc_id] = {
                    "id": doc_id,
                    "text": dense_res["documents"][0][rank],
                    "metadata": dense_res["metadatas"][0][rank],
                    "dense_sim": round(sim, 4),
                }

        if self.bm25:
            scores = self.bm25.get_scores(query.lower().split())
            ranked_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:6]
            for rank, idx in enumerate(ranked_indices):
                if scores[idx] <= 0:
                    continue
                doc = self.notes_docs[idx]
                doc_id = doc["id"]
                rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + 1.0 / (60 + rank + 1)
                if doc_id not in doc_lookup:
                    doc_lookup[doc_id] = {**doc, "dense_sim": 0.0}

        sorted_ids = sorted(rrf_scores.keys(), key=lambda d: rrf_scores[d], reverse=True)[:top_k]
        return [doc_lookup[d] for d in sorted_ids], best_dense_sim
