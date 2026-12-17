# StudyRAG

**StudyRAG** is a multimodal, syllabus-bounded Retrieval-Augmented Generation (RAG) study assistant and Past-Year Question (PYQ) analytics platform built for university exam preparation.

Unlike generic "chat with PDF" apps, StudyRAG enforces a strict syllabus boundary, grounds answers exclusively in your uploaded course notes with deterministic `[Source, Page X]` citation verification, handles large scanned/handwritten PDFs via 2-stage contact-sheet thumbnail triage, and maps past exam papers to syllabus topics with marks-scaled model answer generation.

---

## Key Features

- **3-Zone Syllabus Boundary Guardrail** — Fast-path semantic gating (`>= 0.56` in-syllabus, `< 0.34` out-of-syllabus with 0 LLM calls) and a structured JSON LLM judge for borderline queries, backed by a versioned per-workspace LRU cache.
- **Structure-Aware Chunking** — Infers Markdown headings (`#`, `##`, `###`) from PDF font-size distributions, preserves sections up to `1200` chars with `150`-char sentence-snapped overlap, and prefixes sub-chunks with their parent section heading.
- **Hybrid Retrieval (Dense + BM25 + RRF)** — Combines asymmetric `gemini-embedding-001` (`768`-D, `RETRIEVAL_DOCUMENT` vs `RETRIEVAL_QUERY`) cosine search in ChromaDB with `BM25Okapi` lexical scoring via Reciprocal Rank Fusion ($k=60$).
- **Strict Grounding & Deterministic Citation Verification** — Streams note-grounded answers (`temperature=0.0`), abstains when top similarity falls below `0.28`, and validates/fixes `[SourceFilename, Page X]` citations in-place against retrieved chunk metadata.
- **Query-Targeted Lazy OCR for Handwritten Notes** — Queues scanned PDF pages in `< 1s`, uses cached 4×4 contact-sheet thumbnails (1 Vision call) to locate up to 4 query-relevant pages (fast-exiting in 1 call if the topic isn't in your notes), and transcribes selected pages together in a single batched Vision call.
- **Background PYQ Extraction & Past Paper Analytics** — Queues past exam PDFs immediately into a per-workspace background thread with live `@st.fragment(run_every=3)` progress updates, 2-stage contact-sheet page triage (skipping unrelated subjects), zero-reencode sub-PDF batching, SQLite topic frequency analytics, and 2 / 5 / 10-mark model answer drafting.
- **Per-User Workspace Isolation & Refresh Persistence** — Assigns each visitor an unguessable 128-bit workspace token (`?ws=...`) backed by isolated temporary ChromaDB, SQLite, upload, and cache storage so sessions survive browser refreshes with zero cross-user data leakage.

---

## Architecture

```mermaid

flowchart TB

    subgraph ING["1. Ingestion Pipeline (Per-User Isolated Workspace)"]
        direction TB

        PDF["PDF Bulk / PDF / Image"]
        NOTES["Notes PDF / Scans"]

        PDF --> EXTRACT["Submit Request → Background Worker / Thread"]
        EXTRACT --> OCR["Stage 1: OCR / Content-Based Extraction"]
        OCR --> CHUNK["Stage 2: Split Content into Chunks"]

        NOTES --> DECIDE{"Structured Text<br/>or OCR Challenge?"}

        DECIDE -->|No / Scanned| SCAN["Scanned Document Processing"]
        DECIDE -->|Yes / Digital| DIGITAL["Structured Document Extraction"]

        SCAN --> CLEAN["Structured Content + Metadata"]
        DIGITAL --> CLEAN

        UPLOAD["Upload PDF / Image"]
        UPLOAD --> PARSE["PyMuPDF / Tesseract OCR"]
        PARSE --> ROUTE{"Document Processing"}

        ROUTE --> TEXT["Extracted Text / Text Extraction"]
        ROUTE --> TABLE["Table / Structured Data Extraction"]

        TEXT --> CLEAN
        TABLE --> CLEAN

        CHUNK --> CLEAN

        CLEAN --> STORE["SQLite / Vector Database<br/>Embeddings + Metadata"]
        STORE --> DB[("Persistent User Database / Vector Store")]
    end

    subgraph QUERY["2. Online Query Pipeline (Priority & Query Handling)"]
        direction TB

        Q["Student Query"]

        Q --> VALIDATE["2-Tier Input Validation<br/>Prompt / Query / Length / Limit Checks"]
        Q --> DIRECT["Intent / Query Processing<br/>Routing and Request Handling"]

        VALIDATE --> DEC{"Is Similarity /<br/>Match Found in PQQ?"}

        DEC -->|Yes| BLOCK["Block / Out of Scope"]
        DEC -->|No| RETRIEVE["Hybrid Retrieval: Dense + BM25 + RRF"]

        DIRECT --> REWRITE["Query Rewriting /<br/>Refinement and Context Preparation"]

        RETRIEVE --> TOP{"Top Score ≥ Threshold?"}

        TOP -->|Yes| RAG["Retrieve Relevant Chunks<br/>Pass to RAG Prompt"]
        TOP -->|No| FALLBACK["Fallback / Alternative Retrieval"]

        TOP -->|No| FALLBACK

        RAG --> ANSWER["LLM-Based Context-Aware Answer<br/>+ Citations / Source References"]

        FALLBACK --> ANSWER

        ANSWER --> VERIFY["Response Verification /<br/>Grounding and Faithfulness Check"]

        VERIFY --> OUTPUT["Verified Generated Answer<br/>+ Source Examples"]
    end

    STORE --> RETRIEVE
    DB --> RETRIEVE
    CLEAN --> REWRITE
    DB --> REWRITE

    style ING fill:#151515,stroke:#777,color:#fff
    style QUERY fill:#151515,stroke:#777,color:#fff
    style DEC fill:#292929,stroke:#aaa,color:#fff
    style DECIDE fill:#292929,stroke:#aaa,color:#fff
    style TOP fill:#292929,stroke:#aaa,color:#fff
    style ROUTE fill:#292929,stroke:#aaa,color:#fff
    style DB fill:#202020,stroke:#aaa,color:#fff


```

---

## Tech Stack & Storage Design

| Component | Technology | Role |
| :--- | :--- | :--- |
| **Frontend & Async UI** | Streamlit (`st.write_stream`, `@st.fragment`, `st.query_params`) | Interactive study workspace, live background PYQ status, URL-backed session persistence |
| **LLM & Vision** | Google GenAI SDK (`gemini-2.5-flash` + `gemini-3.5-flash-lite` fallback) | Grounded streaming RAG, structured JSON extraction, Vision OCR, thumbnail triage (`thinking_budget=0`) |
| **Embeddings** | `gemini-embedding-001` (`768`-D MRL) | Asymmetric `RETRIEVAL_DOCUMENT` and `RETRIEVAL_QUERY` embeddings |
| **Vector Store** | ChromaDB (`PersistentClient`, HNSW cosine) | Unstructured semantic retrieval with `doc_type` metadata filtering (`syllabus` vs `notes`) |
| **Lexical Search** | `rank-bm25` (`BM25Okapi`) | Exact theorem/symbol matching fused with dense search via RRF |
| **Relational Store** | SQLite (`studyrag_pyq.db`, `lazy_ocr_queue.db`) | Topic frequency aggregations (`GROUP BY`, `COUNT`, `UNIQUE` dedup) and atomic deferred OCR queue |
| **PDF Engine** | PyMuPDF (`pymupdf`) | Font-size heading detection, zero-reencode sub-PDF slicing, and 4×4 contact-sheet rendering |

---

## Project Structure

```text
StudyRAG/
├── app.py                  # Streamlit UI, per-user workspace isolation, background PYQ worker
├── requirements.txt        # Python dependencies (pysqlite3-binary scoped to Linux)
├── core/
│   ├── ingestion.py        # Structure-aware chunking, LazyPageQueue, note thumbnail triage & batched OCR
│   ├── vector_store.py     # Lazy ChromaDB + BM25 hybrid retrieval with RRF and locked embedding cache
│   ├── guardrails.py       # 3-zone syllabus boundary validator + versioned LRU cache
│   ├── generator.py        # Grounded streaming RAG, marks-scaled exam synthesis, citation verifier
│   ├── pyq_analyzer.py     # Thread-safe SQLite PYQ DB, 2-stage thumbnail triage & sub-PDF extraction
│   ├── llm_utils.py        # Lazy Gemini client init, 15 RPM global rate pacer, retry & fallback logic
│   └── pipeline.py         # Unified programmatic StudyRAGPipeline interface
└── eval/
    └── benchmark.py        # Profiled RAG benchmark (guardrail, similarity, citations, faithfulness, latency)
```

---

## RAG Concepts


| Concept | Where Implemented | Exact Implementation Details |
| --- | --- | --- |
| Multimodal Document Ingestion | core/ingestion.py | Dual-path PDF parser: PyMuPDF font-analysis for digital PDFs + Gemini Vision OCR for handwritten/scanned PDFs & images. |
| Structure-Aware Chunking | core/ingestion.py | Reconstructs Markdown headings (`#`, `##`, `###`) from median body font size + bold flags, splits by section boundaries, and falls back to sentence/newline-snapped overlapping windows (`1200` chars, `150` overlap) with `[Heading]` prefixing. |
| Task-Aware & MRL Embeddings | core/vector_store.py | `gemini-embedding-001` with `output_dimensionality=768` (Matryoshka dimension reduction) and asymmetric `task_type` (`RETRIEVAL_DOCUMENT` vs `RETRIEVAL_QUERY`) + LRU query embedding cache. |
| Metadata-Filtered Vector Storage | core/vector_store.py | Single ChromaDB HNSW cosine collection filtered by `doc_type` (`syllabus` vs `notes`), with `doc_type`-prefixed `chunk_id`s to prevent upsert collisions. |
| Hybrid Search + RRF | core/vector_store.py | Combines Dense Semantic Search (ChromaDB) + Sparse Lexical Search (`BM25Okapi`) via Reciprocal Rank Fusion (`1 / (60 + rank + 1)`). |
| 3-Tier Semantic Guardrail | core/guardrails.py | Embedding fast-path accept (`>= 0.56`) / reject (`< 0.34`) to avoid unnecessary LLM latency, escalating only borderline queries to a structured-output LLM judge. |
| Evidence Confidence Gate (Abstention) | app.py | Refuses to hallucinate when `best_dense_sim < 0.28`, clearly separating strict note-grounded RAG from Gemini exam synthesis mode. |
| Post-Generation Citation Verification | core/generator.py | Deterministic verification ensuring every `[Source, Page X]` points to an actual retrieved chunk; fixes wrong page numbers and enforces sentence-level coverage. |
| Structured Outputs (Constrained Decoding) | core/guardrails.py, core/pyq_analyzer.py, core/ingestion.py | Pydantic schemas (`SyllabusDecision`, `PYQPaperExtraction`, `RelevantPageSelection`, `BatchTranscription`, `FaithfulnessScore`) with `response_mime_type="application/json"`. |
| Lazy / On-Demand Multimodal Indexing | core/ingestion.py | Defers expensive Vision OCR until query time, using cached 4×4 contact-sheet thumbnail triage + single-call multi-page transcription. |
| LLM-as-a-Judge Evaluation | eval/benchmark.py | Automated benchmark tracking Guardrail Accuracy, Top-1 Similarity, Citation Compliance, Faithfulness (1–5), and stage-by-stage latency. |


## Local Setup

### 1. Clone & Create a Virtual Environment

```bash
git clone https://github.com/Bhumisti2006/StudyRAG.git
cd StudyRAG
python -m venv venv
```

Activate the environment:
- **Windows (PowerShell):** `.\venv\Scripts\Activate.ps1`
- **macOS / Linux:** `source venv/bin/activate`

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure Your Gemini API Key

Create a `.env` file in the project root:

```env
GEMINI_API_KEY=your_gemini_api_key_here
```

### 4. Run the App

```bash
streamlit run app.py
```

---

## Deploying on Streamlit Community Cloud

1. Push the repository to GitHub (`.env`, `study_chroma_db/`, `studyrag_pyq.db`, and `uploaded_pdfs/` are ignored via `.gitignore`).
2. Create a new app on [Streamlit Community Cloud](https://share.streamlit.io/) pointing to `app.py`.
3. In **App Settings → Secrets**, add:
   ```toml
   GEMINI_API_KEY = "your_gemini_api_key_here"
   ```
4. Share the base app URL (without `?ws=...`) — each visitor automatically gets a fresh private workspace that persists across refreshes.

---

## Running the Evaluation Benchmark

After indexing a syllabus and notes into `./study_chroma_db`, run:

```bash
python eval/benchmark.py
```

This generates `eval_results.md` with per-query and aggregate metrics:
- **Syllabus Guardrail Accuracy**
- **Avg Top-1 Retrieval Similarity**
- **Deterministic Inline Citation Compliance**
- **LLM-as-a-Judge Faithfulness (1–5)**
- **Per-Stage Latency Breakdown (Guardrail / Retrieval / LLM)**
