try:
    __import__("pysqlite3")
    import sys

    sys.modules["sqlite3"] = sys.modules.pop("pysqlite3")
except ImportError:
    pass

from dotenv import load_dotenv

load_dotenv()

from collections import OrderedDict
import gc
import os
import shutil
import tempfile
import threading
import time
import uuid

import streamlit as st
from google.genai.errors import ClientError, ServerError
from pydantic import ValidationError

from core.ingestion import (
    process_study_file,
    LazyPageQueue,
    process_pending_pages_batch,
)
from core.vector_store import HybridStudyStore
from core.guardrails import check_syllabus_boundary
from core.pyq_analyzer import PYQDatabase
from core.generator import (
    generate_grounded_answer_stream,
    generate_marks_model_answer,
    validate_and_fix_citations,
)

SIMILARITY_THRESHOLD = 0.28
_CLEANUP_LOCK = threading.Lock()
_LAST_CLEANUP_TS = 0.0
_CLEANUP_INTERVAL_SEC = 1800.0
_STALE_WORKSPACE_AGE_SEC = 12 * 3600.0

st.set_page_config(page_title="StudyRAG", layout="wide")


def _cleanup_stale_workspaces(exclude_dir: str | None = None):
    """Prunes abandoned studyrag_* temp directories older than 12 hours (throttled to every 30 min)."""
    global _LAST_CLEANUP_TS
    now = time.time()
    with _CLEANUP_LOCK:
        if now - _LAST_CLEANUP_TS < _CLEANUP_INTERVAL_SEC:
            return
        _LAST_CLEANUP_TS = now

    tmp_root = tempfile.gettempdir()
    exclude_abs = os.path.abspath(exclude_dir) if exclude_dir else None
    try:
        for entry in os.scandir(tmp_root):
            if not entry.is_dir() or not entry.name.startswith("studyrag_"):
                continue
            entry_abs = os.path.abspath(entry.path)
            if exclude_abs and entry_abs == exclude_abs:
                continue
            try:
                if now - entry.stat().st_mtime > _STALE_WORKSPACE_AGE_SEC:
                    shutil.rmtree(entry.path, ignore_errors=True)
            except OSError:
                pass
    except OSError:
        pass


def _release_session_chroma(store: HybridStudyStore | None):
    """Stops only this session's unique ChromaDB instance without affecting other visitors."""
    if store is None or not hasattr(store, "chroma"):
        return
    chroma_client = store.chroma
    ident = getattr(chroma_client, "_identifier", None)

    if hasattr(chroma_client, "close"):
        try:
            chroma_client.close()
        except Exception:
            pass

    if hasattr(chroma_client, "_system"):
        try:
            chroma_client._system.stop()
        except Exception:
            pass

    if ident:
        try:
            from chromadb.api.shared_system_client import SharedSystemClient

            SharedSystemClient._identifier_to_system.pop(ident, None)
            SharedSystemClient._identifier_to_refcount.pop(ident, None)
        except Exception:
            pass


def init_session_workspace():
    """Creates a fresh, isolated temporary workspace solely for the current browser session."""
    old_dir = st.session_state.get("session_dir")
    _release_session_chroma(st.session_state.get("store"))

    for key in ("pyq_db", "lazy_queue"):
        obj = st.session_state.get(key)
        if obj is not None and hasattr(obj, "close"):
            obj.close()

    st.session_state.store = None
    st.session_state.pyq_db = None
    st.session_state.lazy_queue = None
    gc.collect()

    if old_dir and os.path.exists(old_dir):
        shutil.rmtree(old_dir, ignore_errors=True)

    session_dir = os.path.join(tempfile.gettempdir(), f"studyrag_{uuid.uuid4().hex}")
    upload_dir = os.path.join(session_dir, "uploaded_pdfs")
    os.makedirs(upload_dir, exist_ok=True)

    chroma_dir = os.path.join(session_dir, "study_chroma_db")
    pyq_db_path = os.path.join(session_dir, "studyrag_pyq.db")
    lazy_db_path = os.path.join(session_dir, "lazy_ocr_queue.db")

    st.session_state.session_dir = session_dir
    st.session_state.upload_dir = upload_dir
    st.session_state.store = HybridStudyStore(persist_dir=chroma_dir)
    st.session_state.pyq_db = PYQDatabase(db_path=pyq_db_path)
    st.session_state.lazy_queue = LazyPageQueue(db_path=lazy_db_path, upload_dir=upload_dir)
    st.session_state.answer_cache = OrderedDict()
    st.session_state.uploader_nonce = st.session_state.get("uploader_nonce", 0) + 1
    st.session_state.workspace_nonce = st.session_state.get("workspace_nonce", 0) + 1
    _cleanup_stale_workspaces(exclude_dir=session_dir)


if "session_dir" not in st.session_state or "upload_dir" not in st.session_state:
    init_session_workspace()

if "answer_cache" not in st.session_state:
    st.session_state.answer_cache = OrderedDict()

store = st.session_state.store
pyq_db = st.session_state.pyq_db
lazy_queue = st.session_state.lazy_queue
upload_dir = st.session_state.upload_dir
answer_cache = st.session_state.answer_cache
nonce = st.session_state.uploader_nonce
workspace_nonce = st.session_state.get("workspace_nonce", 0)


def _handle_api_error(err: Exception):
    msg = str(err)
    if "429" in msg or "RESOURCE_EXHAUSTED" in msg:
        st.error(
            "Gemini Free Tier quota limit reached (15 RPM or daily RPD limit). "
            "Your indexed chunks and queued pages are saved in your current session—wait a minute or switch API keys and try again."
        )
    elif "GEMINI_API_KEY" in msg:
        st.error(msg)
    elif isinstance(err, ValidationError):
        st.error("Received an unexpected structured response from Gemini. Please try again.")
    else:
        st.error(f"An error occurred: {msg}")


def retrieve_with_lazy_ocr(query_text: str, top_k: int = 3) -> tuple[list[dict], float]:
    """Searches ChromaDB first; if coverage is missing and scanned pages are queued, OCRs batches on demand."""
    chunks, best_sim = store.hybrid_search_notes(query_text, top_k=top_k)

    while (not chunks or best_sim < SIMILARITY_THRESHOLD) and lazy_queue.get_pending_count() > 0:
        with st.spinner(
            f"Indexing handwritten pages on demand ({lazy_queue.get_pending_count()} pages remaining)..."
        ):
            process_pending_pages_batch(
                lazy_queue,
                batch_size=4,
                on_page_records=store.add_chunks,
            )
            chunks, best_sim = store.hybrid_search_notes(query_text, top_k=top_k)

    return chunks, best_sim


# --- SIDEBAR: WORKSPACE INGESTION ---
with st.sidebar:
    st.header("Course Workspace")

    if st.session_state.pop("workspace_cleared", False):
        st.success("Your private workspace has been cleared.")

    topics_count = len(pyq_db.get_all_topics())
    pyq_count = sum(r["frequency"] for r in pyq_db.get_topic_frequencies())
    notes_count = len(store.notes_docs)
    pending_pages = lazy_queue.get_pending_count()

    st.info(
        f"**Saved in Session:** {notes_count} note chunks ({pending_pages} pages queued for lazy OCR) • "
        f"{topics_count} syllabus topics • {pyq_count} PYQs"
    )

    syllabus_file = st.file_uploader(
        "Official Syllabus (PDF / Image)",
        type=["pdf", "png", "jpg", "jpeg"],
        key=f"syllabus_uploader_{nonce}",
    )
    notes_files = st.file_uploader(
        "Notes, Slides & Scans",
        type=["pdf", "png", "jpg", "jpeg"],
        accept_multiple_files=True,
        key=f"notes_uploader_{nonce}",
    )
    pyq_files = st.file_uploader(
        "Past Exam Papers (PDF / Image)",
        type=["pdf", "png", "jpg", "jpeg"],
        accept_multiple_files=True,
        key=f"pyq_uploader_{nonce}",
    )
    default_year = st.number_input(
        "Default Exam Year",
        min_value=2000,
        max_value=2030,
        value=2025,
        step=1,
    )

    st.divider()

    if st.button("Index Workspace", type="primary", width="stretch"):
        if not syllabus_file and not notes_files and not pyq_files:
            st.warning("Upload at least one syllabus, notes, or past paper file first.")
        else:
            t_start = time.perf_counter()
            try:
                with st.status("Indexing workspace...", expanded=True) as status:
                    if syllabus_file:
                        t0 = time.perf_counter()
                        st.write(f"Indexing syllabus: `{syllabus_file.name}`...")
                        syl_chunks = process_study_file(
                            syllabus_file.getvalue(),
                            syllabus_file.name,
                            doc_type="syllabus",
                            upload_dir=upload_dir,
                        )
                        store.add_chunks(syl_chunks)
                        raw_syl = "\n\n".join(c.text for c in syl_chunks)
                        if raw_syl.strip():
                            pyq_db.extract_and_save_syllabus_topics(raw_syl)
                        st.write(f"Syllabus done ({time.perf_counter() - t0:.1f}s)")

                    if notes_files:
                        for nf in notes_files:
                            t0 = time.perf_counter()
                            st.write(f"Queuing notes: `{nf.name}`...")
                            note_chunks = process_study_file(
                                nf.getvalue(),
                                nf.name,
                                doc_type="notes",
                                lazy_queue=lazy_queue,
                                upload_dir=upload_dir,
                            )
                            store.add_chunks(note_chunks)
                            st.write(f"Notes queued ({time.perf_counter() - t0:.1f}s)")

                    if pyq_files:
                        course_topics = pyq_db.get_all_topics()
                        for pf in pyq_files:
                            t0 = time.perf_counter()
                            st.write(f"Extracting PYQs: `{pf.name}`...")
                            pyq_chunks = process_study_file(
                                pf.getvalue(),
                                pf.name,
                                doc_type="pyq_temp",
                                course_keywords=course_topics,
                                upload_dir=upload_dir,
                            )
                            raw_pyq = "\n\n".join(c.text for c in pyq_chunks)
                            if raw_pyq.strip():
                                pyq_db.parse_and_store_pyq(raw_pyq, default_year=int(default_year))
                            st.write(f"PYQs extracted ({time.perf_counter() - t0:.1f}s)")

                    status.update(
                        label=f"Workspace indexed in {time.perf_counter() - t_start:.1f}s!",
                        state="complete",
                    )
                st.session_state.uploader_nonce = st.session_state.get("uploader_nonce", 0) + 1
                st.rerun()
            except (ClientError, ServerError, ValidationError, ValueError, RuntimeError) as e:
                _handle_api_error(e)

    if st.button("Clear Workspace", width="stretch"):
        init_session_workspace()
        st.session_state.workspace_cleared = True
        st.rerun()


# --- MAIN HEADER ---
st.title("StudyRAG")
st.caption("Syllabus-bounded study assistant with citation verification and past-paper analytics.")

tab_study, tab_pyq = st.tabs(["Study & Query", "Past Paper Analytics"])

# --- TAB 1: STUDY & QUERY ---
with tab_study:
    col_left, col_right = st.columns([1.6, 1.0], gap="large")

    with col_left:
        user_query = st.text_input(
            "Ask RAG (Strictly Grounded in Your Notes)",
            placeholder="e.g., State and prove Euler's formula for a connected planar graph",
            key=f"query_input_{workspace_nonce}",
        )

    if user_query:
        try:
            t_gate = time.perf_counter()
            gate = check_syllabus_boundary(user_query, store)
            gate_sec = time.perf_counter() - t_gate

            with col_left:
                if not gate.in_syllabus:
                    st.error(f"Out of Syllabus: {gate.reason}")
                    st.caption(f"Stage latency — Guardrail: {gate_sec:.2f}s")
                else:
                    st.caption(f"Syllabus match: **{gate.matched_topic}** • Mode: **Strict Note-Grounded RAG**")
                    t_ret = time.perf_counter()
                    chunks, best_sim = retrieve_with_lazy_ocr(user_query, top_k=3)
                    ret_sec = time.perf_counter() - t_ret

                    st.subheader("RAG Answer")
                    if not chunks or best_sim < SIMILARITY_THRESHOLD:
                        st.warning(
                            f"Insufficient detail in the uploaded notes to answer this completely (top similarity: {best_sim:.2f})."
                        )
                    else:
                        t_gen = time.perf_counter()
                        answer_slot = st.empty()
                        with answer_slot:
                            streamed_text = st.write_stream(
                                generate_grounded_answer_stream(
                                    user_query,
                                    chunks,
                                    cache=answer_cache,
                                )
                            )
                        verified_text = validate_and_fix_citations(
                            streamed_text if isinstance(streamed_text, str) else "",
                            chunks,
                            strict_line_citations=True,
                        )
                        if verified_text and verified_text != streamed_text:
                            answer_slot.markdown(verified_text)
                        gen_sec = time.perf_counter() - t_gen
                        st.caption(
                            f"Stage latency — Guardrail: {gate_sec:.2f}s • Retrieval: {ret_sec:.2f}s • Generation: {gen_sec:.2f}s"
                        )

                    if chunks:
                        with st.expander("Source Excerpts"):
                            for idx, c in enumerate(chunks, 1):
                                meta = c["metadata"]
                                st.markdown(
                                    f"**{idx}. {meta.get('source', 'Unknown')} — Page {meta.get('page', '?')}** "
                                    f"*(Section: {meta.get('section', 'General')})*"
                                )
                                st.text(c["text"])
                                if idx < len(chunks):
                                    st.divider()

            with col_right:
                st.caption("EXAM FREQUENCY & PAST QUESTIONS")

                if not gate.in_syllabus:
                    st.info("Past paper lookup skipped because the query is outside your syllabus.")
                else:
                    pyq_hits = pyq_db.search_pyqs_around_topic(
                        query=user_query,
                        matched_syllabus_topic=gate.matched_topic,
                        limit=6,
                    )

                    if pyq_hits["count"] == 0:
                        st.info(
                            f"No past questions recorded around **{gate.matched_topic or user_query}**."
                        )
                    else:
                        m1, m2, m3 = st.columns(3)
                        m1.metric("Times Asked", f"{pyq_hits['count']}x")
                        m2.metric("Total Marks", pyq_hits["total_marks"])
                        m3.metric(
                            "Years",
                            ", ".join(pyq_hits["years"]) if pyq_hits["years"] else "N/A",
                        )

                        st.divider()

                        for idx, q_item in enumerate(pyq_hits["questions"], 1):
                            with st.container(border=True):
                                st.markdown(
                                    f"**{q_item['year']} — {q_item['marks']} Marks** "
                                    f"*(Topic: {q_item['topic']})*"
                                )
                                st.write(q_item["question"])

                                if st.button(
                                    f"Draft {q_item['marks']}-Mark Answer",
                                    key=f"side_pyq_{q_item['id']}_{idx}",
                                ):
                                    q_chunks, q_sim = retrieve_with_lazy_ocr(
                                        q_item["question"], top_k=3
                                    )
                                    matched_chunks = (
                                        q_chunks if (q_chunks and q_sim >= SIMILARITY_THRESHOLD) else []
                                    )
                                    with st.spinner(
                                        f"Drafting {q_item['marks']}-mark exam answer with Gemini..."
                                    ):
                                        model_ans = generate_marks_model_answer(
                                            question=q_item["question"],
                                            marks=q_item["marks"],
                                            chunks=matched_chunks,
                                        )
                                    mode_label = (
                                        "Notes + Gemini Exam Synthesis"
                                        if matched_chunks
                                        else "Gemini LLM Exam Synthesis (No matching note chunks)"
                                    )
                                    st.caption(f"Mode: **{mode_label}**")
                                    st.markdown(model_ans)
        except (ClientError, ServerError, ValidationError, ValueError, RuntimeError) as e:
            _handle_api_error(e)
    else:
        with col_right:
            st.caption("EXAM FREQUENCY & PAST QUESTIONS")
            st.info("Ask a question to view past exam occurrences and draft marks-scaled model answers.")


# --- TAB 2: PAST PAPER ANALYTICS ---
with tab_pyq:
    st.caption("TOPIC FREQUENCY BREAKDOWN")
    freq_rows = pyq_db.get_topic_frequencies()

    if not freq_rows:
        st.info("No past year questions indexed yet. Upload PYQ papers in the sidebar and click Index Workspace.")
    else:
        st.dataframe(freq_rows, width="stretch", hide_index=True)
        st.divider()

        topic_options = [row["topic"] for row in freq_rows]
        selected_topic = st.selectbox("Filter questions by syllabus topic", topic_options)

        if selected_topic:
            topic_questions = pyq_db.get_questions_for_topic(selected_topic)
            for idx, q_item in enumerate(topic_questions, 1):
                with st.container(border=True):
                    q_col, m_col = st.columns([4, 1])
                    with q_col:
                        st.markdown(
                            f"**{q_item['year']} ({q_item['marks']} Marks)** — {q_item['question']}"
                        )
                    with m_col:
                        default_marks = q_item["marks"] if q_item["marks"] in [2, 5, 10] else 5
                        target_marks = st.selectbox(
                            "Marks",
                            options=[2, 5, 10],
                            index=[2, 5, 10].index(default_marks),
                            key=f"marks_sel_{q_item['id']}_{idx}",
                            label_visibility="collapsed",
                        )

                    if st.button("Draft Model Answer", key=f"draft_btn_{q_item['id']}_{idx}"):
                        try:
                            q_chunks, q_sim = retrieve_with_lazy_ocr(
                                q_item["question"], top_k=3
                            )
                            matched_chunks = (
                                q_chunks if (q_chunks and q_sim >= SIMILARITY_THRESHOLD) else []
                            )
                            with st.spinner(f"Drafting {target_marks}-mark model answer with Gemini..."):
                                drafted = generate_marks_model_answer(
                                    question=q_item["question"],
                                    marks=target_marks,
                                    chunks=matched_chunks,
                                )
                            mode_label = (
                                "Notes + Gemini Exam Synthesis"
                                if matched_chunks
                                else "Gemini LLM Exam Synthesis (No matching note chunks)"
                            )
                            st.caption(f"Mode: **{mode_label}**")
                            st.markdown(drafted)
                        except (ClientError, ServerError, ValidationError, ValueError, RuntimeError) as e:
                            _handle_api_error(e)