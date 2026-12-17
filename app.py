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
import re
import secrets
import shutil
import tempfile
import threading
import time

import streamlit as st

from core.ingestion import (
    process_study_file,
    LazyPageQueue,
    triage_and_ocr_relevant_pages,
)
from core.vector_store import HybridStudyStore
from core.pyq_analyzer import PYQDatabase

SIMILARITY_THRESHOLD = 0.28
_WS_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{16,64}$")
_MAX_ACTIVE_WORKSPACES = 40
_CLEANUP_INTERVAL_SEC = 1800.0
_STALE_WORKSPACE_AGE_SEC = 12 * 3600.0

st.set_page_config(page_title="StudyRAG", layout="wide")


@st.cache_resource
def _get_workspace_registry():
    """Holds per-token isolated workspace handles keyed by unguessable 128-bit workspace IDs."""
    return {
        "workspaces": OrderedDict(),
        "lock": threading.Lock(),
        "last_cleanup": 0.0,
    }


def _release_workspace_handles(ws: dict | None):
    """Stops only this workspace's background worker, ChromaDB, and SQLite handles without affecting other visitors."""
    if not ws:
        return
    pyq_job = ws.get("pyq_job")
    if pyq_job and pyq_job.get("cancel_event"):
        pyq_job["cancel_event"].set()
    _release_session_chroma(ws.get("store"))
    for key in ("pyq_db", "lazy_queue"):
        obj = ws.get(key)
        if obj is not None and hasattr(obj, "close"):
            obj.close()


def _cleanup_stale_workspaces(active_dirs: set[str]):
    """Prunes abandoned studyrag_* temp directories older than 12 hours (throttled to every 30 min)."""
    reg = _get_workspace_registry()
    now = time.time()
    with reg["lock"]:
        if now - reg["last_cleanup"] < _CLEANUP_INTERVAL_SEC:
            return
        reg["last_cleanup"] = now

    tmp_root = tempfile.gettempdir()
    try:
        for entry in os.scandir(tmp_root):
            if not entry.is_dir() or not entry.name.startswith("studyrag_"):
                continue
            entry_abs = os.path.abspath(entry.path)
            if entry_abs in active_dirs:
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
    if store is None or getattr(store, "chroma", None) is None:
        return
    chroma_client = store.chroma
    ident = getattr(chroma_client, "_identifier", None)

    if hasattr(chroma_client, "close"):
        try:
            chroma_client.close()
            store.chroma = None
            store.collection = None
            return
        except Exception:
            pass

    try:
        system = getattr(chroma_client, "_system", None)
        if system is not None:
            system.stop()
    except Exception:
        pass

    if ident:
        try:
            from chromadb.api.shared_system_client import SharedSystemClient

            SharedSystemClient._identifier_to_system.pop(ident, None)
            SharedSystemClient._identifier_to_refcount.pop(ident, None)
        except Exception:
            pass

    store.chroma = None
    store.collection = None


def _resolve_workspace_id() -> str:
    """Returns a validated per-user workspace ID from URL query params or creates a new 128-bit token."""
    raw = st.query_params.get("ws")
    if isinstance(raw, list):
        raw = raw[0] if raw else None
    if isinstance(raw, str) and _WS_ID_PATTERN.match(raw):
        return raw

    ws_id = st.session_state.get("workspace_id")
    if isinstance(ws_id, str) and _WS_ID_PATTERN.match(ws_id):
        st.query_params["ws"] = ws_id
        return ws_id

    ws_id = secrets.token_urlsafe(16)
    st.query_params["ws"] = ws_id
    return ws_id


def _get_or_create_workspace(ws_id: str) -> dict:
    """Reuses this user's private workspace across refreshes without sharing state with other users."""
    reg = _get_workspace_registry()
    workspaces: OrderedDict = reg["workspaces"]

    with reg["lock"]:
        if ws_id in workspaces:
            ws = workspaces[ws_id]
            workspaces.move_to_end(ws_id)
            ws["last_access"] = time.time()
            try:
                os.utime(ws["session_dir"], None)
            except OSError:
                pass
            return ws

    session_dir = os.path.join(tempfile.gettempdir(), f"studyrag_{ws_id}")
    upload_dir = os.path.join(session_dir, "uploaded_pdfs")
    os.makedirs(upload_dir, exist_ok=True)
    try:
        os.utime(session_dir, None)
    except OSError:
        pass

    chroma_dir = os.path.join(session_dir, "study_chroma_db")
    pyq_db_path = os.path.join(session_dir, "studyrag_pyq.db")
    lazy_db_path = os.path.join(session_dir, "lazy_ocr_queue.db")

    ws = {
        "ws_id": ws_id,
        "session_dir": session_dir,
        "upload_dir": upload_dir,
        "store": HybridStudyStore(persist_dir=chroma_dir),
        "pyq_db": PYQDatabase(db_path=pyq_db_path),
        "lazy_queue": LazyPageQueue(db_path=lazy_db_path, upload_dir=upload_dir),
        "answer_cache": OrderedDict(),
        "pyq_job": {
            "lock": threading.Lock(),
            "queue": [],
            "running": False,
            "cancel_event": threading.Event(),
            "status": "idle",
            "message": "",
            "files_total": 0,
            "files_done": 0,
            "questions_added": 0,
            "error": None,
            "needs_full_rerun": False,
        },
        "last_access": time.time(),
    }

    evicted: list[dict] = []
    with reg["lock"]:
        if ws_id in workspaces:
            _release_workspace_handles(ws)
            ws = workspaces[ws_id]
            workspaces.move_to_end(ws_id)
            return ws
        workspaces[ws_id] = ws
        workspaces.move_to_end(ws_id)
        while len(workspaces) > _MAX_ACTIVE_WORKSPACES:
            _, old_ws = workspaces.popitem(last=False)
            evicted.append(old_ws)
        active_dirs = {os.path.abspath(item["session_dir"]) for item in workspaces.values()}

    for old_ws in evicted:
        _release_workspace_handles(old_ws)

    _cleanup_stale_workspaces(active_dirs)
    return ws


def clear_current_workspace():
    """Destroys ONLY this user's private workspace and rotates to a fresh unguessable workspace token."""
    reg = _get_workspace_registry()
    workspaces: OrderedDict = reg["workspaces"]
    old_ws_id = st.session_state.get("workspace_id")
    old_ws = None

    if old_ws_id:
        with reg["lock"]:
            old_ws = workspaces.pop(old_ws_id, None)

    old_dir = (old_ws or {}).get("session_dir") or st.session_state.get("session_dir")
    _release_workspace_handles(old_ws)
    gc.collect()

    if old_dir and os.path.exists(old_dir):
        shutil.rmtree(old_dir, ignore_errors=True)

    new_ws_id = secrets.token_urlsafe(16)
    st.query_params["ws"] = new_ws_id
    st.session_state.workspace_id = new_ws_id
    st.session_state.uploader_nonce = st.session_state.get("uploader_nonce", 0) + 1
    st.session_state.workspace_nonce = st.session_state.get("workspace_nonce", 0) + 1


def _run_pyq_worker(ws: dict):
    """Background per-workspace worker that triages and extracts queued PYQ files without blocking the UI."""
    job = ws["pyq_job"]
    cancel_event: threading.Event = job["cancel_event"]
    ws_pyq_db: PYQDatabase = ws["pyq_db"]

    while not cancel_event.is_set():
        with job["lock"]:
            if not job["queue"]:
                job["running"] = False
                if job["error"]:
                    job["status"] = "error"
                elif job["files_done"] > 0:
                    job["status"] = "done"
                    job["message"] = (
                        f"Extracted {job['questions_added']} new question(s) from "
                        f"{job['files_done']} past paper(s)."
                    )
                else:
                    job["status"] = "idle"
                job["needs_full_rerun"] = True
                return
            file_bytes, filename, exam_year = job["queue"].pop(0)
            job["status"] = "running"
            job["message"] = f"Starting `{filename}`..."

        def _on_progress(msg: str):
            with job["lock"]:
                job["message"] = msg

        try:
            added = ws_pyq_db.extract_pyqs_from_file(
                file_bytes,
                filename,
                default_year=exam_year,
                enable_triage=True,
                progress_cb=_on_progress,
                cancel_event=cancel_event,
            )
            try:
                os.utime(ws["session_dir"], None)
            except OSError:
                pass
            with job["lock"]:
                job["files_done"] += 1
                job["questions_added"] += added
        except Exception as err:
            err_msg = str(err)
            if "429" in err_msg or "RESOURCE_EXHAUSTED" in err_msg:
                friendly = (
                    "Gemini Free Tier quota reached during background PYQ extraction. "
                    "Already-extracted questions are saved—wait a minute and re-upload remaining papers."
                )
            else:
                friendly = f"PYQ extraction error on `{filename}`: {err_msg}"
            with job["lock"]:
                job["error"] = friendly
                job["message"] = friendly
                job["queue"].clear()


def _enqueue_pyq_files(ws: dict, items: list[tuple[bytes, str, int]]):
    """Queues uploaded PYQ files immediately (< 0.05s) and launches a background worker thread."""
    if not items:
        return
    job = ws["pyq_job"]
    should_start = False
    with job["lock"]:
        if not job["running"]:
            job["files_total"] = 0
            job["files_done"] = 0
            job["questions_added"] = 0
            job["error"] = None
            job["needs_full_rerun"] = False
            job["running"] = True
            should_start = True
        job["queue"].extend(items)
        job["files_total"] += len(items)
        job["status"] = "queued" if should_start else "running"
        job["message"] = f"Queued {len(items)} past paper file(s) for background extraction..."

    if should_start:
        t = threading.Thread(target=_run_pyq_worker, args=(ws,), daemon=True)
        t.start()


def _get_pyq_job_snapshot(ws: dict) -> dict:
    job = ws.get("pyq_job")
    if not job:
        return {
            "running": False,
            "status": "idle",
            "message": "",
            "files_total": 0,
            "files_done": 0,
            "questions_added": 0,
            "error": None,
            "needs_full_rerun": False,
        }
    with job["lock"]:
        return {
            "running": job["running"],
            "status": job["status"],
            "message": job["message"],
            "files_total": job["files_total"],
            "files_done": job["files_done"],
            "questions_added": job["questions_added"],
            "error": job["error"],
            "needs_full_rerun": job["needs_full_rerun"],
        }


workspace_id = _resolve_workspace_id()
st.session_state.workspace_id = workspace_id
workspace = _get_or_create_workspace(workspace_id)

st.session_state.session_dir = workspace["session_dir"]
st.session_state.upload_dir = workspace["upload_dir"]
store = workspace["store"]
pyq_db = workspace["pyq_db"]
lazy_queue = workspace["lazy_queue"]
upload_dir = workspace["upload_dir"]
answer_cache = workspace["answer_cache"]
pyq_job = workspace["pyq_job"]
nonce = st.session_state.get("uploader_nonce", 0)
workspace_nonce = st.session_state.get("workspace_nonce", 0)


def _is_handled_error(err: Exception) -> bool:
    return type(err).__name__ in (
        "ClientError",
        "ServerError",
        "APIError",
        "ValidationError",
        "FileDataError",
    ) or isinstance(err, (ValueError, RuntimeError))


def _handle_api_error(err: Exception):
    msg = str(err)
    if "429" in msg or "RESOURCE_EXHAUSTED" in msg:
        st.error(
            "Gemini Free Tier quota limit reached (15 RPM or daily RPD limit). "
            "Your indexed chunks and queued pages are saved in your workspace—wait a minute or switch API keys and try again."
        )
    elif "GEMINI_API_KEY" in msg:
        st.error(msg)
    elif type(err).__name__ == "ValidationError":
        st.error("Received an unexpected structured response from Gemini. Please try again.")
    else:
        st.error(f"An error occurred: {msg}")


def retrieve_with_lazy_ocr(query_text: str, top_k: int = 3) -> tuple[list[dict], float]:
    """
    Searches ChromaDB first. If coverage is missing and scanned pages are queued,
    uses 1-call contact-sheet triage + 1-call batched OCR to index ONLY the relevant pages
    (never looping blindly through 30+ irrelevant handwritten pages).
    """
    chunks, best_sim = store.hybrid_search_notes(query_text, top_k=top_k)

    pending = lazy_queue.get_pending_count()
    if (not chunks or best_sim < SIMILARITY_THRESHOLD) and pending > 0:
        with st.spinner(
            f"Scanning {pending} queued note page(s) to find relevant sections..."
        ):
            new_records, found = triage_and_ocr_relevant_pages(
                lazy_queue,
                query_text=query_text,
                max_pages=4,
                on_page_records=store.add_chunks,
            )
            if found and new_records:
                chunks, best_sim = store.hybrid_search_notes(query_text, top_k=top_k)

    return chunks, best_sim


def _render_workspace_counts():
    topics_count = len(pyq_db.get_all_topics())
    pyq_count = sum(r["frequency"] for r in pyq_db.get_topic_frequencies())
    notes_count = len(store.notes_docs)
    pending_pages = lazy_queue.get_pending_count()
    st.info(
        f"**Saved in Session:** {notes_count} note chunks ({pending_pages} pages queued for lazy OCR) • "
        f"{topics_count} syllabus topics • {pyq_count} PYQs"
    )


@st.fragment(run_every=3)
def _poll_pyq_background_status():
    _render_workspace_counts()
    snap = _get_pyq_job_snapshot(workspace)
    if snap["running"]:
        st.caption(
            f"⏳ **Extracting PYQs in background ({snap['files_done']}/{snap['files_total']}):** "
            f"{snap['message']}"
        )
    elif snap["needs_full_rerun"]:
        with pyq_job["lock"]:
            pyq_job["needs_full_rerun"] = False
        st.rerun()


# --- SIDEBAR: WORKSPACE INGESTION ---
with st.sidebar:
    st.header("Course Workspace")

    if st.session_state.pop("workspace_cleared", False):
        st.success("Your private workspace has been cleared.")

    job_snap = _get_pyq_job_snapshot(workspace)
    if job_snap["running"] or job_snap["needs_full_rerun"]:
        _poll_pyq_background_status()
    else:
        _render_workspace_counts()
        if job_snap["status"] == "done" and job_snap["message"]:
            st.success(job_snap["message"])
        elif job_snap["status"] == "error" and job_snap["error"]:
            st.error(job_snap["error"])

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
                        pyq_items = [
                            (pf.getvalue(), pf.name, int(default_year))
                            for pf in pyq_files
                        ]
                        _enqueue_pyq_files(workspace, pyq_items)
                        st.write(
                            f"Queued {len(pyq_items)} past paper(s) for background extraction — you can start asking questions right away!"
                        )

                    status.update(
                        label=f"Workspace indexed in {time.perf_counter() - t_start:.1f}s!",
                        state="complete",
                    )
                st.session_state.uploader_nonce = st.session_state.get("uploader_nonce", 0) + 1
                st.rerun()
            except Exception as e:
                if _is_handled_error(e):
                    _handle_api_error(e)
                else:
                    raise

    if st.button("Clear Workspace", width="stretch"):
        clear_current_workspace()
        st.session_state.workspace_cleared = True
        st.rerun()

    st.caption(
        "Your private workspace persists across refreshes via your unique page URL. "
        "Share the base URL (without `?ws=...`) if others need their own workspace."
    )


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
            from core.guardrails import check_syllabus_boundary
            from core.generator import (
                generate_grounded_answer_stream,
                generate_marks_model_answer,
                validate_and_fix_citations,
            )

            t_gate = time.perf_counter()
            gate = check_syllabus_boundary(user_query, store)
            gate_sec = time.perf_counter() - t_gate

            # Always search PYQ bank (fast local SQLite) so exam questions appear even if missing from notes
            pyq_hits = pyq_db.search_pyqs_around_topic(
                query=user_query,
                matched_syllabus_topic=gate.matched_topic if gate.in_syllabus else "",
                limit=6,
            )
            in_course = gate.in_syllabus or pyq_hits["count"] > 0
            effective_topic = (
                gate.matched_topic
                if gate.in_syllabus
                else (pyq_hits["questions"][0]["topic"] if pyq_hits["questions"] else user_query)
            )

            # Render right panel FIRST so past exam questions appear immediately even if lazy OCR/RAG fails or notes lack coverage
            with col_right:
                st.caption("EXAM FREQUENCY & PAST QUESTIONS")

                if not in_course:
                    st.info("Past paper lookup skipped because the query is outside your syllabus.")
                elif pyq_hits["count"] == 0:
                    st.info(
                        f"No past questions recorded around **{effective_topic or user_query}**."
                    )
                else:
                    if not gate.in_syllabus:
                        st.caption("Matched directly from your uploaded Past Papers.")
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
                                try:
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
                                except Exception as e:
                                    if _is_handled_error(e):
                                        _handle_api_error(e)
                                    else:
                                        raise

            with col_left:
                if not in_course:
                    st.error(f"Out of Syllabus: {gate.reason}")
                    st.caption(f"Stage latency — Guardrail: {gate_sec:.2f}s")
                else:
                    match_source = "Syllabus match" if gate.in_syllabus else "Past Paper topic match"
                    st.caption(f"{match_source}: **{effective_topic}** • Mode: **Strict Note-Grounded RAG**")
                    t_ret = time.perf_counter()
                    chunks, best_sim = retrieve_with_lazy_ocr(user_query, top_k=3)
                    ret_sec = time.perf_counter() - t_ret

                    st.subheader("RAG Answer")
                    if not chunks or best_sim < SIMILARITY_THRESHOLD:
                        st.warning(
                            f"Insufficient detail in the uploaded notes to answer this completely (top similarity: {best_sim:.2f})."
                        )
                        if pyq_hits["count"] > 0:
                            st.info(
                                f"Found **{pyq_hits['count']} matching past exam question(s)** in the panel on the right — "
                                "click **Draft Answer** there to generate a full exam-ready model answer."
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
        except Exception as e:
            if _is_handled_error(e):
                _handle_api_error(e)
            else:
                raise
    else:
        with col_right:
            st.caption("EXAM FREQUENCY & PAST QUESTIONS")
            st.info("Ask a question to view past exam occurrences and draft marks-scaled model answers.")


# --- TAB 2: PAST PAPER ANALYTICS ---
with tab_pyq:
    st.caption("TOPIC FREQUENCY BREAKDOWN")
    freq_rows = pyq_db.get_topic_frequencies()
    pyq_snap_tab = _get_pyq_job_snapshot(workspace)

    if pyq_snap_tab["running"]:
        st.info(
            f"⏳ **Extracting PYQs in background ({pyq_snap_tab['files_done']}/{pyq_snap_tab['files_total']}):** "
            f"{pyq_snap_tab['message']} — this tab will refresh automatically when done."
        )

    if not freq_rows:
        if not pyq_snap_tab["running"]:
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
                            from core.generator import generate_marks_model_answer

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
                        except Exception as e:
                            if _is_handled_error(e):
                                _handle_api_error(e)
                            else:
                                raise