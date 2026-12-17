import os
import sys
import time
from dotenv import load_dotenv

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

load_dotenv()

from google.genai import types
from pydantic import BaseModel
from core.vector_store import HybridStudyStore
from core.guardrails import check_syllabus_boundary
from core.generator import CITATION_PATTERN, generate_grounded_answer
from core.llm_utils import generate_with_retry

EVAL_SET = [
    {
        "query": "State and prove Euler's formula for a connected planar graph",
        "expected_in_syllabus": True,
    },
    {
        "query": "What is the upper bound on the number of edges in a connected planar simple graph?",
        "expected_in_syllabus": True,
    },
    {
        "query": "State Dirac's theorem for Hamiltonian graphs",
        "expected_in_syllabus": True,
    },
    {
        "query": "Explain database normalization and 3NF in DBMS",
        "expected_in_syllabus": False,
    },
    {
        "query": "How does TCP congestion control work in computer networks?",
        "expected_in_syllabus": False,
    },
]

class FaithfulnessScore(BaseModel):
    score: int  # 1 to 5
    reason: str


def verify_citations_against_chunks(answer: str, chunks: list[dict]) -> tuple[bool, str]:
    """Checks both citation syntax AND that every cited (source, page) matches retrieved chunks."""
    matches = CITATION_PATTERN.findall(answer)
    if not matches:
        return False, "MISSING"

    valid_pairs = {
        (ch["metadata"]["source"].strip().lower(), int(ch["metadata"]["page"]))
        for ch in chunks
    }
    for src, pg in matches:
        if (src.strip().lower(), int(pg)) not in valid_pairs:
            return False, f"BAD_REF({src},p{pg})"

    return True, "PASS"


def judge_faithfulness(query: str, answer: str, chunks: list[dict]) -> int:
    context = "\n\n".join(c["text"] for c in chunks)
    prompt = f"""You are a strict RAG evaluator.
Rate how strictly grounded the Answer is in the Context (1 = hallucinated/outside info, 5 = 100% grounded in context).

Context:
{context[:6000]}

Question: {query}
Answer: {answer}
"""
    res = generate_with_retry(
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=0.0,
            response_mime_type="application/json",
            response_schema=FaithfulnessScore,
        ),
    )
    if not res or not res.text:
        return 0
    return FaithfulnessScore.model_validate_json(res.text).score


def run_benchmark():
    store = HybridStudyStore()
    rows = []

    gate_correct = 0
    in_syl_total = 0
    citation_pass = 0
    sim_scores = []
    faith_scores = []
    app_latencies = []

    print("Running StudyRAG Profiled Evaluation Benchmark...\n")

    for idx, item in enumerate(EVAL_SET, 1):
        q = item["query"]
        exp_in = item["expected_in_syllabus"]

        # Stage 1: Guardrail
        t0 = time.perf_counter()
        gate = check_syllabus_boundary(q, store)
        t_gate = time.perf_counter() - t0

        is_gate_ok = gate.in_syllabus == exp_in
        if is_gate_ok:
            gate_correct += 1

        sim_str = "-"
        cite_str = "-"
        faith_str = "-"
        t_ret = 0.0
        t_gen = 0.0
        answer = ""
        chunks = []

        if gate.in_syllabus and exp_in:
            in_syl_total += 1

            # Stage 2: Hybrid Retrieval
            t1 = time.perf_counter()
            chunks, best_sim = store.hybrid_search_notes(q, top_k=3)
            t_ret = time.perf_counter() - t1

            sim_scores.append(best_sim)
            sim_str = f"{best_sim:.2f}"

            if chunks and best_sim >= 0.28:
                # Stage 3: Grounded Generation (cold run, cache disabled)
                t2 = time.perf_counter()
                answer = generate_grounded_answer(q, chunks, use_cache=False)
                t_gen = time.perf_counter() - t2

                is_cite_ok, cite_status = verify_citations_against_chunks(answer, chunks)
                if is_cite_ok:
                    citation_pass += 1
                cite_str = cite_status
            else:
                cite_str = "NO_CTX"

        app_total = t_gate + t_ret + t_gen
        app_latencies.append(app_total)

        # Judge faithfulness outside app latency timer
        if answer and chunks:
            f_score = judge_faithfulness(q, answer, chunks)
            faith_scores.append(f_score)
            faith_str = f"{f_score}/5"

        stage_breakdown = f"{app_total:.2f}s (G:{t_gate:.1f}s R:{t_ret:.1f}s L:{t_gen:.1f}s)"
        rows.append(
            f"| Q{idx} | {q[:34]}... | {'PASS' if is_gate_ok else 'FAIL'} | {sim_str} | {cite_str} | {faith_str} | {stage_breakdown} |"
        )

    header = (
        "| ID | Query | Guardrail | Top Sim | Citation | Faithfulness | App Latency (Gate / Ret / LLM) |\n"
        "|----|-------|-----------|---------|----------|--------------|--------------------------------|"
    )
    table_md = header + "\n" + "\n".join(rows)

    gate_acc = (gate_correct / len(EVAL_SET)) * 100
    avg_sim = sum(sim_scores) / len(sim_scores) if sim_scores else 0.0
    cite_rate = (citation_pass / in_syl_total) * 100 if in_syl_total else 0.0
    avg_faith = sum(faith_scores) / len(faith_scores) if faith_scores else 0.0
    avg_lat = sum(app_latencies) / len(app_latencies) if app_latencies else 0.0

    summary_md = (
        f"\n### Aggregate Benchmark Scores\n"
        f"| Metric | Score |\n"
        f"|--------|-------|\n"
        f"| Syllabus Guardrail Accuracy | {gate_acc:.1f}% ({gate_correct}/{len(EVAL_SET)}) |\n"
        f"| Avg Top-1 Retrieval Similarity | {avg_sim:.3f} |\n"
        f"| Inline Citation Compliance | {cite_rate:.1f}% ({citation_pass}/{in_syl_total}) |\n"
        f"| Avg Groundedness / Faithfulness | {avg_faith:.2f} / 5.00 |\n"
        f"| Avg App Query Latency | {avg_lat:.2f}s |\n"
    )

    print(table_md)
    print(summary_md)

    with open("eval_results.md", "w", encoding="utf-8") as f:
        f.write("# StudyRAG Benchmark Results\n\n" + table_md + "\n" + summary_md)
    print("Saved report to eval_results.md")


if __name__ == "__main__":
    run_benchmark()