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
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1377.5195416666666 2001.0569999999998" width="1377.5195416666666" height="2001.0569999999998" style="--bg:#18181B;--fg:#F4F4F5;--line:#71717A;--muted:#A1A1AA;--surface:#27272A;--border:#3F3F46;background:var(--bg)">
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&amp;display=swap');
  text { font-family: 'Inter', system-ui, sans-serif; }
  svg {
    /* Derived from --bg and --fg (overridable via --line, --accent, etc.) */
    --_text:          var(--fg);
    --_text-sec:      var(--muted, color-mix(in srgb, var(--fg) 60%, var(--bg)));
    --_text-muted:    var(--muted, color-mix(in srgb, var(--fg) 40%, var(--bg)));
    --_text-faint:    color-mix(in srgb, var(--fg) 25%, var(--bg));
    --_line:          var(--line, color-mix(in srgb, var(--fg) 50%, var(--bg)));
    --_arrow:         var(--accent, color-mix(in srgb, var(--fg) 85%, var(--bg)));
    --_node-fill:     var(--surface, color-mix(in srgb, var(--fg) 3%, var(--bg)));
    --_node-stroke:   var(--border, color-mix(in srgb, var(--fg) 20%, var(--bg)));
    --_group-fill:    var(--bg);
    --_group-hdr:     color-mix(in srgb, var(--fg) 5%, var(--bg));
    --_inner-stroke:  color-mix(in srgb, var(--fg) 12%, var(--bg));
    --_key-badge:     color-mix(in srgb, var(--fg) 10%, var(--bg));
  }
</style>
<defs>
  <marker id="arrowhead" markerWidth="8" markerHeight="5" refX="7" refY="2.5" orient="auto">
    <polygon points="0 0, 8 2.5, 0 5" fill="var(--_arrow)" stroke="var(--_arrow)" stroke-width="0.75" stroke-linejoin="round" />
  </marker>
  <marker id="arrowhead-start" markerWidth="8" markerHeight="5" refX="1" refY="2.5" orient="auto-start-reverse">
    <polygon points="8 0, 0 2.5, 8 5" fill="var(--_arrow)" stroke="var(--_arrow)" stroke-width="0.75" stroke-linejoin="round" />
  </marker>
</defs>
<g class="subgraph" data-id="Upload" data-label="1. Ingestion Pipeline (Per-User Isolated Workspace)">
  <rect x="134.89841666666663" y="58" width="1157.9904999999999" height="657.5590000000001" rx="0" ry="0" fill="var(--_group-fill)" stroke="var(--_node-stroke)" stroke-width="1" />
  <rect x="134.89841666666663" y="58" width="1157.9904999999999" height="28" rx="0" ry="0" fill="var(--_group-hdr)" stroke="var(--_node-stroke)" stroke-width="1" />
  <text x="146.89841666666663" y="72" font-size="12" font-weight="600" fill="var(--_text-sec)" dy="4.199999999999999">1. Ingestion Pipeline (Per-User Isolated Workspace)</text>
</g>
<g class="subgraph" data-id="Query" data-label="2. Online Query Pipeline (Study &amp; Query Tab)">
  <rect x="90.26779166666662" y="775.5590000000001" width="1247.25175" height="1159.4979999999998" rx="0" ry="0" fill="var(--_group-fill)" stroke="var(--_node-stroke)" stroke-width="1" />
  <rect x="90.26779166666662" y="775.5590000000001" width="1247.25175" height="28" rx="0" ry="0" fill="var(--_group-hdr)" stroke="var(--_node-stroke)" stroke-width="1" />
  <text x="102.26779166666662" y="789.5590000000001" font-size="12" font-weight="600" fill="var(--_text-sec)" dy="4.199999999999999">2. Online Query Pipeline (Study &amp; Query Tab)</text>
</g>
<polyline class="edge" data-from="SQL" data-to="PQ" data-style="solid" data-arrow-start="false" data-arrow-end="true" points="459.30691666666655,701.6715000000002 459.30691666666655,763.5590000000001 549.9844583333332,763.5590000000001 549.9844583333332,904.4590000000001" fill="none" stroke="var(--_line)" stroke-width="1" marker-end="url(#arrowhead)" />
<polyline class="edge" data-from="CDB" data-to="R1" data-style="solid" data-arrow-start="false" data-arrow-end="true" points="1166.3679166666664,684.7715000000001 1166.3679166666664,757.5590000000001 883.9117499999998,757.5590000000001 883.9117499999999,1295.9540000000002" fill="none" stroke="var(--_line)" stroke-width="1" marker-end="url(#arrowhead)" />
<polyline class="edge" data-from="SQL" data-to="L1" data-style="solid" data-arrow-start="false" data-arrow-end="true" points="459.30691666666655,701.6715000000002 459.30691666666655,763.5590000000001 699.5915416666664,763.5590000000001 699.5915416666664,1661.6570000000002" fill="none" stroke="var(--_line)" stroke-width="1" marker-end="url(#arrowhead)" />
<polyline class="edge" data-from="L1" data-to="CDB" data-style="solid" data-arrow-start="false" data-arrow-end="true" points="691.5915416666664,1715.457 691.5915416666664,1953.0569999999998 40.039999999999964,1953.0569999999998 40.039999999999964,40 1275.8889166666665,40 1275.8889166666663,578.859 1211.4971666666663,578.859 1211.4971666666663,616.9715000000001" fill="none" stroke="var(--_line)" stroke-width="1" marker-end="url(#arrowhead)" />
<polyline class="edge" data-from="U1" data-to="S1" data-style="solid" data-arrow-start="false" data-arrow-end="true" points="1019.8525416666664,363.259 1019.8525416666665,416.89233333333334" fill="none" stroke="var(--_line)" stroke-width="1" marker-end="url(#arrowhead)" />
<polyline class="edge" data-from="S1" data-to="S2" data-style="solid" data-arrow-start="false" data-arrow-end="true" points="1019.8525416666665,453.7923333333333 1019.8525416666665,485.53816666666665 1166.3679166666664,485.53816666666665 1166.3679166666664,517.284" fill="none" stroke="var(--_line)" stroke-width="1" marker-end="url(#arrowhead)" />
<polyline class="edge" data-from="S2" data-to="CDB" data-style="solid" data-arrow-start="false" data-arrow-end="true" points="1166.3679166666664,554.184 1166.3679166666664,594.02775 1166.3679166666664,594.02775 1166.3679166666664,616.9715000000001" fill="none" stroke="var(--_line)" stroke-width="1" marker-end="url(#arrowhead)" />
<polyline class="edge" data-from="S1" data-to="S3" data-style="solid" data-arrow-start="false" data-arrow-end="true" points="1019.8525416666665,453.7923333333333 1019.8525416666665,485.53816666666665 917.4664166666664,485.53816666666665 917.4664166666664,517.284" fill="none" stroke="var(--_line)" stroke-width="1" marker-end="url(#arrowhead)" />
<polyline class="edge" data-from="S3" data-to="SQL" data-style="solid" data-arrow-start="false" data-arrow-end="true" points="917.4664166666664,554.184 917.4664166666664,594.02775 459.30691666666655,594.02775 459.30691666666655,616.9715000000001" fill="none" stroke="var(--_line)" stroke-width="1" marker-end="url(#arrowhead)" />
<polyline class="edge" data-from="U2" data-to="N1" data-style="solid" data-arrow-start="false" data-arrow-end="true" points="541.8712916666666,138.9 541.8712916666666,186.9" fill="none" stroke="var(--_line)" stroke-width="1" marker-end="url(#arrowhead)" />
<polyline class="edge" data-from="N1" data-to="N2" data-style="solid" data-arrow-start="false" data-arrow-end="true" data-label="Yes (Digital)" points="571.2644583333333,333.8658333333333 571.2644583333333,375.259 668.5649166666665,375.259 668.5649166666665,517.284" fill="none" stroke="var(--_line)" stroke-width="1" marker-end="url(#arrowhead)" />
<polyline class="edge" data-from="N2" data-to="CDB" data-style="solid" data-arrow-start="false" data-arrow-end="true" points="668.5649166666665,571.084 668.5649166666665,594.02775 1166.3679166666664,594.02775 1166.3679166666664,616.9715000000001" fill="none" stroke="var(--_line)" stroke-width="1" marker-end="url(#arrowhead)" />
<polyline class="edge" data-from="N1" data-to="N3" data-style="solid" data-arrow-start="false" data-arrow-end="true" data-label="No (Scanned)" points="512.478125,333.8658333333334 512.478125,375.259 459.30691666666667,375.259 459.30691666666655,517.284" fill="none" stroke="var(--_line)" stroke-width="1" marker-end="url(#arrowhead)" />
<polyline class="edge" data-from="N3" data-to="SQL" data-style="solid" data-arrow-start="false" data-arrow-end="true" points="459.30691666666655,571.084 459.30691666666655,594.02775 459.30691666666655,594.02775 459.30691666666655,616.9715000000001" fill="none" stroke="var(--_line)" stroke-width="1" marker-end="url(#arrowhead)" />
<polyline class="edge" data-from="U3" data-to="P1" data-style="solid" data-arrow-start="false" data-arrow-end="true" points="255.9769166666666,138.9 255.9769166666666,248.17950000000002" fill="none" stroke="var(--_line)" stroke-width="1" marker-end="url(#arrowhead)" />
<polyline class="edge" data-from="P1" data-to="P2" data-style="solid" data-arrow-start="false" data-arrow-end="true" points="255.9769166666666,301.97950000000003 255.9769166666667,416.89233333333334" fill="none" stroke="var(--_line)" stroke-width="1" marker-end="url(#arrowhead)" />
<polyline class="edge" data-from="P2" data-to="P3" data-style="solid" data-arrow-start="false" data-arrow-end="true" points="255.9769166666667,470.69233333333335 255.9769166666666,517.284" fill="none" stroke="var(--_line)" stroke-width="1" marker-end="url(#arrowhead)" />
<polyline class="edge" data-from="P3" data-to="SQL" data-style="solid" data-arrow-start="false" data-arrow-end="true" points="255.97691666666663,571.084 255.97691666666663,594.02775 459.30691666666655,594.02775 459.30691666666655,616.9715000000001" fill="none" stroke="var(--_line)" stroke-width="1" marker-end="url(#arrowhead)" />
<polyline class="edge" data-from="Q" data-to="G1" data-style="solid" data-arrow-start="false" data-arrow-end="true" points="260.08095833333334,856.4590000000001 260.08095833333334,880.4590000000001 239.1337916666666,880.4590000000001 239.1337916666666,904.4590000000001" fill="none" stroke="var(--_line)" stroke-width="1" marker-end="url(#arrowhead)" />
<polyline class="edge" data-from="Q" data-to="PQ" data-style="solid" data-arrow-start="false" data-arrow-end="true" points="260.08095833333334,856.4590000000001 260.08095833333334,880.4590000000001 474.99212499999993,880.4590000000001 474.99212499999993,904.4590000000001" fill="none" stroke="var(--_line)" stroke-width="1" marker-end="url(#arrowhead)" />
<polyline class="edge" data-from="PQ" data-to="RP" data-style="solid" data-arrow-start="false" data-arrow-end="true" points="512.4882916666666,958.2590000000001 512.4882916666666,1006.2590000000001" fill="none" stroke="var(--_line)" stroke-width="1" marker-end="url(#arrowhead)" />
<polyline class="edge" data-from="G1" data-to="G2" data-style="solid" data-arrow-start="false" data-arrow-end="true" points="239.1337916666666,958.2590000000001 239.1337916666666,1006.2590000000001" fill="none" stroke="var(--_line)" stroke-width="1" marker-end="url(#arrowhead)" />
<polyline class="edge" data-from="G2" data-to="OOS" data-style="solid" data-arrow-start="false" data-arrow-end="true" data-label="No" points="210.2346249999999,1150.7548333333334 210.23462500000002,1295.9540000000002" fill="none" stroke="var(--_line)" stroke-width="1" marker-end="url(#arrowhead)" />
<polyline class="edge" data-from="G2" data-to="R1" data-style="solid" data-arrow-start="false" data-arrow-end="true" data-label="Yes" points="268.03295833333334,1150.7548333333334 268.0329583333332,1259.9540000000002 798.0514166666666,1259.9540000000002 798.0514166666666,1295.9540000000002" fill="none" stroke="var(--_line)" stroke-width="1" marker-end="url(#arrowhead)" />
<polyline class="edge" data-from="R1" data-to="R2" data-style="solid" data-arrow-start="false" data-arrow-end="true" points="883.9117499999999,1332.8540000000003 883.9117499999999,1344.8540000000003 950.1260416666665,1344.8540000000003 950.1260416666665,1380.8540000000003" fill="none" stroke="var(--_line)" stroke-width="1" marker-end="url(#arrowhead)" />
<polyline class="edge" data-from="R2" data-to="L1" data-style="solid" data-arrow-start="false" data-arrow-end="true" data-label="No &amp; Pending Scans &gt; 0" points="909.0002916666665,1504.2312500000003 909.0002916666665,1557.3570000000002 802.837125,1557.3570000000002 802.837125,1625.6570000000002 748.2062916666665,1625.6570000000002 748.2062916666665,1661.6570000000002" fill="none" stroke="var(--_line)" stroke-width="1" marker-end="url(#arrowhead)" />
<polyline class="edge" data-from="L1" data-to="R1" data-style="solid" data-arrow-start="false" data-arrow-end="true" points="691.5915416666664,1661.6570000000002 691.5915416666664,1625.6570000000002 711.7143333333332,1625.6570000000002 711.7143333333332,1344.8540000000003 798.0514166666666,1344.8540000000003 798.0514166666666,1332.8540000000003" fill="none" stroke="var(--_line)" stroke-width="1" marker-end="url(#arrowhead)" />
<polyline class="edge" data-from="R2" data-to="NI" data-style="solid" data-arrow-start="false" data-arrow-end="true" data-label="Still &lt; 0.28" points="950.1260416666665,1545.3570000000002 950.1260416666665,1661.6570000000002" fill="none" stroke="var(--_line)" stroke-width="1" marker-end="url(#arrowhead)" />
<polyline class="edge" data-from="R2" data-to="GEN" data-style="solid" data-arrow-start="false" data-arrow-end="true" data-label="Yes" points="991.2517916666666,1504.2312500000003 991.2517916666666,1557.3570000000002 1202.7325416666665,1557.3570000000002 1202.7325416666665,1661.6570000000002" fill="none" stroke="var(--_line)" stroke-width="1" marker-end="url(#arrowhead)" />
<polyline class="edge" data-from="GEN" data-to="VER" data-style="solid" data-arrow-start="false" data-arrow-end="true" points="1202.7325416666665,1715.457 1202.7325416666665,1763.457" fill="none" stroke="var(--_line)" stroke-width="1" marker-end="url(#arrowhead)" />
<polyline class="edge" data-from="VER" data-to="ANS" data-style="solid" data-arrow-start="false" data-arrow-end="true" points="1202.7325416666665,1817.257 1202.7325416666665,1865.257" fill="none" stroke="var(--_line)" stroke-width="1" marker-end="url(#arrowhead)" />
<g class="edge-label" data-from="N1" data-to="N2" data-label="Yes (Digital)">
  <rect x="632.0649166666665" y="423.009" width="72.89200000000002" height="30.3" rx="2" ry="2" fill="var(--bg)" stroke="var(--_inner-stroke)" stroke-width="1" />
  <text x="668.5109166666665" y="438.159" text-anchor="middle" font-size="11" font-weight="400" fill="var(--_text-sec)" dy="3.8499999999999996">Yes (Digital)</text>
</g>
<g class="edge-label" data-from="N1" data-to="N3" data-label="No (Scanned)">
  <rect x="418.3069166666666" y="423.009" width="81.208" height="30.3" rx="2" ry="2" fill="var(--bg)" stroke="var(--_inner-stroke)" stroke-width="1" />
  <text x="458.9109166666666" y="438.159" text-anchor="middle" font-size="11" font-weight="400" fill="var(--_text-sec)" dy="3.8499999999999996">No (Scanned)</text>
</g>
<g class="edge-label" data-from="G2" data-to="OOS" data-label="No">
  <rect x="194.7346249999999" y="1222.654" width="30.718000000000004" height="30.3" rx="2" ry="2" fill="var(--bg)" stroke="var(--_inner-stroke)" stroke-width="1" />
  <text x="210.09362499999992" y="1237.804" text-anchor="middle" font-size="11" font-weight="400" fill="var(--_text-sec)" dy="3.8499999999999996">No</text>
</g>
<g class="edge-label" data-from="G2" data-to="R1" data-label="Yes">
  <rect x="249.53295833333317" y="1222.654" width="36.658" height="30.3" rx="2" ry="2" fill="var(--bg)" stroke="var(--_inner-stroke)" stroke-width="1" />
  <text x="267.8619583333332" y="1237.804" text-anchor="middle" font-size="11" font-weight="400" fill="var(--_text-sec)" dy="3.8499999999999996">Yes</text>
</g>
<g class="edge-label" data-from="R2" data-to="L1" data-label="No &amp; Pending Scans &gt; 0">
  <rect x="738.837125" y="1588.357" width="127.54" height="30.3" rx="2" ry="2" fill="var(--bg)" stroke="var(--_inner-stroke)" stroke-width="1" />
  <text x="802.607125" y="1603.507" text-anchor="middle" font-size="11" font-weight="400" fill="var(--_text-sec)" dy="3.8499999999999996">No &amp; Pending Scans &gt; 0</text>
</g>
<g class="edge-label" data-from="R2" data-to="NI" data-label="Still &lt; 0.28">
  <rect x="918.1260416666665" y="1588.357" width="63.982" height="30.3" rx="2" ry="2" fill="var(--bg)" stroke="var(--_inner-stroke)" stroke-width="1" />
  <text x="950.1170416666665" y="1603.507" text-anchor="middle" font-size="11" font-weight="400" fill="var(--_text-sec)" dy="3.8499999999999996">Still &lt; 0.28</text>
</g>
<g class="edge-label" data-from="R2" data-to="GEN" data-label="Yes">
  <rect x="1184.2325416666665" y="1588.357" width="36.658" height="30.3" rx="2" ry="2" fill="var(--bg)" stroke="var(--_inner-stroke)" stroke-width="1" />
  <text x="1202.5615416666665" y="1603.507" text-anchor="middle" font-size="11" font-weight="400" fill="var(--_text-sec)" dy="3.8499999999999996">Yes</text>
</g>
<g class="node" data-id="U1" data-label="Syllabus PDF / Image" data-shape="rectangle">
  <rect x="937.3745416666665" y="326.35900000000004" width="164.95600000000002" height="36.900000000000006" rx="0" ry="0" fill="var(--_node-fill)" stroke="var(--_node-stroke)" stroke-width="0.75" />
  <text x="1019.8525416666664" y="344.809" text-anchor="middle" font-size="13" font-weight="500" fill="var(--_text)" dy="4.55">Syllabus PDF / Image</text>
</g>
<g class="node" data-id="S1" data-label="PyMuPDF Text or Vision OCR" data-shape="rectangle">
  <rect x="911.8100416666665" y="416.89233333333334" width="216.08499999999998" height="36.900000000000006" rx="0" ry="0" fill="var(--_node-fill)" stroke="var(--_node-stroke)" stroke-width="0.75" />
  <text x="1019.8525416666665" y="435.34233333333333" text-anchor="middle" font-size="13" font-weight="500" fill="var(--_text)" dy="4.55">PyMuPDF Text or Vision OCR</text>
</g>
<g class="node" data-id="S2" data-label="Structure-Aware Chunking" data-shape="rectangle">
  <rect x="1066.8469166666664" y="517.284" width="199.04199999999994" height="36.900000000000006" rx="0" ry="0" fill="var(--_node-fill)" stroke="var(--_node-stroke)" stroke-width="0.75" />
  <text x="1166.3679166666664" y="535.734" text-anchor="middle" font-size="13" font-weight="500" fill="var(--_text)" dy="4.55">Structure-Aware Chunking</text>
</g>
<g class="node" data-id="CDB" data-label="ChromaDB
(Cosine HNSW Vectors)" data-shape="cylinder">
  <rect x="1076.1094166666664" y="623.9715000000001" width="180.51699999999997" height="53.80000000000001" fill="var(--_node-fill)" stroke="none" />
  <line x1="1076.1094166666664" y1="623.9715000000001" x2="1076.1094166666664" y2="677.7715000000001" stroke="var(--_node-stroke)" stroke-width="0.75" />
  <line x1="1256.6264166666665" y1="623.9715000000001" x2="1256.6264166666665" y2="677.7715000000001" stroke="var(--_node-stroke)" stroke-width="0.75" />
  <ellipse cx="1166.3679166666664" cy="677.7715000000001" rx="90.25849999999998" ry="7" fill="var(--_node-fill)" stroke="var(--_node-stroke)" stroke-width="0.75" />
  <ellipse cx="1166.3679166666664" cy="623.9715000000001" rx="90.25849999999998" ry="7" fill="var(--_node-fill)" stroke="var(--_node-stroke)" stroke-width="0.75" />
  <text x="1166.3679166666664" y="650.8715000000001" text-anchor="middle" font-size="13" font-weight="500" fill="var(--_text)"><tspan x="1166.3679166666664" dy="-3.9000000000000012">ChromaDB</tspan><tspan x="1166.3679166666664" dy="16.900000000000002">(Cosine HNSW Vectors)</tspan></text>
</g>
<g class="node" data-id="S3" data-label="Structured JSON Topic Extraction" data-shape="rectangle">
  <rect x="796.0859166666664" y="517.284" width="242.76099999999994" height="36.900000000000006" rx="0" ry="0" fill="var(--_node-fill)" stroke="var(--_node-stroke)" stroke-width="0.75" />
  <text x="917.4664166666664" y="535.734" text-anchor="middle" font-size="13" font-weight="500" fill="var(--_text)" dy="4.55">Structured JSON Topic Extraction</text>
</g>
<g class="node" data-id="SQL" data-label="SQLite
(syllabus_topics, pyq_bank,
pending_ocr_pages)" data-shape="cylinder">
  <rect x="356.08091666666655" y="623.9715000000001" width="206.452" height="70.7" fill="var(--_node-fill)" stroke="none" />
  <line x1="356.08091666666655" y1="623.9715000000001" x2="356.08091666666655" y2="694.6715000000002" stroke="var(--_node-stroke)" stroke-width="0.75" />
  <line x1="562.5329166666666" y1="623.9715000000001" x2="562.5329166666666" y2="694.6715000000002" stroke="var(--_node-stroke)" stroke-width="0.75" />
  <ellipse cx="459.30691666666655" cy="694.6715000000002" rx="103.226" ry="7" fill="var(--_node-fill)" stroke="var(--_node-stroke)" stroke-width="0.75" />
  <ellipse cx="459.30691666666655" cy="623.9715000000001" rx="103.226" ry="7" fill="var(--_node-fill)" stroke="var(--_node-stroke)" stroke-width="0.75" />
  <text x="459.30691666666655" y="659.3215000000001" text-anchor="middle" font-size="13" font-weight="500" fill="var(--_text)"><tspan x="459.30691666666655" dy="-12.350000000000001">SQLite</tspan><tspan x="459.30691666666655" dy="16.900000000000002">(syllabus_topics, pyq_bank,</tspan><tspan x="459.30691666666655" dy="16.900000000000002">pending_ocr_pages)</tspan></text>
</g>
<g class="node" data-id="U2" data-label="Notes PDF / Scans" data-shape="rectangle">
  <rect x="466.0622916666666" y="102" width="151.618" height="36.900000000000006" rx="0" ry="0" fill="var(--_node-fill)" stroke="var(--_node-stroke)" stroke-width="0.75" />
  <text x="541.8712916666666" y="120.45" text-anchor="middle" font-size="13" font-weight="500" fill="var(--_text)" dy="4.55">Notes PDF / Scans</text>
</g>
<g class="node" data-id="N1" data-label="Embedded text
&gt;= 60 chars/page?" data-shape="diamond">
  <polygon points="541.8712916666666,186.89999999999998 630.0507916666666,275.0795 541.8712916666666,363.259 453.6917916666666,275.0795" fill="var(--_node-fill)" stroke="var(--_node-stroke)" stroke-width="0.75" />
  <text x="541.8712916666666" y="275.0795" text-anchor="middle" font-size="13" font-weight="500" fill="var(--_text)"><tspan x="541.8712916666666" dy="-3.9000000000000012">Embedded text</tspan><tspan x="541.8712916666666" dy="16.900000000000002">&gt;= 60 chars/page?</tspan></text>
</g>
<g class="node" data-id="N2" data-label="Structure-Aware Chunking
+ Embeddings" data-shape="rectangle">
  <rect x="569.0439166666665" y="517.284" width="199.04199999999994" height="53.800000000000004" rx="0" ry="0" fill="var(--_node-fill)" stroke="var(--_node-stroke)" stroke-width="0.75" />
  <text x="668.5649166666665" y="544.184" text-anchor="middle" font-size="13" font-weight="500" fill="var(--_text)"><tspan x="668.5649166666665" dy="-3.9000000000000012">Structure-Aware Chunking</tspan><tspan x="668.5649166666665" dy="16.900000000000002">+ Embeddings</tspan></text>
</g>
<g class="node" data-id="N3" data-label="Instant Queue (&lt;0.5s)
pending_ocr_pages" data-shape="rectangle">
  <rect x="377.5699166666666" y="517.284" width="163.474" height="53.800000000000004" rx="0" ry="0" fill="var(--_node-fill)" stroke="var(--_node-stroke)" stroke-width="0.75" />
  <text x="459.30691666666655" y="544.184" text-anchor="middle" font-size="13" font-weight="500" fill="var(--_text)"><tspan x="459.30691666666655" dy="-3.9000000000000012">Instant Queue (&lt;0.5s)</tspan><tspan x="459.30691666666655" dy="16.900000000000002">pending_ocr_pages</tspan></text>
</g>
<g class="node" data-id="U3" data-label="PYQ Booklet PDF / Image" data-shape="rectangle">
  <rect x="162.75441666666663" y="102" width="186.44499999999996" height="36.900000000000006" rx="0" ry="0" fill="var(--_node-fill)" stroke="var(--_node-stroke)" stroke-width="0.75" />
  <text x="255.97691666666663" y="120.45" text-anchor="middle" font-size="13" font-weight="500" fill="var(--_text)" dy="4.55">PYQ Booklet PDF / Image</text>
</g>
<g class="node" data-id="P1" data-label="Instant Enqueue (&lt;0.1s)
Background Worker Thread" data-shape="rectangle">
  <rect x="150.89841666666663" y="248.17950000000002" width="210.15699999999998" height="53.800000000000004" rx="0" ry="0" fill="var(--_node-fill)" stroke="var(--_node-stroke)" stroke-width="0.75" />
  <text x="255.97691666666663" y="275.0795" text-anchor="middle" font-size="13" font-weight="500" fill="var(--_text)"><tspan x="255.97691666666663" dy="-3.9000000000000012">Instant Enqueue (&lt;0.1s)</tspan><tspan x="255.97691666666663" dy="16.900000000000002">Background Worker Thread</tspan></text>
</g>
<g class="node" data-id="P2" data-label="Stage 1: 4x4 Contact-Sheet
Thumbnail Triage (1 call)" data-shape="rectangle">
  <rect x="159.4199166666667" y="416.89233333333334" width="193.11399999999998" height="53.800000000000004" rx="0" ry="0" fill="var(--_node-fill)" stroke="var(--_node-stroke)" stroke-width="0.75" />
  <text x="255.97691666666668" y="443.7923333333333" text-anchor="middle" font-size="13" font-weight="500" fill="var(--_text)"><tspan x="255.97691666666668" dy="-3.9000000000000012">Stage 1: 4x4 Contact-Sheet</tspan><tspan x="255.97691666666668" dy="16.900000000000002">Thumbnail Triage (1 call)</tspan></text>
</g>
<g class="node" data-id="P3" data-label="Stage 2: Sub-PDF Slicing
(12 pages/call -&gt; JSON)" data-shape="rectangle">
  <rect x="162.38391666666664" y="517.284" width="187.18599999999998" height="53.800000000000004" rx="0" ry="0" fill="var(--_node-fill)" stroke="var(--_node-stroke)" stroke-width="0.75" />
  <text x="255.97691666666663" y="544.184" text-anchor="middle" font-size="13" font-weight="500" fill="var(--_text)"><tspan x="255.97691666666663" dy="-3.9000000000000012">Stage 2: Sub-PDF Slicing</tspan><tspan x="255.97691666666663" dy="16.900000000000002">(12 pages/call -&gt; JSON)</tspan></text>
</g>
<g class="node" data-id="Q" data-label="Student Query" data-shape="rectangle">
  <rect x="197.23945833333332" y="819.5590000000001" width="125.68299999999999" height="36.900000000000006" rx="0" ry="0" fill="var(--_node-fill)" stroke="var(--_node-stroke)" stroke-width="0.75" />
  <text x="260.08095833333334" y="838.0090000000001" text-anchor="middle" font-size="13" font-weight="500" fill="var(--_text)" dy="4.55">Student Query</text>
</g>
<g class="node" data-id="G1" data-label="3-Tier Syllabus Guardrail
(Fast-path &gt;=0.56 / &lt;0.34 / LLM Judge)" data-shape="rectangle">
  <rect x="106.26779166666662" y="904.4590000000001" width="265.73199999999997" height="53.800000000000004" rx="0" ry="0" fill="var(--_node-fill)" stroke="var(--_node-stroke)" stroke-width="0.75" />
  <text x="239.1337916666666" y="931.359" text-anchor="middle" font-size="13" font-weight="500" fill="var(--_text)"><tspan x="239.1337916666666" dy="-3.9000000000000012">3-Tier Syllabus Guardrail</tspan><tspan x="239.1337916666666" dy="16.900000000000002">(Fast-path &gt;=0.56 / &lt;0.34 / LLM Judge)</tspan></text>
</g>
<g class="node" data-id="PQ" data-label="Instant SQLite PYQ Search
(Query-First Keyword Ranking)" data-shape="rectangle">
  <rect x="399.9997916666666" y="904.4590000000001" width="224.97699999999995" height="53.800000000000004" rx="0" ry="0" fill="var(--_node-fill)" stroke="var(--_node-stroke)" stroke-width="0.75" />
  <text x="512.4882916666666" y="931.359" text-anchor="middle" font-size="13" font-weight="500" fill="var(--_text)"><tspan x="512.4882916666666" dy="-3.9000000000000012">Instant SQLite PYQ Search</tspan><tspan x="512.4882916666666" dy="16.900000000000002">(Query-First Keyword Ranking)</tspan></text>
</g>
<g class="node" data-id="RP" data-label="Right Panel: Exam Frequency,
Past Questions &amp; Draft Answer" data-shape="rectangle">
  <rect x="403.33429166666656" y="1006.2590000000001" width="218.30799999999996" height="53.800000000000004" rx="0" ry="0" fill="var(--_node-fill)" stroke="var(--_node-stroke)" stroke-width="0.75" />
  <text x="512.4882916666666" y="1033.159" text-anchor="middle" font-size="13" font-weight="500" fill="var(--_text)"><tspan x="512.4882916666666" dy="-3.9000000000000012">Right Panel: Exam Frequency,</tspan><tspan x="512.4882916666666" dy="16.900000000000002">Past Questions &amp; Draft Answer</tspan></text>
</g>
<g class="node" data-id="G2" data-label="In Syllabus OR
Matched in PYQs?" data-shape="diamond">
  <polygon points="239.1337916666666,1006.2590000000002 325.83129166666663,1092.9565000000002 239.1337916666666,1179.6540000000002 152.43629166666662,1092.9565000000002" fill="var(--_node-fill)" stroke="var(--_node-stroke)" stroke-width="0.75" />
  <text x="239.1337916666666" y="1092.9565000000002" text-anchor="middle" font-size="13" font-weight="500" fill="var(--_text)"><tspan x="239.1337916666666" dy="-3.9000000000000012">In Syllabus OR</tspan><tspan x="239.1337916666666" dy="16.900000000000002">Matched in PYQs?</tspan></text>
</g>
<g class="node" data-id="OOS" data-label="Block: Out of Syllabus" data-shape="rectangle">
  <rect x="126.64512499999998" y="1295.9540000000002" width="167.179" height="36.900000000000006" rx="0" ry="0" fill="var(--_node-fill)" stroke="var(--_node-stroke)" stroke-width="0.75" />
  <text x="210.234625" y="1314.4040000000002" text-anchor="middle" font-size="13" font-weight="500" fill="var(--_text)" dy="4.55">Block: Out of Syllabus</text>
</g>
<g class="node" data-id="R1" data-label="Hybrid Search: Dense + BM25 + RRF" data-shape="rectangle">
  <rect x="712.1910833333332" y="1295.9540000000002" width="257.581" height="36.900000000000006" rx="0" ry="0" fill="var(--_node-fill)" stroke="var(--_node-stroke)" stroke-width="0.75" />
  <text x="840.9815833333332" y="1314.4040000000002" text-anchor="middle" font-size="13" font-weight="500" fill="var(--_text)" dy="4.55">Hybrid Search: Dense + BM25 + RRF</text>
</g>
<g class="node" data-id="R2" data-label="Top Sim &gt;= 0.28?" data-shape="diamond">
  <polygon points="950.1260416666665,1380.8540000000003 1032.3775416666665,1463.1055000000003 950.1260416666665,1545.3570000000004 867.8745416666666,1463.1055000000003" fill="var(--_node-fill)" stroke="var(--_node-stroke)" stroke-width="0.75" />
  <text x="950.1260416666665" y="1463.1055000000003" text-anchor="middle" font-size="13" font-weight="500" fill="var(--_text)" dy="4.55">Top Sim &gt;= 0.28?</text>
</g>
<g class="node" data-id="L1" data-label="1-Call Note Contact-Sheet Triage
+ 1-Call Batched Vision OCR" data-shape="rectangle">
  <rect x="578.3620416666665" y="1661.6570000000002" width="226.45899999999997" height="53.800000000000004" rx="0" ry="0" fill="var(--_node-fill)" stroke="var(--_node-stroke)" stroke-width="0.75" />
  <text x="691.5915416666666" y="1688.5570000000002" text-anchor="middle" font-size="13" font-weight="500" fill="var(--_text)"><tspan x="691.5915416666666" dy="-3.9000000000000012">1-Call Note Contact-Sheet Triage</tspan><tspan x="691.5915416666666" dy="16.900000000000002">+ 1-Call Batched Vision OCR</tspan></text>
</g>
<g class="node" data-id="NI" data-label="Refuse: Insufficient Detail in Notes
(Point to Right Panel PYQs)" data-shape="rectangle">
  <rect x="832.8210416666666" y="1661.6570000000002" width="234.60999999999993" height="53.800000000000004" rx="0" ry="0" fill="var(--_node-fill)" stroke="var(--_node-stroke)" stroke-width="0.75" />
  <text x="950.1260416666665" y="1688.5570000000002" text-anchor="middle" font-size="13" font-weight="500" fill="var(--_text)"><tspan x="950.1260416666665" dy="-3.9000000000000012">Refuse: Insufficient Detail in Notes</tspan><tspan x="950.1260416666665" dy="16.900000000000002">(Point to Right Panel PYQs)</tspan></text>
</g>
<g class="node" data-id="GEN" data-label="Stream Gemini 2.5 Flash
(temp=0.0, thinking_budget=0)" data-shape="rectangle">
  <rect x="1095.4310416666665" y="1661.6570000000002" width="214.60299999999998" height="53.800000000000004" rx="0" ry="0" fill="var(--_node-fill)" stroke="var(--_node-stroke)" stroke-width="0.75" />
  <text x="1202.7325416666665" y="1688.5570000000002" text-anchor="middle" font-size="13" font-weight="500" fill="var(--_text)"><tspan x="1202.7325416666665" dy="-3.9000000000000012">Stream Gemini 2.5 Flash</tspan><tspan x="1202.7325416666665" dy="16.900000000000002">(temp=0.0, thinking_budget=0)</tspan></text>
</g>
<g class="node" data-id="VER" data-label="Post-Stream Citation Validator
(Regex Normalize + Chunk Verify)" data-shape="rectangle">
  <rect x="1083.9455416666665" y="1763.457" width="237.57399999999996" height="53.800000000000004" rx="0" ry="0" fill="var(--_node-fill)" stroke="var(--_node-stroke)" stroke-width="0.75" />
  <text x="1202.7325416666665" y="1790.3570000000002" text-anchor="middle" font-size="13" font-weight="500" fill="var(--_text)"><tspan x="1202.7325416666665" dy="-3.9000000000000012">Post-Stream Citation Validator</tspan><tspan x="1202.7325416666665" dy="16.900000000000002">(Regex Normalize + Chunk Verify)</tspan></text>
</g>
<g class="node" data-id="ANS" data-label="Verified Grounded Answer
+ Source Excerpts" data-shape="rectangle">
  <rect x="1103.9525416666663" y="1865.257" width="197.55999999999997" height="53.800000000000004" rx="0" ry="0" fill="var(--_node-fill)" stroke="var(--_node-stroke)" stroke-width="0.75" />
  <text x="1202.7325416666663" y="1892.1570000000002" text-anchor="middle" font-size="13" font-weight="500" fill="var(--_text)"><tspan x="1202.7325416666663" dy="-3.9000000000000012">Verified Grounded Answer</tspan><tspan x="1202.7325416666663" dy="16.900000000000002">+ Source Excerpts</tspan></text>
</g>
</svg>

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
