# Production Hybrid RAG Pipeline with Source Citations

End-to-end Retrieval-Augmented Generation (RAG) system built for the **SkillCraft Technology — AI Engineering Internship (Task 01)**. Runs completely self-contained in Google Colab using open-weight models—**zero API keys or Hugging Face tokens required**.

## Overview

This pipeline ingests a technical PDF (default: *Attention Is All You Need*, `arXiv:1706.03762`, or any custom uploaded PDF), retrieves evidence using both lexical and semantic search fused with Reciprocal Rank Fusion (RRF), reranks candidates with a cross-encoder, generates grounded answers with inline `[Page X, Section: Y]` citations, and audits citation accuracy automatically.

## Key Features

- **Structure-Aware PDF Ingestion (`PyMuPDF`):** Detects section headings via font-size and boldness heuristics, joins broken hyphenated words across lines, and builds sentence-aware overlapping chunks (`180` words, `40`-word overlap) tagged with exact `page_num` and `section` metadata.
- **Hybrid Retrieval (Lexical + Dense):**
  - **Lexical:** `BM25Okapi` (`rank-bm25`) with technical-token-preserving tokenization (retains decimals like `28.4` and `0.98`, plus hyphenated terms).
  - **Dense:** `BAAI/bge-base-en-v1.5` (with BGE query instruction prefix) indexed in `FAISS IndexFlatIP` over L2-normalized vectors for exact cosine similarity.
  - **Fusion:** Reciprocal Rank Fusion (`k = 60`, configurable BM25/Dense weights) alongside an optional Min-Max weighted linear fusion mode.
- **Cross-Encoder Reranking:** `BAAI/bge-reranker-base` scores the top `20` fused candidates down to the top `5` context passages with sigmoid confidence filtering (`min_rerank_score = 0.05`) and rank-shift tracking.
- **100% Local Grounded Generation:** Runs `Qwen/Qwen3-4B-Instruct-2507` in **FP16** on a Google Colab T4 GPU (with `Qwen/Qwen2.5-1.5B-Instruct` as a CPU fallback), avoiding external API quotas while keeping all document processing private.
- **Automated Citation Verification:** Enforces strict inline `[Page X, Section: Y]` citations via system prompting and runs a regex audit checking every cited page against the retrieved source chunks (`verified_citations`, `invalid_pages`, and `integrity_score`).
- **Interactive Gradio Web UI:** Launched directly from Colab with a shareable public link and three tabs:
  1. **Ask with Citations** — live Q&A with selectable retrieval mode, top-K, BM25/Dense weight slider, reranker confidence floor, latency breakdown, and citation audit.
  2. **Compare Retrievers** — side-by-side results across BM25, Dense, Hybrid (RRF), and Hybrid + Reranker.
  3. **Benchmark Report** — summary table and comparison visualization.

## Architecture

```text
PDF Document (PyMuPDF font/heading parser)
   └──► Overlapping Chunks (page_num + section metadata)
           ├──► Lexical Index: BM25Okapi
           └──► Dense Index: BAAI/bge-base-en-v1.5 + FAISS (IndexFlatIP)
                    └──► Hybrid Fusion: Reciprocal Rank Fusion (Top 20)
                            └──► Cross-Encoder Reranker: BAAI/bge-reranker-base (Top 5)
                                    └──► Local LLM: Qwen3-4B-Instruct-2507 (FP16)
                                            └──► Grounded Answer + Regex Citation Audit
```

## Retrieval Comparison (BM25 vs. Dense vs. Hybrid vs. Reranked)

Evaluated at `k = 5` across 10 curated queries spanning **Lexical** (Q1–Q3), **Semantic** (Q4–Q6), and **Hybrid** (Q7–Q10) retrieval on *Attention Is All You Need* (`arXiv:1706.03762`).

<!-- Paste the Markdown table from eval_summary.csv / your generated README.md right here -->

![Retrieval Comparison](retrieval_comparison.png)

> Detailed per-query metrics are available in [`eval_per_query.csv`](eval_per_query.csv) and aggregate scores in [`eval_summary.csv`](eval_summary.csv).

## Repository Structure

```text
SCT_AI_01/
├── SCT_AI_01_Hybrid_RAG.ipynb   # Complete Colab notebook with outputs
├── retrieval_comparison.png     # Metrics bar chart + per-query MRR heatmap
├── eval_summary.csv             # Aggregate Hit@5, Recall@5, MRR@5, NDCG@5 & latency
├── eval_per_query.csv           # Per-query benchmark breakdown
├── requirements.txt             # Python dependencies
└── README.md                    # Project documentation
```

## How to Run (Google Colab)

1. Click the **Open in Colab** badge at the top of this README.
2. Go to **Runtime → Change runtime type → T4 GPU**.
3. Click **Runtime → Run all** (no API keys needed; the first run downloads model weights directly to Colab's cloud disk).
4. Open the generated `.gradio.live` URL from the final cell to interact with the web UI or upload your own PDF.

## Author

- **Adithya S** — B.E. in AI & ML, BMS Institute of Technology and Management, Bengaluru
- **LinkedIn:** [linkedin.com/in/adithya-s06](https://www.linkedin.com/in/adithya-s06)
- **GitHub:** [github.com/adithya-s06](https://github.com/adithya-s06)
