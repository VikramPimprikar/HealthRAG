# Changelog: `ResearchPaper.tex` $\rightarrow$ `Final_Research_Paper/main.tex`

This document summarizes all critical corrections, additions, and formatting upgrades applied when transforming `e:\HealthRAG\ResearchPaper.tex` into `Final_Research_Paper/main.tex`.

---

## 1. Technical & Experimental Corrections (Code-Verified)

1. **Corrected Primary Biomedical Encoder & Error Hypothesis:**
   * *Before:* Claimed `NeuML/pubmedbert-base-embeddings` and hypothesized in Section V-B that PubMedBERT lacked sentence-similarity fine-tuning.
   * *After:* Corrected to the actual checkpoint **`pritamdeka/S-PubMedBert-MS-MARCO`** (768-dim, fine-tuned on MS-MARCO over PubMedBERT) and updated the failure diagnosis to dense identifier compression + top-$K_p = 75$ pool truncation in `MedicalRAGService.retrieve_evidence()`.
2. **Corrected Ingestion & Chunking Pipeline:**
   * *Before:* Claimed `RecursiveCharacterTextSplitter` (500 chars / 50 overlap) producing 936 chunks, and attributed patient ID lookup errors to chunk boundary splitting.
   * *After:* Documented the actual `scripts/create_vectordb.py` pipeline, which ingests **920 patient narratives + 8 clinical guideline articles = 928 atomic LangChain `Document` objects** without text splitting (noting `RAG_CHUNK_SIZE=500` in `config.py` is unused by the primary indexer).
3. **Corrected Retrieval Depth, LLM Model, and Evaluator Adapter:**
   * *Before:* Claimed $K=3$ and `llama-3.1-8b-instant` (`top_p=1.0`) for both generation and evaluation.
   * *After:* Corrected to **$K=5$** (`"retrieval_k": 5`), candidate pool $K_p = 75$ with heuristic ID/concept boosts (Eq. 3), Groq fallback cascade led by **`openai/gpt-oss-120b`** ($T=0.2$, `max_tokens=800`), and genuine **RAGAS 0.4.3** (`GroqChatModel` sequential $n$-completion wrapper at $T=0.0$ with `all-MiniLM-L6-v2` evaluator embeddings).
4. **Corrected Evaluation Dataset Size & Cohort Provenance:**
   * *Before:* Claimed 50 clinician-style questions and Cleveland-only UCI dataset.
   * *After:* Corrected to the actual **$N=10$** curated benchmark (`data/rag_evaluation_dataset.json`, matching `data/model_comparison.json`), added a per-category breakdown table (Table IV), and accurately identified `data/heart_disease.csv` as the 920-record four-center UCI Heart Disease dataset (Cleveland, Hungary, Switzerland, VA Long Beach).
5. **Added Missing Dual-Path Routing (`StructuredPatientDataEngine` & `is_clinical_query`):**
   * *Before:* Omitted deterministic structured query routing and `bypass_structured=True` evaluation isolation.
   * *After:* Documented both production routing (`bypass_structured=False`) and isolated vector benchmarking (`bypass_structured=True`).
6. **Replaced Unverified Security Counts with Reproducible Observed Benchmarks:**
   * *Before:* Claimed 500 interactions, 30 RBAC combinations, 25 tampered files, and an outdated 3-role RBAC table.
   * *After:* Executed live verification against `backend/app/blockchain/` and reported exact observed metrics (Table V): 928/928 baseline checks ($6.13\,\mathrm{ms}$/doc), 50/50 simulated tamper detections, 101-block ledger append/verify/tamper test, `test_evidence_tampering.py` (10/10), `test_blockchain_demo_5_steps.py` (5/5), 36-check RBAC matrix, and transparent disclosure of `test_rbac_roles_doctor_nurse` failure (7/8 pytest pass) in `access_control.py`.
7. **Corrected Block Hash Equation & Algorithm 1:**
   * *Before:* Omitted block metadata fields (`user_id`, `action`, `status`, `query_hash`, `evidence_hash`, canonical `provenance`) and `canonicalize_evidence()` normalization steps.
   * *After:* Updated Equation (4) and Algorithm 1 to match `Block.calculate_hash()` and `evidence_verifier.py` verbatim.
8. **Maintained Strict Scope Integrity:**
   * Excluded XGBoost and ML classification pipelines completely per project scope rules.

---

## 2. Structural, Visual, and LaTeX Improvements

1. **Replaced Missing `Archi.png` with Three Verified Research Figures (`figures/`):**
   * `figures/architecture.pdf` (Fig. 1): Full-width dual-path RAG + Trust architecture diagram matching actual source code.
   * `figures/integrity_audit_flow.pdf` (Fig. 2): Canonical SHA-256 baseline verification + single-node hash-chained ledger diagram.
   * `figures/rag_benchmark.pdf` (Fig. 3): Side-by-side RAGAS metrics, refusal rates, and mean latency chart from `data/model_comparison.json`.
2. **Fixed Broken Bibliography & Added Structured `references.bib`:**
   * Separated the corrupted `\bibitem{uci}`/`\bibitem{ragas}` entry, verified all 26 references against real publications, and migrated to standard BibTeX (`IEEEtran.bst`).
3. **Improved IEEE Formatting & Page Budget:**
   * Replaced manual `\author` table with standard `\IEEEauthorblockN` and `\IEEEauthorblockA`.
   * Added comparative Related Work synthesis table (Table I).
   * Escaped all special characters (`\&`), fixed table column wrapping in Table V, balanced final bibliography columns with `\balance`, and formatted the manuscript into a clean IEEE conference paper.
