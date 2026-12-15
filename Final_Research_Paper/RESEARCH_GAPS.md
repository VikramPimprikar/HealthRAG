# Research Gaps, Missing Experiments, and Technical Limitations

**Project:** RAGChainMed (`e:\HealthRAG`)  
**Scope:** Strictly verified gaps based on actual source code, tests, and dataset logs.

---

## 1. Retrieval and NLP Gaps

1. **Pure Dense Vector Failure on Exact Alphanumeric Patient Identifiers (`P1000`–`P1919`)**:
   * **Observed Evidence:** Under isolated dense retrieval (`bypass_structured=True`), 4 of 5 `Patient_Lookup` queries (`EVAL_003`, `EVAL_005`, `EVAL_007`, `EVAL_009`) failed to place the target patient record at top ranks (or missed the `pool_k = 75` cutoff entirely), causing 50% safe abstention under `S-PubMedBert-MS-MARCO`.
   * **Root Cause in Code:** `MedicalRAGService.retrieve_evidence()` (`backend/app/rag/enhanced_rag_pipeline.py`, lines 297–339) only evaluates its regex Patient ID boost (`+2.0`) over the top `pool_k = min(max(top_k * 15, 60), ntotal) = 75` dense L2 results. Any record ranked beyond index 75 by dense cosine/L2 similarity is dropped before lexical matching runs.
   * **Missing Experiment:** Benchmark a true **Hybrid Retriever** combining BM25 lexical scores (across all 928 documents) with dense `S-PubMedBert-MS-MARCO` scores using Reciprocal Rank Fusion (RRF), plus a retrieval-trained biomedical bi-encoder/cross-encoder (e.g., `ncbi/MedCPT`).

2. **Small Single-Run Evaluation Benchmark (`N = 10`)**:
   * **Observed Evidence:** `data/model_comparison.json` evaluates only 10 queries (`data/rag_evaluation_dataset.json`) in a single execution without multi-seed variance, confidence intervals, or clinician grading. Meanwhile, `data/evaluation_dataset.json` (25 general cardiology questions) has not yet been integrated into the `model_comparison.json` dual-encoder pipeline.
   * **Required Work:** Expand the paired `MiniLM` vs. `PubMedBERT` benchmark to $\ge 50$ stratified clinical queries (including general pathology, patient lookups, and multi-condition cohorts), run multiple evaluation seeds, and compute bootstrap 95% confidence intervals.

3. **RAGAS Evaluator JSON-Schema Fragility (`ragas_evaluation_results.json`)**:
   * **Observed Evidence:** In `scripts/evaluate_ragas_fast.py` / `data/ragas_evaluation_results.json` (5 cached samples), `InstructorRetryException` (`json_validate_failed` and `max completion tokens reached before generating a valid document`) produced `null` scores for `context_recall` and `faithfulness` across all 5 samples when calling Groq (`openai/gpt-oss-120b`).
   * **Required Work:** Increase `max_tokens` for structured RAGAS judge calls, enforce deterministic JSON-mode fallback or open-source NLI entailment judges, and report judge inter-rater agreement against human clinician annotations.

4. **Unused Configuration Parameters & Legacy Code Drift**:
   * **Observed Evidence:** `backend/app/config.py` defines `RAG_CHUNK_SIZE = 500` and `RAG_CHUNK_OVERLAP = 50`, which `scripts/create_vectordb.py` ignores (ingesting 928 unsplit `Document` objects). Legacy `backend/app/rag/rag_pipeline.py` uses `CharacterTextSplitter(200, 20)` on `knowledge.txt`, and `backend/app/rag/llm_explainer.py` references OpenAI `gpt-4o-mini` rather than Groq.
   * **Required Work:** Unify configuration and remove or deprecate dead legacy modules.

---

## 2. Security, RBAC, and Auditability Gaps

5. **RBAC Policy Drift Between `access_control.py` and Test Suites (Active Test Failure)**:
   * **Observed Evidence:** Running `pytest scripts/test_evidence_baseline_integrity.py` results in **7 passed, 1 FAILED** (`test_rbac_roles_doctor_nurse`). Specifically, `backend/app/blockchain/access_control.py` (lines 111–120) grants `NURSE001` both `Permission.QUERY_KNOWLEDGE_BASE` and `Permission.VIEW_AUDIT_LOGS`, whereas `test_evidence_baseline_integrity.py` (lines 162–164) and `test_system_e2e.py` (lines 84–90, 289–296) assert that `NURSE001` must receive `HTTP 403 Forbidden` on `/api/v1/query` and `/api/v1/evidence/verify-integrity`. Furthermore, `UserRole.AUDITOR` exists in the enum but has no active default account.
   * **Required Work:** Decide on the clinical governance policy for Nurses (whether Nurses may query RAG or inspect audit logs) and synchronize `access_control.py` and the pytest/E2E assertions accordingly.

6. **Single-Node Hash Chain & Volatile In-Memory Ledger**:
   * **Observed Evidence:** `backend/app/blockchain/audit_log.py` maintains `Blockchain.chain` as an in-memory Python list initialized with a fresh genesis block upon service startup, separate from the legacy 3-row `audit_logs.db` SQLite file. Moreover, a root/host compromise could alter both `data/evidence_baseline_hashes.json` and `heart_narratives.json` simultaneously, or rewrite the entire single-node chain.
   * **Required Work:** Persist the active `Blockchain` chain atomically to append-only write-once storage, sign user requests with cryptographic JWT/mTLS credentials instead of a spoofable `X-User-Id` HTTP header, and periodically anchor the latest block hash $H_i$ to an external immutable ledger or permissioned multi-node consortium (e.g., Hyperledger Fabric).

---

## 3. Clinical & Deployment Gaps

7. **Synthetic Narratives & External Hosted LLM Privacy**:
   * **Observed Evidence:** `data/heart_disease.csv` is a de-identified public dataset (920 records) enriched with synthetic names (`scripts/generate_narratives.py`). In production, sending retrieved clinical evidence to an external hosted API (`Groq`) creates PHI transmission risks unless backed by a HIPAA Business Associate Agreement (BAA) or replaced by on-premise open-weight LLM inference.
   * **Required Work:** Validate on de-identified hospital HL7 FHIR / clinical notes with board-certified cardiologists, and benchmark local on-premise LLM serving (e.g., vLLM / Ollama) for latency and faithfulness.
