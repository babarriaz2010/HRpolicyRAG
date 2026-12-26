# HR Policy RAG Assistant

A retrieval-augmented generation (RAG) application that helps employees explore HR policy documents through natural-language questions. It combines local document indexing, semantic and keyword retrieval, Google Gemini, and verifiable document/page references behind a FastAPI service with a Streamlit chat interface.

This project demonstrates an end-to-end enterprise AI engineering workflow: ingestion, embedding generation, persistent indexing, retrieval evaluation, grounded response generation, API integration, and automated testing.

**Project status:** Functional portfolio MVP. Retrieval benchmarking and grounding controls are implemented; production hardening and end-to-end answer evaluation remain in progress.

## Features

- PDF ingestion with **PyMuPDF**, preserving source filenames and physical PDF page numbers.
- Token-aware chunking with LangChain text splitters (220-token chunks, 40-token overlap).
- Local 384-dimensional normalized embeddings using `all-MiniLM-L6-v2`.
- Persistent ChromaDB storage and repeatable indexing using unique chunk IDs.
- Semantic search, standalone BM25 keyword search, and hybrid search using Reciprocal Rank Fusion (RRF).
- Grounded answer generation using Google Gemini, with source identifiers mapped back to documents and pages.
- Citation integrity validation, a separate LLM-based grounding check, and safe fallback responses.
- FastAPI endpoints with Pydantic request/response models and interactive Swagger documentation.
- Streamlit chat interface with displayed conversation history, configurable retrieval depth, citations, and response timing.
- Document-level and page-level retrieval evaluation, with pytest coverage of core components.

## Architecture

```mermaid
flowchart TD
    PDF[HR policy PDFs] --> ING[PyMuPDF ingestion]
    ING --> CH[Token-aware chunking]
    CH --> EMB[MiniLM embeddings]
    EMB --> DB[(ChromaDB)]
    UI[Streamlit chat UI] -->|HTTP JSON| API[FastAPI]
    API --> RAG[RAG service]
    RAG --> RET[Retriever]
    RET --> SEM[Semantic search]
    RET --> BM[BM25 keyword search]
    DB --> SEM
    DB --> BM
    SEM --> FUS[Selected ranking: semantic or hybrid RRF]
    BM --> FUS
    FUS --> PROMPT[Prompt and context builder]
    PROMPT --> LLM[Google Gemini]
    LLM --> CITE[Citation validation]
    CITE --> CHECK[Grounding verification]
    CHECK -->|Supported| ANS[Answer and sources]
    CHECK -->|Unsupported| SAFE[Safe fallback]
    RET -->|Insufficient context| SAFE
    ANS --> API
    SAFE --> API
    API --> UI
```

Both retrieval methods share the same indexed chunks. In semantic mode only the semantic ranking is used; hybrid mode additionally uses BM25 and RRF. The backend keeps the existing query-level semantic relevance gate (0.35) in both modes.

## Technology stack

| Layer | Technology |
| --- | --- |
| Language | Python (developed on 3.12) |
| Backend | FastAPI, Uvicorn, Pydantic |
| Frontend | Streamlit, HTTPX |
| Document extraction | PyMuPDF |
| Chunking | LangChain text splitters, Transformers tokenizer |
| Embeddings | Sentence Transformers (`all-MiniLM-L6-v2`), NumPy |
| Vector store | ChromaDB |
| Lexical retrieval | Local BM25 implementation |
| Rank fusion | Reciprocal Rank Fusion (RRF) |
| LLM | Google Gemini via `google-genai` |
| Evaluation and testing | Custom retrieval benchmarks, pytest |

## Project structure

```text
HRPolicyRAG/
├── app/
│   ├── ingestion.py           # Extract PDF text and page metadata
│   ├── chunking.py            # Token-based text splitting
│   ├── embeddings.py          # Document and query embeddings
│   ├── vector_store.py        # Persistent ChromaDB interface
│   ├── indexing.py           # Ingestion-to-index orchestration
│   ├── retriever.py          # Semantic search and relevance gate
│   ├── bm25_retriever.py      # Keyword ranking
│   ├── hybrid_retriever.py    # Semantic + BM25 rank fusion
│   ├── prompts.py            # System prompt and retrieved context
│   ├── llm.py                # Gemini API service
│   ├── citations.py          # Source citation validation
│   ├── guardrails.py         # LLM-based answer grounding check
│   ├── rag.py                # RAG orchestration
│   ├── schemas.py            # Pydantic API schemas
│   └── main.py               # FastAPI application
├── data/
│   ├── pdfs/                 # Policy PDFs (provide authorized copies)
│   └── chroma/               # Generated local vector index (ignored by Git)
├── evaluation/
│   ├── retrieval_dataset.json
│   ├── retrieval_eval.py
│   ├── page_retrieval_dataset.json
│   └── page_retrieval_eval.py
├── tests/                    # Automated component and retrieval tests
├── streamlit_app.py          # HTTP-based chatbot frontend
├── .env.example              # Example environment configuration
├── .gitignore
├── requirements.txt
└── README.md
```

## Getting started

### 1. Install dependencies

Clone your GitHub repository and open its root directory. Python 3.12 is the development environment used for this project.

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

macOS/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The tokenizer and NumPy are used directly by the application and are installed transitively by the current requirements. If either is absent from your environment, install it with `python -m pip install transformers numpy`.

The first embedding-model load may download weights from Hugging Face. Subsequent runs can use cached weights. Public model access may work without a Hugging Face token; downloading can require network access.

### 2. Set environment variables

Copy `.env.example` to `.env` (`Copy-Item .env.example .env` in PowerShell or `cp .env.example .env` in macOS/Linux), then set your own configuration:

```dotenv
GOOGLE_API_KEY=your_google_api_key_here
GEMINI_MODEL=gemini-3.5-flash-lite
HR_RETRIEVAL_MODE=semantic
```

| Variable | Description |
| --- | --- |
| `GOOGLE_API_KEY` | Your Gemini API credential. Required for answer generation. |
| `GEMINI_MODEL` | Gemini model available to your API account. Change it if the example model is unavailable. |
| `HR_RETRIEVAL_MODE` | `semantic` (default) or `hybrid` (BM25 + semantic ranking through RRF). Restart the backend after switching. |
| `HR_API_URL` | Optional environment variable for the Streamlit process. Defaults to `http://127.0.0.1:8000`. |

Never commit `.env` or real credentials. Existing process environment variables take precedence over the `.env` file.

### 3. Add and index policy documents

Put authorized PDF documents into `data/pdfs/`. The baseline corpus comprised 10 University of Portsmouth HR policy PDFs, including sickness absence, grievance, disciplinary, probation, safeguarding, and whistleblowing policies. The documents are third-party material; check their current validity and redistribution permissions before publishing or replacing them.

Run the full indexing pipeline:

```bash
python -m app.indexing
```

Confirm the generated index:

```bash
python -m app.vector_store
```

The database is stored locally in `data/chroma/`. After indexing changes, restart the backend to refresh the BM25 snapshot. Re-running indexing with unchanged chunk IDs uses upserts; this does not remove stale chunks from modified or deleted PDFs. For a changed corpus, build a fresh index or implement stale-record cleanup before relying on it.

### 4. Start the backend

Open a terminal with the project environment activated:

```bash
python -m uvicorn app.main:app --reload --port 8000
```

- API: <http://127.0.0.1:8000>
- Health: <http://127.0.0.1:8000/health>
- Swagger UI: <http://127.0.0.1:8000/docs>
- ReDoc: <http://127.0.0.1:8000/redoc>

`--reload` is intended for development. Keep the backend running while using the frontend.

### 5. Start the frontend

In a second terminal, activate the same environment and run:

```bash
python -m streamlit run streamlit_app.py
```

Open <http://localhost:8501> in a browser. Select the number of retrieved chunks, ask a policy question, and inspect the returned sources and PDF pages.

## API reference

| Method | Endpoint | Purpose |
| --- | --- | --- |
| GET | `/` | API overview |
| GET | `/health` | Indexed chunk count and configured LLM |
| POST | `/chat` | Generate a grounded answer to a question |

Example request to `POST /chat`:

```json
{
  "question": "How can I raise a formal grievance?",
  "top_k": 3
}
```

`question` is limited to 2,000 characters and `top_k` must be between 1 and 10. The response includes `question`, `answer`, `sources`, `retrieved_chunks`, and `response_time`. Each returned source contains its identifier, document, physical PDF page, chunk ID, and cosine similarity. Hybrid rank scores are kept separate from cosine similarity.

PowerShell example:

```powershell
$body = @{ question = "Can my probation period be extended?"; top_k = 3 } | ConvertTo-Json
Invoke-RestMethod -Uri "http://127.0.0.1:8000/chat" -Method Post -ContentType "application/json" -Body $body
```

Sample questions:

- What are the stages of a disciplinary hearing?
- How can I raise a formal grievance?
- Can an employee's probation period be extended?
- Can I bring a representative to a grievance meeting?
- How should I report sickness absence?
- How do I configure a Wi-Fi router? (out-of-domain rejection test)

Responses depend on available evidence. A correct source filename does not guarantee that a relevant passage has been retrieved.

## Retrieval evaluation

The original 12-question document-level evaluation is preserved. An extended baseline contains 11 positive and 2 out-of-domain questions (13 total), with manually reviewed expected physical PDF pages. Both semantic and lexical systems use the same corpus of 151 extracted pages and 476 chunks.

Measured page-level results on the extended dataset:

| Metric | Semantic | BM25 | Hybrid (RRF) |
| --- | ---: | ---: | ---: |
| Page Hit@1 | 18.18% | 45.45% | 27.27% |
| Page Hit@3 | 36.36% | 54.55% | 54.55% |
| Page Hit@5 | 54.55% | 81.82% | 63.64% |
| Page Hit@10 | 90.91% | 81.82% | 81.82% |
| Page MRR@3 | 0.273 | 0.485 | 0.394 |

The semantic baseline found the expected document in the top three for all 11 positive questions but the expected page for only 4 of them. BM25 improves passage ranking at small K. The tested hybrid configuration (20 candidates per method, RRF constant 60) improves over semantic Hit@3 but does not beat BM25, demonstrating why retrieval strategies must be benchmarked rather than assumed superior. Both negative cases were rejected by the hybrid mode's existing cosine gate. These small, manually labeled evaluation results are not claims of production accuracy; page labels are not exhaustive, and answer-level faithfulness has not yet been benchmarked.

Run the benchmarks:

```bash
# Original document-level benchmark
python -m evaluation.retrieval_eval

# Compare page-level retrieval methods on the same labels
python -m evaluation.page_retrieval_eval --method semantic
python -m evaluation.page_retrieval_eval --method bm25
python -m evaluation.page_retrieval_eval --method hybrid
```

For interactive retrieval experiments:

```bash
python -m app.retriever
python -m app.bm25_retriever
python -m app.hybrid_retriever
```

## Testing

```bash
python -m pytest -v
```

Tests cover PDF ingestion, chunk IDs and token limits, embedding dimensions and normalization, persistent storage, duplicate prevention, page-level metrics, BM25, rank fusion, citation parsing, and mocked grounding checks. The latest targeted retrieval suite passed 22 tests; this is not a claim that all current application tests have been rerun. Tests that load the embedding model require cached weights or network access for the initial download.

## Security, reliability and limitations

- Credentials and generated database files are excluded from Git using `.gitignore`. Never upload unpublished or confidential HR policies without authorization.
- Gemini receives the question and retrieved policy passages for generation and verification. Use public or appropriately authorized material and review the provider's data handling requirements before deploying with employee data.
- Retrieved content is treated as untrusted reference material in prompts. Citation validation and a second LLM check provide additional safeguards, not guarantees against hallucination or prompt injection.
- No authentication or role-based document access is currently implemented; run locally and do not expose the API to untrusted users.
- Conversation history is displayed in Streamlit, but follow-up questions are currently retrieved independently. Conversational query rewriting is planned.
- Some PDFs contain notices, historical versions, or cover pages. Review corpus quality and policy versions before treating generated answers as authoritative.
- This software is an informational portfolio demonstration, not a substitute for official HR guidance. Users should consult the applicable policy and HR personnel for consequential decisions.

## Roadmap

- [x] PDF ingestion, chunking, embeddings and persistent indexing
- [x] Semantic retrieval and document/page-level evaluation
- [x] BM25 keyword search and hybrid RRF retrieval
- [x] Gemini generation, citation checks and grounding safeguards
- [x] FastAPI backend and Streamlit chatbot
- [ ] Cross-encoder reranking and retrieval optimization
- [ ] Conversational query rewriting and session-aware retrieval
- [ ] Additional API and end-to-end generation tests
- [ ] Answer faithfulness and claim-level citation evaluation
- [ ] Incremental indexing and document version management
- [ ] Authentication, authorization, rate limits and observability
- [ ] Docker packaging and deployment

## Acknowledgements and data

The baseline uses University of Portsmouth HR policy documents as demonstration inputs. The HR documents and pretrained models belong to their respective rights holders and are not relicensed by this project. No license for redistribution of third-party source documents is implied. Verify permissions for every file before pushing it to a public repository.
