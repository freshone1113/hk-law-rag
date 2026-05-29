# Hong Kong Legal Assistant

Hong Kong Legal Assistant is a course project for CS-5481. It implements a retrieval-augmented generation (RAG) system for answering questions about Hong Kong law. The project combines a Vue 3 web interface, a FastAPI RAG service, LangChain-based retrieval components, Milvus/Milvus Lite vector storage, BM25 keyword retrieval, optional Cross-Encoder reranking, and Ollama-hosted large language models such as Qwen.

The system is designed as an end-to-end legal information assistant: a user enters a legal question, the backend extracts legal keywords, retrieves relevant Hong Kong law passages, builds an LLM prompt from the retrieved context, calls a local model, and returns both the generated answer and the source snippets used by the retrieval pipeline.

> Disclaimer: this project provides general legal information for academic demonstration purposes only. It is not legal advice and should not be used as a substitute for professional legal consultation.

## Table of Contents

- [Project Highlights](#project-highlights)
- [System Architecture](#system-architecture)
- [Repository Structure](#repository-structure)
- [Core Components](#core-components)
- [Data and Retrieval Pipeline](#data-and-retrieval-pipeline)
- [API Design](#api-design)
- [Frontend Application](#frontend-application)
- [Prerequisites](#prerequisites)
- [Quick Start](#quick-start)
- [Rebuilding the Vector Store](#rebuilding-the-vector-store)
- [Configuration](#configuration)
- [Testing and Evaluation](#testing-and-evaluation)
- [Known Notes](#known-notes)
- [Future Improvements](#future-improvements)

## Project Highlights

- Legal Q&A workflow for Hong Kong law questions.
- Vue 3 + Vite frontend with a dedicated legal query page.
- FastAPI backend exposing a `/rag` endpoint for retrieval-augmented answering.
- LangChain-compatible retriever classes and document objects.
- Milvus Lite / Milvus standalone support for vector similarity search.
- Hybrid retrieval strategy combining semantic search and BM25 keyword search.
- Query keyword extraction using spaCy with rule-based fallback logic.
- Legal synonym expansion for common legal topics such as forgery, fraud, contracts, visas, immigration, theft, assault, bribery, and consumer disputes.
- Optional Cross-Encoder reranking to improve top-k result quality.
- Ollama integration for local LLM inference using Qwen models.
- Source snippet formatting so frontend users can inspect retrieved legal provisions.
- Evaluation artifacts and diagnostic scripts for checking retrieval quality.

## System Architecture

The project contains two backend areas:

1. `poc/demo/`: the main RAG implementation used by the frontend legal assistant.
2. `api/`: a lightweight mock/demo chat API using LangChain fake chat models. This is useful for API experimentation, but it is not the main legal RAG service.

The main production-like flow is:

```mermaid
flowchart LR
    User["User"] --> UI["Vue 3 UI<br>/law-query"]
    UI --> API["FastAPI RAG API<br>POST /rag"]
    API --> KW["Keyword Extraction<br>spaCy + rules + synonyms"]
    KW --> Retriever["Final Retriever"]
    Retriever --> Hybrid["Hybrid Retrieval<br>Milvus semantic + BM25"]
    Hybrid --> Rerank["Optional Cross-Encoder Reranking"]
    Rerank --> Docs["Top Legal Chunks"]
    Docs --> Prompt["Prompt Builder"]
    Prompt --> LLM["Ollama LLM<br>Qwen3 4B / 8B"]
    LLM --> API
    API --> UI
```

The data layer can run in two modes:

- Milvus Lite, started from Python with local data under `milvus_lite_data/`.
- Milvus standalone, started by Docker Compose with etcd and MinIO under `poc/demo/docker-compose.yml`.

## Repository Structure

```text
.
|-- README.md
|-- package.json
|-- hk_law_retrieval_demo.json
|-- milvus_init_log.txt
|-- documents/
|   `-- CS5481_Project.pdf
|-- notes/
|   `-- meeting 1.md
|-- api/
|   |-- main.py
|   |-- chats.py
|   |-- langchain_mock.py
|   `-- requirements.txt
|-- ui/
|   |-- package.json
|   |-- vite.config.ts
|   |-- index.html
|   `-- src/
|       |-- App.vue
|       |-- main.ts
|       |-- router/index.ts
|       |-- views/LawQueryView.vue
|       `-- chats/law-rag-api.ts
`-- poc/
    `-- demo/
        |-- rag_api.py
        |-- rag_test3.py
        |-- docker-compose.yml
        |-- hk_law_langchain_docs.jsonl
        |-- hk_law_retriever.pkl
        |-- hk_law_langchain_final_retriever.pkl
        |-- hk_law_langchain_milvus_init.py
        |-- hk_law_langchain_vector_write.py
        |-- hk_law_langchain_retriever.py
        |-- hk_law_langchain_hybrid_search.py
        |-- hk_law_langchain_rerank.py
        |-- hk_law_langchain_final_retriever.py
        |-- hk_law_langchain_test_report.py
        |-- check_data_status.py
        |-- diagnose_retriever_issue.py
        |-- recreate_healthy_collection.py
        |-- vector_insert_report.csv
        `-- Chinese retrieval accuracy report
```

Large generated folders such as `node_modules/`, `ui/node_modules/`, `milvus_lite_data/`, `poc/demo/volumes/`, and `poc/demo/milvus_lite_data/` are runtime or dependency artifacts rather than source modules.

## Core Components

### Frontend: `ui/`

The frontend is a Vue 3 single-page application created with Vite. It provides the user-facing legal query workflow.

Important files:

- `ui/src/App.vue`: global layout and top navigation.
- `ui/src/router/index.ts`: routes for `/`, `/about`, and `/law-query`.
- `ui/src/views/LawQueryView.vue`: main legal assistant page.
- `ui/src/chats/law-rag-api.ts`: frontend API client for `POST http://127.0.0.1:8000/rag`.
- `ui/vite.config.ts`: Vite configuration, Vue plugins, Tailwind plugin, and local proxy settings.

The legal query page allows users to:

- Enter a legal question.
- Select an LLM model, currently `qwen3:4b` or `qwen3:8b`.
- Submit the query to the FastAPI RAG backend.
- View the generated legal answer.
- View cleaned reference provisions and snippets returned by retrieval.
- Toggle a dark-mode style state inside the page.

### Main RAG API: `poc/demo/rag_api.py`

This is the primary backend service for the legal assistant. It exposes:

- `POST /rag`: retrieve relevant legal passages and generate an answer.

Main responsibilities:

- Load a persisted final retriever from `hk_law_langchain_final_retriever.pkl`.
- Fall back to constructing `HKLawFinalRetriever` if the pickle is unavailable.
- Extract and expand keywords through functions imported from `rag_test3.py`.
- Retrieve relevant documents.
- Format retrieved snippets.
- Build the final prompt.
- Call the selected Ollama model.
- Return a structured JSON response to the frontend.

The service also enables CORS for frontend development.

### Mock Chat API: `api/`

The `api/` folder contains a smaller demo API:

- `api/main.py`: defines a FastAPI app with `GET /` and `POST /api/chat`.
- `api/chats.py`: converts frontend-style chat messages into LangChain message objects.
- `api/langchain_mock.py`: creates a fake chat model with generated placeholder responses.

This module is separate from the legal RAG endpoint and is mainly useful as a simple chat API prototype.

### Retrieval Pipeline: `poc/demo/`

The RAG logic is split across several scripts:

- `rag_test3.py`: keyword extraction, synonym expansion, prompt construction, retriever loading, context formatting, and Ollama calls.
- `hk_law_langchain_retriever.py`: LangChain-compatible Milvus retriever.
- `hk_law_langchain_hybrid_search.py`: hybrid retrieval with Milvus semantic retrieval and BM25 keyword retrieval.
- `hk_law_langchain_rerank.py`: Cross-Encoder reranking wrapper with fallback scoring.
- `hk_law_langchain_final_retriever.py`: final orchestrated retriever combining hybrid search, reranking, deduplication, score harmonization, backfilling, filtering, and result annotation.
- `hk_law_langchain_vector_write.py`: loads JSONL legal chunks, cleans fields, creates the Milvus schema, embeds documents, and writes vectors.
- `hk_law_langchain_milvus_init.py`: initializes a Milvus Lite vector collection.

## Data and Retrieval Pipeline

The project uses legal text chunks stored as JSON Lines in:

```text
poc/demo/hk_law_langchain_docs.jsonl
```

Each line is expected to contain:

```json
{
  "page_content": "Legal text chunk...",
  "metadata": {
    "chunk_id": "...",
    "law_field": "...",
    "doc_type": "...",
    "source": "...",
    "clause_num": "...",
    "generated_time": "..."
  }
}
```

The retrieval process is:

1. User query is received by `POST /rag`.
2. `rag_test3.py` extracts legal keywords using spaCy when available.
3. Rule-based extraction is used as a fallback for section numbers, Cap numbers, quoted phrases, title-like phrases, and important tokens.
4. Legal synonyms are added when terms match known legal concepts.
5. The keyword query is sent to the retriever.
6. The final retriever uses a chain of retrieval methods:
   - Semantic retrieval from Milvus.
   - BM25 keyword retrieval from JSONL documents.
   - Weighted hybrid retrieval.
   - Optional Cross-Encoder reranking.
   - Deduplication and score harmonization.
7. Top documents are converted into context snippets.
8. The context and original question are inserted into the prompt template.
9. Ollama generates the final answer.
10. The API returns the answer, retrieved sources, used keywords, elapsed time, and optionally the full prompt.

The target ordinance filtering logic in `hk_law_langchain_hybrid_search.py` focuses on six Hong Kong ordinances:

| Cap | Ordinance |
| --- | --- |
| Cap.7 | Landlord and Tenant (Consolidation) Ordinance |
| Cap.57 | Employment Ordinance |
| Cap.115 | Immigration Ordinance |
| Cap.200 | Crimes Ordinance |
| Cap.245 | Public Order Ordinance |
| Cap.279 | Education Ordinance |

## API Design

### `POST /rag`

Runs the full legal RAG pipeline.

Request body:

```json
{
  "query": "What is the penalty for theft under Hong Kong law?",
  "model": "qwen3:4b",
  "top_k": 8,
  "keyword_top_n": 6,
  "char_limit": 4000,
  "include_prompt": false
}
```

Fields:

- `query`: required legal question.
- `model`: model selected by the user. Supported frontend values are `qwen3:4b` and `qwen3:8b`.
- `top_k`: number of documents used after retrieval.
- `keyword_top_n`: number of extracted keywords used to build the retrieval query.
- `char_limit`: maximum context length passed into the prompt.
- `include_prompt`: whether the response should include the generated prompt for debugging.

Response body:

```json
{
  "answer": "Generated answer...",
  "retrieved_sources": [
    {
      "source": "Cap.200 Crimes Ordinance",
      "snippet": "Relevant legal text preview..."
    }
  ],
  "used_keywords": ["theft", "crime", "Hong Kong"],
  "elapsed": 1.42,
  "prompt": null
}
```

### `GET /`

The mock API in `api/main.py` returns:

```json
{
  "Hello": "World"
}
```

### `POST /api/chat`

The mock chat API accepts chat messages and returns a fake generated response. This endpoint is not used by the main legal query frontend.

## Frontend Application

The main route is:

```text
http://localhost:5173/law-query
```

The frontend sends requests directly to:

```text
http://127.0.0.1:8000/rag
```

The response is displayed in two sections:

- `Legal Answer`: generated response from the selected Ollama model.
- `Reference Provisions`: retrieved source names and snippets after frontend filtering.

The current UI includes example prompts such as:

- What is the penalty for theft under Hong Kong law?
- How does contract termination work in Hong Kong?
- What are the requirements for a valid will?

## Prerequisites

Install these tools before running the project:

- Python 3.10 or later.
- Node.js matching the frontend engine requirement: `^20.19.0` or `>=22.12.0`.
- npm.
- Docker Desktop, if using Milvus standalone with Docker Compose.
- Ollama, if running local Qwen models.
- A Python virtual environment or Conda environment.

Recommended Ollama models:

```bash
ollama pull qwen3:4b
ollama pull qwen3:8b
```

Make sure Ollama is running on:

```text
http://localhost:11434
```

## Quick Start

The following steps run the main RAG backend and Vue frontend.

### 1. Enter the project directory

Because this submitted folder contains a nested folder with the same name, use the inner project folder:

```bash
cd "CS-5481-group3 code"
```

### 2. Create and activate a Python environment

Example with Conda:

```bash
conda create -n hk-law-rag python=3.10
conda activate hk-law-rag
```

Example with `venv`:

```bash
python -m venv .venv
source .venv/bin/activate
```

### 3. Install backend dependencies

For the main legal RAG backend, install the API requirements:

```bash
pip install -r api/requirements.txt
```

Depending on your environment, you may also need:

```bash
pip install spacy rank-bm25 sentence-transformers langchain-community
python -m spacy download en_core_web_sm
```

If using CPU-only PyTorch, replace GPU-specific Torch packages with the CPU-compatible version for your platform.

### 4. Start the RAG backend

Run the main backend from `poc/demo`:

```bash
cd poc/demo
uvicorn rag_api:app --reload --host 127.0.0.1 --port 8000
```

You should see FastAPI listening on:

```text
http://127.0.0.1:8000
```

### 5. Start the frontend

Open a second terminal:

```bash
cd ui
npm install
npm run dev
```

Open:

```text
http://localhost:5173/law-query
```

### 6. Ask a question

Try:

```text
What is the penalty for theft under Hong Kong law?
```

The UI should return:

- A generated legal answer.
- Retrieved legal source snippets.
- A loading state while the backend performs retrieval and generation.

## Running Milvus Standalone with Docker

If you prefer Docker-based Milvus instead of Milvus Lite, start the included services:

```bash
cd poc/demo
docker compose up -d
```

This starts:

- etcd on port `2379`.
- MinIO on ports `9000` and `9001`.
- Milvus standalone on ports `19530` and `9091`.

To stop the services:

```bash
docker compose down
```

Runtime data is stored under:

```text
poc/demo/volumes/
```

## Rebuilding the Vector Store

The repository already contains persisted retrieval artifacts, including:

- `poc/demo/hk_law_retriever.pkl`
- `poc/demo/hk_law_langchain_final_retriever.pkl`
- `poc/demo/hk_law_langchain_docs.jsonl`
- Milvus Lite data folders

If you need to rebuild the vector database from JSONL:

### 1. Initialize Milvus Lite

```bash
cd poc/demo
python hk_law_langchain_milvus_init.py
```

This creates the collection:

```text
hk_law_chunk_collection
```

### 2. Write document vectors

```bash
python hk_law_langchain_vector_write.py
```

This script:

- Starts Milvus Lite.
- Recreates the collection schema.
- Loads legal documents from JSONL.
- Truncates fields to Milvus-safe byte lengths.
- Embeds document chunks.
- Inserts vectors in batches.
- Writes a summary report.

Note: some scripts contain Windows-specific absolute paths from the original development environment. If rebuilding on a new machine, update those paths to point to the local `poc/demo/hk_law_langchain_docs.jsonl` file.

### 3. Verify collection status

```bash
python check_data_status.py
python list_all_collections.py
```

### 4. Test retrieval

```bash
python hk_law_langchain_final_retriever.py
```

or:

```bash
python rag_test3.py
```

## Configuration

### Environment Variables

`poc/demo/rag_api.py` supports:

| Variable | Default | Purpose |
| --- | --- | --- |
| `RAG_RETRIEVER_PKL` | `poc/demo/hk_law_langchain_final_retriever.pkl` | Path to the serialized final retriever |
| `OLLAMA_HTTP_URL` | `http://localhost:11434` | Ollama HTTP API base URL |

Example:

```bash
export RAG_RETRIEVER_PKL="/absolute/path/to/hk_law_langchain_final_retriever.pkl"
export OLLAMA_HTTP_URL="http://localhost:11434"
```

### Model Mapping

The backend maps frontend model values through:

```python
MODEL_MAP = {
    "qwen3:4b": "qwen3:4b",
    "qwen3:8b": "qwen3:8b",
    "default": "qwen3:4b"
}
```

If you add a new Ollama model, update:

- `MODEL_MAP` in `poc/demo/rag_api.py`.
- The `<select>` options in `ui/src/views/LawQueryView.vue`.

### Retrieval Parameters

The `/rag` endpoint accepts:

- `top_k`: final number of documents used for answer generation.
- `keyword_top_n`: number of extracted keywords.
- `char_limit`: maximum context length.
- `include_prompt`: debugging option for inspecting the generated prompt.

The final retriever also has internal parameters:

- `semantic_weight`
- `bm25_weight`
- `initial_k`
- `rerank_k`
- `final_k`
- `use_hybrid`
- `use_rerank`

These are configured in `HKLawFinalRetriever`.

## Testing and Evaluation

The project contains several testing and diagnostic files:

- `poc/demo/hk_law_langchain_test_report.py`: script for retrieval testing/report generation.
- `poc/demo/香港法律检索精度测试报告.md`: retrieval accuracy report.
- `poc/demo/test_results_1.json`: sample retrieval output.
- `poc/demo/vector_insert_report.csv`: vector insertion report.
- `poc/demo/diagnose_retriever_issue.py`: retriever troubleshooting helper.
- `poc/demo/check_data_status.py`: data status checker.

The included Chinese retrieval report records:

- 10 test cases.
- Average response time around 1.741 seconds.
- Average relevance score around 0.856.
- Reported retrieval accuracy around 98.00%.
- Reported high-quality result ratio around 98.00%.

The same report also notes that the response-time target was not fully met, so there is room for optimization.

## Known Notes

- The main project folder is nested inside another folder with the same name.
- `poc/demo/requirements.txt` appears to contain environment-export style content and may have encoding issues. `api/requirements.txt` is more readable for the core FastAPI/LangChain stack.
- Some scripts contain Windows-specific absolute paths such as `F:\...`. Update these paths before rebuilding data on macOS or Linux.
- Several generated artifacts are committed or present in the folder, including vector databases, model files, pickles, and `node_modules`.
- The frontend currently calls `http://127.0.0.1:8000/rag` directly in `ui/src/chats/law-rag-api.ts`.
- The Vite proxy in `ui/vite.config.ts` proxies `/api`, but the RAG client uses the explicit `/rag` backend URL instead.
- The mock API under `api/` is separate from the main legal RAG API under `poc/demo/`.
- The RAG API has graceful fallback behavior: if LangChain Ollama fails, it attempts the Ollama HTTP API; if both fail, it returns a user-facing temporary-unavailability message.

## Future Improvements

- Normalize project structure so the main backend lives under a clean `backend/` or `server/` folder.
- Remove committed dependency folders and generated vector-store artifacts from source control.
- Replace absolute Windows paths with relative project paths.
- Consolidate Python requirements into a clean, reproducible dependency file.
- Add `.env.example` for backend and frontend configuration.
- Add automated backend tests for `/rag`, retriever loading, source formatting, and keyword extraction.
- Add frontend tests for query submission, loading states, error states, and source rendering.
- Improve source citation formatting with Cap number, section number, and ordinance title.
- Add streaming responses from the LLM for better perceived latency.
- Add a proper retrieval evaluation harness with ground-truth labels.
- Support configurable model providers beyond Ollama.
- Add stronger legal-answer guardrails and clearer citations for production use.

## License and Academic Context

This repository is an academic group project for CS-5481. The implementation demonstrates practical integration of RAG, vector search, hybrid retrieval, reranking, and local LLM inference for legal-information retrieval.
