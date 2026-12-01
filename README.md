# Local Air-Gapped RAG Engine

A zero-egress, "bring-your-own-docs" Retrieval-Augmented Generation (RAG) CLI pipeline built with Python, PyMuPDF, Qdrant, and Ollama. Designed for querying technical documentation, RFCs, or compliance frameworks entirely offline with optional 2-stage Table of Contents (ToC) query planning.

## Architecture

```mermaid
flowchart LR
    subgraph Ingestion ["1. Local Ingestion (ingest.py & build_toc_index.py)"]
        PDF["Local PDFs<br/>(./data/<domain>/*.pdf)"] --> Parse["PyMuPDF<br/>Chunking & ToC Extraction"]
        Parse --> Embed1["Ollama<br/>(nomic-embed-text)"]
        Parse --> ToC["toc_index.json<br/>(Deduplicated Chapter Index)"]
    end

    subgraph Storage ["2. Vector Store (Docker)"]
        Embed1 -->|Upsert Vectors| Qdrant[("Qdrant DB<br/>127.0.0.1:6333")]
    end

    subgraph Retrieval ["3. Grounded Query (plan_queries.py & query.py)"]
        User(["CLI User Prompt"]) --> Planner["2-Stage ToC Planner<br/>(Optional --smart)"]
        ToC --> Planner
        User --> Embed2["Ollama<br/>(nomic-embed-text)"]
        Planner -->|Scoped Book & Page Filters| Qdrant
        Embed2 -->|Top-K Similarity| Qdrant
        Qdrant -->|Retrieved Chunks| LLM["Ollama<br/>(qwen3:14b)"]
        LLM --> Answer(["Grounded Response + Citations"])
    end
```

## Security & Privacy Design

* **Zero Egress by Default:** Embedding generation, vector similarity search, and LLM inference run locally over loopback (`127.0.0.1`). No document chunks or prompts leave the host.
* **Loopback-Only Container Binding:** `docker-compose.yml` binds Qdrant strictly to `127.0.0.1:6333`, preventing exposure on local network interfaces.
* **Read-Only Retrieval:** `query.py` and `plan_queries.py` perform read-only vector lookups and schema-constrained JSON planning with no shell or tool execution.
* **Data Isolation:** Local `.env` files, PDFs (`./data/`), generated catalogs (`catalog.json`, `toc_index.json`), and vector storage (`./qdrant_storage/`) are excluded via `.gitignore`.

## 5-Minute Quickstart

### 1. Clone & Configure
```bash
git clone [https://github.com/](https://github.com/)<your-username>/<your-public-repo>.git
cd local-airgapped-rag
cp .env.example .env
```

### 2. Pull Local Models & Start Qdrant
```bash
ollama pull nomic-embed-text:latest
ollama pull qwen3:14b
docker compose up -d
```

### 3. Install Python Dependencies
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 4. Ingest PDFs & Query
Drop PDFs into `./data/` (flat files default to the `general` domain, or organize into `./data/01_RAG_Cyber/`, `./data/02_RAG_AI_Agents/`, or `./data/03_RAG_Scripting_Code/`), then run:
```bash
python ingest.py
python build_toc_index.py
python query.py
```

### Useful CLI Flags
* `python query.py --list-books` — List indexed documents, aliases, and page counts.
* `python query.py --domain cyber --smart "Your question"` — Run 2-stage ToC narrowing before vector retrieval.
* `python query.py --retrieve-only --json "Your question"` — Output raw retrieved chunks as JSON without LLM synthesis.
