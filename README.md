# IVF Chatbot Prototype

A Retrieval-Augmented Generation (RAG) chatbot for answering clinical IVF questions.

## Features
-   **RAG Pipeline**: Ingests, chunks, embeds, and retrieves clinical documents.
-   **Hybrid Search**: Uses FAISS for vector search (with sklearn fallback).
-   **Safety**: Detects high-risk queries and escalates them.
-   **UI**: Modern, responsive web interface.
-   **API**: FastAPI backend.

## Setup

1.  **Install Dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

2.  **Prepare Data**:
    Place your raw JSON/JSONL files in `data/raw/`.
    Then run the pipeline:
    ```bash
    # 1. Ingest raw data
    python src/ingest_json.py

    # 2. Chunk text
    python src/preprocess.py

    # 3. Generate embeddings and index
    python src/embeddings.py
    ```

## Running the Application

Start the server with:
```bash
uvicorn src.main:app --reload
```

Access the chatbot at: **http://localhost:8000**

## Project Structure
-   `src/`: Source code.
    -   `config.py`: Configuration settings.
    -   `rag_pipeline.py`: Core RAG logic.
    -   `main.py`: FastAPI backend.
-   `static/`: Frontend assets (HTML/CSS/JS).
-   `data/`: Data storage (raw and processed).
