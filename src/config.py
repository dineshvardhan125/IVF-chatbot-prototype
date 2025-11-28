import os
from pathlib import Path
from dotenv import load_dotenv

# Base Paths
BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

class Settings:
    # Base Paths
    BASE_DIR = BASE_DIR
    DATA_DIR = BASE_DIR / "data"
    RAW_DIR = DATA_DIR / "raw"
    PROCESSED_DIR = DATA_DIR / "processed"
    
    # File Paths
    PROCESSED_DOCS_PATH = PROCESSED_DIR / "processed_docs.jsonl"
    CHUNKS_PATH = PROCESSED_DIR / "chunks.jsonl"
    EMBEDDINGS_PATH = PROCESSED_DIR / "embeddings.npy"
    METADATA_PATH = PROCESSED_DIR / "metadata.jsonl"
    FAISS_INDEX_PATH = PROCESSED_DIR / "index.faiss"
    SKLEARN_INDEX_PATH = PROCESSED_DIR / "index_knn.pkl"
    
    # Model Settings
    EMBED_MODEL_NAME = os.getenv("EMBED_MODEL_NAME", "sentence-transformers/all-mpnet-base-v2")
    HF_MODEL_NAME = os.getenv("HF_MODEL_NAME", "google/flan-t5-small")
    
    # RAG Settings
    TOP_K = int(os.getenv("TOP_K", "5"))
    BATCH_SIZE = int(os.getenv("BATCH_SIZE", "32"))
    CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", "0.18"))
    
    # Chunking Settings
    MAX_CHARS = 1200
    MIN_CHARS = 40
    OVERLAP = 150
    
    # Safety
    RISK_KEYWORDS = [
        "dose", "dosage", "mg", "emergency", "severe pain", "bleeding",
        "hospital", "chest pain", "shortness of breath", "unconscious", "stop medication"
    ]
    
    # API Keys
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
    USE_OPENAI = bool(OPENAI_API_KEY)
    OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

    GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
    USE_GEMINI = bool(GEMINI_API_KEY)
    GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")

settings = Settings()
