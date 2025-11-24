# src/embeddings.py
import json
import os
import pickle
import numpy as np
from typing import List, Dict, Any, Optional, Tuple
from pathlib import Path

try:
    from config import settings
    from logger import logger
except ImportError:
    from src.config import settings
    from src.logger import logger

def load_chunks(path: Path) -> List[Dict[str, Any]]:
    """Load chunks from jsonl file."""
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run preprocessing first.")
        
    chunks = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            chunks.append(json.loads(line))
    return chunks

def save_metadata(chunks: List[Dict[str, Any]], path: Path):
    """Save metadata to jsonl file."""
    with open(path, "w", encoding="utf-8") as f:
        for c in chunks:
            meta = {
                "chunk_id": c.get("chunk_id"),
                "parent_id": c.get("parent_id"),
                "source": c.get("source"),
                "audience": c.get("audience"),
                "text": c.get("text")
            }
            f.write(json.dumps(meta, ensure_ascii=False) + "\n")

def try_import_faiss():
    try:
        import faiss
        return faiss
    except ImportError:
        return None

def build_faiss_index(embs: np.ndarray, index_path: Path):
    """Build and save FAISS index."""
    import faiss
    d = embs.shape[1]
    index = faiss.IndexFlatIP(d)  # inner product on normalized vectors == cosine
    
    # faiss expects float32
    embs32 = embs.astype("float32")
    index.add(embs32)
    faiss.write_index(index, str(index_path))
    return index

def build_sklearn_index(embs: np.ndarray, index_path: Path):
    """Build and save sklearn NearestNeighbors index."""
    from sklearn.neighbors import NearestNeighbors
    
    nbrs = NearestNeighbors(n_neighbors=10, metric='cosine', algorithm='brute')
    nbrs.fit(embs)
    
    with open(index_path, "wb") as f:
        pickle.dump(nbrs, f)
    return nbrs

def main():
    settings.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    logger.info("Loading chunks...")
    try:
        chunks = load_chunks(settings.CHUNKS_PATH)
        texts = [c["text"] for c in chunks]
        logger.info(f"Loaded {len(texts)} chunks.")
    except Exception as e:
        logger.error(f"Failed to load chunks: {e}")
        return

    logger.info(f"Loading embedding model: {settings.EMBED_MODEL_NAME}")
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as e:
        logger.error("sentence-transformers not installed. pip install sentence-transformers")
        raise e

    model = SentenceTransformer(settings.EMBED_MODEL_NAME)

    logger.info("Computing embeddings...")
    embs = model.encode(texts, batch_size=settings.BATCH_SIZE, show_progress_bar=True, convert_to_numpy=True)
    
    # normalize to unit length for cosine similarity using inner product
    norms = np.linalg.norm(embs, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    embs = embs / norms

    # Save embeddings (float32 to save space)
    np.save(settings.EMBEDDINGS_PATH, embs.astype("float32"))
    logger.info(f"Saved embeddings to {settings.EMBEDDINGS_PATH} (shape {embs.shape})")

    # Save metadata
    save_metadata(chunks, settings.METADATA_PATH)
    logger.info(f"Saved metadata to {settings.METADATA_PATH}")

    # Try FAISS
    faiss_mod = try_import_faiss()
    if faiss_mod is not None:
        try:
            logger.info("Building FAISS index...")
            build_faiss_index(embs.astype("float32"), settings.FAISS_INDEX_PATH)
            logger.info(f"Saved FAISS index to {settings.FAISS_INDEX_PATH}")
            return
        except Exception as e:
            logger.warning(f"FAISS build failed: {e}. Falling back to sklearn.")
    else:
        logger.warning("faiss not installed; using sklearn NearestNeighbors fallback.")

    # sklearn fallback
    try:
        build_sklearn_index(embs, settings.SKLEARN_INDEX_PATH)
        logger.info(f"Saved sklearn NearestNeighbors to {settings.SKLEARN_INDEX_PATH}")
    except Exception as e:
        logger.error("Failed to build fallback sklearn index. Install scikit-learn.")
        raise e

if __name__ == "__main__":
    main()
