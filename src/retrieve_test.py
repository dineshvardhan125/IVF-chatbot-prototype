import json
import numpy as np
import sys
import os

EMB_PATH = "data/processed/embeddings.npy"
META_PATH = "data/processed/metadata.jsonl"
FAISS_PATH = "data/processed/index.faiss"
KNN_PATH = "data/processed/index_knn.pkl"   # sklearn fallback

# Try FAISS import
try:
    import faiss
    HAS_FAISS = True
except:
    HAS_FAISS = False

from sentence_transformers import SentenceTransformer

def load_metadata(path):
    meta = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            meta.append(json.loads(line))
    return meta

def load_index():
    if HAS_FAISS and os.path.exists(FAISS_PATH):
        index = faiss.read_index(FAISS_PATH)
        return index, "faiss"
    # fallback to sklearn
    import pickle
    with open(KNN_PATH, "rb") as f:
        nn = pickle.load(f)
    return nn, "sklearn"

def encode_query(q):
    model = SentenceTransformer("sentence-transformers/all-mpnet-base-v2")
    emb = model.encode([q], convert_to_numpy=True)
    # normalize
    norm = np.linalg.norm(emb, axis=1, keepdims=True)
    emb = emb / np.where(norm == 0, 1, norm)
    return emb.astype("float32")

def search(query, top_k=5):
    # load metadata + embeddings
    meta = load_metadata(META_PATH)
    embs = np.load(EMB_PATH)

    q_emb = encode_query(query)

    index, mode = load_index()

    if mode == "faiss":
        scores, idx = index.search(q_emb, top_k)
        scores = scores[0]
        idx = idx[0]
    else:
        # sklearn cosine distance returns small distance for closer vectors
        distances, idx = index.kneighbors(q_emb, n_neighbors=top_k)
        distances = distances[0]
        idx = idx[0]
        # convert cosine distance -> similarity
        scores = 1 - distances

    results = []
    for score, i in zip(scores, idx):
        chunk = meta[i]
        results.append({
            "score": float(score),
            "chunk_id": chunk["chunk_id"],
            "parent_id": chunk["parent_id"],
            "text": chunk["text"]
        })
    return results

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python retrieve_test.py \"your query\" [k]")
        sys.exit(1)

    query = sys.argv[1]
    k = int(sys.argv[2]) if len(sys.argv) > 2 else 5

    results = search(query, k)

    for r in results:
        print(f"Score: {r['score']:.4f} | ChunkID: {r['chunk_id']} | Parent: {r['parent_id']}")
        print(r["text"][:400])
        print("-" * 80)
