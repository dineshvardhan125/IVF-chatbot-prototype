# src/preprocess.py
import json
import os
from typing import List, Tuple
from pathlib import Path

try:
    from config import settings
    from logger import logger
except ImportError:
    from src.config import settings
    from src.logger import logger

def split_by_paragraphs(text: str) -> List[str]:
    """
    Primary split: paragraph boundaries (blank lines).
    Returns list of paragraphs (trimmed).
    """
    parts = [p.strip() for p in text.split("\n\n") if p.strip()]
    return parts

def further_split_long_text(s: str, max_chars: int = settings.MAX_CHARS, overlap: int = settings.OVERLAP) -> List[str]:
    """
    If a paragraph is too long, split it into overlapping windows.
    Keeps sentences/lines intact where possible by splitting on newline or spaces.
    """
    if len(s) <= max_chars:
        return [s]

    pieces = []
    start = 0
    while start < len(s):
        end = start + max_chars
        if end >= len(s):
            pieces.append(s[start:].strip())
            break
            
        # try to backtrack to last sentence boundary or space
        split_at = s.rfind("\n", start, end)
        if split_at <= start:
            split_at = s.rfind(". ", start, end)
        if split_at <= start:
            split_at = s.rfind(" ", start, end)
        if split_at <= start:
            split_at = end  # forced split
            
        pieces.append(s[start:split_at].strip())
        # move start forward with overlap
        start = max(split_at - overlap, split_at)
        
    return pieces

def chunk_text(text: str) -> List[str]:
    """Chunk text into smaller pieces respecting paragraph boundaries and max length."""
    paragraphs = split_by_paragraphs(text)
    chunks = []
    
    for p in paragraphs:
        if len(p) < settings.MIN_CHARS:
            # merge small paragraphs into previous if exists else skip
            if chunks:
                chunks[-1] = (chunks[-1] + "\n\n" + p).strip()
            else:
                # store short paragraph (so we don't lose tiny but important lines)
                chunks.append(p)
            continue

        if len(p) > settings.MAX_CHARS:
            pieces = further_split_long_text(p)
            for pc in pieces:
                if len(pc) >= settings.MIN_CHARS:
                    chunks.append(pc)
        else:
            chunks.append(p)
            
    # as a final pass, remove any leftover tiny chunks
    cleaned = [c for c in chunks if len(c) >= settings.MIN_CHARS]
    return cleaned

def preprocess() -> Tuple[int, int]:
    """Read processed docs, chunk them, and write to chunks.jsonl."""
    if not settings.PROCESSED_DOCS_PATH.exists():
        raise FileNotFoundError(f"Input not found: {settings.PROCESSED_DOCS_PATH}. Run ingest first.")

    settings.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    total_docs = 0
    total_chunks = 0

    try:
        with open(settings.PROCESSED_DOCS_PATH, "r", encoding="utf-8") as fin, \
             open(settings.CHUNKS_PATH, "w", encoding="utf-8") as fout:
            
            for line in fin:
                line = line.strip()
                if not line:
                    continue
                try:
                    doc = json.loads(line)
                except Exception as e:
                    logger.warning(f"Skipping invalid json line: {e}")
                    continue

                total_docs += 1
                parent_id = doc.get("id") or doc.get("doc_id") or doc.get("source") or f"doc_{total_docs}"
                source = doc.get("source", "")
                audience = doc.get("audience", "general")
                tags = doc.get("tags", [])

                text = doc.get("text") or doc.get("content") or ""
                if not text or not text.strip():
                    continue

                pieces = chunk_text(text)
                for i, piece in enumerate(pieces):
                    chunk = {
                        "chunk_id": f"{parent_id}_{i}",
                        "parent_id": parent_id,
                        "source": source,
                        "audience": audience,
                        "tags": tags,
                        "text": piece
                    }
                    fout.write(json.dumps(chunk, ensure_ascii=False) + "\n")
                    total_chunks += 1

        logger.info(f"Preprocessing complete. Docs read: {total_docs}. Chunks written: {total_chunks}")
        return total_docs, total_chunks
        
    except Exception as e:
        logger.error(f"Preprocessing failed: {e}")
        raise

if __name__ == "__main__":
    try:
        preprocess()
    except Exception as e:
        logger.error(f"Error: {e}")
