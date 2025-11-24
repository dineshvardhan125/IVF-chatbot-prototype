# src/ingest_json.py
import json
import os
from typing import List, Dict, Any, Optional, Union
from pathlib import Path

try:
    from config import settings
    from logger import logger
except ImportError:
    from src.config import settings
    from src.logger import logger

# If your JSON keys differ, add them to this list in order of preference
TEXT_KEYS = ["text", "content", "body", "description"]
TITLE_KEYS = ["title", "name", "headline"]

def extract_text_from_doc(d: Dict[str, Any]) -> str:
    """Extract main text content from a document dictionary."""
    # try a single text field
    for k in TEXT_KEYS:
        if k in d and d[k]:
            return str(d[k]).strip()
            
    # fall back to combining title + other fields
    title = ""
    for k in TITLE_KEYS:
        if k in d and d[k]:
            title = str(d[k]).strip()
            break
            
    # try to combine common structured fields
    parts = []
    if title:
        parts.append(title)
        
    # include possible sections
    for k in ["summary", "details", "body", "content", "description"]:
        if k in d and d[k]:
            parts.append(str(d[k]).strip())
            
    # if still empty, try serialize the object minimal
    if parts:
        return "\n\n".join(parts)
        
    # as last resort, serialize all text-like fields
    textbits = []
    for k, v in d.items():
        if isinstance(v, (str, int, float)):
            textbits.append(f"{k}: {v}")
    return "\n".join(textbits).strip()

def guess_audience(d: Dict[str, Any]) -> str:
    """Infer the target audience for the document."""
    # try to infer audience if field present
    for k in ("audience", "role", "target"):
        if k in d and d[k]:
            return str(d[k])
            
    # otherwise rough guess by presence of 'staff' or 'patient' words in tags/title
    txt = " ".join([str(d.get("title", "")), str(d.get("tags", "")), str(d.get("source", ""))]).lower()
    if "staff" in txt or "sop" in txt or "front desk" in txt:
        return "staff"
    return "general"

def load_json_file(path: Path) -> List[Dict[str, Any]]:
    """Load documents from a JSON or JSONL file."""
    try:
        with open(path, "r", encoding="utf-8") as f:
            s = f.read().strip()
            
        if not s:
            return []
            
        # try jsonl: 1 obj per line
        if "\n" in s and s.count("\n") > 0:
            try:
                lines = [json.loads(l) for l in s.splitlines() if l.strip()]
                # if every line is a dict -> jsonl
                if all(isinstance(x, dict) for x in lines):
                    return lines
            except Exception:
                pass
                
        # try full JSON
        obj = json.loads(s)
        
        # if top-level list
        if isinstance(obj, list):
            return obj
            
        # if dict with 'documents' or 'docs'
        if isinstance(obj, dict):
            for key in ("documents", "docs", "items"):
                if key in obj and isinstance(obj[key], list):
                    return obj[key]
            # treat single object as one doc
            return [obj]
            
    except Exception as e:
        logger.error(f"Failed to parse {path}: {e}")
        return []
        
    return []

def normalize_doc(d: Dict[str, Any], source_fname: str) -> Optional[Dict[str, Any]]:
    """Normalize a raw document into a standard schema."""
    text = extract_text_from_doc(d)
    if not text:
        return None
        
    doc_id = None
    for k in ("id", "doc_id", "document_id", "uid"):
        if k in d and d[k]:
            doc_id = str(d[k])
            break
            
    if not doc_id:
        # fallback: filename + counter if needed (caller will ensure uniqueness)
        doc_id = None
        
    meta = {
        "id": doc_id,
        "source": source_fname,
        "audience": guess_audience(d),
        "text": text,
        "tags": d.get("tags", []) if isinstance(d.get("tags", []), list) else []
    }
    return meta

def main():
    # Ensure directories exist
    settings.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    
    all_docs = []
    
    # Process JSON/JSONL files
    if settings.RAW_DIR.exists():
        files = list(settings.RAW_DIR.glob("*"))
        logger.info(f"Found {len(files)} files in {settings.RAW_DIR}")
        
        for filepath in files:
            fname = filepath.name
            
            if fname.lower().endswith((".json", ".jsonl")):
                items = load_json_file(filepath)
                if not items:
                    logger.warning(f"No docs parsed from {fname}")
                    continue
                    
                for i, item in enumerate(items):
                    norm = normalize_doc(item, fname)
                    if norm is None:
                        continue
                        
                    # if id missing, create one
                    if not norm["id"]:
                        norm["id"] = f"{filepath.stem}_{i}"
                    all_docs.append(norm)
            
            elif fname.lower().endswith(".txt"):
                # Treat txt files as single-document raw text
                try:
                    with open(filepath, "r", encoding="utf-8") as f:
                        txt = f.read().strip()
                        if not txt:
                            continue
                        all_docs.append({
                            "id": filepath.stem,
                            "source": fname,
                            "audience": "general",
                            "text": txt,
                            "tags": []
                        })
                except Exception as e:
                    logger.error(f"Error reading {fname}: {e}")
    else:
        logger.warning(f"Raw data directory not found: {settings.RAW_DIR}")

    # Write out processed jsonl
    try:
        with open(settings.PROCESSED_DOCS_PATH, "w", encoding="utf-8") as out:
            for d in all_docs:
                out.write(json.dumps(d, ensure_ascii=False) + "\n")
        logger.info(f"Wrote {len(all_docs)} docs to {settings.PROCESSED_DOCS_PATH}")
    except Exception as e:
        logger.error(f"Failed to write output: {e}")

if __name__ == "__main__":
    main()
