# src/rag_pipeline.py
import json
import time
import os
from typing import List, Dict, Any, Optional, Tuple
import numpy as np
from pathlib import Path

try:
    from config import settings
    from logger import logger
except ImportError:
    from src.config import settings
    from src.logger import logger

# Try FAISS
try:
    import faiss
    HAS_FAISS = True
except ImportError:
    HAS_FAISS = False

# HF fallback
try:
    from transformers import pipeline
    HF_AVAILABLE = True
except ImportError:
    HF_AVAILABLE = False

# OpenAI
try:
    import openai
except ImportError:
    openai = None

# Gemini
try:
    import google.generativeai as genai
except ImportError:
    genai = None

class RAGService:
    def __init__(self):
        self.embed_model = None
        self.index = None
        self.metas = []
        self.hf_gen = None
        self._initialized = False

    def initialize(self):
        """Load resources if not already loaded."""
        if self._initialized:
            return

        logger.info("Initializing RAG Service...")
        logger.info(f"USE_GEMINI: {settings.USE_GEMINI}")
        logger.info(f"USE_OPENAI: {settings.USE_OPENAI}")
        
        if settings.USE_GEMINI:
            logger.info(f"Primary Model: Gemini ({settings.GEMINI_MODEL})")
            if genai:
                genai.configure(api_key=settings.GEMINI_API_KEY)
        elif settings.USE_OPENAI:
             logger.info(f"Primary Model: OpenAI ({settings.OPENAI_MODEL})")
        else:
             logger.info(f"Primary Model: HuggingFace ({settings.HF_MODEL_NAME})")
        
        # Load Embedding Model
        from sentence_transformers import SentenceTransformer
        self.embed_model = SentenceTransformer(settings.EMBED_MODEL_NAME)
        
        # Load Index
        if HAS_FAISS and settings.FAISS_INDEX_PATH.exists():
            logger.info(f"Loading FAISS index from {settings.FAISS_INDEX_PATH}")
            self.index = faiss.read_index(str(settings.FAISS_INDEX_PATH))
        elif settings.SKLEARN_INDEX_PATH.exists():
            logger.info(f"Loading sklearn index from {settings.SKLEARN_INDEX_PATH}")
            import pickle
            with open(settings.SKLEARN_INDEX_PATH, "rb") as f:
                self.index = pickle.load(f)
        else:
            logger.warning("No index found. Retrieval will fail.")
            self.index = None

        # Load Metadata
        if settings.METADATA_PATH.exists():
            logger.info(f"Loading metadata from {settings.METADATA_PATH}")
            with open(settings.METADATA_PATH, "r", encoding="utf-8") as f:
                for line in f:
                    self.metas.append(json.loads(line))
        else:
            logger.warning("No metadata found.")

        # Load Generator (HF Fallback)
        if HF_AVAILABLE and not settings.USE_OPENAI:
            logger.info(f"Loading HF model: {settings.HF_MODEL_NAME}")
            self.hf_gen = pipeline("text2text-generation", model=settings.HF_MODEL_NAME, device=-1)
            
        self._initialized = True
        logger.info("RAG Service initialized.")

    def is_high_risk(self, query: str) -> bool:
        q = query.lower()
        for kw in settings.RISK_KEYWORDS:
            if kw in q:
                return True
        return False

    def check_chitchat(self, query: str) -> Optional[str]:
        """Check for common chit-chat phrases and return a canned response."""
        q = query.lower().strip()
        
        # Greetings
        greetings = ["hi", "hello", "hey", "good morning", "good afternoon", "good evening", "greetings"]
        if any(q == g or q.startswith(g + " ") for g in greetings):
            return "Hello! I am your IVF Assistant. How can I help you today?"

        # Gratitude
        gratitude = ["thanks", "thank you", "thx", "thanks a lot"]
        if any(q == g or q.startswith(g + " ") for g in gratitude):
            return "You're welcome! Let me know if you have any other questions."

        # Farewells
        farewells = ["bye", "goodbye", "see you", "cya"]
        if any(q == g or q.startswith(g + " ") for g in farewells):
            return "Goodbye! Take care."
            
        # Identity
        if "who are you" in q or "what are you" in q:
            return "I am an AI assistant designed to help answer questions about IVF based on clinical documents."

        return None

    def retrieve(self, query: str, topk: int = settings.TOP_K) -> List[Dict[str, Any]]:
        if not self._initialized:
            self.initialize()
            
        if self.embed_model is None or self.index is None or not self.metas:
            logger.error("Resources not available for retrieval.")
            return []

        q_emb = self.embed_model.encode([query], convert_to_numpy=True)
        q_emb = q_emb.astype("float32")
        
        # Normalize query if using cosine similarity (inner product)
        if HAS_FAISS:
            faiss.normalize_L2(q_emb)
            D, I = self.index.search(q_emb, topk)
            scores = D[0]
            idxs = I[0]
        else:
            # sklearn fallback
            # normalize
            norm = np.linalg.norm(q_emb, axis=1, keepdims=True)
            q_emb = q_emb / np.where(norm == 0, 1, norm)
            
            distances, idxs = self.index.kneighbors(q_emb, n_neighbors=topk)
            scores = 1 - distances[0] # convert distance to similarity
            idxs = idxs[0]

        results = []
        for score, i in zip(scores, idxs):
            if i < 0 or i >= len(self.metas):
                continue
            m = self.metas[int(i)]
            results.append({
                "score": float(score),
                "chunk_id": m.get("chunk_id"),
                "parent_id": m.get("parent_id"),
                "text": m.get("text")
            })
            
        return self._dedupe_by_parent(results)

    def _dedupe_by_parent(self, results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        seen = set()
        out = []
        for r in results:
            pid = r.get("parent_id")
            if pid in seen:
                continue
            seen.add(pid)
            out.append(r)
        return out

    def generate_answer(self, prompt: str) -> str:
        # Try Gemini first
        if settings.USE_GEMINI and genai:
            try:
                model = genai.GenerativeModel(settings.GEMINI_MODEL)
                # Gemini doesn't use system messages in the same way, usually just part of the prompt
                # But we can use the prompt as is since it contains instructions
                resp = model.generate_content(prompt)
                return resp.text.strip()
            except Exception as e:
                logger.error(f"Gemini generation failed: {e}")
                # Fall through to OpenAI

        # Try OpenAI next
        if settings.USE_OPENAI and openai:
            try:
                # Initialize client (v1+ style)
                client = openai.OpenAI(api_key=settings.OPENAI_API_KEY)
                resp = client.chat.completions.create(
                    model=settings.OPENAI_MODEL,
                    messages=[
                        {"role": "system", "content": "You are a concise clinical information assistant."},
                        {"role": "user", "content": prompt}
                    ],
                    temperature=0.0,
                    max_tokens=200
                )
                # Access response attributes (v1+ style)
                return resp.choices[0].message.content.strip()
            except Exception as e:
                logger.error(f"OpenAI generation failed: {e}")
                # Fall through to HF fallback

        # Fallback to HF if available
        if HF_AVAILABLE and self.hf_gen is None:
            logger.info(f"Loading HF model for fallback: {settings.HF_MODEL_NAME}")
            self.hf_gen = pipeline("text2text-generation", model=settings.HF_MODEL_NAME, device=-1)
        
        if self.hf_gen:
            return self._generate_hf(prompt)
            
        return "No generation model available."

    def _generate_hf(self, prompt: str) -> str:
        if not self.hf_gen:
            return "No HF model loaded."
        out = self.hf_gen(prompt, max_length=200, do_sample=False, no_repeat_ngram_size=3, early_stopping=True)
        return out[0]["generated_text"].strip()

    def answer_query(self, query: str, topk: int = settings.TOP_K) -> Dict[str, Any]:
        # Safety check
        if self.is_high_risk(query):
            return {
                "query": query,
                "answer": "This is a medical concern. Please contact your clinic or emergency services immediately.",
                "retrieved": [],
                "latency_s": 0.0
            }

        # Chit-Chat check removed (handled by LLM fallback)

        t0 = time.time()
        retrieved = self.retrieve(query, topk=topk)
        
        # Determine if we have valid context
        has_context = False
        if retrieved and retrieved[0]["score"] >= settings.CONFIDENCE_THRESHOLD:
            has_context = True

        if not has_context:
            # Fallback / Chit-Chat Prompt
            # We let the LLM handle greetings or general questions, but refuse medical queries without context.
            prompt = f"""You are a helpful IVF clinical assistant.
User Query: {query}

Instructions:
- If this is a greeting (e.g. "hi", "hello") or casual conversation, reply politely.
- If this is a question about your identity, explain you are an AI assistant for IVF information.
- If this is a medical or clinical question, politely state that you do not have enough information in your reference documents to answer it.
- Do NOT hallucinate or make up medical information.
"""
            answer = self.generate_answer(prompt)
            
            return {
                "query": query,
                "answer": answer,
                "retrieved": retrieved if retrieved else [],
                "latency_s": time.time() - t0
            }

        # Build RAG Prompt (High Confidence)
        passages = []
        used_ids = []
        total_chars = 0
        char_limit = 1500
        
        for r in retrieved:
            chunk_text = r["text"].strip()
            if total_chars + len(chunk_text) > char_limit:
                break
            passages.append(f"[{r['chunk_id']}] {chunk_text}")
            used_ids.append(r["chunk_id"])
            total_chars += len(chunk_text)
            
        passages_block = "\n\n".join(passages)
        
        prompt_template = """You are a concise clinical information assistant. Use ONLY the PASSAGES provided to answer the user's question.
If the answer is not contained in the passages, reply exactly: "I don't know — please consult clinic staff."

Rules:
- Answer in <= 3 sentences.
- Do NOT repeat passages verbatim.
- Append a final line: Sources: <comma-separated chunk_ids>

PASSAGES:
{passages}

Question: {query}

Answer:
"""
        prompt = prompt_template.format(passages=passages_block, query=query)
        
        answer = self.generate_answer(prompt)
        
        # Ensure Sources line
        if "Sources:" not in answer:
            src_line = "Sources: " + ", ".join(used_ids) if used_ids else "Sources:"
            answer = answer.strip() + "\n\n" + src_line
            
        t1 = time.time()
        return {
            "query": query,
            "answer": answer,
            "retrieved": retrieved,
            "latency_s": t1 - t0
        }

# Singleton instance for easy import
rag_service = RAGService()

def answer_query(query: str, topk: int = settings.TOP_K) -> Dict[str, Any]:
    """Wrapper for backward compatibility and CLI."""
    return rag_service.answer_query(query, topk)

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("query", help="Question in quotes")
    p.add_argument("--k", type=int, default=settings.TOP_K)
    args = p.parse_args()
    
    print(json.dumps(answer_query(args.query, topk=args.k), ensure_ascii=False, indent=2))
