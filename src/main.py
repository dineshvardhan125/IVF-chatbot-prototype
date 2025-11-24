import os
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional, Dict, Any

try:
    from src.rag_pipeline import rag_service
    from src.logger import logger
except ImportError:
    from rag_pipeline import rag_service
    from logger import logger

app = FastAPI(title="IVF Chatbot API", version="1.0.0")

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Request Models
class ChatRequest(BaseModel):
    query: str
    top_k: Optional[int] = 5

class ChatResponse(BaseModel):
    query: str
    answer: str
    retrieved: List[Dict[str, Any]]
    latency_s: float

# Initialize RAG on startup
@app.on_event("startup")
async def startup_event():
    logger.info("Starting up API...")
    try:
        rag_service.initialize()
    except Exception as e:
        logger.error(f"Failed to initialize RAG service: {e}")

# API Endpoints
@app.post("/api/chat", response_model=ChatResponse)
async def chat_endpoint(request: ChatRequest):
    try:
        logger.info(f"Received query: {request.query}")
        response = rag_service.answer_query(request.query, topk=request.top_k)
        return response
    except Exception as e:
        logger.error(f"Error processing query: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
async def health_check():
    return {"status": "ok"}

# Mount static files (Frontend)
# Ensure static directory exists
static_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "static")
if not os.path.exists(static_dir):
    os.makedirs(static_dir)

app.mount("/", StaticFiles(directory=static_dir, html=True), name="static")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("src.main:app", host="0.0.0.0", port=8000, reload=True)
