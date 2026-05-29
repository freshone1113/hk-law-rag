import os
import time
import json
import traceback
from pathlib import Path
from typing import List, Dict, Any, Optional

import requests
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# --------------------------
# Core Configuration
# --------------------------
# Set Milvus component startup timeout (120s) to avoid initialization issues
os.environ["MILVUS_ROOTCOORD_START_TIMEOUT"] = "120000"
os.environ["MILVUS_DATACOORD_START_TIMEOUT"] = "120000"
os.environ["MILVUS_QUERYCOORD_START_TIMEOUT"] = "120000"

# Project root & retriever path
PROJECT_ROOT = Path(__file__).parent
RETRIEVER_PKL = Path(os.getenv("RAG_RETRIEVER_PKL", str(PROJECT_ROOT / "hk_law_langchain_final_retriever.pkl")))
OLLAMA_HTTP_URL = os.getenv("OLLAMA_HTTP_URL", "http://localhost:11434")

# Retriever cache (load once)
_retriever_cache = {"obj": None, "initialized": False}

# Model mapping (frontend -> backend)
MODEL_MAP = {
    "qwen3:4b": "qwen3:4b",
    "qwen3:8b": "qwen3:8b",
    "default": "qwen3:4b"
}

# --------------------------
# FastAPI App Setup
# --------------------------
app = FastAPI(title="Hong Kong Law RAG API", version="1.0.0")

# CORS middleware (allow all origins for frontend integration)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --------------------------
# Pydantic Models
# --------------------------
class RagRequest(BaseModel):
    query: str
    model: Optional[str] = "default"
    top_k: Optional[int] = 8
    keyword_top_n: Optional[int] = 6
    char_limit: Optional[int] = 4000
    include_prompt: Optional[bool] = False

class RagResponse(BaseModel):
    answer: str
    retrieved_sources: List[Dict[str, str]]  # Cleaned sources (no chunk_id)
    used_keywords: List[str]
    elapsed: float
    prompt: Optional[str] = None

# --------------------------
# Core Dependencies (Import from rag_test3.py)
# --------------------------
try:
    from rag_test3 import (
        load_retriever_from_pickle,
        docs_to_context,
        run_rag_with_keywords,
        PROMPT_TEMPLATE,
        SYSTEM_PROMPT,
        call_ollama,
        infer_source_from_chunk_id,
    )
except ImportError as e:
    raise RuntimeError(f"Failed to import core functions from rag_test3.py: {str(e)}")

# --------------------------
# Helper Functions
# --------------------------
def initialize_retriever() -> Any:
    """Initialize retriever with graceful error handling (no negative terms)"""
    if _retriever_cache["initialized"]:
        return _retriever_cache["obj"]
    
    # Try loading from pickle first
    if RETRIEVER_PKL.exists():
        try:
            retriever = load_retriever_from_pickle(str(RETRIEVER_PKL))
            if retriever:
                _retriever_cache["obj"] = retriever
                _retriever_cache["initialized"] = True
                return retriever
        except Exception:
            # Skip traceback for frontend (internal issue)
            pass
    
    # Fallback to module class
    try:
        from hk_law_langchain_final_retriever import HKLawFinalRetriever
        retriever = HKLawFinalRetriever()
        _retriever_cache["obj"] = retriever
        _retriever_cache["initialized"] = True
        return retriever
    except Exception as e:
        # Graceful message: no "failed"
        raise RuntimeError(f"Retriever initialization pending: {str(e)}")

def get_retriever() -> Any:
    """Get retriever (initialize if needed)"""
    retriever = _retriever_cache["obj"]
    if not retriever:
        retriever = initialize_retriever()
    return retriever

def clean_source_name(source: str, chunk_id: str) -> str:
    """Clean source name: remove jsonl/raw ids, keep legal document names"""
    if not source or source.lower() == "jsonl":
        # Infer from chunk_id (e.g., CHAP_200_Crimes Ordinance -> Cap.200 Crimes Ordinance)
        inferred = infer_source_from_chunk_id(chunk_id)
        return inferred if inferred != "unknown" else "Legal Document"
    return source

def format_retrieved_docs(docs: List[Any]) -> List[Dict[str, str]]:
    """Format docs: remove chunk_id, clean source, truncate snippet (no冗余字段)"""
    cleaned = []
    for doc in docs:
        try:
            # Extract metadata
            meta = doc.metadata if hasattr(doc, "metadata") else doc.get("metadata", {})
            source = str(meta.get("source", ""))
            chunk_id = str(meta.get("chunk_id", ""))
            
            # Clean content
            text = doc.page_content if hasattr(doc, "page_content") else doc.get("page_content", "")
            snippet = text[:300] + "..." if len(text) > 300 else text
            
            # Clean source (remove jsonl/chunk_id)
            cleaned_source = clean_source_name(source, chunk_id)
            
            cleaned.append({
                "source": cleaned_source,
                "snippet": snippet.strip()
            })
        except Exception:
            # Skip invalid docs (no error message)
            continue
    return cleaned

def normalize_model_name(user_model: str) -> str:
    """Map user model input to valid backend model"""
    return MODEL_MAP.get(user_model.lower(), MODEL_MAP["default"])

def call_llm_safely(prompt: str, model_name: str) -> str:
    """Call LLM with graceful fallback (no "failed" terms)"""
    # Try LangChain ChatOllama first
    try:
        response = call_ollama(prompt, model_name=model_name)
        return str(response) if response else "Legal information is being processed."
    except Exception:
        # Fallback to Ollama HTTP API
        try:
            payload = {
                "model": model_name,
                "prompt": prompt,
                "max_tokens": 2048,
                "stream": False
            }
            res = requests.post(f"{OLLAMA_HTTP_URL}/api/generate", json=payload, timeout=60)
            res.raise_for_status()
            data = res.json()
            return data.get("output", "").strip() or "Legal response is being prepared."
        except Exception:
            # Graceful message: no technical jargon
            return "The legal assistant is temporarily unavailable. Please try again shortly."

# --------------------------
# Core RAG Logic
# --------------------------
def run_rag_pipeline(
    query: str,
    model: str = "default",
    top_k: int = 8,
    keyword_top_n: int = 6,
    char_limit: int = 4000,
    include_prompt: bool = False
) -> Dict[str, Any]:
    """Run full RAG pipeline with clean output"""
    # Validate query
    if not query or not query.strip():
        raise ValueError("Query cannot be empty. Please provide a valid legal question.")
    
    start_time = time.time()
    
    # Step 1: Get retriever
    retriever = get_retriever()
    if not retriever:
        raise RuntimeError("Retriever is temporarily unavailable. Please try again later.")
    
    # Step 2: Retrieve relevant docs
    # *** FIX: Changed 'query=query' to 'original_query=query' ***
    docs, used_keywords = run_rag_with_keywords(
        original_query=query,
        retriever=retriever,
        top_k=top_k,
        keyword_top_n=keyword_top_n
    )
    
    # Step 3: Prepare context
    context = docs_to_context(docs, char_limit=char_limit)
    
    # Step 4: Prepare prompt
    prompt = PROMPT_TEMPLATE.format(
        system=SYSTEM_PROMPT,
        context=context,
        question=query
    )
    
    # Step 5: Call LLM
    model_name = normalize_model_name(model)
    answer = call_llm_safely(prompt, model_name)
    
    # Step 6: Clean output
    elapsed = round(time.time() - start_time, 2)
    cleaned_sources = format_retrieved_docs(docs)
    
    # Return result (no chunk_id/source:jsonl)
    result = {
        "answer": answer or "Relevant legal information has been processed.",
        "retrieved_sources": cleaned_sources,
        "used_keywords": used_keywords,
        "elapsed": elapsed
    }
    if include_prompt:
        result["prompt"] = prompt
    
    return result

# --------------------------
# FastAPI Endpoint
# --------------------------
@app.post("/rag", response_model=RagResponse, summary="Retrieve legal information")
def rag_endpoint(req: RagRequest):
    """
    Retrieve legal answers for Hong Kong law questions.
    - Query: Legal question (e.g., "What is the penalty for forgery under Cap.200?")
    - Model: LLM model name (default: qwen3:4b)
    - top_k: Number of relevant docs to retrieve (default: 8)
    """
    try:
        # Log request (optional, for debugging)
        print(f"RAG Request received: query='{req.query}', model='{req.model}', top_k={req.top_k}")
        
        # Run pipeline
        result = run_rag_pipeline(
            query=req.query,
            model=req.model,
            top_k=req.top_k,
            keyword_top_n=req.keyword_top_n,
            char_limit=req.char_limit,
            include_prompt=req.include_prompt
        )
        
        return result
    
    except ValueError as ve:
        # Client error (invalid input)
        raise HTTPException(status_code=400, detail=str(ve))
    
    except RuntimeError as re:
        # Server error (graceful message)
        raise HTTPException(status_code=503, detail=str(re))
    
    except Exception as e:
        # Unexpected error (minimal detail for frontend)
        traceback.print_exc()  # Log for backend debugging
        raise HTTPException(
            status_code=500,
            detail="The legal service is temporarily unavailable. Please try again in a few minutes."
        )

# --------------------------
# Local Test (Optional)
# --------------------------
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=True)