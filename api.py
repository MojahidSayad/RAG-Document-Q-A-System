"""
FastAPI backend for RAG system
Production-ready REST API with document management and query handling
"""

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from typing import Optional, List
import os
import logging
from datetime import datetime
import tempfile
import shutil
from pathlib import Path

from langchain_community.document_loaders import DirectoryLoader, PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_ollama import OllamaLLM
from langchain_classic.chains import RetrievalQA

# ---- Setup Logging ----
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ---- Initialize FastAPI ----
app = FastAPI(
    title="RAG API",
    description="Retrieval-Augmented Generation API for document Q&A",
    version="1.0.0"
)

# ---- Enable CORS ----
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---- Mount Static Files ----
# Serve static files from the current directory
current_dir = Path(__file__).parent
app.mount("/static", StaticFiles(directory=current_dir), name="static")

# ---- Configuration ----
DATA_DIR = r"C:\Users\sayad\OneDrive\Desktop\INITIALIZER\TD_RAG_+\data"
CHROMA_DB_DIR = "./chroma_db"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
K_RESULTS = 3
MODEL_NAME = "phi3"

# Create data directory if it doesn't exist
Path(DATA_DIR).mkdir(parents=True, exist_ok=True)

# ---- Global Variables ----
embeddings = None
vector_db = None
qa_chain = None
conversation_history = []

# ---- Pydantic Models ----
class QueryRequest(BaseModel):
    query: str
    use_source_docs: bool = False

class QueryResponse(BaseModel):
    answer: str
    sources: Optional[List[str]] = None
    timestamp: str

class UploadResponse(BaseModel):
    message: str
    files_uploaded: int

class HealthResponse(BaseModel):
    status: str
    rag_initialized: bool

# ---- Helper Functions ----
def initialize_rag():
    """Initialize the RAG system with current documents"""
    global embeddings, vector_db, qa_chain
    
    try:
        logger.info("Initializing RAG system...")
        
        # Check if documents exist
        pdf_files = list(Path(DATA_DIR).glob("**/*.pdf"))
        if not pdf_files:
            logger.warning("No PDF files found in data directory")
            return False
        
        logger.info(f"Found {len(pdf_files)} PDF files")
        
        # Load and process documents
        doc_loader = DirectoryLoader(
            DATA_DIR,
            glob="**/*.pdf",
            loader_cls=PyMuPDFLoader,
            show_progress=True
        )
        docs = doc_loader.load()
        logger.info(f"Loaded {len(docs)} documents")
        
        # Split documents
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP
        )
        chunks = text_splitter.split_documents(docs)
        logger.info(f"Created {len(chunks)} chunks")
        
        # Initialize embeddings
        embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        
        # Store in ChromaDB
        vector_db = Chroma.from_documents(
            documents=chunks,
            embedding=embeddings,
            persist_directory=CHROMA_DB_DIR
        )
        logger.info("ChromaDB initialized and populated")
        
        # Setup retriever and LLM
        retriever = vector_db.as_retriever(
            search_type="similarity",
            search_kwargs={"k": K_RESULTS}
        )
        llm = OllamaLLM(model=MODEL_NAME, temperature=0)
        
        # Create QA chain
        qa_chain = RetrievalQA.from_chain_type(
            llm=llm,
            chain_type="stuff",
            retriever=retriever,
            return_source_documents=True
        )
        
        logger.info("RAG system initialized successfully")
        return True
        
    except Exception as e:
        logger.error(f"Error initializing RAG: {str(e)}")
        return False

# ---- API Endpoints ----

@app.on_event("startup")
async def startup_event():
    """Initialize RAG system on startup"""
    initialize_rag()

@app.get("/health", response_model=HealthResponse)
def health_check():
    """Health check endpoint"""
    return {
        "status": "ok",
        "rag_initialized": qa_chain is not None
    }

@app.post("/query", response_model=QueryResponse)
def query_documents(request: QueryRequest):
    """Query the RAG system"""
    if qa_chain is None:
        raise HTTPException(
            status_code=503,
            detail="RAG system not initialized. Please upload documents first."
        )
    
    try:
        logger.info(f"Processing query: {request.query}")
        
        result = qa_chain.invoke({"query": request.query})
        
        sources = None
        if request.use_source_docs and "source_documents" in result:
            sources = [doc.metadata.get("source", "unknown") 
                      for doc in result["source_documents"]]
        
        # Store in conversation history
        conversation_history.append({
            "query": request.query,
            "answer": result["result"],
            "timestamp": datetime.now().isoformat()
        })
        
        return QueryResponse(
            answer=result["result"],
            sources=sources,
            timestamp=datetime.now().isoformat()
        )
        
    except Exception as e:
        logger.error(f"Error processing query: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/upload", response_model=UploadResponse)
async def upload_documents(files: List[UploadFile] = File(...)):
    """Upload PDF documents"""
    try:
        uploaded_count = 0
        
        for file in files:
            if file.filename.endswith('.pdf'):
                # Save file to data directory
                file_path = Path(DATA_DIR) / file.filename
                with open(file_path, "wb") as f:
                    shutil.copyfileobj(file.file, f)
                uploaded_count += 1
                logger.info(f"Uploaded: {file.filename}")
            else:
                logger.warning(f"Skipped non-PDF file: {file.filename}")
        
        if uploaded_count > 0:
            # Reinitialize RAG with new documents
            initialize_rag()
        
        return UploadResponse(
            message=f"Successfully uploaded {uploaded_count} PDF files",
            files_uploaded=uploaded_count
        )
        
    except Exception as e:
        logger.error(f"Error uploading files: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/conversation-history")
def get_conversation_history():
    """Get conversation history"""
    return {"history": conversation_history}

@app.delete("/conversation-history")
def clear_conversation_history():
    """Clear conversation history"""
    global conversation_history
    conversation_history = []
    return {"message": "Conversation history cleared"}

@app.get("/documents")
def list_documents():
    """List uploaded documents"""
    try:
        pdf_files = list(Path(DATA_DIR).glob("**/*.pdf"))
        documents = [str(f.name) for f in pdf_files]
        return {
            "count": len(documents),
            "documents": documents
        }
    except Exception as e:
        logger.error(f"Error listing documents: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

# ---- Root Endpoint ----
@app.get("/")
def root():
    """Root endpoint - redirect to UI"""
    return {
        "message": "RAG API is running",
        "docs": "/docs",
        "ui": "/index.html",
        "endpoints": {
            "health": "GET /health",
            "query": "POST /query",
            "upload": "POST /upload",
            "documents": "GET /documents",
            "history": "GET /conversation-history"
        }
    }

@app.get("/index.html")
def get_index():
    """Serve index.html"""
    index_path = Path(__file__).parent / "index.html"
    if index_path.exists():
        return FileResponse(index_path, media_type="text/html")
    else:
        raise HTTPException(status_code=404, detail="index.html not found")

if __name__ == "__main__":
    import uvicorn
    print("\n" + "="*50)
    print("🚀 RAG API Server Starting...")
    print("="*50)
    print("\n📱 Access the API at:")
    # print("   • Web UI:    http://localhost:8000/index.html")
    print("   • Web UI:    http://localhost:8000/index.html")
    print("   • API Docs:  http://localhost:8000/docs")
    print("   • API Base:  http://localhost:8000")
    print("\n💻 Or use the machine IP for remote access")
    print("="*50 + "\n")
    uvicorn.run(app, host="127.0.0.1", port=8000)

