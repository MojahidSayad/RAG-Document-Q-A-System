# RAG Document Q&A System - Production Setup

A production-ready **Retrieval-Augmented Generation (RAG)** system with FastAPI backend and modern web UI.

## Features

✅ **REST API** - Query documents via HTTP endpoints  
✅ **Web UI** - Interactive interface for document upload and Q&A  
✅ **Document Management** - Upload/manage PDFs dynamically  
✅ **Conversation History** - Track all queries and answers  
✅ **CORS Support** - Enable cross-origin requests  
✅ **Error Handling** - Comprehensive logging and error responses  
✅ **Health Checks** - System status monitoring  

## Project Structure

```
TD_RAG_+/
├── main.py                 # Original CLI version
├── api.py                  # FastAPI backend (NEW)
├── index.html              # Web UI (NEW)
├── requirements.txt        # Python dependencies
├── data/                   # PDF documents folder
├── chroma_db/              # Vector database (auto-created)
└── README.md              # This file
```

## Quick Start

### 1. Install Dependencies

```powershell
cd c:\Users\sayad\OneDrive\Desktop\INITIALIZER\TD_RAG_+
(Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned) ; (& .\.venv\Scripts\Activate.ps1)
pip install -r requirements.txt
```

### 2. Ensure Ollama is Running

```powershell
ollama serve
```

In another terminal, pull the model:
```powershell
ollama pull llama3
```

### 3. Start the FastAPI Server

```powershell
(Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned) ; (& .\.venv\Scripts\Activate.ps1)
python api.py
```

The server will start at: **http://localhost:8000**

### 4. Access the Web UI

Open your browser and go to: **http://localhost:8000/index.html**

Or use the API directly at: **http://localhost:8000/docs**

## API Endpoints

### Health Check
```bash
GET /health
```
Response:
```json
{
  "status": "ok",
  "rag_initialized": true
}
```

### Query Documents
```bash
POST /query
Content-Type: application/json

{
  "query": "What is the main topic?",
  "use_source_docs": true
}
```

### Upload Documents
```bash
POST /upload
Content-Type: multipart/form-data

files: [document1.pdf, document2.pdf]
```

### Get Conversation History
```bash
GET /conversation-history
```

### List Documents
```bash
GET /documents
```

## Usage Examples

### Using cURL

```bash
# Query documents
curl -X POST "http://localhost:8000/query" \
  -H "Content-Type: application/json" \
  -d '{"query": "What is this document about?"}'

# Upload documents
curl -X POST "http://localhost:8000/upload" \
  -F "files=@document1.pdf" \
  -F "files=@document2.pdf"

# Check health
curl "http://localhost:8000/health"
```

### Using Python

```python
import requests

api_url = "http://localhost:8000"

# Query
response = requests.post(
    f"{api_url}/query",
    json={"query": "Summarize the main points"}
)
print(response.json()["answer"])

# Upload
with open("document.pdf", "rb") as f:
    files = {"files": f}
    response = requests.post(f"{api_url}/upload", files=files)
    print(response.json())
```

## Web UI Features

- 📤 **Upload PDFs** - Drag and drop or select files
- 🔍 **Ask Questions** - Query your documents
- 📝 **View History** - See all previous queries
- ℹ️ **System Status** - Monitor RAG status
- 📄 **Document List** - See uploaded documents
- 🔗 **Source References** - Get document sources for answers

## Configuration

Edit settings in `api.py`:

```python
DATA_DIR = r"C:\Users\sayad\OneDrive\Desktop\INITIALIZER\TD_RAG_+\data"
CHROMA_DB_DIR = "./chroma_db"
CHUNK_SIZE = 1000                    # Document chunk size
CHUNK_OVERLAP = 200                  # Overlap between chunks
K_RESULTS = 3                        # Number of relevant documents to retrieve
MODEL_NAME = "llama3"                # Ollama model to use
```

## Troubleshooting

### API Won't Start
```
Error: Address already in use
Solution: Change port in api.py
uvicorn.run(app, host="0.0.0.0", port=8001)
```

### No Documents Found
```
Ensure PDFs are in: C:\Users\sayad\OneDrive\Desktop\INITIALIZER\TD_RAG_+\data\
Or use the Web UI to upload documents
```

### Ollama Connection Error
```
Make sure Ollama is running:
ollama serve (in separate terminal)
```

### CORS Errors in Browser
```
The API already has CORS enabled for all origins
Check browser console for specific errors
```

## Production Deployment

### Docker (Optional)

Create `Dockerfile`:
```dockerfile
FROM python:3.11
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .
CMD ["python", "api.py"]
```

Build and run:
```bash
docker build -t rag-api .
docker run -p 8000:8000 rag-api
```

### Environment Variables

Create `.env` file:
```
DATA_DIR=./data
CHROMA_DB_DIR=./chroma_db
OLLAMA_MODEL=llama3
```

## Next Steps

1. **Database Integration** - Add PostgreSQL for persistent storage
2. **User Authentication** - Add login/API keys
3. **Advanced Retrieval** - Implement hybrid search, reranking
4. **Monitoring** - Add metrics and performance tracking
5. **Caching** - Cache embeddings and results
6. **Async Tasks** - Implement background document processing

## Support

For issues or questions, check:
- API Docs: http://localhost:8000/docs
- ReDoc: http://localhost:8000/redoc
- index.html: http://localhost:8000/index.html
- Logs in terminal output

---

