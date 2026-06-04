import os
from langchain_community.document_loaders import DirectoryLoader, PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_ollama import OllamaLLM
from langchain_classic.chains import RetrievalQA

# --- 1. Ingestion Pipeline ---
print("Loading and splitting documents...")
doc_loader = DirectoryLoader(
    r"C:\Users\sayad\OneDrive\Desktop\INITIALIZER\TD_RAG_+\data",
 
    glob="**/*.pdf",
    loader_cls=PyMuPDFLoader,
    show_progress=True
)
docs = doc_loader.load()

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)
chunks = text_splitter.split_documents(docs)

# Initialize Embeddings
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

# Store in ChromaDB
print("Embedding chunks and storing in ChromaDB...")
vector_db = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory="./chroma_db"
)
print("Data embedded and saved to './chroma_db'.")

# --- 2. Retrieval-Augmented Generation Setup ---

# Set up the Retriever
retriever = vector_db.as_retriever(search_type="similarity", search_kwargs={"k": 3})

# Setup Ollama (Free local LLM)
llm = OllamaLLM(model="llama3", temperature=0)

# Create the RetrievalQA chain using langchain_classic
qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    chain_type="stuff",
    retriever=retriever,
    return_source_documents=True
)

# --- 3. Dynamic User Interaction ---
user_query = input("Please enter your question: ")

# Invoke the chain
result = qa_chain.invoke({"query": user_query})

print("\nAnswer:", result["result"])


