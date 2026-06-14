# 🧠 Local RAG Knowledge Assistant

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![Python: 3.9+](https://img.shields.io/badge/Python-3.9+-blue.svg)](https://www.python.org/)
[![Framework: LangChain](https://img.shields.io/badge/Framework-LangChain-brightgreen.svg)](https://www.langchain.com/)
[![Database: FAISS](https://img.shields.io/badge/VectorDB-FAISS-orange.svg)](https://github.com/facebookresearch/faiss)
[![LLM: Ollama](https://img.shields.io/badge/LLM-Ollama-red.svg)](https://ollama.com/)
[![Privacy: 100% Offline](https://img.shields.io/badge/Privacy-100%25%20Offline-success.svg)](#)

A production-quality, enterprise-grade Retrieval-Augmented Generation (RAG) system running **100% locally and offline**. This application allows users to upload documents (PDFs, Word documents, text files), automatically parse and vectorize them using local embedding models, and query them using local Large Language Models (LLMs) with high-fidelity, page-level source citations.

No cloud APIs, no network requests, and zero data leakage.

---

## 📖 Project Overview

Enterprise knowledge management demands strict data privacy. The **Local RAG Knowledge Assistant** addresses this by executing the entire document processing, embedding generation, vector indexing, and language generation pipeline locally on the user's host machine. 

### Why Qwen2.5:3b?
By default, the assistant utilizes **Qwen2.5:3b** served via **Ollama**. Qwen2.5:3b provides state-of-the-art context window handling, instruction following, and multilingual support for a model of its parameter size, allowing users to experience fast token-streaming rates even on consumer-grade laptop CPUs.

---

## 🏗️ System Architecture

The project data flow maps raw documents to vectorized representation and schedules chat interactions:

```
DATA INGESTION PIPELINE:
                                 +--------------------+
                                 |  Raw Documents     |
                                 |  (PDF, DOCX, TXT)  |
                                 +---------+----------+
                                           |
                                           | (Ingestion & Chunking)
                                           v
                                 +--------------------+
                                 | Document Chunks    |
                                 +---------+----------+
                                           |
                                           | (BAAI/bge-small-en-v1.5)
                                           v
                                 +--------------------+
                                 | Vector Embeddings  |
                                 +---------+----------+
                                           |
                                           | (Serialization)
                                           v
                                 +--------------------+
                                 | Local FAISS DB     |
                                 | (data/vectorstore) |
                                 +---------+----------+

RAG RETRIEVAL & INFERENCE LOOP:
                                           |
                                           | (Index Query / Similarity Search)
                                           v
+------------------+             +--------------------+             +------------------+
|    User Query    | ----------> |  FAISS Retriever   | ----------> | Relevant Chunks  |
+------------------+             +--------------------+             +---------+--------+
                                                                              |
                                                                              | (Inject)
                                                                              v
+------------------+             +--------------------+             +------------------+
|  ChatOllama LLM  | <---------- |  Prompt Template   | <---------- |  System Prompt   |
|   (qwen2.5:3b)   |             | (Context + Query)  |             +------------------+
+--------+---------+             +--------------------+
         |
         | (Stream Tokens)
         v
+------------------+
|   Streamlit UI   |
| (Citation Mode)  |
+------------------+
```

---

## ✨ Key Features

*   **Multi-Format Document Ingestion**: Native parsing of `.pdf`, `.docx`, and `.txt` files.
*   **Recursive Chunking**: Smart paragraph slicing using character-based boundaries to preserve semantic cohesion.
*   **Local Vector Database**: Highly optimized memory-mapped FAISS index files saved directly to disk.
*   **LCEL Chain Pipelines**: Implemented with LangChain Expression Language (LCEL) to guarantee compatibility across modern LangChain packages.
*   **Enterprise Citation Mode**: Automatically lists document names, chunk indexes, and page offsets directly underneath each answer.
*   **Real-time Output Streaming**: Answers stream word-by-word into the chat interface for low-latency feedback.
*   **Interactive Sidebar Controls**: Configure settings (temperature, chunk size, top-k retrieval, embedding models) directly on the fly.

---

## 📂 Project Structure

```
RAG_Knowledge_Assistant/
├── config/
│   └── __init__.py         # Package initialization
├── data/
│   ├── documents/          # Input storage for raw PDFs, Word, & TXT files
│   └── vectorstore/        # Serialized local FAISS database index files
├── src/
│   ├── __init__.py
│   ├── ingestion.py        # Document parsing, metadata collection, & text splitters
│   ├── embeddings.py       # Thread-safe Singleton local embedding model manager
│   ├── vectorstore.py      # FAISS creation, additions, disk serialization, & retrieval
│   ├── llm.py              # Thread-safe Singleton Ollama model connector
│   └── chains.py           # LCEL-compiled document retrieval QA chains
├── tests/
│   ├── __init__.py
│   └── test_rag.py         # End-to-end integration verification script
├── ui/
│   ├── __init__.py
│   ├── streamlit_app.py    # Main Streamlit interface with Citation Mode CSS overrides
│   └── components/
│       └── __init__.py
├── .env.example            # Environment configuration template
├── requirements.txt        # Package dependencies list
└── README.md               # User manual and documentation
```

---

## 🚀 Installation & Setup

### Prerequisites
*   [Python 3.9+](https://www.python.org/downloads/)
*   [Ollama for Windows](https://ollama.com/download/windows)

### 1. Model Preparation
Download and launch Ollama, then open PowerShell and pull the designated models:
```powershell
# Pull the LLM
ollama pull qwen2.5:3b

# (Optional) Pull a model to run embeddings inside Ollama if preferred
ollama pull nomic-embed-text
```

### 2. Project Virtual Environment Setup
Open PowerShell or CMD inside the project directory:
```powershell
# Create virtual environment
python -m venv venv

# Activate virtual environment
# PowerShell:
.\venv\Scripts\Activate.ps1
# CMD:
.\venv\Scripts\activate.bat

# Install dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Environment Variable Setup
Copy the template configuration file to create `.env`:
```powershell
Copy-Item .env.example .env
```
Inside `.env`, you can customize models, URLs, or folder directories.

---

## 💻 Usage Guide

### Step 1: Run System Verification Tests
Test the full RAG pipeline end-to-end (ingesting a sample mock file, indexing, and querying) by running:
```powershell
python tests/test_rag.py
```

### Step 2: Start the Web UI
Launch the Streamlit dashboard:
```powershell
streamlit run ui/streamlit_app.py
```
A browser tab will automatically open at `http://localhost:8501`.

### Step 3: Indexing and Chatting
1.  **Drop Documents**: Upload your files in the sidebar. They will save in `data/documents/` and automatically build the FAISS vector database.
2.  **Ask Questions**: Type your prompt into the chat window. The system will retrieve relevant chunks, list sources, and stream responses.

---

## ❓ Example Questions

If testing the system with corporate policy documents, you can query:
*   *“What is the employee remote work policy described in the handbook?”*
*   *“Based on the contract, what are the payment terms and notice periods?”*
*   *“Compare the specifications of Project A versus Project B from the uploaded PDF drafts.”*

---

## 🔍 Citation Mode Details

Our professional Citation Mode ensures strict transparency:

### 1. Document References
A dedicated index card is rendered for every matching passage:
```
📄 employee_handbook.pdf | Chunk: 12 | Page: 4
```

### 2. Inline References & Source Footer
Directly underneath the streaming reply, a curated list maps sources:
```
Sources:
[1] employee_handbook.pdf (Chunk 12)
[2] NDA_template.docx (Chunk 2)
```

---

## 🖼️ Screenshots Section

Below is a conceptual layout of the RAG Knowledge Assistant:

```
+-------------------------------------------------------------------------+
| [🧠 Local RAG Assistant]                Active Model: [qwen2.5:3b]       |
+-------------------------------------------------------------------------+
| [Config]       |                                                        |
| URL: [127...]  |  Welcome to your Local RAG Knowledge Assistant         |
| Model: [qwen]  |  Upload documents on the left to start offline chat.   |
|                |                                                        |
| [Upload Files] |  User: What is the remote policy?                      |
| [Doc.pdf   [x]]|  Assistant: Employees can work remotely up to 3 days   |
|                |  per week. [1]                                         |
| [Buttons]      |                                                        |
| [Rebuild DB]   |  Sources:                                              |
| [Clear Chat]   |  [1] handbook.pdf (Chunk 4)                            |
|                |  v Show Reference Contexts                             |
+----------------+--------------------------------------------------------+
```

---

## 🛠️ Future Improvements

*   **Reranking Engine**: Integrate a local cross-encoder model (e.g., `BAAI/bge-reranker-large`) to optimize chunk relevance before sending text to the LLM.
*   **Hybrid Search**: Combine dense embeddings (FAISS) with sparse lexical search (BM25) to return highly accurate keyword matches.
*   **Memory Integration**: Implement conversational history buffers (`ConversationBufferWindowMemory`) to retain chat context across long sessions.
*   **Metadata Filtering**: Filter searches based on selected files, file types, or dates directly from the UI.

---

## 📄 License

Distributed under the MIT License. See `LICENSE` for more information.
