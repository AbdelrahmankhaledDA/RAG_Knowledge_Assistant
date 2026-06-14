import os
import sys
import logging
from pathlib import Path

# Add project root directory to Python path to support execution from any directory
sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.ingestion import load_directory, split_documents
from src.embeddings import load_embedding_model
from src.vectorstore import create_vectorstore, save_vectorstore, load_vectorstore
from src.llm import load_llm
from src.chains import build_retriever, build_rag_chain, ask_question

# Configure logging to console
logging.basicConfig(level=logging.WARNING, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger("RAGTest")

def main():
    print("=" * 60)
    print("STARTING LOCAL RAG SYSTEM INTEGRATION TEST")
    print("=" * 60)

    # 0. Setup directories and generate mock document if folder is empty
    docs_dir = Path("data/documents")
    docs_dir.mkdir(parents=True, exist_ok=True)
    
    # Search for files that are not system files or keeps
    existing_files = [f for f in docs_dir.iterdir() if f.is_file() and f.name != ".gitkeep"]
    if not existing_files:
        print("[*] No test files found in data/documents. Creating a sample test document...")
        sample_path = docs_dir / "sample_rag_test.txt"
        with open(sample_path, "w", encoding="utf-8") as f:
            f.write(
                "The RAG Knowledge Assistant is a project built with LangChain, FAISS, and Streamlit.\n"
                "It runs completely locally on Windows using Ollama as the LLM provider.\n"
                "The default model is qwen2.5:3b, which is highly efficient for general chat tasks.\n"
                "Embeddings are computed locally using sentence-transformers, specifically BAAI/bge-small-en-v1.5.\n"
                "This project does not require any OpenAI API keys, making it 100% private."
            )
        print(f"[*] Created sample document: {sample_path.name}")
    
    # 1. Load documents
    print("\n[1] Loading documents from data/documents/...")
    documents = load_directory(str(docs_dir))
    num_docs_loaded = len(documents)
    print(f"    -> Number of documents loaded: {num_docs_loaded}")
    
    if num_docs_loaded == 0:
        print("[!] No documents could be loaded. Aborting test.")
        return

    # 2. Split documents into chunks
    print("\n[2] Splitting documents into chunks...")
    chunks = split_documents(documents, chunk_size=1000, chunk_overlap=200)
    num_chunks_created = len(chunks)
    print(f"    -> Number of chunks created: {num_chunks_created}")
    
    if num_chunks_created == 0:
        print("[!] No chunks created. Aborting test.")
        return

    # 3. Create embeddings model
    print("\n[3] Initializing local embedding model (sentence-transformers: BAAI/bge-small-en-v1.5)...")
    embeddings = load_embedding_model("BAAI/bge-small-en-v1.5")
    print("    -> Embedding model loaded successfully.")

    # 4. Create FAISS vectorstore
    print("\n[4] Creating FAISS vectorstore...")
    vectorstore = create_vectorstore(chunks, embeddings)
    if not vectorstore:
        print("[!] Failed to create vectorstore. Aborting test.")
        return
    print("    -> FAISS vectorstore created successfully.")

    # 5. Save vectorstore
    print("\n[5] Saving vectorstore locally...")
    db_dir = "data/vectorstore"
    saved = save_vectorstore(vectorstore, db_dir)
    print(f"    -> Vectorstore saved to {db_dir}: {saved}")

    # 6. Load vectorstore
    print("\n[6] Loading vectorstore locally to verify serialization...")
    loaded_vectorstore = load_vectorstore(db_dir, embeddings)
    if not loaded_vectorstore:
        print("[!] Failed to load vectorstore from disk. Aborting test.")
        return
    print("    -> Vectorstore loaded successfully from disk.")

    # 7. Initialize qwen2.5:3b
    print("\n[7] Initializing Ollama ChatOllama model (qwen2.5:3b)...")
    try:
        llm = load_llm(model_name="qwen2.5:3b", base_url="http://localhost:11434", temperature=0.1)
        print("    -> ChatOllama initialized successfully.")
    except Exception as e:
        print(f"\n[!] Critical Error initializing LLM. Make sure Ollama is running.")
        print(f"    Details: {e}")
        return

    # 8. Build retriever
    print("\n[8] Building retriever (k=3)...")
    retriever = build_retriever(loaded_vectorstore, k=3)
    print("    -> Retriever built successfully.")

    # 9. Build RAG chain
    print("\n[9] Building RAG pipeline chain...")
    rag_chain = build_rag_chain(llm, retriever)
    print("    -> RAG chain built successfully.")

    # 10. Ask a sample question
    sample_question = "What embedding model is used in this project?"
    print(f"\n[10] Asking sample question: '{sample_question}'...")
    
    result = ask_question(rag_chain, sample_question)
    final_answer = result.get("answer", "No answer generated.")
    sources = result.get("sources", [])
    
    print("\n" + "=" * 60)
    print("TEST RESULTS SUMMARY")
    print("=" * 60)
    print(f"Number of documents loaded: {num_docs_loaded}")
    print(f"Number of chunks created:    {num_chunks_created}")
    print(f"Number of retrieved sources: {len(sources)}")
    print("-" * 60)
    print(f"Final answer:\n{final_answer}")
    print("-" * 60)
    
    print("Source filenames:")
    filenames = set(src.get("filename", "unknown") for src in sources)
    for fname in filenames:
        print(f" - {fname}")
    print("=" * 60)

if __name__ == "__main__":
    main()
