import os
import sys
from pathlib import Path
import streamlit as st

# Add the project root directory to the python path
sys.path.append(str(Path(__file__).resolve().parent.parent))

# Import local modules
from src.ingestion import load_directory, split_documents
from src.embeddings import load_embedding_model
from src.vectorstore import create_vectorstore, save_vectorstore, load_vectorstore, similarity_search
from src.llm import generate_response

# Configure page settings
st.set_page_config(
    page_title="Local RAG Knowledge Assistant",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------------------------------------------------
# 1. Custom CSS Theme & Styles (Premium Dark-Space Theme)
# ---------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif;
    }

    .stApp {
        background: radial-gradient(circle at top right, #1e1b4b, #0f172a 60%);
        color: #f8fafc;
    }

    /* Glassmorphism Sidebar */
    [data-testid="stSidebar"] {
        background-color: rgba(15, 23, 42, 0.7) !important;
        backdrop-filter: blur(12px);
        border-right: 1px solid rgba(255, 255, 255, 0.05);
    }

    /* Header styling */
    .main-title {
        font-size: 2.6rem;
        font-weight: 700;
        background: linear-gradient(135deg, #a78bfa, #6366f1, #3b82f6);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.1rem;
        letter-spacing: -0.05rem;
    }

    .sub-title {
        font-size: 1.0rem;
        color: #94a3b8;
        margin-bottom: 2rem;
    }

    /* Custom cards for sources */
    .source-card {
        background: rgba(30, 41, 59, 0.45);
        border: 1px solid rgba(99, 102, 241, 0.2);
        border-radius: 12px;
        padding: 1rem;
        margin-bottom: 0.8rem;
        transition: all 0.3s ease;
    }

    .source-card:hover {
        border-color: rgba(99, 102, 241, 0.6);
        box-shadow: 0 4px 15px rgba(99, 102, 241, 0.15);
        transform: translateY(-1px);
    }

    .source-header {
        font-weight: 600;
        color: #818cf8;
        font-size: 0.85rem;
        margin-bottom: 0.5rem;
        display: flex;
        justify-content: space-between;
    }

    .source-content {
        font-size: 0.85rem;
        color: #cbd5e1;
        line-height: 1.45;
        white-space: pre-wrap;
    }

    /* Button adjustments */
    .stButton>button {
        width: 100%;
        background: linear-gradient(135deg, #4f46e5, #3b82f6) !important;
        color: white !important;
        border: none !important;
        border-radius: 8px !important;
        padding: 0.5rem 1rem !important;
        font-weight: 600 !important;
        transition: all 0.2s ease !important;
    }

    .stButton>button:hover {
        transform: scale(1.01) !important;
        box-shadow: 0 4px 12px rgba(79, 70, 229, 0.35) !important;
    }
    
    /* Document label pill in sidebar */
    .doc-pill {
        background: rgba(255, 255, 255, 0.05);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 8px;
        padding: 0.4rem 0.6rem;
        margin-bottom: 0.4rem;
        font-size: 0.85rem;
        display: flex;
        justify-content: space-between;
        align-items: center;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# ---------------------------------------------------------
# 2. File & Folder Setup
# ---------------------------------------------------------
DOCS_DIR = Path("data/documents")
VECTOR_DB_DIR = Path("data/vectorstore")

DOCS_DIR.mkdir(parents=True, exist_ok=True)
VECTOR_DB_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------
# 3. Sidebar Layout & Options
# ---------------------------------------------------------
st.sidebar.markdown("<h2 style='color: #818cf8; font-weight: 600; margin-bottom: 1rem;'>⚙️ Configuration</h2>", unsafe_allow_html=True)

# Model configuration options
ollama_url = st.sidebar.text_input("Ollama Base URL", value="http://localhost:11434")
llm_model = st.sidebar.text_input("LLM Model (Ollama)", value="qwen2.5:3b")
embedding_model = st.sidebar.text_input("Embedding Model (HF)", value="BAAI/bge-small-en-v1.5")

# Parameter Sliders
st.sidebar.markdown("<hr style='margin: 1rem 0; opacity: 0.15;'/>", unsafe_allow_html=True)
st.sidebar.markdown("<h4 style='color: #f1f5f9;'>Chunking Settings</h4>", unsafe_allow_html=True)
chunk_size = st.sidebar.slider("Chunk Size", min_value=200, max_value=2000, value=1000, step=100)
chunk_overlap = st.sidebar.slider("Chunk Overlap", min_value=0, max_value=500, value=200, step=50)

st.sidebar.markdown("<hr style='margin: 1rem 0; opacity: 0.15;'/>", unsafe_allow_html=True)
st.sidebar.markdown("<h4 style='color: #f1f5f9;'>Retrieval & Generation</h4>", unsafe_allow_html=True)
top_k = st.sidebar.slider("Retrieve Top-K Chunks", min_value=1, max_value=10, value=4, step=1)
temperature = st.sidebar.slider("Temperature", min_value=0.0, max_value=1.2, value=0.2, step=0.1)

# File uploader
st.sidebar.markdown("<hr style='margin: 1rem 0; opacity: 0.15;'/>", unsafe_allow_html=True)
st.sidebar.markdown("<h4 style='color: #f1f5f9;'>Upload Documents</h4>", unsafe_allow_html=True)
uploaded_files = st.sidebar.file_uploader(
    "Support: PDF, DOCX, TXT", 
    type=["pdf", "docx", "txt"], 
    accept_multiple_files=True,
    label_visibility="collapsed"
)

# ---------------------------------------------------------
# 4. Session State & Vector Store Loading
# ---------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state["messages"] = []

if "vectorstore" not in st.session_state:
    st.session_state["vectorstore"] = None

# Automatically attempt to load vectorstore on startup if files exist on disk
db_files_exist = (VECTOR_DB_DIR / "index.faiss").exists() and (VECTOR_DB_DIR / "index.pkl").exists()
if st.session_state["vectorstore"] is None and db_files_exist:
    try:
        embeddings = load_embedding_model(embedding_model)
        st.session_state["vectorstore"] = load_vectorstore(str(VECTOR_DB_DIR), embeddings)
    except Exception as e:
        st.sidebar.error(f"Failed to auto-load vectorstore: {e}")


# ---------------------------------------------------------
# 5. Core Ingestion & Rebuild Logic
# ---------------------------------------------------------
def build_vector_store():
    """Reads documents from disk, chunks them, vectorizes, and saves the FAISS index."""
    try:
        # Load documents
        documents = load_directory(str(DOCS_DIR))
        if not documents:
            st.error("No valid documents found in data/documents/ directory.")
            return False
            
        # Split documents into chunks
        chunks = split_documents(documents, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        if not chunks:
            st.error("Failed to divide documents into text chunks.")
            return False
            
        # Load local embeddings
        embeddings = load_embedding_model(embedding_model)
        
        # Create and persist FAISS index
        vectorstore = create_vectorstore(chunks, embeddings)
        if not vectorstore:
            st.error("Failed to construct the FAISS index.")
            return False
            
        saved = save_vectorstore(vectorstore, str(VECTOR_DB_DIR))
        if saved:
            st.session_state["vectorstore"] = vectorstore
            return True
        else:
            st.error("Failed to serialize and save vectorstore locally.")
            return False
            
    except Exception as e:
        st.error(f"Error compiling knowledge base: {str(e)}")
        return False


# Handle File Saving & Auto-build Loop
if uploaded_files:
    new_files_added = False
    for f in uploaded_files:
        filepath = DOCS_DIR / f.name
        # Write to local disk if file is not already cached
        if not filepath.exists():
            with open(filepath, "wb") as dest:
                dest.write(f.getbuffer())
            new_files_added = True
            
    if new_files_added:
        st.sidebar.info("Processing uploaded documents...")
        with st.spinner("Processing new documents..."):
            if build_vector_store():
                st.sidebar.success("Knowledge base auto-updated!")
                st.rerun()

# ---------------------------------------------------------
# 6. Sidebar Actions & Document Listing
# ---------------------------------------------------------
st.sidebar.markdown("<hr style='margin: 1rem 0; opacity: 0.15;'/>", unsafe_allow_html=True)
st.sidebar.markdown("<h4 style='color: #f1f5f9;'>Actions</h4>", unsafe_allow_html=True)

if st.sidebar.button("🔄 Rebuild Knowledge Base"):
    with st.spinner("Reindexing all documents..."):
        if build_vector_store():
            st.sidebar.success("Database rebuilt successfully!")
            st.rerun()

if st.sidebar.button("🧹 Clear Chat History"):
    st.session_state["messages"] = []
    st.rerun()

# Listing documents currently inside data/documents
st.sidebar.markdown("<hr style='margin: 1rem 0; opacity: 0.15;'/>", unsafe_allow_html=True)
st.sidebar.markdown("<h4 style='color: #f1f5f9;'>📂 Managed Files</h4>", unsafe_allow_html=True)
disk_files = [f for f in DOCS_DIR.iterdir() if f.is_file() and f.name != ".gitkeep"]
if disk_files:
    for f in disk_files:
        st.sidebar.markdown(
            f"""
            <div class="doc-pill">
                <span>📄 {f.name}</span>
                <span style="opacity: 0.5; font-size: 0.75rem;">{f.stat().st_size / 1024:.1f} KB</span>
            </div>
            """,
            unsafe_allow_html=True
        )
else:
    st.sidebar.info("No files in local directory. Upload some above!")

# ---------------------------------------------------------
# 7. Main Chat Dashboard Layout
# ---------------------------------------------------------
st.markdown("<h1 class='main-title'>🧠 Local RAG Knowledge Assistant</h1>", unsafe_allow_html=True)
st.markdown("<p class='sub-title'>100% local, secure, and private RAG pipeline powered by Qwen2.5:3b and FAISS</p>", unsafe_allow_html=True)

# Main screen onboarding instructions when chat is clean
if not st.session_state["messages"]:
    st.markdown(
        """
        <div style="margin-top: 5%; padding: 2.5rem; background: rgba(30, 41, 59, 0.35); border-radius: 16px; border: 1px solid rgba(99, 102, 241, 0.15); backdrop-filter: blur(5px);">
            <h3 style="color: #a78bfa; font-weight: 600; margin-top: 0; margin-bottom: 0.75rem;">Get Started</h3>
            <p style="color: #94a3b8; font-size: 1.05rem; line-height: 1.6; margin-bottom: 1.5rem;">
                This assistant parses uploaded documents locally, stores them inside a FAISS vector database, 
                and references them to answer questions securely. All processing occurs offline on your machine.
            </p>
            <ol style="color: #cbd5e1; font-size: 0.95rem; line-height: 1.8;">
                <li>Drag and drop some <b>PDF, DOCX, or TXT</b> files into the sidebar upload panel.</li>
                <li>The system will automatically ingest, chunk, and index the text into a local vectorstore.</li>
                <li>Type your question in the chat bar below. The system will retrieve relevant chunks and output a sourced answer.</li>
            </ol>
        </div>
        """,
        unsafe_allow_html=True
    )

# ---------------------------------------------------------
# 8. Render Chat Log & Sources
# ---------------------------------------------------------
for msg in st.session_state["messages"]:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])
        
        # Display collapsible references for previous assistant messages
        if msg["role"] == "assistant" and msg.get("sources"):
            with st.expander("📚 Show Reference Contexts", expanded=False):
                for src in msg["sources"]:
                    st.markdown(
                        f"""
                        <div class="source-card">
                            <div class="source-header">
                                <span>📄 {src['filename']}</span>
                                <span>ID: <code>{src['chunk_id']}</code></span>
                            </div>
                            <div class="source-content">{src['content']}</div>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

# ---------------------------------------------------------
# 9. Question Answering Stream Loop
# ---------------------------------------------------------
if prompt := st.chat_input("Ask a question about your documents..."):
    # Render user query
    st.session_state["messages"].append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.write(prompt)
        
    # Process assistant response
    with st.chat_message("assistant"):
        # 1. Similarity Search Context Retrieval
        retrieved_docs = []
        sources = []
        context_text = ""
        
        if st.session_state["vectorstore"] is not None:
            with st.spinner("Searching knowledge base..."):
                try:
                    retrieved_docs = similarity_search(
                        st.session_state["vectorstore"],
                        prompt,
                        k=top_k
                    )
                except Exception as e:
                    st.error(f"Error querying index: {e}")
            
            # Format combined text block
            
            context_text = "\n\n".join(doc.page_content for doc in retrieved_docs)
            
            # Structuring sources metadata
            for idx, doc in enumerate(retrieved_docs):
                filename = doc.metadata.get("filename", "unknown")
                source_path = doc.metadata.get("source", "unknown")
                start_offset = doc.metadata.get("start_index", 0)
                chunk_id = doc.metadata.get("chunk_id", f"{filename}_chunk_{idx}_offset_{start_offset}")
                sources.append({
                    "content": doc.page_content,
                    "filename": filename,
                    "source_path": source_path,
                    "chunk_id": chunk_id
                })
        else:
            context_text = "No document context is currently available. Please upload files."
            
        # 2. Prompts Construction
        system_instructions = (
            "You are a helpful and precise assistant. Answer the user's question based "
            "ONLY on the following retrieved context. If the context does not contain "
            "the answer, state that you do not know. Do not extrapolate or make up facts.\n\n"
            "Context:\n{context}"
        )
        # Inject context block into system prompt
        formatted_sys_prompt = system_instructions.format(context=context_text)
        
        # 3. Stream Inference via Ollama
        full_response = ""
        try:
            stream_gen = generate_response(
                prompt=prompt,
                system_prompt=formatted_sys_prompt,
                model_name=llm_model,
                base_url=ollama_url,
                temperature=temperature,
                stream=True
            )
            
            # Write stream output block dynamically
            full_response = st.write_stream(stream_gen)
            
        except Exception as e:
            full_response = f"Failed to generate response: {str(e)}"
            st.error(full_response)
            
        # 4. Display collapsible source references
        if sources:
            with st.expander("📚 Show Reference Contexts", expanded=False):
                for src in sources:
                    st.markdown(
                        f"""
                        <div class="source-card">
                            <div class="source-header">
                                <span>📄 {src['filename']}</span>
                                <span>ID: <code>{src['chunk_id']}</code></span>
                            </div>
                            <div class="source-content">{src['content']}</div>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )
                    
        # Append message and citation metadata to session history
        st.session_state["messages"].append({
            "role": "assistant",
            "content": full_response,
            "sources": sources
        })
