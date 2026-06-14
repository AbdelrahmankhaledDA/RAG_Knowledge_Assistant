import logging
import os
from pathlib import Path
from typing import List, Optional, Union

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

# Configure logging for production tracing
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger("RAGVectorstore")

DEFAULT_VECTORSTORE_PATH = "data/vectorstore"


def create_vectorstore(
    documents: List[Document], 
    embedding_model: Embeddings
) -> Optional[FAISS]:
    """
    Creates a new FAISS vector store from a list of LangChain Document objects.
    
    Args:
        documents (List[Document]): List of chunked documents to index.
        embedding_model (Embeddings): Embedding model instance to vectorize the chunks.
        
    Returns:
        Optional[FAISS]: The initialized FAISS vector store instance, or None if creation fails.
    """
    if not documents:
        logger.warning("No documents provided to create vectorstore. Aborting creation.")
        return None
        
    try:
        logger.info(f"Creating new FAISS vector store from {len(documents)} chunks...")
        vectorstore = FAISS.from_documents(documents, embedding_model)
        logger.info("Successfully created FAISS vector store.")
        return vectorstore
    except Exception as e:
        logger.error(f"Error creating FAISS vector store: {str(e)}", exc_info=True)
        return None


def save_vectorstore(
    vectorstore: FAISS, 
    path: Union[str, Path] = DEFAULT_VECTORSTORE_PATH
) -> bool:
    """
    Persists the FAISS vector store index locally.
    
    Args:
        vectorstore (FAISS): The FAISS database instance to save.
        path (str | Path): Folder path to save index files (index.faiss and index.pkl).
        
    Returns:
        bool: True if save succeeded, False otherwise.
    """
    try:
        save_path = Path(path)
        # Ensure the parent directory exists
        save_path.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Saving FAISS index local files to: {save_path.resolve()}")
        vectorstore.save_local(str(save_path))
        logger.info("Successfully saved FAISS vector store local files.")
        return True
    except Exception as e:
        logger.error(f"Error saving FAISS vector store: {str(e)}", exc_info=True)
        return False


def load_vectorstore(
    path: Union[str, Path] = DEFAULT_VECTORSTORE_PATH, 
    embedding_model: Optional[Embeddings] = None
) -> Optional[FAISS]:
    """
    Loads a persisted FAISS vector store from the local filesystem.
    
    Args:
        path (str | Path): Path to the folder containing the FAISS files.
        embedding_model (Embeddings, optional): The embedding model instance. If None, it attempts 
                                                to load the default model from src.embeddings.
        
    Returns:
        Optional[FAISS]: The loaded FAISS vector store instance, or None if loading fails/not found.
    """
    if embedding_model is None:
        # Import dynamically to prevent circular dependencies at startup
        from src.embeddings import load_embedding_model
        embedding_model = load_embedding_model()
        
    load_path = Path(path)
    # Check if index files exist (normally index.faiss and index.pkl)
    if not (load_path / "index.faiss").exists() or not (load_path / "index.pkl").exists():
        logger.warning(f"FAISS index files not found in: {load_path.resolve()}. Returning None.")
        return None
        
    try:
        logger.info(f"Loading FAISS vector store from {load_path.resolve()}...")
        # allow_dangerous_deserialization is required for loading pickled FAISS objects locally
        vectorstore = FAISS.load_local(
            folder_path=str(load_path),
            embeddings=embedding_model,
            allow_dangerous_deserialization=True
        )
        logger.info("Successfully loaded FAISS vector store.")
        return vectorstore
    except Exception as e:
        logger.error(f"Error loading FAISS vector store: {str(e)}", exc_info=True)
        return None


def add_documents(
    vectorstore: FAISS, 
    documents: List[Document], 
    path_to_save: Optional[Union[str, Path]] = DEFAULT_VECTORSTORE_PATH
) -> bool:
    """
    Adds new documents incrementally to the existing FAISS vector store index.
    
    Args:
        vectorstore (FAISS): The active FAISS database instance.
        documents (List[Document]): New document chunks to add.
        path_to_save (str | Path, optional): If provided, automatically saves the updated database to this directory.
        
    Returns:
        bool: True if documents were successfully added (and saved, if path_to_save is provided), False otherwise.
    """
    if not documents:
        logger.warning("No documents provided to add_documents.")
        return False
        
    try:
        logger.info(f"Adding {len(documents)} new document chunks incrementally to FAISS...")
        vectorstore.add_documents(documents)
        logger.info("Successfully added documents incrementally.")
        
        if path_to_save:
            return save_vectorstore(vectorstore, path_to_save)
        return True
    except Exception as e:
        logger.error(f"Error adding documents to FAISS: {str(e)}", exc_info=True)
        return False


def similarity_search(vectorstore: FAISS, query: str, k: int = 4) -> List[Document]:
    if not query.strip():
        logger.warning("Blank or empty query provided to similarity_search.")
        return []

    try:
        logger.info(f"Searching FAISS vector store for query: '{query}' (k={k})...")
        results = vectorstore.similarity_search_with_score(query, k=k)
        logger.info(f"Successfully retrieved {len(results)} matches.")
        return [doc for doc, _score in results]
    except Exception as e:
        logger.error(f"Error performing similarity search in FAISS: {str(e)}", exc_info=True)
        return []
