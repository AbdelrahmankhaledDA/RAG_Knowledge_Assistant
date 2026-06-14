import logging
import threading
from typing import List, Optional
from langchain_community.embeddings import HuggingFaceEmbeddings

# Configure logging for production tracing
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger("RAGEmbeddings")

# Module-level variables to implement thread-safe Singleton model caching
_model_lock = threading.Lock()
_cached_model: Optional[HuggingFaceEmbeddings] = None
_cached_model_name: Optional[str] = None


def load_embedding_model(model_name: str = "BAAI/bge-small-en-v1.5") -> HuggingFaceEmbeddings:
    """
    Loads and caches the HuggingFaceEmbeddings model (Singleton pattern).
    If a different model name is requested, the current cached model is replaced.
    
    Args:
        model_name (str): Hugging Face repository name of the model. Defaults to 'BAAI/bge-small-en-v1.5'.
        
    Returns:
        HuggingFaceEmbeddings: The initialized and cached LangChain embedding model instance.
        
    Raises:
        RuntimeError: If model loading fails.
    """
    global _cached_model, _cached_model_name
    
    with _model_lock:
        if _cached_model is None or _cached_model_name != model_name:
            logger.info(f"Initializing local embedding model: {model_name}")
            try:
                # BAAI/bge models perform best when embeddings are normalized (required for cosine similarity)
                encode_kwargs = {"normalize_embeddings": True}
                _cached_model = HuggingFaceEmbeddings(
                    model_name=model_name,
                    encode_kwargs=encode_kwargs
                )
                _cached_model_name = model_name
                logger.info(f"Successfully loaded and cached embedding model: {model_name}")
            except Exception as e:
                logger.error(f"Failed to load embedding model '{model_name}': {str(e)}", exc_info=True)
                raise RuntimeError(f"Could not initialize embedding model: {model_name}") from e
                
        return _cached_model


def embed_documents(texts: List[str], model_name: str = "BAAI/bge-small-en-v1.5") -> List[List[float]]:
    """
    Generates embedding vectors for a list of document strings.
    
    Args:
        texts (List[str]): List of strings to encode.
        model_name (str): Model name to use. Defaults to 'BAAI/bge-small-en-v1.5'.
        
    Returns:
        List[List[float]]: List of high-dimensional embedding vectors.
    """
    if not texts:
        logger.warning("Empty list of texts provided to embed_documents.")
        return []
        
    try:
        model = load_embedding_model(model_name)
        embeddings = model.embed_documents(texts)
        logger.info(f"Successfully generated embeddings for {len(texts)} document chunks.")
        return embeddings
    except Exception as e:
        logger.error(f"Error generating document embeddings: {str(e)}", exc_info=True)
        return []


def embed_query(text: str, model_name: str = "BAAI/bge-small-en-v1.5") -> List[float]:
    """
    Generates an embedding vector for a single query string.
    
    Args:
        text (str): The query string to encode.
        model_name (str): Model name to use. Defaults to 'BAAI/bge-small-en-v1.5'.
        
    Returns:
        List[float]: The query embedding vector.
    """
    if not text:
        logger.warning("Empty text string provided to embed_query.")
        return []
        
    try:
        model = load_embedding_model(model_name)
        embedding = model.embed_query(text)
        logger.debug("Successfully generated query embedding.")
        return embedding
    except Exception as e:
        logger.error(f"Error generating query embedding: {str(e)}", exc_info=True)
        return []
