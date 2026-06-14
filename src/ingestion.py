import logging
import os
from pathlib import Path
from typing import List, Union

from langchain_community.document_loaders import PyPDFLoader, Docx2txtLoader, TextLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Configure logging for production tracing
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger("RAGIngestion")


def get_loader(file_path: Union[str, Path]):
    """
    Returns the appropriate LangChain loader based on file extension.
    
    Args:
        file_path (str | Path): The path to the file.
        
    Returns:
        BaseLoader: A LangChain document loader instance.
    
    Raises:
        ValueError: If the file extension is unsupported.
    """
    path = Path(file_path)
    ext = path.suffix.lower()
    
    if ext == ".pdf":
        return PyPDFLoader(str(path))
    elif ext == ".docx":
        return Docx2txtLoader(str(path))
    elif ext == ".txt":
        # Use UTF-8 encoding by default to avoid decoding errors on Windows/Linux
        return TextLoader(str(path), encoding="utf-8")
    else:
        raise ValueError(f"Unsupported file extension: {ext}")


def load_document(file_path: Union[str, Path]) -> List[Document]:
    """
    Loads a single document using the corresponding LangChain loader.
    Ensures metadata fields (filename, source) are correctly populated.
    
    Args:
        file_path (str | Path): Path to the target document.
        
    Returns:
        List[Document]: List of extracted LangChain Document objects.
    """
    path = Path(file_path)
    if not path.exists():
        logger.error(f"Target file does not exist: {file_path}")
        return []
    
    try:
        loader = get_loader(path)
        documents = loader.load()
        
        # Guarantee metadata schema: filename and source path
        for doc in documents:
            doc.metadata["filename"] = path.name
            doc.metadata["source"] = str(path.resolve())
            
        logger.info(f"Successfully loaded document: {path.name} ({len(documents)} pages/sections)")
        return documents
    except Exception as e:
        logger.error(f"Failed to load document {path.name}: {str(e)}", exc_info=True)
        return []


def load_directory(directory_path: Union[str, Path], allowed_extensions: List[str] = None) -> List[Document]:
    """
    Loads all supported documents from a directory.
    
    Args:
        directory_path (str | Path): Path to the directory containing files.
        allowed_extensions (List[str], optional): List of allowed extensions. Defaults to ['.pdf', '.docx', '.txt'].
        
    Returns:
        List[Document]: List of loaded LangChain Document objects.
    """
    if allowed_extensions is None:
        allowed_extensions = [".pdf", ".docx", ".txt"]
        
    dir_path = Path(directory_path)
    if not dir_path.is_dir():
        logger.error(f"Provided path is not a directory or does not exist: {directory_path}")
        return []
        
    all_documents = []
    logger.info(f"Scanning directory {directory_path} for files with extensions: {allowed_extensions}")
    
    for file in dir_path.iterdir():
        if file.is_file() and file.suffix.lower() in allowed_extensions:
            docs = load_document(file)
            all_documents.extend(docs)
            
    logger.info(f"Loaded a total of {len(all_documents)} document page objects from {directory_path}")
    return all_documents


def split_documents(
    documents: List[Document], 
    chunk_size: int = 1000, 
    chunk_overlap: int = 200
) -> List[Document]:
    """
    Splits a list of Document objects into smaller text chunks.
    
    Args:
        documents (List[Document]): The raw document objects to split.
        chunk_size (int): Max character length per chunk. Defaults to 1000.
        chunk_overlap (int): Overlap window between consecutive chunks. Defaults to 200.
        
    Returns:
        List[Document]: The list of chunked Document objects.
    """
    if not documents:
        logger.warning("No documents provided to split.")
        return []
        
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        add_start_index=True  # Useful metadata to identify the offset of the chunk
    )
    
    try:
        chunks = splitter.split_documents(documents)
        for i, chunk in enumerate(chunks):
            chunk.metadata["chunk_id"] = i
            chunk.metadata["total_chunks"] = len(chunks)
        logger.info(f"Split {len(documents)} document objects into {len(chunks)} text chunks.")
        return chunks
    except Exception as e:
        logger.error(f"Error occurred during text splitting: {str(e)}", exc_info=True)
        return []
