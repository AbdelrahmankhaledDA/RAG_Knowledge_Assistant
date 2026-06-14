import logging
from typing import Any, Dict, List, Optional

from langchain_ollama import ChatOllama
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable, RunnableParallel, RunnablePassthrough, RunnableLambda
from langchain_core.vectorstores import VectorStoreRetriever

# Configure logging for production tracing
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger("RAGChains")


def build_retriever(vectorstore: FAISS, k: int = 4) -> VectorStoreRetriever:
    """
    Configures and returns a LangChain VectorStoreRetriever from the FAISS database.
    
    Args:
        vectorstore (FAISS): The active FAISS database index.
        k (int): Number of top documents to retrieve. Defaults to 4.
        
    Returns:
        VectorStoreRetriever: The configured retriever instance.
    """
    try:
        logger.info(f"Building FAISS retriever with k={k}")
        return vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": k})
    except Exception as e:
        logger.error(f"Failed to build retriever: {str(e)}", exc_info=True)
        raise RuntimeError("Failed to build FAISS retriever.") from e


def build_rag_chain(
    llm: ChatOllama, 
    retriever: VectorStoreRetriever, 
    system_prompt: Optional[str] = None
) -> Runnable:
    """
    Compiles the retrieval QA pipeline using LangChain Expression Language (LCEL).
    This design avoids dependencies on the deprecated or relocated 'langchain.chains' module.
    
    Args:
        llm (ChatOllama): The ChatOllama client instance.
        retriever (VectorStoreRetriever): The FAISS retriever.
        system_prompt (str, optional): Instruction instructions for system prompt.
        
    Returns:
        Runnable: The executable LangChain LCEL chain.
    """
    try:
        if not system_prompt:
            system_prompt = """
You are a professional Retrieval-Augmented Generation (RAG) assistant.

Rules:
1. Answer ONLY using the provided context.
2. Do NOT make up information.
3. If the answer is not found in the context, respond exactly:
   "I cannot find this information in the uploaded documents."
4. Be concise and factual.
5. If information comes from multiple documents, combine it clearly.
6. Always prioritize evidence from the documents over assumptions.

Context:
{context}
"""
        else:
            # Ensure LangChain's required {context} placeholder exists in system prompt
            if "{context}" not in system_prompt:
                system_prompt += "\n\nContext:\n{context}"

        logger.info("Constructing chat prompt template...")
        prompt = ChatPromptTemplate.from_messages([
            ("system", system_prompt),
            ("human", "{input}"),
        ])
        
        # Helper function to format retrieved documents into a single text block
        def format_docs(docs: List[Any]) -> str:
            return "\n\n".join(doc.page_content for doc in docs)

        # LCEL Construction:
        # 1. Fetch relevant documents and format context block concurrently
        retrieve_and_format = RunnableParallel({
            "context": retriever | RunnableLambda(format_docs),
            "docs": retriever,
            "input": RunnablePassthrough()
        })
        
        # 2. Invoke the LLM on context and input, returning both answer and source documents
        def generate_answer(inputs: Dict[str, Any]) -> Dict[str, Any]:
            prompt_val = prompt.invoke({"context": inputs["context"], "input": inputs["input"]})
            response = llm.invoke(prompt_val)
            return {
                "answer": response.content,
                "context": inputs["docs"]
            }
            
        rag_chain = retrieve_and_format | RunnableLambda(generate_answer)
        logger.info("RAG LCEL chain compiled successfully.")
        return rag_chain
    except Exception as e:
        logger.error(f"Failed to construct RAG chain using LCEL: {str(e)}", exc_info=True)
        raise RuntimeError("Failed to compile LangChain RAG pipeline via LCEL.") from e


def ask_question(rag_chain: Runnable, question: str) -> Dict[str, Any]:
    """
    Invokes the LCEL RAG chain for a given query, extracts response, and structures 
    sources metadata.
    
    Args:
        rag_chain (Runnable): The compiled LCEL chain.
        question (str): The user search question.
        
    Returns:
        Dict[str, Any]: A dictionary structured as:
            - 'answer': str (LLM response content)
            - 'sources': List[Dict[str, Any]] (extracted metadata of source chunks)
    """
    if not question.strip():
        logger.warning("Empty query provided to ask_question.")
        return {"answer": "Please provide a valid question.", "sources": []}
        
    try:
        logger.info(f"Querying RAG LCEL chain with input: '{question}'")
        # Invoke the chain directly with the question string
        response = rag_chain.invoke(question)
        
        answer = response.get("answer", "")
        retrieved_docs = response.get("context", [])
        
        sources = []
        for idx, doc in enumerate(retrieved_docs):
            filename = doc.metadata.get("filename", "unknown")
            source_path = doc.metadata.get("source", "unknown")
            start_offset = doc.metadata.get("start_index", 0)
            
            # Build and guarantee a unique chunk_id if not present
            chunk_id = doc.metadata.get("chunk_id")
            if not chunk_id:
                chunk_id = f"{filename}_chunk_{idx}_offset_{start_offset}"
                
            sources.append({
                "content": doc.page_content,
                "filename": filename,
                "source_path": source_path,
                "chunk_id": chunk_id,
                "metadata": doc.metadata
            })
            
        logger.info(f"RAG query finished. Retrieved {len(sources)} source reference chunks.")
        return {
            "answer": answer,
            "sources": sources
        }
    except Exception as e:
        logger.error(f"Error executing ask_question on RAG LCEL chain: {str(e)}", exc_info=True)
        return {
            "answer": f"Error occurred while processing your request: {str(e)}",
            "sources": []
        }
