import logging
import os
import threading
from typing import Any, Generator, Optional, Union

from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, SystemMessage

# Configure logging for production tracing
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger("RAGLLM")

# Module-level variables to implement thread-safe Singleton caching of the Ollama client
_llm_lock = threading.Lock()
_cached_llm: Optional[ChatOllama] = None
_cached_model_key: Optional[str] = None  # Keeps track of the configuration combination


def load_llm(
    model_name: str = "qwen2.5:3b",
    base_url: str = "http://localhost:11434",
    temperature: float = 0.2,
    **kwargs: Any
) -> ChatOllama:
    """
    Loads and caches the Ollama LLM client (Singleton pattern).
    If the requested model, base URL, or temperature differs from the cached instance,
    a new client is instantiated and cached.
    
    Args:
        model_name (str): The name of the model registered in Ollama. Defaults to 'qwen2.5:3b'.
        base_url (str): The Ollama server URL. Defaults to 'http://localhost:11434'.
        temperature (float): Model sampling temperature. Defaults to 0.2.
        **kwargs: Additional parameters passed to ChatOllama.
        
    Returns:
        ChatOllama: The cached chat model instance.
        
    Raises:
        RuntimeError: If model connection/loading fails.
    """
    global _cached_llm, _cached_model_key
    
    # Compound key to detect setting updates (e.g., if modified in the UI sidebar)
    model_key = f"{model_name}@{base_url}_temp_{temperature}"
    
    with _llm_lock:
        if _cached_llm is None or _cached_model_key != model_key:
            logger.info(f"Initializing ChatOllama client: {model_name} at {base_url} (temp={temperature})")
            try:
                _cached_llm = ChatOllama(
                    model=model_name,
                    base_url=base_url,
                    temperature=temperature,
                    **kwargs
                )
                _cached_model_key = model_key
                logger.info(f"Successfully loaded and cached LLM: {model_name}")
            except Exception as e:
                logger.error(f"Failed to connect to Ollama service or load model {model_name}: {str(e)}", exc_info=True)
                raise RuntimeError(
                    f"Could not load LLM '{model_name}'. Please verify that Ollama is running at {base_url}."
                ) from e
                
        return _cached_llm


def generate_response(
    prompt: str,
    system_prompt: Optional[str] = None,
    model_name: str = "qwen2.5:3b",
    base_url: str = "http://localhost:11434",
    temperature: float = 0.2,
    stream: bool = False,
    **kwargs: Any
) -> Union[str, Generator[str, None, None]]:
    """
    Generates a response from the local Ollama LLM.
    Supports optional system prompt instructions and streaming chunks.
    
    Args:
        prompt (str): The user query or prompt.
        system_prompt (str, optional): Custom instructions for the model's persona/behavior.
        model_name (str): The Ollama model name to query. Defaults to 'qwen2.5:3b'.
        base_url (str): The Ollama server URL. Defaults to 'http://localhost:11434'.
        temperature (float): LLM sampling temperature. Defaults to 0.2.
        stream (bool): If True, yields string chunks as they are generated. Otherwise returns full string.
        **kwargs: Additional parameters passed to the model invoke/stream.
        
    Returns:
        Union[str, Generator[str, None, None]]: The string response, or a generator yielding string chunks.
    """
    if not prompt.strip():
        logger.warning("Blank or empty prompt provided to generate_response.")
        if stream:
            return (chunk for chunk in [""])
        return ""
        
    try:
        # Load the model (utilizes cached Singleton instance)
        llm = load_llm(model_name=model_name, base_url=base_url, temperature=temperature)
        
        # Build message history schema
        messages = []
        if system_prompt:
            messages.append(SystemMessage(content=system_prompt))
        messages.append(HumanMessage(content=prompt))
        
        logger.info(f"Requesting LLM response from model '{model_name}'. Stream={stream}")
        
        if stream:
            def generator() -> Generator[str, None, None]:
                try:
                    for chunk in llm.stream(messages, **kwargs):
                        # ChatOllama yields BaseMessageChunk objects; extract content string
                        content = chunk.content
                        if content:
                            yield content
                except Exception as e:
                    logger.error(f"Error during response streaming: {str(e)}", exc_info=True)
                    yield f"\n[Streaming Error: {str(e)}]"
            return generator()
        else:
            response = llm.invoke(messages, **kwargs)
            return response.content
            
    except Exception as e:
        error_msg = f"Failed to generate response from model {model_name}: {str(e)}"
        logger.error(error_msg, exc_info=True)
        if stream:
            return (chunk for chunk in [f"[Error: {error_msg}]"])
        return f"[Error: {error_msg}]"
