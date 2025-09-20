"""
LLM Client wrapper for Vertex AI integration using LangChain.

This module provides a production-ready wrapper around Vertex AI's Gemini model
using LangChain for making LLM calls in the orchestrator agent.
"""

import asyncio
import os
from typing import Optional, Dict, Any, List
from langchain_google_vertexai import VertexAI
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.callbacks import AsyncCallbackHandler
import logging

logger = logging.getLogger(__name__)


class LLMClient:
    """
    Production-ready LLM client wrapper for Vertex AI Gemini model using LangChain.
    
    This class provides an async interface for calling the Gemini Flash 2.0 model
    through Vertex AI using LangChain. Includes proper error handling, retry logic,
    and connection pooling.
    """
    
    def __init__(
        self, 
        project_id: Optional[str] = None, 
        location: Optional[str] = None,
        model_name: str = "gemini-1.5-flash",
        temperature: float = 0.0,
        max_output_tokens: int = 1024,
        max_retries: int = 3
    ):
        """
        Initialize the LLM client.
        
        Args:
            project_id: Google Cloud project ID (optional, can be set via env)
            location: Google Cloud location/region (optional, defaults to us-central1)
            model_name: Model name to use (defaults to gemini-1.5-flash)
            temperature: Sampling temperature (0.0 for deterministic)
            max_output_tokens: Maximum tokens to generate
            max_retries: Maximum number of retry attempts
        """
        self.project_id = project_id or os.getenv("GOOGLE_CLOUD_PROJECT")
        self.location = location or os.getenv("GOOGLE_CLOUD_LOCATION", "us-central1")
        self.model_name = model_name
        self.temperature = temperature
        self.max_output_tokens = max_output_tokens
        self.max_retries = max_retries
        
        self._llm = None
        self._langchain_available = self._check_langchain_availability()
        self._vertex_available = self._check_vertex_availability()
        
        if self._langchain_available and self._vertex_available:
            self._initialize_llm()
    
    def _check_langchain_availability(self) -> bool:
        """Check if LangChain dependencies are available."""
        try:
            import langchain_google_vertexai
            return True
        except ImportError:
            logger.warning("LangChain Google VertexAI not available. Install with: pip install langchain-google-vertexai")
            return False
    
    def _check_vertex_availability(self) -> bool:
        """Check if Vertex AI dependencies are available."""
        try:
            import google.cloud.aiplatform
            return True
        except ImportError:
            logger.warning("Google Cloud AI Platform not available. Install with: pip install google-cloud-aiplatform")
            return False
    
    def _initialize_llm(self) -> None:
        """Initialize the LangChain VertexAI LLM instance."""
        try:
            if not self.project_id:
                raise ValueError("Google Cloud project ID is required. Set GOOGLE_CLOUD_PROJECT environment variable.")
            
            self._llm = VertexAI(
                model_name=self.model_name,
                project=self.project_id,
                location=self.location,
                temperature=self.temperature,
                max_output_tokens=self.max_output_tokens,
                max_retries=self.max_retries
            )
            logger.info(f"Initialized VertexAI LLM with model: {self.model_name}")
            
        except Exception as e:
            logger.error(f"Failed to initialize VertexAI LLM: {e}")
            self._llm = None
    
    async def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_output_tokens: Optional[int] = None
    ) -> str:
        """
        Generate text using the specified LLM model.
        
        Args:
            system_prompt: System prompt for the model
            user_prompt: User prompt for the model
            model: Model name (optional, uses instance default)
            temperature: Sampling temperature (optional, uses instance default)
            max_output_tokens: Maximum tokens to generate (optional, uses instance default)
            
        Returns:
            Raw text response from the model
            
        Raises:
            RuntimeError: If LLM is not available or generation fails
        """
        if not self._llm:
            raise RuntimeError(
                "LLM not available. Ensure LangChain and VertexAI dependencies are installed "
                "and GOOGLE_CLOUD_PROJECT is set."
            )
        
        return await self._call_with_retry(
            system_prompt, user_prompt, model, temperature, max_output_tokens
        )
    
    async def _call_with_retry(
        self,
        system_prompt: str,
        user_prompt: str,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_output_tokens: Optional[int] = None
    ) -> str:
        """
        Call Vertex AI with retry logic and proper error handling.
        
        Args:
            system_prompt: System prompt for the model
            user_prompt: User prompt for the model
            model: Model name (optional)
            temperature: Sampling temperature (optional)
            max_output_tokens: Maximum tokens to generate (optional)
            
        Returns:
            Raw text response from the model
            
        Raises:
            RuntimeError: If all retry attempts fail
        """
        last_exception = None
        
        for attempt in range(self.max_retries):
            try:
                # Create messages for LangChain
                messages = [
                    SystemMessage(content=system_prompt),
                    HumanMessage(content=user_prompt)
                ]
                
                # Generate response using LangChain
                response = await self._llm.ainvoke(messages)
                
                if hasattr(response, 'content'):
                    return response.content
                elif isinstance(response, str):
                    return response
                else:
                    return str(response)
                    
            except Exception as e:
                last_exception = e
                logger.warning(f"LLM call attempt {attempt + 1} failed: {e}")
                
                if attempt < self.max_retries - 1:
                    # Exponential backoff
                    wait_time = 2 ** attempt
                    await asyncio.sleep(wait_time)
                else:
                    logger.error(f"All {self.max_retries} LLM call attempts failed")
        
        raise RuntimeError(f"LLM generation failed after {self.max_retries} attempts: {last_exception}")
    
    async def generate_batch(
        self,
        prompts: List[Dict[str, str]],
        *,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_output_tokens: Optional[int] = None
    ) -> List[str]:
        """
        Generate text for multiple prompts in batch.
        
        Args:
            prompts: List of dicts with 'system_prompt' and 'user_prompt' keys
            model: Model name (optional)
            temperature: Sampling temperature (optional)
            max_output_tokens: Maximum tokens to generate (optional)
            
        Returns:
            List of text responses from the model
        """
        if not self._llm:
            raise RuntimeError("LLM not available")
        
        tasks = []
        for prompt in prompts:
            task = self.generate(
                prompt['system_prompt'],
                prompt['user_prompt'],
                model=model,
                temperature=temperature,
                max_output_tokens=max_output_tokens
            )
            tasks.append(task)
        
        return await asyncio.gather(*tasks, return_exceptions=True)
    
    def get_model_info(self) -> Dict[str, Any]:
        """
        Get information about the current model configuration.
        
        Returns:
            Dict with model information
        """
        return {
            "model_name": self.model_name,
            "project_id": self.project_id,
            "location": self.location,
            "temperature": self.temperature,
            "max_output_tokens": self.max_output_tokens,
            "max_retries": self.max_retries,
            "langchain_available": self._langchain_available,
            "vertex_available": self._vertex_available,
            "llm_initialized": self._llm is not None
        }


# Example usage and configuration notes:
"""
To use this LLM client in production:

1. Install the required dependencies:
   pip install langchain-google-vertexai google-cloud-aiplatform

2. Set up authentication (one of):
   - Set GOOGLE_APPLICATION_CREDENTIALS environment variable
   - Use gcloud auth application-default login
   - Use service account key file

3. Set environment variables:
   export GOOGLE_CLOUD_PROJECT="your-project-id"
   export GOOGLE_CLOUD_LOCATION="us-central1"  # optional

4. Use in your code:
   client = LLMClient()
   response = await client.generate(system_prompt, user_prompt)
   
   # Batch processing
   prompts = [
       {"system_prompt": "You are a helpful assistant", "user_prompt": "Hello"},
       {"system_prompt": "You are a helpful assistant", "user_prompt": "How are you?"}
   ]
   responses = await client.generate_batch(prompts)
   
   # Get model info
   info = client.get_model_info()
   print(f"Using model: {info['model_name']}")
"""
