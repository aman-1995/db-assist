"""
Production FAISS client wrapper for vector similarity search.

This module provides a production-ready wrapper around FAISS for loading and searching
vector indices with proper error handling, caching, and performance optimization.
"""

import json
import os
import pickle
import asyncio
from typing import List, Dict, Optional, Any, Tuple
from pathlib import Path
import logging
import numpy as np

logger = logging.getLogger(__name__)


class FaissClient:
    """
    Production-ready FAISS client wrapper for vector similarity search.
    
    This class provides methods to load FAISS indices and metadata, and perform
    vector searches with proper error handling, caching, and performance optimization.
    """
    
    def __init__(
        self, 
        index_path: str, 
        metadata_path: str, 
        embedding_model: Optional[str] = None,
        cache_dir: Optional[str] = None,
        max_cache_size: int = 1000
    ):
        """
        Initialize the FAISS client.
        
        Args:
            index_path: Path to the FAISS index file
            metadata_path: Path to the metadata JSONL file
            embedding_model: Optional embedding model name for query encoding
            cache_dir: Directory for caching embeddings (optional)
            max_cache_size: Maximum number of cached embeddings
        """
        self.index_path = index_path
        self.metadata_path = metadata_path
        self.embedding_model = embedding_model or "sentence-transformers/all-MiniLM-L6-v2"
        self.cache_dir = cache_dir or "cache"
        self.max_cache_size = max_cache_size
        
        self._index = None
        self._metadata = None
        self._embedding_model_instance = None
        self._embedding_cache = {}
        self._faiss_available = self._check_faiss_availability()
        self._sentence_transformers_available = self._check_sentence_transformers_availability()
        
        # Create cache directory
        os.makedirs(self.cache_dir, exist_ok=True)
    
    def _check_faiss_availability(self) -> bool:
        """Check if FAISS is available."""
        try:
            import faiss
            return True
        except ImportError:
            logger.warning("FAISS not available. Install with: pip install faiss-cpu")
            return False
    
    def _check_sentence_transformers_availability(self) -> bool:
        """Check if sentence-transformers is available."""
        try:
            import sentence_transformers
            return True
        except ImportError:
            logger.warning("Sentence transformers not available. Install with: pip install sentence-transformers")
            return False
    
    def load(self) -> bool:
        """
        Load the FAISS index and metadata.
        
        Returns:
            True if successful, False otherwise
        """
        try:
            # Check if files exist
            if not os.path.exists(self.index_path) or not os.path.exists(self.metadata_path):
                logger.error(f"Index or metadata file not found: {self.index_path}, {self.metadata_path}")
                return False
            
            # Load metadata
            self._metadata = self._load_metadata()
            if self._metadata is None:
                logger.error("Failed to load metadata")
                return False
            
            # Load FAISS index if available
            if self._faiss_available:
                self._index = self._load_faiss_index()
                if self._index is None:
                    logger.error("Failed to load FAISS index")
                    return False
            
            # Load embedding model if available
            if self._sentence_transformers_available and self._faiss_available:
                self._embedding_model_instance = self._load_embedding_model()
                if self._embedding_model_instance is None:
                    logger.warning("Failed to load embedding model, will use metadata-only search")
            
            logger.info(f"Successfully loaded FAISS client with {len(self._metadata)} metadata entries")
            return True
            
        except Exception as e:
            logger.error(f"Error loading FAISS client: {e}")
            return False
    
    def _load_metadata(self) -> Optional[Dict[str, Any]]:
        """Load metadata from JSONL file."""
        try:
            metadata = {}
            with open(self.metadata_path, 'r', encoding='utf-8') as f:
                for line in f:
                    if line.strip():
                        item = json.loads(line.strip())
                        # Use chunk_id as key for fast lookup
                        chunk_id = item.get('chunk_id')
                        if chunk_id:
                            metadata[chunk_id] = item
            return metadata
        except Exception as e:
            print(f"Error loading metadata: {e}")
            return None
    
    def _load_faiss_index(self) -> Optional[Any]:
        """Load FAISS index from file."""
        if not self._faiss_available:
            return None
        
        try:
            import faiss
            
            # Load the index
            index = faiss.read_index(self.index_path)
            logger.info(f"Loaded FAISS index with {index.ntotal} vectors")
            return index
            
        except Exception as e:
            logger.error(f"Error loading FAISS index: {e}")
            return None
    
    def _load_embedding_model(self) -> Optional[Any]:
        """Load sentence transformer model."""
        if not self._sentence_transformers_available:
            return None
        
        try:
            from sentence_transformers import SentenceTransformer
            
            # Check if model is cached
            cache_path = os.path.join(self.cache_dir, f"{self.embedding_model.replace('/', '_')}.pkl")
            if os.path.exists(cache_path):
                logger.info(f"Loading cached embedding model from {cache_path}")
                with open(cache_path, 'rb') as f:
                    model = pickle.load(f)
            else:
                logger.info(f"Loading embedding model: {self.embedding_model}")
                model = SentenceTransformer(self.embedding_model)
                # Cache the model
                with open(cache_path, 'wb') as f:
                    pickle.dump(model, f)
            
            return model
            
        except Exception as e:
            logger.error(f"Error loading embedding model: {e}")
            return None
    
    def search(self, query: str, top_k: int) -> List[Dict]:
        """
        Search for similar vectors in the FAISS index.
        
        Args:
            query: Query text to search for
            top_k: Number of top results to return
            
        Returns:
            List of dictionaries with doc_id, chunk_id, text, page, score
        """
        if not self.index_exists():
            return []
        
        try:
            if self._faiss_available and self._index and self._embedding_model_instance:
                return self._search_with_faiss(query, top_k)
            else:
                # Fallback to metadata-only search
                return self._search_metadata_only(query, top_k)
                
        except Exception as e:
            print(f"Error during search: {e}")
            return []
    
    def _search_with_faiss(self, query: str, top_k: int) -> List[Dict]:
        """Search using FAISS index and embedding model."""
        try:
            # Check cache first
            cache_key = f"{query}_{top_k}"
            if cache_key in self._embedding_cache:
                return self._embedding_cache[cache_key]
            
            # Encode the query
            query_embedding = self._embedding_model_instance.encode([query])
            
            # Search the index
            scores, indices = self._index.search(query_embedding, top_k)
            
            # Retrieve metadata for the results
            results = []
            for i, (score, idx) in enumerate(zip(scores[0], indices[0])):
                if idx < len(self._metadata) and idx >= 0:
                    # Get metadata by index (assuming metadata is ordered by index)
                    metadata_items = list(self._metadata.values())
                    if idx < len(metadata_items):
                        item = metadata_items[idx].copy()
                        item['score'] = float(score)
                        item['index'] = int(idx)
                        results.append(item)
            
            # Cache the results
            if len(self._embedding_cache) < self.max_cache_size:
                self._embedding_cache[cache_key] = results
            
            return results
            
        except Exception as e:
            logger.error(f"Error in FAISS search: {e}")
            return []
    
    def _search_metadata_only(self, query: str, top_k: int) -> List[Dict]:
        """Fallback search using only metadata (keyword matching)."""
        if not self._metadata:
            return []
        
        query_lower = query.lower()
        scored_results = []
        
        for chunk_id, metadata in self._metadata.items():
            text = metadata.get('text', '').lower()
            score = 0.0
            
            # Simple keyword matching
            if query_lower in text:
                score = 0.5
                # Boost score for exact phrase matches
                if query_lower == text.strip():
                    score = 0.9
                elif text.startswith(query_lower):
                    score = 0.7
            
            if score > 0:
                result = metadata.copy()
                result['score'] = score
                scored_results.append(result)
        
        # Sort by score and return top_k
        scored_results.sort(key=lambda x: x['score'], reverse=True)
        return scored_results[:top_k]
    
    def index_exists(self) -> bool:
        """
        Check if the FAISS index and metadata files exist.
        
        Returns:
            True if both files exist, False otherwise
        """
        return (os.path.exists(self.index_path) and 
                os.path.exists(self.metadata_path) and
                self._index is not None and
                self._metadata is not None)
    
    def get_metadata_count(self) -> int:
        """Get the number of metadata entries loaded."""
        return len(self._metadata) if self._metadata else 0
    
    async def search_batch(
        self, 
        queries: List[str], 
        top_k: int = 5
    ) -> List[List[Dict]]:
        """
        Search for multiple queries in batch.
        
        Args:
            queries: List of query strings
            top_k: Number of top results to return per query
            
        Returns:
            List of search results for each query
        """
        tasks = []
        for query in queries:
            task = asyncio.create_task(self._search_async(query, top_k))
            tasks.append(task)
        
        return await asyncio.gather(*tasks, return_exceptions=True)
    
    async def _search_async(self, query: str, top_k: int) -> List[Dict]:
        """Async wrapper for search method."""
        # Run the synchronous search in a thread pool
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self.search, query, top_k)
    
    def health_check(self) -> Dict[str, Any]:
        """
        Perform a health check on the FAISS client.
        
        Returns:
            Dict with health check results
        """
        try:
            if not self.index_exists():
                return {
                    "status": "unhealthy",
                    "error": "Index or metadata not loaded",
                    "faiss_available": self._faiss_available,
                    "sentence_transformers_available": self._sentence_transformers_available
                }
            
            # Test search with a simple query
            test_results = self.search("test query", 1)
            
            return {
                "status": "healthy",
                "metadata_count": len(self._metadata) if self._metadata else 0,
                "index_loaded": self._index is not None,
                "embedding_model_loaded": self._embedding_model_instance is not None,
                "faiss_available": self._faiss_available,
                "sentence_transformers_available": self._sentence_transformers_available,
                "cache_size": len(self._embedding_cache)
            }
            
        except Exception as e:
            return {
                "status": "unhealthy",
                "error": str(e),
                "faiss_available": self._faiss_available,
                "sentence_transformers_available": self._sentence_transformers_available
            }
    
    def get_index_info(self) -> Dict[str, Any]:
        """
        Get information about the loaded index.
        
        Returns:
            Dict with index information
        """
        if not self._index:
            return {"status": "not_loaded"}
        
        try:
            import faiss
            return {
                "status": "loaded",
                "total_vectors": self._index.ntotal,
                "dimension": self._index.d,
                "is_trained": self._index.is_trained,
                "metadata_count": len(self._metadata) if self._metadata else 0,
                "embedding_model": self.embedding_model,
                "cache_size": len(self._embedding_cache)
            }
        except Exception as e:
            return {
                "status": "error",
                "error": str(e)
            }
    
    def clear_cache(self) -> None:
        """Clear the embedding cache."""
        self._embedding_cache.clear()
        logger.info("Embedding cache cleared")
    
    def get_cache_stats(self) -> Dict[str, Any]:
        """Get cache statistics."""
        return {
            "cache_size": len(self._embedding_cache),
            "max_cache_size": self.max_cache_size,
            "cache_usage": len(self._embedding_cache) / self.max_cache_size * 100
        }


# Example usage and configuration notes:
"""
To use this FAISS client in production:

1. Install the required dependencies:
   pip install faiss-cpu sentence-transformers

2. Prepare your data:
   - Create FAISS index using your embedding model
   - Create metadata JSONL file with chunk information
   - Place both files in the resources/ directory

3. Use in your code:
   client = FaissClient(
       "resources/faiss_policy.index", 
       "resources/faiss_policy_metadata.jsonl",
       embedding_model="sentence-transformers/all-MiniLM-L6-v2",
       cache_dir="cache"
   )
   
   if client.load():
       # Single search
       results = client.search("settlement T+2", top_k=5)
       for result in results:
           print(f"Score: {result['score']}, Text: {result['text'][:100]}...")
       
       # Batch search
       queries = ["settlement T+2", "trade compliance", "risk management"]
       batch_results = await client.search_batch(queries, top_k=3)
       
       # Health check
       health = client.health_check()
       print(f"FAISS status: {health['status']}")
       
       # Index information
       info = client.get_index_info()
       print(f"Index has {info['total_vectors']} vectors")
       
       # Cache statistics
       cache_stats = client.get_cache_stats()
       print(f"Cache usage: {cache_stats['cache_usage']:.1f}%")

4. Metadata JSONL format:
   {"chunk_id": "p23-c3", "doc_id": "policy_v3.pdf", "text": "Settlement must occur within 2 business days...", "page": 23}
   {"chunk_id": "p12-c1", "doc_id": "policy_v3.pdf", "text": "Definitions of trade types...", "page": 12}

5. Performance features:
   - Embedding model caching
   - Query result caching
   - Batch processing support
   - Health monitoring
   - Proper error handling and logging
"""
