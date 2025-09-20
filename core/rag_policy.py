"""
RAG (Retrieval-Augmented Generation) policy module.
"""

from typing import List, Dict, Any, Optional
from enum import Enum


class RetrievalStrategy(Enum):
    """Enumeration of retrieval strategies."""
    DATABASE = "database"
    FAQ = "faq"
    HYBRID = "hybrid"
    SEMANTIC = "semantic"


class RAGPolicy:
    """Policy class for RAG operations."""
    
    def __init__(self):
        """Initialize the RAG policy."""
        self.strategy = RetrievalStrategy.HYBRID
        self.confidence_threshold = 0.7
        self.max_results = 10
    
    def determine_strategy(self, query: str, context: Optional[Dict[str, Any]] = None) -> RetrievalStrategy:
        """Determine the best retrieval strategy for a given query."""
        # Simple heuristic-based strategy selection
        if any(keyword in query.lower() for keyword in ['faq', 'help', 'how to']):
            return RetrievalStrategy.FAQ
        elif any(keyword in query.lower() for keyword in ['select', 'query', 'data']):
            return RetrievalStrategy.DATABASE
        else:
            return RetrievalStrategy.HYBRID
    
    def should_retrieve(self, confidence: float) -> bool:
        """Determine if retrieval should be performed based on confidence."""
        return confidence >= self.confidence_threshold
    
    def get_retrieval_params(self, strategy: RetrievalStrategy) -> Dict[str, Any]:
        """Get parameters for the specified retrieval strategy."""
        params = {
            'max_results': self.max_results,
            'confidence_threshold': self.confidence_threshold
        }
        
        if strategy == RetrievalStrategy.DATABASE:
            params.update({
                'use_schema': True,
                'include_metadata': True
            })
        elif strategy == RetrievalStrategy.FAQ:
            params.update({
                'use_semantic_search': True,
                'include_examples': True
            })
        
        return params
