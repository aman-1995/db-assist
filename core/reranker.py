"""
LLM-based reranking helper for retrieval results.

This module provides helper functions for using LLM to rerank candidate
chunks and rewrite queries for better retrieval performance.
"""

import json
import logging
from typing import List, Dict, Any, Optional
from core.llm_client import LLMClient


logger = logging.getLogger(__name__)


async def rewrite_query(llm_client: LLMClient, question: str) -> str:
    """
    Rewrite a question into a concise search query optimized for embedding retrieval.
    
    Args:
        llm_client: LLM client instance
        question: Original question to rewrite
        
    Returns:
        Rewritten query string optimized for semantic search
    """
    system_prompt = """You are a query rewriting expert. Your job is to rewrite user questions into concise search queries (3-8 words) optimized for semantic embedding and retrieval. Focus on the key concepts and remove unnecessary words.

Output only the rewritten query, no explanations or extra text."""

    user_prompt = f"""Original Question: {question}

Rewrite a short search query (3-8 words) optimized for semantic embedding and retrieval. Output the single-line rewritten query only.

Example:
Input: "Does trade TR123 meet T+2 settlement and any exceptions apply?"
Output: "T+2 settlement exceptions"

Your output:"""

    try:
        response = await llm_client.generate(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=0.0,
            max_output_tokens=50
        )
        
        # Clean up the response
        rewritten_query = response.strip()
        
        # Fallback to original question if rewrite is too long or empty
        if len(rewritten_query.split()) > 10 or not rewritten_query:
            logger.warning(f"Query rewrite failed or too long, using original: {rewritten_query}")
            return question
        
        logger.info(f"Query rewritten: '{question}' -> '{rewritten_query}'")
        return rewritten_query
        
    except Exception as e:
        logger.error(f"Query rewrite failed: {e}")
        return question


async def rerank_chunks(
    llm_client: LLMClient, 
    question: str, 
    chunks: List[Dict], 
    top_n: int
) -> List[Dict]:
    """
    Rerank candidate chunks using LLM to improve relevance.
    
    Args:
        llm_client: LLM client instance
        question: Original question
        chunks: List of candidate chunks with doc_id, chunk_id, text, score
        top_n: Number of top results to return
        
    Returns:
        List of reranked chunks with updated scores and reasons
    """
    if not chunks:
        return []
    
    system_prompt = """You are a high-precision retrieval reranker. Given a user's question and a list of candidate document chunks, assign a relevance score [0.0-1.0] to each chunk and give a one-sentence reason for the score. Return EXACTLY a JSON array of objects with fields: chunk_id, score, reason. Use deterministic reasoning (ReAct internally) and do not return extra text."""

    # Format chunks for the prompt
    chunks_text = ""
    for i, chunk in enumerate(chunks, 1):
        chunk_id = chunk.get('chunk_id', f'chunk_{i}')
        doc_id = chunk.get('doc_id', 'unknown')
        text = chunk.get('text', '')[:500]  # Truncate long text
        faiss_score = chunk.get('score', 0.0)
        
        chunks_text += f'{i}) {{"chunk_id": "{chunk_id}", "doc_id": "{doc_id}", "text": "{text}", "faiss_score": {faiss_score}}}\n'

    user_prompt = f"""Question: {question}
Candidate chunks:
{chunks_text}

Task:
- Use the QUESTION and CANDIDATES to produce a JSON array of objects:
  [{{"chunk_id":"p23-c3","score":0.92,"reason":"explicit statement about T+2 and exceptions."}}, ...]
- Score must be between 0.0 and 1.0. Give a one-sentence reason for each chunk.
- Output EXACTLY the JSON array, no extra commentary.

Example output:
[
  {{"chunk_id":"p23-c3","score":0.92,"reason":"Explicit clause describing T+2 settlement and exceptions."}},
  {{"chunk_id":"p12-c1","score":0.45,"reason":"General definition; less relevant to settlement timing."}}
]"""

    try:
        response = await llm_client.generate(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=0.0,
            max_output_tokens=1024
        )
        
        # Parse JSON response
        reranked_results = _parse_rerank_response(response, chunks)
        
        # Sort by score and return top_n
        reranked_results.sort(key=lambda x: x['score'], reverse=True)
        
        logger.info(f"Reranked {len(chunks)} chunks, returning top {min(top_n, len(reranked_results))}")
        return reranked_results[:top_n]
        
    except Exception as e:
        logger.error(f"Reranking failed: {e}")
        # Fallback to original chunks with normalized FAISS scores
        return _fallback_rerank(chunks, top_n)


def _parse_rerank_response(response: str, original_chunks: List[Dict]) -> List[Dict]:
    """
    Parse LLM rerank response and merge with original chunk data.
    
    Args:
        response: Raw LLM response
        original_chunks: Original chunks for metadata
        
    Returns:
        List of reranked chunks with updated scores
    """
    try:
        # Clean up response - remove any markdown formatting
        response = response.strip()
        if response.startswith('```json'):
            response = response[7:]
        if response.endswith('```'):
            response = response[:-3]
        response = response.strip()
        
        # Parse JSON
        rerank_data = json.loads(response)
        
        if not isinstance(rerank_data, list):
            raise ValueError("Response is not a JSON array")
        
        # Create lookup for original chunks
        chunk_lookup = {chunk.get('chunk_id', f'chunk_{i}'): chunk 
                       for i, chunk in enumerate(original_chunks)}
        
        # Merge rerank scores with original chunk data
        reranked_chunks = []
        for item in rerank_data:
            if not isinstance(item, dict):
                continue
                
            chunk_id = item.get('chunk_id')
            if not chunk_id:
                continue
            
            # Get original chunk data
            original_chunk = chunk_lookup.get(chunk_id, {})
            
            # Create reranked chunk
            reranked_chunk = original_chunk.copy()
            reranked_chunk['score'] = float(item.get('score', 0.0))
            reranked_chunk['rerank_reason'] = item.get('reason', 'No reason provided')
            reranked_chunk['reranked'] = True
            
            reranked_chunks.append(reranked_chunk)
        
        return reranked_chunks
        
    except (json.JSONDecodeError, ValueError, KeyError) as e:
        logger.error(f"Failed to parse rerank response: {e}")
        logger.error(f"Response was: {response[:200]}...")
        raise


def _fallback_rerank(chunks: List[Dict], top_n: int) -> List[Dict]:
    """
    Fallback reranking using normalized FAISS scores.
    
    Args:
        chunks: Original chunks
        top_n: Number of top results to return
        
    Returns:
        List of chunks with normalized scores
    """
    if not chunks:
        return []
    
    # Normalize FAISS scores to 0-1 range
    scores = [chunk.get('score', 0.0) for chunk in chunks]
    if scores:
        min_score = min(scores)
        max_score = max(scores)
        score_range = max_score - min_score if max_score > min_score else 1.0
        
        for chunk in chunks:
            original_score = chunk.get('score', 0.0)
            normalized_score = (original_score - min_score) / score_range
            chunk['score'] = normalized_score * 0.8  # Reduce confidence for fallback
            chunk['rerank_reason'] = 'Fallback ranking using FAISS scores'
            chunk['reranked'] = False
    
    # Sort by normalized score
    chunks.sort(key=lambda x: x['score'], reverse=True)
    
    logger.warning(f"Using fallback reranking for {len(chunks)} chunks")
    return chunks[:top_n]


def _normalize_scores(scores: List[float]) -> List[float]:
    """
    Normalize scores to 0-1 range using min-max normalization.
    
    Args:
        scores: List of raw scores
        
    Returns:
        List of normalized scores
    """
    if not scores:
        return []
    
    min_score = min(scores)
    max_score = max(scores)
    
    if max_score == min_score:
        return [0.5] * len(scores)  # All same score, return middle value
    
    score_range = max_score - min_score
    return [(score - min_score) / score_range for score in scores]


# Example usage:
"""
# Initialize LLM client
llm_client = LLMClient()

# Rewrite query
rewritten = await rewrite_query(llm_client, "Does trade TR123 meet T+2 settlement requirements?")
# Output: "T+2 settlement requirements"

# Rerank chunks
chunks = [
    {"chunk_id": "p23-c3", "doc_id": "policy.pdf", "text": "Settlement must occur within 2 business days...", "score": 0.78},
    {"chunk_id": "p12-c1", "doc_id": "policy.pdf", "text": "Definitions of trade types...", "score": 0.45}
]

reranked = await rerank_chunks(llm_client, "T+2 settlement requirements", chunks, top_n=2)
# Output: [{"chunk_id": "p23-c3", "score": 0.92, "reason": "Explicit statement about T+2 settlement", ...}, ...]
"""
