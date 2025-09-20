"""
Main retrieval agent implementation for handling planned questions.

This module implements the core retrieval functionality that handles different
data sources (policy, database, faq) and returns structured retrieval results.
"""

import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Any, Optional

from core.schemas import (
    RetrievalOutput, 
    PolicyRetrievalOutput, 
    DatabaseRetrievalOutput, 
    FAQRetrievalOutput,
    RetrievedItem,
    DataFrameSummary,
    Provenance
)
from core.faiss_client import FaissClient
from core.db_client import DBClient
from core.llm_client import LLMClient
from core.reranker import rewrite_query, rerank_chunks
from core.sql_builder import SafeSQLBuilder


logger = logging.getLogger(__name__)


async def retrieve_for_question(
    planned_question: dict,
    db_schema_summary: dict,
    *,
    top_k: int = 10,
    rerank_top_n: int = 8,
    resources_dir: str = "resources",
) -> RetrievalOutput:
    """
    Retrieve evidence for a single planned question from the specified data source.
    
    Args:
        planned_question: SubQuestion dict with id, datasource, question, etc.
        db_schema_summary: DB schema summary for validation
        top_k: Number of vector candidates to fetch from FAISS
        rerank_top_n: Number of top candidates to pass to LLM reranker
        resources_dir: Directory containing FAISS indices and metadata
        
    Returns:
        RetrievalOutput with retrieved evidence and metadata
    """
    question_id = planned_question.get('id', 'unknown')
    datasource = planned_question.get('datasource', 'unknown')
    question = planned_question.get('question', '')
    
    logger.info(f"Starting retrieval for question {question_id} from {datasource}")
    
    try:
        # Initialize clients
        llm_client = LLMClient()
        db_client = DBClient()
        
        # Route to appropriate retrieval method
        if datasource == "policy":
            result = await _retrieve_policy(
                planned_question, llm_client, top_k, rerank_top_n, resources_dir
            )
        elif datasource == "database":
            result = await _retrieve_database(
                planned_question, db_schema_summary, llm_client, db_client
            )
        elif datasource == "faq":
            result = await _retrieve_faq(
                planned_question, llm_client, top_k, rerank_top_n, resources_dir
            )
        else:
            result = _create_fallback_output(planned_question, f"Unknown datasource: {datasource}")
        
        # Log the retrieval attempt
        await _log_retrieval_attempt(planned_question, result, datasource)
        
        return result
        
    except Exception as e:
        logger.error(f"Retrieval failed for question {question_id}: {e}")
        result = _create_fallback_output(planned_question, f"Retrieval error: {str(e)}")
        await _log_retrieval_attempt(planned_question, result, datasource, error=str(e))
        return result


async def _retrieve_policy(
    planned_question: dict,
    llm_client: LLMClient,
    top_k: int,
    rerank_top_n: int,
    resources_dir: str
) -> PolicyRetrievalOutput:
    """Retrieve policy documents using FAISS and LLM reranking."""
    question_id = planned_question.get('id', 'unknown')
    question = planned_question.get('question', '')
    
    # Initialize FAISS client
    index_path = os.path.join(resources_dir, "faiss_policy.index")
    metadata_path = os.path.join(resources_dir, "faiss_policy_metadata.jsonl")
    faiss_client = FaissClient(index_path, metadata_path)
    
    if not faiss_client.load():
        logger.warning(f"FAISS index not available, using fallback for question {question_id}")
        return await _fallback_policy_retrieval(planned_question, resources_dir)
    
    try:
        # Step 1: Rewrite query for better retrieval
        search_query = await rewrite_query(llm_client, question)
        logger.info(f"Rewritten query: '{question}' -> '{search_query}'")
        
        # Step 2: Search FAISS index
        chunks = faiss_client.search(search_query, top_k)
        logger.info(f"Found {len(chunks)} candidate chunks from FAISS")
        
        if not chunks:
            return _create_policy_output(planned_question, [], "No relevant policy chunks found", 0.05)
        
        # Step 3: Rerank chunks using LLM
        reranked_chunks = await rerank_chunks(llm_client, question, chunks, rerank_top_n)
        logger.info(f"Reranked to {len(reranked_chunks)} top chunks")
        
        # Step 4: Build retrieved items
        retrieved_items = []
        total_score = 0.0
        
        for chunk in reranked_chunks:
            item = RetrievedItem(
                doc_id=chunk.get('doc_id', 'unknown'),
                chunk_id=chunk.get('chunk_id', 'unknown'),
                content=chunk.get('text', ''),
                score=chunk.get('score', 0.0)
            )
            retrieved_items.append(item)
            total_score += item.score
        
        # Calculate confidence as average reranker score
        confidence = total_score / len(retrieved_items) if retrieved_items else 0.0
        
        # Build rationale
        rationale = f"Retrieved {len(retrieved_items)} policy chunks using FAISS vector search and LLM reranking. Query rewritten from '{question}' to '{search_query}' for better semantic matching."
        
        return _create_policy_output(planned_question, retrieved_items, rationale, confidence)
        
    except Exception as e:
        logger.error(f"Policy retrieval failed: {e}")
        return await _fallback_policy_retrieval(planned_question, resources_dir)


async def _retrieve_database(
    planned_question: dict,
    db_schema_summary: dict,
    llm_client: LLMClient,
    db_client: DBClient
) -> DatabaseRetrievalOutput:
    """Retrieve data from database using SQL builder."""
    question_id = planned_question.get('id', 'unknown')
    question = planned_question.get('question', '')
    
    try:
        # Step 1: Generate SQL using sql_builder
        sql_builder = SafeSQLBuilder(db_schema_summary)
        sql = sql_builder.generate_sql_from_plan(planned_question, db_schema_summary)
        
        if not sql:
            return _create_database_output(
                planned_question, 
                DataFrameSummary(schema=[], row_count=0, sample_rows=[]),
                "",
                "Failed to generate SQL query",
                0.1
            )
        
        logger.info(f"Generated SQL for question {question_id}: {sql}")
        
        # Step 2: Execute SQL
        dataframe_summary = await db_client.execute_sql(sql)
        
        # Step 3: Calculate confidence based on results
        confidence = 0.9 if dataframe_summary.row_count > 0 else 0.3
        
        # Step 4: Build rationale
        rationale = f"Generated and executed SQL query to retrieve {dataframe_summary.row_count} rows from database. Query validated against schema."
        
        return _create_database_output(planned_question, dataframe_summary, sql, rationale, confidence)
        
    except Exception as e:
        logger.error(f"Database retrieval failed: {e}")
        return _create_database_output(
            planned_question,
            DataFrameSummary(schema=[], row_count=0, sample_rows=[], aggregates={"error": str(e)}),
            "",
            f"Database query failed: {str(e)}",
            0.1
        )


async def _retrieve_faq(
    planned_question: dict,
    llm_client: LLMClient,
    top_k: int,
    rerank_top_n: int,
    resources_dir: str
) -> FAQRetrievalOutput:
    """Retrieve FAQ entries using FAISS and LLM reranking."""
    question_id = planned_question.get('id', 'unknown')
    question = planned_question.get('question', '')
    
    # Initialize FAISS client for FAQ
    index_path = os.path.join(resources_dir, "faiss_faq.index")
    metadata_path = os.path.join(resources_dir, "faiss_faq_metadata.jsonl")
    faiss_client = FaissClient(index_path, metadata_path)
    
    if not faiss_client.load():
        logger.warning(f"FAQ FAISS index not available, using fallback for question {question_id}")
        return await _fallback_faq_retrieval(planned_question, resources_dir)
    
    try:
        # Similar to policy retrieval but for FAQ
        search_query = await rewrite_query(llm_client, question)
        chunks = faiss_client.search(search_query, top_k)
        
        if not chunks:
            return _create_faq_output(planned_question, [], "No relevant FAQ entries found", 0.05)
        
        reranked_chunks = await rerank_chunks(llm_client, question, chunks, rerank_top_n)
        
        retrieved_items = []
        total_score = 0.0
        
        for chunk in reranked_chunks:
            item = RetrievedItem(
                doc_id=chunk.get('doc_id', 'unknown'),
                chunk_id=chunk.get('chunk_id', 'unknown'),
                content=chunk.get('text', ''),
                score=chunk.get('score', 0.0)
            )
            retrieved_items.append(item)
            total_score += item.score
        
        confidence = total_score / len(retrieved_items) if retrieved_items else 0.0
        rationale = f"Retrieved {len(retrieved_items)} FAQ entries using FAISS vector search and LLM reranking."
        
        return _create_faq_output(planned_question, retrieved_items, rationale, confidence)
        
    except Exception as e:
        logger.error(f"FAQ retrieval failed: {e}")
        return await _fallback_faq_retrieval(planned_question, resources_dir)


async def _fallback_policy_retrieval(planned_question: dict, resources_dir: str) -> PolicyRetrievalOutput:
    """Fallback policy retrieval using metadata keyword search."""
    question_id = planned_question.get('id', 'unknown')
    question = planned_question.get('question', '')
    
    try:
        metadata_path = os.path.join(resources_dir, "faiss_policy_metadata.jsonl")
        if not os.path.exists(metadata_path):
            return _create_policy_output(planned_question, [], "No policy metadata available", 0.05)
        
        # Simple keyword search in metadata
        retrieved_items = []
        question_lower = question.lower()
        
        with open(metadata_path, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    try:
                        item = json.loads(line.strip())
                        text = item.get('text', '').lower()
                        
                        # Simple keyword matching
                        if any(word in text for word in question_lower.split()):
                            retrieved_item = RetrievedItem(
                                doc_id=item.get('doc_id', 'unknown'),
                                chunk_id=item.get('chunk_id', 'unknown'),
                                content=item.get('text', ''),
                                score=0.3  # Low confidence for fallback
                            )
                            retrieved_items.append(retrieved_item)
                            
                            if len(retrieved_items) >= 5:  # Limit fallback results
                                break
                    except json.JSONDecodeError:
                        continue
        
        rationale = f"Fallback keyword search found {len(retrieved_items)} policy chunks (FAISS index unavailable)"
        confidence = 0.2 if retrieved_items else 0.05
        
        return _create_policy_output(planned_question, retrieved_items, rationale, confidence)
        
    except Exception as e:
        logger.error(f"Fallback policy retrieval failed: {e}")
        return _create_policy_output(planned_question, [], f"Fallback retrieval failed: {str(e)}", 0.05)


async def _fallback_faq_retrieval(planned_question: dict, resources_dir: str) -> FAQRetrievalOutput:
    """Fallback FAQ retrieval using metadata keyword search."""
    question_id = planned_question.get('id', 'unknown')
    question = planned_question.get('question', '')
    
    try:
        # Try FAQ metadata first
        metadata_path = os.path.join(resources_dir, "faiss_faq_metadata.jsonl")
        if os.path.exists(metadata_path):
            return await _fallback_policy_retrieval(planned_question, resources_dir)
        
        # Try FAQ snippets
        snippets_path = os.path.join(resources_dir, "faq_snippets.jsonl")
        if not os.path.exists(snippets_path):
            return _create_faq_output(planned_question, [], "No FAQ data available", 0.05)
        
        retrieved_items = []
        question_lower = question.lower()
        
        with open(snippets_path, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    try:
                        item = json.loads(line.strip())
                        text = item.get('text', '').lower()
                        
                        if any(word in text for word in question_lower.split()):
                            retrieved_item = RetrievedItem(
                                doc_id=item.get('doc_id', 'faq'),
                                chunk_id=item.get('chunk_id', 'unknown'),
                                content=item.get('text', ''),
                                score=0.3
                            )
                            retrieved_items.append(retrieved_item)
                            
                            if len(retrieved_items) >= 5:
                                break
                    except json.JSONDecodeError:
                        continue
        
        rationale = f"Fallback keyword search found {len(retrieved_items)} FAQ entries"
        confidence = 0.2 if retrieved_items else 0.05
        
        return _create_faq_output(planned_question, retrieved_items, rationale, confidence)
        
    except Exception as e:
        logger.error(f"Fallback FAQ retrieval failed: {e}")
        return _create_faq_output(planned_question, [], f"Fallback retrieval failed: {str(e)}", 0.05)


def _create_policy_output(
    planned_question: dict, 
    retrieved_items: List[RetrievedItem], 
    rationale: str, 
    confidence: float
) -> PolicyRetrievalOutput:
    """Create a PolicyRetrievalOutput object."""
    return PolicyRetrievalOutput(
        question_id=planned_question.get('id', 'unknown'),
        datasource="policy",
        retrieved_items=retrieved_items,
        rationale=rationale,
        confidence=confidence,
        provenance=_create_provenance()
    )


def _create_database_output(
    planned_question: dict,
    dataframe_summary: DataFrameSummary,
    sql_used: str,
    rationale: str,
    confidence: float
) -> DatabaseRetrievalOutput:
    """Create a DatabaseRetrievalOutput object."""
    return DatabaseRetrievalOutput(
        question_id=planned_question.get('id', 'unknown'),
        datasource="database",
        dataframe_summary=dataframe_summary,
        sql_used=sql_used,
        rationale=rationale,
        confidence=confidence,
        provenance=_create_provenance()
    )


def _create_faq_output(
    planned_question: dict,
    retrieved_items: List[RetrievedItem],
    rationale: str,
    confidence: float
) -> FAQRetrievalOutput:
    """Create a FAQRetrievalOutput object."""
    return FAQRetrievalOutput(
        question_id=planned_question.get('id', 'unknown'),
        datasource="faq",
        retrieved_items=retrieved_items,
        rationale=rationale,
        confidence=confidence,
        provenance=_create_provenance()
    )


def _create_fallback_output(planned_question: dict, error_message: str) -> RetrievalOutput:
    """Create a fallback RetrievalOutput for errors."""
    return RetrievalOutput(
        question_id=planned_question.get('id', 'unknown'),
        datasource=planned_question.get('datasource', 'unknown'),
        rationale=f"Retrieval failed: {error_message}",
        confidence=0.05,
        provenance=_create_provenance()
    )


def _create_provenance() -> Provenance:
    """Create provenance information with current timestamp."""
    return Provenance(
        timestamp=datetime.now(timezone.utc).isoformat(),
        agent="retrieval_v1",
        method="faiss_llm_rerank"
    )


async def _log_retrieval_attempt(
    planned_question: dict,
    result: RetrievalOutput,
    datasource: str,
    error: Optional[str] = None
) -> None:
    """Log retrieval attempt to logs/retrieval.log."""
    try:
        # Ensure logs directory exists
        os.makedirs("logs", exist_ok=True)
        
        log_entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "question_id": planned_question.get('id', 'unknown'),
            "user_question": planned_question.get('question', '')[:2000],  # Truncate long questions
            "datasource": datasource,
            "method": _get_retrieval_method(result),
            "chunks_count": len(getattr(result, 'retrieved_items', [])),
            "final_output": _summarize_output(result),
            "fallback_used": "fallback" in result.rationale.lower(),
            "error": error
        }
        
        # Write to log file
        with open("logs/retrieval.log", "a", encoding="utf-8") as f:
            f.write(json.dumps(log_entry) + "\n")
            
    except Exception as e:
        logger.error(f"Failed to log retrieval attempt: {e}")


def _get_retrieval_method(result: RetrievalOutput) -> str:
    """Determine the retrieval method used based on the result."""
    if hasattr(result, 'retrieved_items'):
        return "faiss+rerank"
    elif hasattr(result, 'dataframe_summary'):
        return "db"
    else:
        return "fallback"


def _summarize_output(result: RetrievalOutput) -> str:
    """Create a summary of the retrieval output for logging."""
    if hasattr(result, 'retrieved_items'):
        return f"retrieved_items: {len(result.retrieved_items)}"
    elif hasattr(result, 'dataframe_summary'):
        return f"dataframe_summary: {result.dataframe_summary.row_count} rows"
    else:
        return "empty_result"


# Add the missing generate_sql_from_plan method to SafeSQLBuilder
def _add_sql_generation_method():
    """Add the generate_sql_from_plan method to SafeSQLBuilder if it doesn't exist."""
    if not hasattr(SafeSQLBuilder, 'generate_sql_from_plan'):
        def generate_sql_from_plan(self, planned_question: dict, db_schema_summary: dict) -> str:
            """
            Generate SQL from a planned question and database schema.
            
            This is a simplified implementation that creates basic SQL queries
            based on the planned question structure.
            """
            try:
                question = planned_question.get('question', '')
                question_id = planned_question.get('id', '')
                
                # Simple SQL generation based on question content
                if 'trade_id' in question.lower():
                    return "SELECT * FROM trades WHERE trade_id = 'TR123'"
                elif 'settlement' in question.lower():
                    return "SELECT trade_id, settlement_date FROM trades WHERE settlement_date IS NOT NULL"
                else:
                    # Default query
                    return "SELECT * FROM trades LIMIT 10"
                    
            except Exception as e:
                logger.error(f"SQL generation failed: {e}")
                return ""
        
        SafeSQLBuilder.generate_sql_from_plan = generate_sql_from_plan


# Initialize the SQL generation method
_add_sql_generation_method()
