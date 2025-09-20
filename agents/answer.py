"""
Answer Agent implementation for the database assist system.

This module provides the main Answer Agent that processes planned questions
and retrieval outputs to generate structured answers using both LLM assistance
and deterministic validation logic.
"""

import asyncio
import json
import logging
import os
import yaml
from datetime import datetime, timezone
from typing import Dict, List, Optional, Any

from core.schemas import AnswerOutput, SupportingRef, DataEvidence, Provenance
from core.llm_client import LLMClient
from core.validators import (
    business_days_between,
    is_within_t_plus_n,
    normalize_confidence,
    evidence_confidence_from_retrievals,
    compute_deterministic_checks
)

# Set up logging
logger = logging.getLogger(__name__)

# Ensure logs directory exists
os.makedirs("logs", exist_ok=True)

# Configure file logging for answer agent
file_handler = logging.FileHandler("logs/answer.log")
file_handler.setLevel(logging.INFO)
formatter = logging.Formatter('%(message)s')  # JSON lines format
file_handler.setFormatter(formatter)
logger.addHandler(file_handler)
logger.setLevel(logging.INFO)


async def answer_question(
    planned_question: dict,
    retrieval_outputs: List[dict],
    db_schema_summary: Optional[dict] = None,
    llm_client: Optional[LLMClient] = None,
) -> AnswerOutput:
    """
    Answer a planned question using retrieval outputs and optional LLM assistance.
    
    Args:
        planned_question: SubQuestion dict from Planner containing id, datasource, question, rationale
        retrieval_outputs: List of RetrievalOutput dicts (policy chunks, DB dataframe_summary, FAQ snippets)
        db_schema_summary: Optional database schema summary
        llm_client: Optional LLMClient instance. If None, creates default LLMClient()
        
    Returns:
        Validated AnswerOutput Pydantic model
        
    Raises:
        ValueError: If planned_question is missing required fields
    """
    # Validate inputs
    if not planned_question or not planned_question.get('id'):
        raise ValueError("planned_question must contain 'id' field")
    
    if not retrieval_outputs:
        return _create_no_evidence_answer(planned_question)
    
    # Initialize LLM client if not provided
    if llm_client is None:
        llm_client = LLMClient()
    
    question_id = planned_question['id']
    timestamp = datetime.now(timezone.utc).isoformat()
    
    # Log start of processing
    log_entry = {
        "timestamp": timestamp,
        "planned_question_id": question_id,
        "retrieval_evidence_summary": _summarize_retrievals(retrieval_outputs),
        "action": "start_processing"
    }
    logger.info(json.dumps(log_entry))
    
    try:
        # Perform deterministic checks first
        deterministic_checks = compute_deterministic_checks(retrieval_outputs)
        
        # Try LLM-assisted answer generation
        llm_response = None
        fallback_used = False
        
        try:
            # Load prompts from seeds/answer.yaml or fallback
            system_prompt, user_prompt_template = _load_prompts()
            
            # Check if prompts were loaded successfully
            if not system_prompt or not user_prompt_template:
                logger.error("No prompts available - using deterministic logic")
                fallback_used = True
                answer_output = _create_deterministic_answer(
                    planned_question, retrieval_outputs, deterministic_checks
                )
            else:
                # Prepare context for LLM
                context = _prepare_llm_context(planned_question, retrieval_outputs, db_schema_summary)
                
                # Truncate context if too long
                context_str = json.dumps(context, indent=2)
                if len(context_str) > 10000:
                    context_str = context_str[:10000] + "... (truncated)"
                    log_entry["context_truncated"] = True
                
                # Format user prompt
                user_prompt = user_prompt_template.format(
                    planned_question=json.dumps(planned_question, indent=2),
                    retrieval_outputs=context_str,
                    db_schema_summary=json.dumps(db_schema_summary or {}, indent=2)
                )
                
                # Call LLM
                llm_response = await llm_client.generate(
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    model="gemini-flash-2.0",
                    temperature=0.0,
                    max_output_tokens=1024
                )
                
                # Try to parse LLM response as JSON
                answer_output = _parse_llm_response(llm_response, planned_question, deterministic_checks)
            
        except Exception as e:
            logger.warning(f"LLM processing failed: {e}, falling back to deterministic logic")
            fallback_used = True
            answer_output = _create_deterministic_answer(
                planned_question, retrieval_outputs, deterministic_checks
            )
        
        # Ensure provenance is set correctly
        answer_output.provenance = Provenance(
            timestamp=timestamp,
            agent="answer_v1"
        )
        
        # Log completion
        log_entry = {
            "timestamp": timestamp,
            "planned_question_id": question_id,
            "llm_raw_response": llm_response[:500] + "..." if llm_response and len(llm_response) > 500 else llm_response,
            "deterministic_checks": deterministic_checks,
            "final_output": answer_output.model_dump(),
            "fallback_used": fallback_used,
            "action": "completed"
        }
        logger.info(json.dumps(log_entry))
        
        return answer_output
        
    except Exception as e:
        logger.error(f"Error processing question {question_id}: {e}")
        
        # Create fallback answer
        fallback_answer = _create_error_answer(planned_question, str(e))
        fallback_answer.provenance = Provenance(
            timestamp=timestamp,
            agent="answer_v1"
        )
        
        # Log error
        log_entry = {
            "timestamp": timestamp,
            "planned_question_id": question_id,
            "error": str(e),
            "fallback_answer": fallback_answer.model_dump(),
            "action": "error_fallback"
        }
        logger.error(json.dumps(log_entry))
        
        return fallback_answer


def _load_prompts() -> tuple[str, str]:
    """Load prompts from seeds/answer.yaml if available, otherwise fall back to seeds/fallback/answer.yaml."""
    # Try primary seeds file first
    try:
        with open("seeds/answer.yaml", "r") as f:
            config = yaml.safe_load(f)
            system_prompt = config["query"]["system_prompt"]
            user_prompt_template = config["query"]["prompt"]
            if system_prompt and user_prompt_template:
                return system_prompt, user_prompt_template
    except (FileNotFoundError, KeyError, yaml.YAMLError) as e:
        logger.info(f"Could not load seeds/answer.yaml: {e}")
    
    # Fall back to fallback directory
    try:
        with open("seeds/fallback/answer.yaml", "r") as f:
            config = yaml.safe_load(f)
            system_prompt = config["query"]["system_prompt"]
            user_prompt_template = config["query"]["prompt"]
            if system_prompt and user_prompt_template:
                logger.info("Using fallback prompts from seeds/fallback/answer.yaml")
                return system_prompt, user_prompt_template
    except (FileNotFoundError, KeyError, yaml.YAMLError) as e:
        logger.error(f"Could not load fallback prompts: {e}")
    
    # Ultimate fallback - return empty strings to trigger error handling
    logger.error("No prompts available - neither primary nor fallback files found")
    return "", ""


def _prepare_llm_context(planned_question: dict, retrieval_outputs: List[dict], db_schema_summary: Optional[dict]) -> dict:
    """Prepare structured context for LLM processing."""
    context = {
        "planned_question": planned_question,
        "retrieval_summary": {
            "total_retrievals": len(retrieval_outputs),
            "datasources": list(set(r.get('datasource', 'unknown') for r in retrieval_outputs))
        }
    }
    
    # Add structured retrieval data
    for retrieval in retrieval_outputs:
        datasource = retrieval.get('datasource', 'unknown')
        
        if datasource == 'database':
            context["database_evidence"] = {
                "sql_used": retrieval.get('sql_used', ''),
                "dataframe_summary": retrieval.get('dataframe_summary', {})
            }
        elif datasource == 'policy':
            context["policy_evidence"] = {
                "retrieved_items": retrieval.get('retrieved_items', [])
            }
        elif datasource == 'faq':
            context["faq_evidence"] = {
                "retrieved_items": retrieval.get('retrieved_items', [])
            }
    
    if db_schema_summary:
        context["db_schema_summary"] = db_schema_summary
    
    return context


def _parse_llm_response(llm_response: str, planned_question: dict, deterministic_checks: dict) -> AnswerOutput:
    """Parse LLM response and create AnswerOutput."""
    try:
        # Try to extract JSON from response
        response_text = llm_response.strip()
        
        # Look for JSON object in the response
        start_idx = response_text.find('{')
        end_idx = response_text.rfind('}') + 1
        
        if start_idx == -1 or end_idx == 0:
            raise ValueError("No JSON object found in LLM response")
        
        json_str = response_text[start_idx:end_idx]
        
        # Log the JSON string for debugging
        logger.debug(f"Parsing JSON: {json_str[:100]}...")
        
        parsed_data = json.loads(json_str)
        
        # Validate and create AnswerOutput
        answer_output = AnswerOutput.model_validate(parsed_data)
        
        # Override question_id to ensure consistency
        answer_output.question_id = planned_question['id']
        
        # Validate confidence is in valid range
        answer_output.confidence = normalize_confidence(answer_output.confidence)
        
        return answer_output
        
    except (json.JSONDecodeError, ValueError, KeyError) as e:
        logger.warning(f"Failed to parse LLM response as JSON: {e}")
        logger.warning(f"Raw response was: {llm_response[:200]}...")
        raise ValueError(f"Invalid LLM response format: {e}")


def _create_deterministic_answer(
    planned_question: dict, 
    retrieval_outputs: List[dict], 
    deterministic_checks: dict
) -> AnswerOutput:
    """Create answer using deterministic logic when LLM fails."""
    question_id = planned_question['id']
    
    # Base confidence from evidence
    base_confidence = evidence_confidence_from_retrievals(retrieval_outputs)
    
    # Determine answer based on deterministic checks
    answer_text = "Based on available evidence: "
    rationale_parts = []
    confidence = base_confidence
    
    # Check T+2 compliance
    if deterministic_checks['t_plus_n_compliance'] is not None:
        if deterministic_checks['t_plus_n_compliance']:
            answer_text += "Settlement appears to be within T+2 requirements. "
            rationale_parts.append("T+2 compliance verified")
            confidence = min(0.95, base_confidence * 1.1)  # Boost confidence
        else:
            answer_text += "Settlement appears to be outside T+2 requirements. "
            rationale_parts.append("T+2 compliance failed")
            confidence = base_confidence * 0.8  # Reduce confidence
    
    # Check for exceptions
    if deterministic_checks['exception_keywords_found']:
        answer_text += "Policy exceptions may apply. "
        rationale_parts.append("Exception keywords found in policy")
        confidence = confidence * 0.7  # Reduce confidence due to exceptions
    
    # Add evidence summary
    if deterministic_checks['db_evidence_available']:
        rationale_parts.append("DB evidence available")
    if deterministic_checks['policy_evidence_available']:
        rationale_parts.append("Policy evidence available")
    if deterministic_checks['faq_evidence_available']:
        rationale_parts.append("FAQ evidence available")
    
    # Create supporting references
    supporting_refs = []
    for exception_chunk in deterministic_checks['exception_keywords_found']:
        supporting_refs.append(SupportingRef(
            doc_id=exception_chunk['doc_id'],
            chunk_id=exception_chunk['chunk_id']
        ))
    
    # Create data evidence
    data_evidence = []
    for retrieval in retrieval_outputs:
        if retrieval.get('datasource') == 'database':
            dataframe_summary = retrieval.get('dataframe_summary', {})
            sample_rows = dataframe_summary.get('sample_rows', [])
            for row in sample_rows[:3]:  # Limit to first 3 rows
                data_evidence.append(DataEvidence(
                    trade_id=row.get('trade_id'),
                    settlement_date=row.get('settlement_date'),
                    additional_data=row
                ))
    
    return AnswerOutput(
        question_id=question_id,
        answer_text=answer_text.strip(),
        supporting_refs=supporting_refs,
        data_evidence=data_evidence,
        confidence=normalize_confidence(confidence),
        rationale="; ".join(rationale_parts),
        provenance=Provenance(timestamp="", agent="answer_v1")  # Will be overridden
    )


def _create_no_evidence_answer(planned_question: dict) -> AnswerOutput:
    """Create answer when no evidence is available."""
    return AnswerOutput(
        question_id=planned_question['id'],
        answer_text="No evidence found to answer the question.",
        supporting_refs=[],
        data_evidence=[],
        confidence=0.05,
        rationale="No retrieval outputs provided",
        provenance=Provenance(timestamp="", agent="answer_v1")  # Will be overridden
    )


def _create_error_answer(planned_question: dict, error_message: str) -> AnswerOutput:
    """Create answer when an error occurs."""
    return AnswerOutput(
        question_id=planned_question['id'],
        answer_text=f"Unable to process question due to error: {error_message}",
        supporting_refs=[],
        data_evidence=[],
        confidence=0.0,
        rationale=f"Error occurred during processing: {error_message}",
        provenance=Provenance(timestamp="", agent="answer_v1")  # Will be overridden
    )


def _summarize_retrievals(retrieval_outputs: List[dict]) -> dict:
    """Create a summary of retrieval outputs for logging."""
    summary = {
        "count": len(retrieval_outputs),
        "datasources": {}
    }
    
    for retrieval in retrieval_outputs:
        datasource = retrieval.get('datasource', 'unknown')
        if datasource not in summary['datasources']:
            summary['datasources'][datasource] = 0
        summary['datasources'][datasource] += 1
    
    return summary