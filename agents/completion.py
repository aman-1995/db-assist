"""
Completion Agent implementation for the database assist system.

This module provides the main Completion Agent that synthesizes answers from
the Answer Agent into a final, user-facing response with provenance and confidence.
"""

import asyncio
import json
import logging
import os
import yaml
from datetime import datetime, timezone
from typing import Dict, List, Optional, Any

from core.schemas import CompletionOutput, SubAnswerSummary, CompletionSource, Provenance
from core.llm_client import LLMClient
from core.completion_utils import (
    _summarize_sub_answer,
    _aggregate_confidences,
    _detect_conflicts,
    _collect_provenance,
    _compose_overall_rationale,
    _compose_user_text_with_llm
)

# Set up logging
logger = logging.getLogger(__name__)

# Ensure logs directory exists
os.makedirs("logs", exist_ok=True)

# Configure file logging for completion agent
file_handler = logging.FileHandler("logs/completion.log")
file_handler.setLevel(logging.INFO)
formatter = logging.Formatter('%(message)s')  # JSON lines format
file_handler.setFormatter(formatter)
logger.addHandler(file_handler)
logger.setLevel(logging.INFO)


async def complete_responses(
    user_query: str,
    planned_questions: List[dict],
    answer_outputs: List[dict],
    orchestrator_output: Optional[dict] = None,
    retrieval_outputs: Optional[List[dict]] = None,
    llm_client: Optional[LLMClient] = None,
) -> CompletionOutput:
    """
    Complete responses by synthesizing sub-answers into a final response.
    
    Args:
        user_query: Original user query
        planned_questions: List of planned sub-questions from planner
        answer_outputs: List of AnswerOutput dicts from Answer Agent
        orchestrator_output: Optional OrchestratorOutput dict
        retrieval_outputs: Optional list of RetrievalOutput dicts for provenance
        llm_client: Optional LLMClient instance. If None, creates default LLMClient()
        
    Returns:
        Validated CompletionOutput Pydantic model
        
    Raises:
        ValueError: If required inputs are missing or invalid
    """
    # Validate inputs
    if not user_query:
        raise ValueError("user_query is required")
    if not planned_questions:
        raise ValueError("planned_questions is required")
    if not answer_outputs:
        return _create_no_answers_completion(user_query)
    
    # Initialize LLM client if not provided
    if llm_client is None:
        llm_client = LLMClient()
    
    timestamp = datetime.now(timezone.utc).isoformat()
    
    # Log start of processing
    log_entry = {
        "timestamp": timestamp,
        "user_query": user_query[:2000],  # Truncate for logging
        "planned_questions": [q.get('id', 'unknown') for q in planned_questions],
        "answer_count": len(answer_outputs),
        "action": "start_processing"
    }
    logger.info(json.dumps(log_entry))
    
    try:
        # Step A: Load seeds & fallback prompts
        system_prompt, user_prompt_template = _load_prompts()
        
        # Step B: Core aggregation logic
        sub_answer_summaries = [_summarize_sub_answer(answer) for answer in answer_outputs]
        aggregated_confidence = _aggregate_confidences(answer_outputs)
        conflict_detected, conflict_descriptions = _detect_conflicts(answer_outputs)
        
        # Step C: Collect provenance
        sources = _collect_provenance(answer_outputs, retrieval_outputs, orchestrator_output)
        
        # Step D: Conflict resolution & escalation
        requires_human_review = False
        if conflict_detected and aggregated_confidence >= 0.7:
            # High confidence conflicting answers - reduce confidence and flag for review
            aggregated_confidence = aggregated_confidence * 0.6
            requires_human_review = True
        
        # Step E: LLM use for final composition (optional, robust)
        final_answer = ""
        overall_rationale = ""
        llm_raw_response = None
        fallback_used = False
        
        try:
            # Check if prompts were loaded successfully
            if not system_prompt or not user_prompt_template:
                logger.error("No prompts available - using deterministic logic")
                fallback_used = True
                completion_output = _create_deterministic_completion(
                    user_query, sub_answer_summaries, aggregated_confidence,
                    conflict_detected, conflict_descriptions, sources, timestamp,
                    orchestrator_output, retrieval_outputs
                )
            else:
                # Prepare context for LLM
                context = {
                    "user_query": user_query,
                    "planned_questions": planned_questions,
                    "answer_outputs": answer_outputs,
                    "orchestrator_output": orchestrator_output
                }
                
                # Truncate context if too long
                context_str = json.dumps(context, indent=2)
                if len(context_str) > 10000:
                    context_str = context_str[:10000] + "... (truncated)"
                    log_entry["context_truncated"] = True
                
                # Format user prompt
                user_prompt = user_prompt_template.format(
                    user_query=user_query,
                    planned_questions=json.dumps(planned_questions, indent=2),
                    answer_outputs=context_str,
                    orchestrator_output=json.dumps(orchestrator_output or {}, indent=2)
                )
                
                # Call LLM
                llm_raw_response = await llm_client.generate(
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    model="gemini-flash-2.0",
                    temperature=0.0,
                    max_output_tokens=512
                )
                
                # Try to parse LLM response
                completion_output = _parse_llm_response(
                    llm_raw_response, user_query, sub_answer_summaries, 
                    aggregated_confidence, sources, timestamp
                )
            
        except Exception as e:
            logger.warning(f"LLM processing failed: {e}, falling back to deterministic logic")
            fallback_used = True
            completion_output = _create_deterministic_completion(
                user_query, sub_answer_summaries, aggregated_confidence,
                conflict_detected, conflict_descriptions, sources, timestamp,
                orchestrator_output, retrieval_outputs
            )
        
        # Step F: Build CompletionOutput and validate
        # Ensure provenance is set correctly
        completion_output.provenance = Provenance(
            timestamp=timestamp,
            agent="completion_v1",
            method="llm_synthesis" if not fallback_used else "deterministic_fallback"
        )
        
        # Step G: Logging & audit trail
        log_entry = {
            "timestamp": timestamp,
            "user_query": user_query[:2000],
            "planned_questions": [q.get('id', 'unknown') for q in planned_questions],
            "answers_summary": sub_answer_summaries,
            "agents_summary": _build_agents_summary(orchestrator_output, planned_questions, retrieval_outputs, answer_outputs),
            "final_output": completion_output.model_dump(),
            "conflict_detected": conflict_detected,
            "requires_human_review": requires_human_review,
            "llm_raw_response": llm_raw_response[:500] + "..." if llm_raw_response and len(llm_raw_response) > 500 else llm_raw_response,
            "internal_notes": f"fallback_used: {fallback_used}",
            "action": "completed"
        }
        logger.info(json.dumps(log_entry))
        
        return completion_output
        
    except Exception as e:
        logger.error(f"Error in completion processing: {e}")
        
        # Create fallback completion
        fallback_completion = _create_error_completion(user_query, str(e), timestamp)
        
        # Log error
        log_entry = {
            "timestamp": timestamp,
            "user_query": user_query[:2000],
            "error": str(e),
            "fallback_completion": fallback_completion.model_dump(),
            "action": "error_fallback"
        }
        logger.error(json.dumps(log_entry))
        
        return fallback_completion


def _load_prompts() -> tuple[str, str]:
    """Load prompts from seeds/completion.yaml if available, otherwise fall back to seeds/fallback/completion.yaml."""
    # Try primary seeds file first
    try:
        with open("seeds/completion.yaml", "r") as f:
            config = yaml.safe_load(f)
            system_prompt = config["query"]["system_prompt"]
            user_prompt_template = config["query"]["prompt"]
            if system_prompt and user_prompt_template:
                return system_prompt, user_prompt_template
    except (FileNotFoundError, KeyError, yaml.YAMLError) as e:
        logger.info(f"Could not load seeds/completion.yaml: {e}")
    
    # Fall back to fallback directory
    try:
        with open("seeds/fallback/completion.yaml", "r") as f:
            config = yaml.safe_load(f)
            system_prompt = config["query"]["system_prompt"]
            user_prompt_template = config["query"]["prompt"]
            if system_prompt and user_prompt_template:
                logger.info("Using fallback prompts from seeds/fallback/completion.yaml")
                return system_prompt, user_prompt_template
    except (FileNotFoundError, KeyError, yaml.YAMLError) as e:
        logger.error(f"Could not load fallback prompts: {e}")
    
    # Ultimate fallback - return empty strings to trigger error handling
    logger.error("No prompts available - neither primary nor fallback files found")
    return "", ""


def _parse_llm_response(
    llm_response: str, 
    user_query: str, 
    sub_answer_summaries: List[str],
    aggregated_confidence: float,
    sources: List[dict],
    timestamp: str
) -> CompletionOutput:
    """Parse LLM response and create CompletionOutput."""
    try:
        # Try to extract JSON from response
        response_text = llm_response.strip()
        
        # Look for JSON object in the response
        start_idx = response_text.find('{')
        end_idx = response_text.rfind('}') + 1
        
        if start_idx == -1 or end_idx == 0:
            raise ValueError("No JSON object found in LLM response")
        
        json_str = response_text[start_idx:end_idx]
        
        # Try to fix common JSON issues
        if not json_str.endswith('}'):
            # Try to find the last complete field
            last_comma = json_str.rfind(',')
            if last_comma > 0:
                json_str = json_str[:last_comma] + '}'
            else:
                # If no comma, try to close the JSON
                json_str = json_str + '}'
        
        parsed_data = json.loads(json_str)
        
        # Validate and create CompletionOutput
        completion_output = CompletionOutput.model_validate(parsed_data)
        
        # Ensure required fields are set
        if not completion_output.sub_answers:
            completion_output.sub_answers = [
                SubAnswerSummary(question_id=f"q{i+1}", summary=summary)
                for i, summary in enumerate(sub_answer_summaries)
            ]
        
        # Ensure sources are properly formatted
        completion_sources = []
        for source in sources:
            completion_sources.append(CompletionSource(
                doc_id=source.get('doc_id'),
                chunk_id=source.get('chunk_id'),
                sql=source.get('sql')
            ))
        completion_output.sources = completion_sources
        
        return completion_output
        
    except (json.JSONDecodeError, ValueError, KeyError) as e:
        logger.warning(f"Failed to parse LLM response as JSON: {e}")
        logger.warning(f"Raw response was: {llm_response[:200]}...")
        raise ValueError(f"Invalid LLM response format: {e}")


def _create_deterministic_completion(
    user_query: str,
    sub_answer_summaries: List[str],
    aggregated_confidence: float,
    conflict_detected: bool,
    conflict_descriptions: List[str],
    sources: List[dict],
    timestamp: str,
    orchestrator_output: Optional[dict] = None,
    retrieval_outputs: Optional[List[dict]] = None
) -> CompletionOutput:
    """Create completion using deterministic logic when LLM fails."""
    
    # Create sub-answers
    sub_answers = []
    for i, summary in enumerate(sub_answer_summaries):
        question_id = f"q{i+1}"
        sub_answers.append(SubAnswerSummary(
            question_id=question_id,
            summary=summary
        ))
    
    # Compose final answer
    if conflict_detected:
        final_answer = f"Analysis of '{user_query}' found conflicting information across sources. "
        final_answer += "Conflicting answers require human review to determine the correct outcome."
    else:
        final_answer = f"Based on analysis of '{user_query}': "
        if aggregated_confidence >= 0.8:
            final_answer += "Strong evidence supports a consistent conclusion across all sources."
        elif aggregated_confidence >= 0.6:
            final_answer += "Moderate evidence available with generally consistent findings."
        else:
            final_answer += "Limited evidence available; results should be verified."
    
    # Compose overall rationale
    overall_rationale = _compose_overall_rationale(
        [], conflict_detected, conflict_descriptions, orchestrator_output, retrieval_outputs
    )
    
    # Format sources
    completion_sources = []
    for source in sources:
        completion_sources.append(CompletionSource(
            doc_id=source.get('doc_id'),
            chunk_id=source.get('chunk_id'),
            sql=source.get('sql')
        ))
    
    return CompletionOutput(
        final_answer=final_answer,
        sub_answers=sub_answers,
        confidence=aggregated_confidence,
        overall_rationale=overall_rationale,
        provenance=Provenance(timestamp=timestamp, agent="completion_v1"),
        sources=completion_sources
    )


def _create_no_answers_completion(user_query: str) -> CompletionOutput:
    """Create completion when no answers are available."""
    timestamp = datetime.now(timezone.utc).isoformat()
    
    return CompletionOutput(
        final_answer=f"No evidence found to answer the query: '{user_query}'",
        sub_answers=[],
        confidence=0.05,
        overall_rationale="No answer outputs provided for completion",
        provenance=Provenance(timestamp=timestamp, agent="completion_v1"),
        sources=[]
    )


def _create_error_completion(user_query: str, error_message: str, timestamp: str) -> CompletionOutput:
    """Create completion when an error occurs."""
    return CompletionOutput(
        final_answer=f"Could not produce final answer due to internal error; please retry or escalate.",
        sub_answers=[],
        confidence=0.05,
        overall_rationale=f"Error occurred during completion: {error_message}",
        provenance=Provenance(timestamp=timestamp, agent="completion_v1"),
        sources=[]
    )


def _build_agents_summary(
    orchestrator_output: Optional[dict],
    planned_questions: List[dict],
    retrieval_outputs: Optional[List[dict]],
    answer_outputs: List[dict]
) -> dict:
    """Build agents summary for logging."""
    summary = {}
    
    if orchestrator_output:
        datasources = orchestrator_output.get('datasources', [])
        if datasources:
            source_names = [ds.get('name', 'unknown') for ds in datasources]
            summary['orchestrator'] = f"selected {'+'.join(source_names)}"
    
    if planned_questions:
        question_ids = [q.get('id', 'unknown') for q in planned_questions]
        summary['planner'] = f"split into {','.join(question_ids)}"
    
    if retrieval_outputs:
        retrieval_summary = []
        for retrieval in retrieval_outputs:
            datasource = retrieval.get('datasource', 'unknown')
            if datasource == 'policy':
                items = retrieval.get('retrieved_items', [])
                if items:
                    doc_chunks = [f"{item.get('doc_id', 'doc')}:{item.get('chunk_id', 'chunk')}" for item in items[:2]]
                    retrieval_summary.append(f"policy {','.join(doc_chunks)}")
            elif datasource == 'database':
                retrieval_summary.append("db rows")
            elif datasource == 'faq':
                retrieval_summary.append("faq items")
        if retrieval_summary:
            summary['retrieval'] = f"returned {','.join(retrieval_summary)}"
    
    if answer_outputs:
        answer_summary = []
        for answer in answer_outputs:
            qid = answer.get('question_id', 'unknown')
            confidence = answer.get('confidence', 0.0)
            status = "ok" if confidence >= 0.7 else "low_conf"
            answer_summary.append(f"{qid} {status}")
        summary['answer'] = f"processed {','.join(answer_summary)}"
    
    return summary