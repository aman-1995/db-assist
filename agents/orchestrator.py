"""
Orchestrator Agent implementation.

This module provides the main orchestrator agent that analyzes user queries
and determines which data sources are needed to answer them.
"""

import json
import logging
import os
import yaml
from datetime import datetime, timezone
from typing import Dict, List, Optional, Any

from core.schemas import OrchestratorOutput, DataSource, Provenance
from core.llm_client import LLMClient


# Configure logging
def _setup_logging():
    """Set up logging for the orchestrator."""
    log_dir = "logs"
    os.makedirs(log_dir, exist_ok=True)
    
    logger = logging.getLogger("orchestrator")
    logger.setLevel(logging.INFO)
    
    # Remove existing handlers to avoid duplicates
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)
    
    # Create file handler for JSON lines logging
    file_handler = logging.FileHandler(os.path.join(log_dir, "orchestrator.log"))
    file_handler.setLevel(logging.INFO)
    
    # Create formatter for JSON lines
    formatter = logging.Formatter('%(message)s')
    file_handler.setFormatter(formatter)
    
    logger.addHandler(file_handler)
    return logger


# Initialize logger
_logger = _setup_logging()


# Fallback prompts will be loaded from seeds/fallback/orchestrator.yaml


def _safe_load_yaml_prompts() -> tuple[str, str]:
    """
    Load system and user prompts from seeds/orchestrator.yaml if available,
    otherwise fall back to seeds/fallback/orchestrator.yaml.
    
    Returns:
        Tuple of (system_prompt, user_prompt)
    """
    # Try primary seeds file first
    try:
        with open("seeds/orchestrator.yaml", "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        
        if "query" in data:
            query_data = data["query"]
            system_prompt = query_data.get("system_prompt", "")
            user_prompt = query_data.get("prompt", "")
            if system_prompt and user_prompt:
                return system_prompt, user_prompt
    except (FileNotFoundError, yaml.YAMLError, KeyError) as e:
        _logger.info(f"Could not load prompts from seeds/orchestrator.yaml: {e}")
    
    # Fall back to fallback directory
    try:
        with open("seeds/fallback/orchestrator.yaml", "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        
        if "query" in data:
            query_data = data["query"]
            system_prompt = query_data.get("system_prompt", "")
            user_prompt = query_data.get("prompt", "")
            if system_prompt and user_prompt:
                _logger.info("Using fallback prompts from seeds/fallback/orchestrator.yaml")
                return system_prompt, user_prompt
    except (FileNotFoundError, yaml.YAMLError, KeyError) as e:
        _logger.error(f"Could not load fallback prompts: {e}")
    
    # Ultimate fallback - return empty strings to trigger error handling
    _logger.error("No prompts available - neither primary nor fallback files found")
    return "", ""


def _fallback_decision(user_query: str) -> OrchestratorOutput:
    """
    Perform fallback heuristics-based decision when LLM fails.
    
    Args:
        user_query: The user's query string
        
    Returns:
        OrchestratorOutput with heuristic-based decisions
    """
    # Define keyword patterns for each datasource
    keywords_policy = ["policy", "compliance", "exception", "T+2", "settlement rule", "regulation", "guideline"]
    keywords_db = ["trade_id", "trade", "settlement", "transaction", "trade_date", "settlement_date", "TR", "ID"]
    keywords_faq = ["how", "faq", "help", "how-to", "what is", "explain", "tutorial"]
    
    # Count keyword matches (case-insensitive)
    query_lower = user_query.lower()
    
    policy_matches = sum(1 for keyword in keywords_policy if keyword.lower() in query_lower)
    db_matches = sum(1 for keyword in keywords_db if keyword.lower() in query_lower)
    faq_matches = sum(1 for keyword in keywords_faq if keyword.lower() in query_lower)
    
    # Build datasources list
    datasources = []
    
    if policy_matches > 0:
        confidence = min(0.95, 0.55 + 0.15 * policy_matches)
        datasources.append(DataSource(
            name="policy",
            reasoning=f"Query contains {policy_matches} policy-related keywords - fallback heuristic",
            confidence=confidence
        ))
    
    if db_matches > 0:
        confidence = min(0.95, 0.55 + 0.15 * db_matches)
        datasources.append(DataSource(
            name="database",
            reasoning=f"Query contains {db_matches} database-related keywords - fallback heuristic",
            confidence=confidence
        ))
    
    if faq_matches > 0:
        confidence = min(0.95, 0.55 + 0.15 * faq_matches)
        datasources.append(DataSource(
            name="faq",
            reasoning=f"Query contains {faq_matches} FAQ-related keywords - fallback heuristic",
            confidence=confidence
        ))
    
    # If no keywords matched, return empty datasources
    if not datasources:
        datasources = []
        overall_rationale = "No specific keywords detected - fallback heuristic could not determine relevant datasources"
    else:
        overall_rationale = f"Fallback heuristic detected {len(datasources)} relevant datasources based on keyword matching"
    
    return OrchestratorOutput(
        datasources=datasources,
        overall_rationale=overall_rationale,
        provenance=Provenance(
            timestamp=datetime.now(timezone.utc).isoformat(),
            agent="orchestrator_v1"
        )
    )


async def _call_llm(
    system_prompt: str,
    user_prompt: str,
    llm_client: LLMClient
) -> str:
    """
    Call the LLM with the provided prompts.
    
    Args:
        system_prompt: System prompt for the model
        user_prompt: User prompt for the model
        llm_client: LLM client instance
        
    Returns:
        Raw text response from the model
        
    Raises:
        Exception: If LLM call fails
    """
    try:
        return await llm_client.generate(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            model="gemini-flash-2.0",
            temperature=0.0,
            max_output_tokens=1024
        )
    except Exception as e:
        _logger.error(f"LLM call failed: {e}")
        raise


def _log_orchestration_run(
    user_query: str,
    llm_raw_response: Optional[str],
    parsed_json: Optional[Dict[str, Any]],
    final_output: OrchestratorOutput,
    fallback_used: bool,
    error: Optional[str] = None
) -> None:
    """
    Log orchestration run details to JSON lines format.
    
    Args:
        user_query: Original user query
        llm_raw_response: Raw response from LLM (if any)
        parsed_json: Parsed JSON from LLM (if any)
        final_output: Final OrchestratorOutput
        fallback_used: Whether fallback heuristics were used
        error: Error message (if any)
    """
    # Truncate long queries for safety
    truncated_query = user_query[:2000] if len(user_query) > 2000 else user_query
    
    log_entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "user_query": truncated_query,
        "llm_raw_response": llm_raw_response,
        "parsed_json": parsed_json,
        "final_output": final_output.model_dump(),
        "fallback_used": fallback_used,
        "error": error
    }
    
    _logger.info(json.dumps(log_entry))


async def orchestrate(
    user_query: str,
    db_schema_summary: Dict[str, Any],
    policy_index_summary: Dict[str, Any],
    faq_index_summary: Optional[Dict[str, Any]] = None,
    llm_client: Optional[LLMClient] = None
) -> OrchestratorOutput:
    """
    Orchestrate data source selection for a user query.
    
    This function analyzes the user's query and determines which data sources
    (policy, database, faq) are needed to provide a comprehensive answer.
    
    Args:
        user_query: The user's natural language query
        db_schema_summary: Summary of database schema information
        policy_index_summary: Summary of policy document index
        faq_index_summary: Optional summary of FAQ index
        llm_client: Optional LLM client instance (creates default if not provided)
        
    Returns:
        OrchestratorOutput with selected data sources and reasoning
        
    Raises:
        ValueError: If user_query is empty or invalid
    """
    # Validate inputs
    if not user_query or not user_query.strip():
        fallback_output = OrchestratorOutput(
            datasources=[],
            overall_rationale="Empty query provided",
            provenance=Provenance(
                timestamp=datetime.now(timezone.utc).isoformat(),
                agent="orchestrator_v1"
            )
        )
        _log_orchestration_run(
            user_query="",
            llm_raw_response=None,
            parsed_json=None,
            final_output=fallback_output,
            fallback_used=True,
            error="Empty query"
        )
        return fallback_output
    
    # Initialize LLM client if not provided
    if llm_client is None:
        llm_client = LLMClient()
    
    # Load prompts
    system_prompt, user_prompt_template = _safe_load_yaml_prompts()
    
    # Check if prompts were loaded successfully
    if not system_prompt or not user_prompt_template:
        _logger.error("No prompts available - using fallback heuristics")
        fallback_output = _fallback_decision(user_query)
        _log_orchestration_run(
            user_query=user_query,
            llm_raw_response=None,
            parsed_json=None,
            final_output=fallback_output,
            fallback_used=True,
            error="No prompts available"
        )
        return fallback_output
    
    # Prepare user prompt with placeholders
    user_prompt = user_prompt_template.format(
        user_query=user_query,
        db_schema_summary=json.dumps(db_schema_summary),
        policy_index_summary=json.dumps(policy_index_summary),
        faq_index_summary=json.dumps(faq_index_summary) if faq_index_summary else "null"
    )
    
    llm_raw_response = None
    parsed_json = None
    fallback_used = False
    error = None
    
    try:
        # Call LLM
        llm_raw_response = await _call_llm(system_prompt, user_prompt, llm_client)
        
        # Parse JSON response
        parsed_json = json.loads(llm_raw_response)
        
        # Validate and create OrchestratorOutput
        output = OrchestratorOutput.model_validate(parsed_json)
        
        # Ensure provenance is set correctly
        output.provenance.timestamp = datetime.now(timezone.utc).isoformat()
        if not output.provenance.agent:
            output.provenance.agent = "orchestrator_v1"
        
        _log_orchestration_run(
            user_query=user_query,
            llm_raw_response=llm_raw_response,
            parsed_json=parsed_json,
            final_output=output,
            fallback_used=False
        )
        
        return output
        
    except (json.JSONDecodeError, ValueError, Exception) as e:
        error = str(e)
        _logger.warning(f"LLM response parsing failed: {e}. Using fallback heuristics.")
        
        # Use fallback heuristics
        fallback_output = _fallback_decision(user_query)
        fallback_used = True
        
        _log_orchestration_run(
            user_query=user_query,
            llm_raw_response=llm_raw_response,
            parsed_json=parsed_json,
            final_output=fallback_output,
            fallback_used=True,
            error=error
        )
        
        return fallback_output