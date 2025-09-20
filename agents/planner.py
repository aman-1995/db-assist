"""
Planner Agent implementation for breaking down user queries into sub-questions.

This module implements the Planner Agent that takes a user query and orchestrator output,
then breaks it down into specific sub-questions for each data source (policy, database, FAQ).
"""

import json
import logging
import os
from datetime import datetime
from typing import Dict, List, Optional, Any

import yaml
from pydantic import ValidationError

from core.llm_client import LLMClient
from core.schemas import PlannerOutput, SubQuestion, Provenance


# Configure logging
logger = logging.getLogger(__name__)


class PlannerAgent:
    """
    Planner Agent for breaking down user queries into structured sub-questions.
    
    This agent takes a user query and orchestrator output, then creates specific
    sub-questions for each data source identified by the orchestrator.
    """
    
    def __init__(self, llm_client: Optional[LLMClient] = None):
        """
        Initialize the Planner Agent.
        
        Args:
            llm_client: Optional LLM client instance. If None, creates a new one.
        """
        self.llm_client = llm_client or LLMClient()
        self._setup_logging()
    
    def _setup_logging(self):
        """Set up logging to logs/planner.log."""
        # Ensure logs directory exists
        os.makedirs("logs", exist_ok=True)
        
        # Create file handler for planner logs
        log_file = "logs/planner.log"
        file_handler = logging.FileHandler(log_file, mode='a')
        file_handler.setLevel(logging.INFO)
        
        # Create formatter for JSON lines
        formatter = logging.Formatter('%(message)s')
        file_handler.setFormatter(formatter)
        
        # Add handler to logger
        logger.addHandler(file_handler)
        logger.setLevel(logging.INFO)
    
    def _load_prompts(self) -> tuple[str, str]:
        """
        Load prompts from seeds/planner.yaml if available,
        otherwise fall back to seeds/fallback/planner.yaml.
        
        Returns:
            Tuple of (system_prompt, user_prompt)
        """
        # Try primary seeds file first
        try:
            with open("seeds/planner.yaml", "r", encoding="utf-8") as f:
                data = yaml.safe_load(f)
            
            if "query" in data:
                query_data = data["query"]
                system_prompt = query_data.get("system_prompt", "")
                user_prompt = query_data.get("prompt", "")
                if system_prompt and user_prompt:
                    return system_prompt, user_prompt
        except (FileNotFoundError, KeyError, yaml.YAMLError) as e:
            logger.info(f"Could not load prompts from seeds/planner.yaml: {e}")
        
        # Fall back to fallback directory
        return self._get_fallback_prompts()
    
    def _get_fallback_prompts(self) -> tuple[str, str]:
        """
        Get fallback prompts from seeds/fallback/planner.yaml.
        
        Returns:
            Tuple of (system_prompt, user_prompt)
        """
        try:
            with open("seeds/fallback/planner.yaml", "r", encoding="utf-8") as f:
                data = yaml.safe_load(f)
            
            if "query" in data:
                query_data = data["query"]
                system_prompt = query_data.get("system_prompt", "")
                user_prompt = query_data.get("prompt", "")
                if system_prompt and user_prompt:
                    logger.info("Using fallback prompts from seeds/fallback/planner.yaml")
                    return system_prompt, user_prompt
        except (FileNotFoundError, yaml.YAMLError, KeyError) as e:
            logger.error(f"Could not load fallback prompts: {e}")
        
        # Ultimate fallback - return empty strings to trigger error handling
        logger.error("No fallback prompts available")
        return "", ""
    
    def _format_prompts(
        self,
        system_prompt: str,
        user_prompt: str,
        user_query: str,
        orchestrator_output: dict,
        db_schema_summary: dict,
        policy_index_summary: dict,
        faq_index_summary: Optional[dict] = None
    ) -> tuple[str, str]:
        """
        Format prompts with actual values.
        
        Args:
            system_prompt: System prompt template
            user_prompt: User prompt template
            user_query: User's original query
            orchestrator_output: Orchestrator output dict
            db_schema_summary: Database schema summary
            policy_index_summary: Policy index summary
            faq_index_summary: Optional FAQ index summary
            
        Returns:
            Tuple of (formatted_system_prompt, formatted_user_prompt)
        """
        # Safely convert dicts to JSON strings
        orchestrator_json = json.dumps(orchestrator_output, indent=2)
        db_schema_json = json.dumps(db_schema_summary, indent=2)
        policy_index_json = json.dumps(policy_index_summary, indent=2)
        faq_index_json = json.dumps(faq_index_summary or {}, indent=2)
        
        # Format user prompt with placeholders
        formatted_user_prompt = user_prompt.format(
            user_query=user_query,
            orchestrator_output=orchestrator_json,
            db_schema_summary=db_schema_json,
            policy_index_summary=policy_index_json,
            faq_index_summary=faq_index_json
        )
        
        return system_prompt, formatted_user_prompt
    
    def _create_fallback_sub_questions(
        self,
        user_query: str,
        orchestrator_output: dict
    ) -> List[SubQuestion]:
        """
        Create fallback sub-questions using simple heuristics.
        
        Args:
            user_query: User's original query
            orchestrator_output: Orchestrator output dict
            
        Returns:
            List of SubQuestion objects
        """
        sub_questions = []
        question_id = 1
        
        # Extract datasources from orchestrator output
        datasources = []
        if "datasources" in orchestrator_output:
            for ds in orchestrator_output["datasources"]:
                if isinstance(ds, dict) and "name" in ds:
                    datasources.append(ds["name"])
                elif isinstance(ds, str):
                    datasources.append(ds)
        
        # If no datasources found, use common ones
        if not datasources:
            datasources = ["policy", "database", "faq"]
        
        # Create generic sub-questions for each datasource
        for datasource in datasources:
            if datasource == "policy":
                question = f"Check relevant policy rules for {user_query}"
                rationale = "Need to understand applicable policy rules and regulations"
                confidence = 0.7
            elif datasource == "database":
                question = f"Retrieve relevant DB entries for {user_query}"
                rationale = "Need to access factual data from the database"
                confidence = 0.8
            elif datasource == "faq":
                question = f"Search FAQ for related answers to {user_query}"
                rationale = "Need to check frequently asked questions for relevant information"
                confidence = 0.6
            else:
                question = f"Search {datasource} for information about {user_query}"
                rationale = f"Need to query {datasource} for relevant information"
                confidence = 0.6
            
            # Adjust confidence based on keyword matches
            query_lower = user_query.lower()
            if any(keyword in query_lower for keyword in ["policy", "rule", "regulation", "compliance"]):
                if datasource == "policy":
                    confidence = min(0.9, confidence + 0.2)
            if any(keyword in query_lower for keyword in ["data", "database", "query", "table", "record"]):
                if datasource == "database":
                    confidence = min(0.9, confidence + 0.2)
            if any(keyword in query_lower for keyword in ["faq", "question", "help", "support"]):
                if datasource == "faq":
                    confidence = min(0.9, confidence + 0.2)
            
            sub_questions.append(SubQuestion(
                id=f"q{question_id}",
                datasource=datasource,
                question=question,
                rationale=rationale,
                confidence=confidence
            ))
            question_id += 1
        
        return sub_questions
    
    def _log_planner_run(
        self,
        user_query: str,
        orchestrator_output: dict,
        llm_raw_response: str,
        parsed_json: Optional[dict],
        final_output: PlannerOutput,
        fallback_used: bool,
        error: Optional[str] = None
    ):
        """
        Log planner run to logs/planner.log in JSON lines format.
        
        Args:
            user_query: User's original query
            orchestrator_output: Orchestrator output dict
            llm_raw_response: Raw LLM response
            parsed_json: Parsed JSON (if successful)
            final_output: Final PlannerOutput
            fallback_used: Whether fallback heuristics were used
            error: Optional error message
        """
        log_entry = {
            "timestamp": datetime.utcnow().isoformat() + "Z",
            "user_query": user_query[:500] if len(user_query) > 500 else user_query,  # Truncate for logging
            "orchestrator_output": orchestrator_output,
            "llm_raw_response": llm_raw_response,
            "parsed_json": parsed_json,
            "final_output": final_output.dict(),
            "fallback_used": fallback_used,
            "error": error
        }
        
        logger.info(json.dumps(log_entry))
    
    async def plan_questions(
        self,
        user_query: str,
        orchestrator_output: dict,
        db_schema_summary: dict,
        policy_index_summary: dict,
        faq_index_summary: Optional[dict] = None
    ) -> PlannerOutput:
        """
        Plan sub-questions for the given user query and orchestrator output.
        
        Args:
            user_query: User's original query
            orchestrator_output: Orchestrator output dict
            db_schema_summary: Database schema summary
            policy_index_summary: Policy index summary
            faq_index_summary: Optional FAQ index summary
            
        Returns:
            PlannerOutput with sub-questions and rationale
        """
        # Handle empty query
        if not user_query or not user_query.strip():
            empty_output = PlannerOutput(
                sub_questions=[],
                overall_rationale="Empty query provided",
                provenance=Provenance(
                    timestamp=datetime.utcnow().isoformat() + "Z",
                    agent="planner_v1"
                )
            )
            self._log_planner_run(
                user_query, orchestrator_output, "", None, empty_output, False
            )
            return empty_output
        
        # Load prompts
        system_prompt, user_prompt = self._load_prompts()
        
        # Check if prompts were loaded successfully
        if not system_prompt or not user_prompt:
            logger.error("No prompts available - using fallback heuristics")
            sub_questions = self._create_fallback_sub_questions(user_query, orchestrator_output)
            fallback_output = PlannerOutput(
                sub_questions=sub_questions,
                overall_rationale="Used fallback heuristics due to missing prompts",
                provenance=Provenance(
                    timestamp=datetime.utcnow().isoformat() + "Z",
                    agent="planner_v1"
                )
            )
            self._log_planner_run(
                user_query, orchestrator_output, "", None, fallback_output, True, "No prompts available"
            )
            return fallback_output
        
        # Format prompts with actual values
        formatted_system_prompt, formatted_user_prompt = self._format_prompts(
            system_prompt, user_prompt, user_query, orchestrator_output,
            db_schema_summary, policy_index_summary, faq_index_summary
        )
        
        # Call LLM
        try:
            llm_raw_response = await self.llm_client.generate(
                system_prompt=formatted_system_prompt,
                user_prompt=formatted_user_prompt,
                model="gemini-flash-2.0",
                temperature=0.0,
                max_output_tokens=1024
            )
        except Exception as e:
            error_msg = f"LLM call failed: {str(e)}"
            logger.error(error_msg)
            
            # Use fallback heuristics
            sub_questions = self._create_fallback_sub_questions(user_query, orchestrator_output)
            fallback_output = PlannerOutput(
                sub_questions=sub_questions,
                overall_rationale="Used fallback heuristics due to LLM failure",
                provenance=Provenance(
                    timestamp=datetime.utcnow().isoformat() + "Z",
                    agent="planner_v1"
                )
            )
            
            self._log_planner_run(
                user_query, orchestrator_output, "", None, fallback_output, True, error_msg
            )
            return fallback_output
        
        # Parse and validate JSON
        parsed_json = None
        fallback_used = False
        
        try:
            # Extract JSON from response (handle potential markdown formatting)
            response_text = llm_raw_response.strip()
            if response_text.startswith("```json"):
                response_text = response_text[7:]
            if response_text.endswith("```"):
                response_text = response_text[:-3]
            response_text = response_text.strip()
            
            parsed_json = json.loads(response_text)
            
            # Validate with Pydantic
            planner_output = PlannerOutput.parse_obj(parsed_json)
            
            # Ensure provenance is properly set
            if not planner_output.provenance.timestamp:
                planner_output.provenance.timestamp = datetime.utcnow().isoformat() + "Z"
            if not planner_output.provenance.agent:
                planner_output.provenance.agent = "planner_v1"
            
        except (json.JSONDecodeError, ValidationError) as e:
            error_msg = f"JSON parsing/validation failed: {str(e)}"
            logger.warning(error_msg)
            
            # Use fallback heuristics
            sub_questions = self._create_fallback_sub_questions(user_query, orchestrator_output)
            planner_output = PlannerOutput(
                sub_questions=sub_questions,
                overall_rationale="Used fallback heuristics due to invalid LLM response",
                provenance=Provenance(
                    timestamp=datetime.utcnow().isoformat() + "Z",
                    agent="planner_v1"
                )
            )
            fallback_used = True
        
        # Log the run
        self._log_planner_run(
            user_query, orchestrator_output, llm_raw_response, parsed_json,
            planner_output, fallback_used
        )
        
        return planner_output


# Convenience function for direct usage
async def plan_questions(
    user_query: str,
    orchestrator_output: dict,
    db_schema_summary: dict,
    policy_index_summary: dict,
    faq_index_summary: Optional[dict] = None
) -> PlannerOutput:
    """
    Convenience function to plan questions using the Planner Agent.
    
    Args:
        user_query: User's original query
        orchestrator_output: Orchestrator output dict
        db_schema_summary: Database schema summary
        policy_index_summary: Policy index summary
        faq_index_summary: Optional FAQ index summary
        
    Returns:
        PlannerOutput with sub-questions and rationale
    """
    agent = PlannerAgent()
    return await agent.plan_questions(
        user_query, orchestrator_output, db_schema_summary,
        policy_index_summary, faq_index_summary
    )