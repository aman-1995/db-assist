"""
Main pipeline implementation using LangGraph workflow.

This module provides the main entry point for the database assist system,
wiring together all agents (orchestrator, planner, retrieval, answer, completion)
into a clean, auditable pipeline using LangGraph.
"""

import asyncio
import json
import logging
import os
from datetime import datetime, timezone
from typing import Dict, List, Optional, Any

from langgraph.graph import StateGraph, END
from pydantic import ValidationError

from core.schemas import PipelineState, CompletionOutput
from agents.orchestrator import orchestrate
from agents.planner import plan_questions
from agents.retrieval import retrieve_for_question
from agents.answer import answer_question
from agents.completion import complete_responses
from core.llm_client import LLMClient
from core.db_client import DBClient
from core.faiss_client import FaissClient


# Configure logging
def _setup_pipeline_logging():
    """Set up logging for the pipeline."""
    log_dir = "logs"
    os.makedirs(log_dir, exist_ok=True)
    
    logger = logging.getLogger("pipeline")
    logger.setLevel(logging.INFO)
    
    # Remove existing handlers to avoid duplicates
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)
    
    # Create file handler for JSON lines logging
    file_handler = logging.FileHandler(os.path.join(log_dir, "pipeline.log"))
    file_handler.setLevel(logging.INFO)
    
    # Create formatter for JSON lines
    formatter = logging.Formatter('%(message)s')
    file_handler.setFormatter(formatter)
    
    logger.addHandler(file_handler)
    return logger


# Initialize logger
_pipeline_logger = _setup_pipeline_logging()


def _log_pipeline_step(
    state: PipelineState,
    agent_name: str,
    input_data: Optional[dict] = None,
    output_data: Optional[dict] = None,
    error: Optional[str] = None
) -> None:
    """
    Log a pipeline step to both in-memory state and persistent log file.
    
    Args:
        state: Current pipeline state
        agent_name: Name of the agent that executed
        input_data: Input data for the agent
        output_data: Output data from the agent
        error: Error message if any
    """
    log_entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "agent": agent_name,
        "input": input_data,
        "output": output_data,
        "error": error
    }
    
    # Add to in-memory logs
    state.logs.append(log_entry)
    
    # Write to persistent log file
    _pipeline_logger.info(json.dumps(log_entry))


async def orchestrator_step(state: PipelineState) -> PipelineState:
    """
    Orchestrator step: determines which data sources to use.
    
    Args:
        state: Current pipeline state
        
    Returns:
        Updated pipeline state with orchestrator output
    """
    try:
        # Get actual schema summaries from clients
        db_client = DBClient()
        faiss_client = FaissClient()
        
        db_schema_summary = await db_client.get_schema_summary()
        policy_index_summary = await faiss_client.get_policy_index_summary()
        faq_index_summary = await faiss_client.get_faq_index_summary()
        
        # Call orchestrator agent
        orchestrator_result = await orchestrate(
            user_query=state.user_query,
            db_schema_summary=db_schema_summary,
            policy_index_summary=policy_index_summary,
            faq_index_summary=faq_index_summary
        )
        
        # Update state
        if hasattr(orchestrator_result, 'model_dump'):
            state.orchestrator_output = orchestrator_result.model_dump()
        else:
            state.orchestrator_output = orchestrator_result
        
        # Log the step
        _log_pipeline_step(
            state=state,
            agent_name="orchestrator",
            input_data={"user_query": state.user_query},
            output_data=state.orchestrator_output
        )
        
        return state
        
    except Exception as e:
        error_msg = f"Orchestrator failed: {str(e)}"
        state.error = error_msg
        
        # Create fallback orchestrator output
        state.orchestrator_output = {
            "datasources": [],
            "overall_rationale": "Orchestrator failed, no data sources selected",
            "provenance": {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "agent": "orchestrator_v1"
            }
        }
        
        _log_pipeline_step(
            state=state,
            agent_name="orchestrator",
            input_data={"user_query": state.user_query},
            output_data=state.orchestrator_output,
            error=error_msg
        )
        
        return state


async def planner_step(state: PipelineState) -> PipelineState:
    """
    Planner step: breaks query into sub-questions.
    
    Args:
        state: Current pipeline state
        
    Returns:
        Updated pipeline state with planner output
    """
    try:
        if not state.orchestrator_output:
            raise ValueError("Orchestrator output is required for planning")
        
        # Get actual schema summaries from clients
        db_client = DBClient()
        faiss_client = FaissClient()
        
        db_schema_summary = await db_client.get_schema_summary()
        policy_index_summary = await faiss_client.get_policy_index_summary()
        faq_index_summary = await faiss_client.get_faq_index_summary()
        
        # Call planner agent
        planner_result = await plan_questions(
            user_query=state.user_query,
            orchestrator_output=state.orchestrator_output,
            db_schema_summary=db_schema_summary,
            policy_index_summary=policy_index_summary,
            faq_index_summary=faq_index_summary
        )
        
        # Update state
        if hasattr(planner_result, 'model_dump'):
            state.planner_output = planner_result.model_dump()
        else:
            state.planner_output = planner_result
        
        # Log the step
        _log_pipeline_step(
            state=state,
            agent_name="planner",
            input_data={
                "user_query": state.user_query,
                "orchestrator_output": state.orchestrator_output
            },
            output_data=state.planner_output
        )
        
        return state
        
    except Exception as e:
        error_msg = f"Planner failed: {str(e)}"
        state.error = error_msg
        
        # Create fallback planner output
        state.planner_output = {
            "sub_questions": [],
            "overall_rationale": "Planner failed, no sub-questions generated",
            "provenance": {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "agent": "planner_v1"
            }
        }
        
        _log_pipeline_step(
            state=state,
            agent_name="planner",
            input_data={
                "user_query": state.user_query,
                "orchestrator_output": state.orchestrator_output
            },
            output_data=state.planner_output,
            error=error_msg
        )
        
        return state


async def retrieval_step(state: PipelineState) -> PipelineState:
    """
    Retrieval step: fetches relevant data from FAISS index or DB API.
    
    Args:
        state: Current pipeline state
        
    Returns:
        Updated pipeline state with retrieval outputs
    """
    try:
        if not state.planner_output or not state.planner_output.get("sub_questions"):
            raise ValueError("Planner output with sub-questions is required for retrieval")
        
        retrieval_outputs = []
        
        # Process each sub-question
        for sub_question in state.planner_output["sub_questions"]:
            try:
                # Get actual schema summary from client
                db_client = DBClient()
                db_schema_summary = await db_client.get_schema_summary()
                
                # Call retrieval agent for this sub-question
                retrieval_result = await retrieve_for_question(
                    planned_question=sub_question,
                    db_schema_summary=db_schema_summary
                )
                
                if hasattr(retrieval_result, 'model_dump'):
                    retrieval_outputs.append(retrieval_result.model_dump())
                else:
                    retrieval_outputs.append(retrieval_result)
                
            except Exception as e:
                # Create fallback retrieval output for this sub-question
                fallback_output = {
                    "question_id": sub_question.get("id", "unknown"),
                    "datasource": sub_question.get("datasource", "unknown"),
                    "rationale": f"Retrieval failed: {str(e)}",
                    "confidence": 0.05,
                    "provenance": {
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                        "agent": "retrieval_v1"
                    }
                }
                retrieval_outputs.append(fallback_output)
        
        # Update state
        state.retrieval_output = retrieval_outputs
        
        # Log the step
        _log_pipeline_step(
            state=state,
            agent_name="retrieval",
            input_data={
                "sub_questions": state.planner_output["sub_questions"]
            },
            output_data={"retrieval_count": len(retrieval_outputs)}
        )
        
        return state
        
    except Exception as e:
        error_msg = f"Retrieval failed: {str(e)}"
        state.error = error_msg
        
        # Create fallback retrieval output
        state.retrieval_output = []
        
        _log_pipeline_step(
            state=state,
            agent_name="retrieval",
            input_data={
                "sub_questions": state.planner_output.get("sub_questions", []) if state.planner_output else []
            },
            output_data={"retrieval_count": 0},
            error=error_msg
        )
        
        return state


async def answer_step(state: PipelineState) -> PipelineState:
    """
    Answer step: answers each planned sub-question.
    
    Args:
        state: Current pipeline state
        
    Returns:
        Updated pipeline state with answer outputs
    """
    try:
        if not state.planner_output or not state.planner_output.get("sub_questions"):
            raise ValueError("Planner output with sub-questions is required for answering")
        
        if not state.retrieval_output:
            raise ValueError("Retrieval output is required for answering")
        
        answer_outputs = []
        
        # Process each sub-question with its corresponding retrieval output
        for i, sub_question in enumerate(state.planner_output["sub_questions"]):
            try:
                # Get corresponding retrieval output
                retrieval_output = state.retrieval_output[i] if i < len(state.retrieval_output) else None
                
                if not retrieval_output:
                    # Create fallback answer
                    fallback_answer = {
                        "question_id": sub_question.get("id", "unknown"),
                        "answer_text": "No retrieval data available to answer this question.",
                        "supporting_refs": [],
                        "data_evidence": [],
                        "confidence": 0.05,
                        "rationale": "No retrieval output available",
                        "provenance": {
                            "timestamp": datetime.now(timezone.utc).isoformat(),
                            "agent": "answer_v1"
                        }
                    }
                    answer_outputs.append(fallback_answer)
                    continue
                
                # Get actual schema summary from client
                db_client = DBClient()
                db_schema_summary = await db_client.get_schema_summary()
                
                # Call answer agent
                answer_result = await answer_question(
                    planned_question=sub_question,
                    retrieval_outputs=[retrieval_output],
                    db_schema_summary=db_schema_summary
                )
                
                if hasattr(answer_result, 'model_dump'):
                    answer_outputs.append(answer_result.model_dump())
                else:
                    answer_outputs.append(answer_result)
                
            except Exception as e:
                # Create fallback answer for this sub-question
                fallback_answer = {
                    "question_id": sub_question.get("id", "unknown"),
                    "answer_text": f"Unable to answer question due to error: {str(e)}",
                    "supporting_refs": [],
                    "data_evidence": [],
                    "confidence": 0.05,
                    "rationale": f"Answer generation failed: {str(e)}",
                    "provenance": {
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                        "agent": "answer_v1"
                    }
                }
                answer_outputs.append(fallback_answer)
        
        # Update state
        state.answer_output = answer_outputs
        
        # Log the step
        _log_pipeline_step(
            state=state,
            agent_name="answer",
            input_data={
                "sub_questions": state.planner_output["sub_questions"],
                "retrieval_count": len(state.retrieval_output)
            },
            output_data={"answer_count": len(answer_outputs)}
        )
        
        return state
        
    except Exception as e:
        error_msg = f"Answer step failed: {str(e)}"
        state.error = error_msg
        
        # Create fallback answer output
        state.answer_output = []
        
        _log_pipeline_step(
            state=state,
            agent_name="answer",
            input_data={
                "sub_questions": state.planner_output.get("sub_questions", []) if state.planner_output else [],
                "retrieval_count": len(state.retrieval_output) if state.retrieval_output else 0
            },
            output_data={"answer_count": 0},
            error=error_msg
        )
        
        return state


async def completion_step(state: PipelineState) -> PipelineState:
    """
    Completion step: aggregates everything into a final answer with provenance.
    
    Args:
        state: Current pipeline state
        
    Returns:
        Updated pipeline state with completion output
    """
    try:
        if not state.answer_output:
            raise ValueError("Answer output is required for completion")
        
        # Call completion agent
        completion_result = await complete_responses(
            user_query=state.user_query,
            planned_questions=state.planner_output.get("sub_questions", []) if state.planner_output else [],
            answer_outputs=state.answer_output,
            orchestrator_output=state.orchestrator_output,
            retrieval_outputs=state.retrieval_output
        )
        
        # Update state
        if hasattr(completion_result, 'model_dump'):
            state.completion_output = completion_result.model_dump()
        else:
            state.completion_output = completion_result
        
        # Log the step
        _log_pipeline_step(
            state=state,
            agent_name="completion",
            input_data={
                "user_query": state.user_query,
                "answer_count": len(state.answer_output)
            },
            output_data=state.completion_output
        )
        
        return state
        
    except Exception as e:
        error_msg = f"Completion failed: {str(e)}"
        state.error = error_msg
        
        # Create fallback completion output
        fallback_completion = {
            "final_answer": f"Unable to provide a complete answer due to error: {str(e)}",
            "sub_answers": [],
            "confidence": 0.05,
            "overall_rationale": f"Completion failed: {str(e)}",
            "provenance": {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "agent": "completion_v1"
            },
            "sources": []
        }
        
        state.completion_output = fallback_completion
        
        _log_pipeline_step(
            state=state,
            agent_name="completion",
            input_data={
                "user_query": state.user_query,
                "answer_count": len(state.answer_output) if state.answer_output else 0
            },
            output_data=state.completion_output,
            error=error_msg
        )
        
        return state


def build_pipeline_graph() -> StateGraph:
    """
    Build the LangGraph pipeline with all agent steps.
    
    Returns:
        Compiled LangGraph StateGraph
    """
    # Create the state graph
    workflow = StateGraph(PipelineState)
    
    # Add nodes for each agent step
    workflow.add_node("orchestrator", orchestrator_step)
    workflow.add_node("planner", planner_step)
    workflow.add_node("retrieval", retrieval_step)
    workflow.add_node("answer", answer_step)
    workflow.add_node("completion", completion_step)
    
    # Add edges to define the flow
    workflow.add_edge("orchestrator", "planner")
    workflow.add_edge("planner", "retrieval")
    workflow.add_edge("retrieval", "answer")
    workflow.add_edge("answer", "completion")
    workflow.add_edge("completion", END)
    
    # Set entry point
    workflow.set_entry_point("orchestrator")
    
    # Compile the graph
    return workflow.compile()


async def run_query(user_query: str) -> dict:
    """
    Run the full pipeline workflow and return the final structured answer.
    
    Args:
        user_query: The user's natural language query
        
    Returns:
        Dict containing the final CompletionOutput
        
    Raises:
        ValueError: If user_query is empty or invalid
    """
    # Validate input
    if not user_query or not user_query.strip():
        raise ValueError("user_query cannot be empty")
    
    # Initialize pipeline state
    state = PipelineState(user_query=user_query.strip())
    
    # Build and run the pipeline graph
    graph = build_pipeline_graph()
    
    try:
        # Execute the pipeline
        final_state = await graph.ainvoke(state)
        
        # Write final pipeline log
        if hasattr(final_state, 'model_dump'):
            final_state_dict = final_state.model_dump()
        else:
            final_state_dict = final_state
        
        final_log_entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "final_state": final_state_dict,
            "pipeline_completed": True
        }
        
        with open("logs/pipeline.log", "a", encoding="utf-8") as f:
            f.write(json.dumps(final_log_entry) + "\n")
        
        # Return the completion output
        if hasattr(final_state, 'completion_output') and final_state.completion_output:
            return final_state.completion_output
        elif isinstance(final_state, dict) and final_state.get('completion_output'):
            return final_state['completion_output']
        else:
            # Fallback if completion output is missing
            return {
                "final_answer": "Pipeline completed but no final answer was generated.",
                "sub_answers": [],
                "confidence": 0.05,
                "overall_rationale": "Pipeline completed with missing completion output",
                "provenance": {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "agent": "pipeline_v1"
                },
                "sources": []
            }
            
    except Exception as e:
        # Log the error
        error_log_entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "error": str(e),
            "user_query": user_query,
            "pipeline_completed": False
        }
        
        with open("logs/pipeline.log", "a", encoding="utf-8") as f:
            f.write(json.dumps(error_log_entry) + "\n")
        
        # Return error response
        return {
            "final_answer": f"Pipeline execution failed: {str(e)}",
            "sub_answers": [],
            "confidence": 0.0,
            "overall_rationale": f"Pipeline error: {str(e)}",
            "provenance": {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "agent": "pipeline_v1"
            },
            "sources": []
        }

