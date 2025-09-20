"""
FastAPI endpoint for triggering the LangGraph workflow.

This module provides a REST API endpoint that accepts user queries and triggers
the multi-agent LangGraph workflow to process them.
"""

import asyncio
import json
import logging
from datetime import datetime, timezone
from typing import Dict, Any, Optional

from fastapi import APIRouter, HTTPException, Header, Request
from pydantic import BaseModel, Field, ValidationError

from main import run_query
from core.schemas import CompletionOutput


# Configure logging
logger = logging.getLogger(__name__)


# Request/Response Models
class WorkflowRequest(BaseModel):
    """Request model for the workflow endpoint."""
    tmid: int = Field(..., description="Trade Manager ID", gt=0)
    user_prompt: str = Field(..., description="User's natural language query", min_length=1, max_length=5000)


class WorkflowResponse(BaseModel):
    """Response model for the workflow endpoint."""
    success: bool = Field(..., description="Whether the workflow executed successfully")
    data: Optional[Dict[str, Any]] = Field(None, description="Workflow execution result")
    error: Optional[str] = Field(None, description="Error message if execution failed")
    execution_time_ms: float = Field(..., description="Total execution time in milliseconds")
    request_id: str = Field(..., description="Request ID for tracking")
    session_id: str = Field(..., description="Session ID for tracking")
    sm_universalid: str = Field(..., description="SM Universal ID for tracking")
    timestamp: str = Field(..., description="ISO timestamp of the response")


# Create router
router = APIRouter(prefix="/api/v1", tags=["workflow"])


def _log_api_request(
    request_id: str,
    session_id: str,
    sm_universalid: str,
    tmid: int,
    user_prompt: str,
    execution_time_ms: float,
    success: bool,
    error: Optional[str] = None
) -> None:
    """
    Log API request details for audit and monitoring.
    
    Args:
        request_id: Unique request identifier
        session_id: Session identifier
        sm_universalid: SM Universal identifier
        tmid: Trade Manager ID
        user_prompt: User's query
        execution_time_ms: Execution time in milliseconds
        success: Whether the request was successful
        error: Error message if any
    """
    log_entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "request_id": request_id,
        "session_id": session_id,
        "sm_universalid": sm_universalid,
        "tmid": tmid,
        "user_prompt": user_prompt[:500],  # Truncate for logging
        "execution_time_ms": execution_time_ms,
        "success": success,
        "error": error
    }
    
    logger.info(f"API Request: {json.dumps(log_entry)}")


@router.post("/workflow/query", response_model=WorkflowResponse)
async def trigger_workflow(
    request: WorkflowRequest,
    request_id: str = Header(..., description="Unique request identifier"),
    session_id: str = Header(..., description="Session identifier"),
    sm_universalid: str = Header(..., description="SM Universal identifier")
) -> WorkflowResponse:
    """
    Trigger the LangGraph workflow to process a user query.
    
    This endpoint accepts a user query along with required headers and triggers
    the multi-agent LangGraph workflow (Orchestrator → Planner → Retrieval → Answer → Completion)
    to generate a comprehensive response.
    
    Args:
        request: Request body containing tmid and user_prompt
        request_id: Unique request identifier (header)
        session_id: Session identifier (header)
        sm_universalid: SM Universal identifier (header)
        
    Returns:
        WorkflowResponse with the execution result
        
    Raises:
        HTTPException: If validation fails or workflow execution fails
    """
    start_time = datetime.now()
    
    try:
        # Validate headers
        if not request_id or not request_id.strip():
            raise HTTPException(
                status_code=400,
                detail="request_id header is required and cannot be empty"
            )
        
        if not session_id or not session_id.strip():
            raise HTTPException(
                status_code=400,
                detail="session_id header is required and cannot be empty"
            )
        
        if not sm_universalid or not sm_universalid.strip():
            raise HTTPException(
                status_code=400,
                detail="sm_universalid header is required and cannot be empty"
            )
        
        # Log the incoming request
        logger.info(f"Processing workflow request: {request_id}")
        
        # Execute the LangGraph workflow
        workflow_result = await run_query(request.user_prompt)
        
        # Calculate execution time
        end_time = datetime.now()
        execution_time_ms = (end_time - start_time).total_seconds() * 1000
        
        # Log successful execution
        _log_api_request(
            request_id=request_id,
            session_id=session_id,
            sm_universalid=sm_universalid,
            tmid=request.tmid,
            user_prompt=request.user_prompt,
            execution_time_ms=execution_time_ms,
            success=True
        )
        
        # Return successful response
        return WorkflowResponse(
            success=True,
            data=workflow_result,
            error=None,
            execution_time_ms=execution_time_ms,
            request_id=request_id,
            session_id=session_id,
            sm_universalid=sm_universalid,
            timestamp=end_time.isoformat()
        )
        
    except ValidationError as e:
        # Handle Pydantic validation errors
        end_time = datetime.now()
        execution_time_ms = (end_time - start_time).total_seconds() * 1000
        error_msg = f"Validation error: {str(e)}"
        
        _log_api_request(
            request_id=request_id,
            session_id=session_id,
            sm_universalid=sm_universalid,
            tmid=request.tmid if hasattr(request, 'tmid') else 0,
            user_prompt=request.user_prompt if hasattr(request, 'user_prompt') else "",
            execution_time_ms=execution_time_ms,
            success=False,
            error=error_msg
        )
        
        raise HTTPException(
            status_code=400,
            detail=error_msg
        )
        
    except ValueError as e:
        # Handle business logic validation errors
        end_time = datetime.now()
        execution_time_ms = (end_time - start_time).total_seconds() * 1000
        error_msg = f"Invalid input: {str(e)}"
        
        _log_api_request(
            request_id=request_id,
            session_id=session_id,
            sm_universalid=sm_universalid,
            tmid=request.tmid,
            user_prompt=request.user_prompt,
            execution_time_ms=execution_time_ms,
            success=False,
            error=error_msg
        )
        
        raise HTTPException(
            status_code=400,
            detail=error_msg
        )
        
    except Exception as e:
        # Handle unexpected errors
        end_time = datetime.now()
        execution_time_ms = (end_time - start_time).total_seconds() * 1000
        error_msg = f"Workflow execution failed: {str(e)}"
        
        _log_api_request(
            request_id=request_id,
            session_id=session_id,
            sm_universalid=sm_universalid,
            tmid=request.tmid,
            user_prompt=request.user_prompt,
            execution_time_ms=execution_time_ms,
            success=False,
            error=error_msg
        )
        
        logger.error(f"Workflow execution failed for request {request_id}: {str(e)}", exc_info=True)
        
        raise HTTPException(
            status_code=500,
            detail="Internal server error during workflow execution"
        )


@router.get("/workflow/health")
async def health_check() -> Dict[str, str]:
    """
    Health check endpoint for the workflow service.
    
    Returns:
        Dict with health status information
    """
    return {
        "status": "healthy",
        "service": "workflow",
        "timestamp": datetime.now(timezone.utc).isoformat()
    }
