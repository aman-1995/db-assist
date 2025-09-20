"""
Simplified FastAPI application for the Database Assist system.

This module provides a simplified FastAPI application that serves the LangGraph workflow
API endpoints without the complex health checking dependencies.
"""

import logging
import os
from contextlib import asynccontextmanager
from typing import AsyncGenerator

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import uvicorn

from api.workflow import router as workflow_router


# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """
    Application lifespan manager for startup and shutdown events.
    
    Args:
        app: FastAPI application instance
    """
    # Startup
    logger.info("Starting Database Assist API server...")
    
    # Ensure logs directory exists
    os.makedirs("logs", exist_ok=True)
    
    logger.info("Database Assist API server started successfully")
    
    yield
    
    # Shutdown
    logger.info("Shutting down Database Assist API server...")
    logger.info("Database Assist API server shutdown complete")


# Create FastAPI application
app = FastAPI(
    title="Database Assist API",
    description="Multi-agent LangGraph workflow API for processing database queries",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Global exception handler
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """
    Global exception handler for unhandled errors.
    
    Args:
        request: The request that caused the exception
        exc: The exception that was raised
        
    Returns:
        JSONResponse with error details
    """
    logger.error(f"Unhandled exception: {str(exc)}", exc_info=True)
    
    return JSONResponse(
        status_code=500,
        content={
            "success": False,
            "error": "Internal server error",
            "detail": "An unexpected error occurred. Please try again later."
        }
    )


# Include workflow router
app.include_router(workflow_router)


# Simple health endpoint
@app.get("/api/v1/health/")
async def health_check() -> dict:
    """
    Simple health check endpoint.
    
    Returns:
        Dict with health status
    """
    return {
        "status": "healthy",
        "service": "database-assist",
        "timestamp": "2024-01-01T00:00:00Z"
    }


# Root endpoint
@app.get("/")
async def root() -> dict:
    """
    Root endpoint providing API information.
    
    Returns:
        Dict with API information
    """
    return {
        "message": "Database Assist API",
        "version": "1.0.0",
        "description": "Multi-agent LangGraph workflow API for processing database queries",
        "docs": "/docs",
        "health": "/api/v1/health/"
    }


if __name__ == "__main__":
    # Run the application
    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )
