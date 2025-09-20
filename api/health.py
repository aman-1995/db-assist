"""
Health check API endpoints for monitoring and observability.

This module provides FastAPI endpoints for health checks, metrics,
and system monitoring.
"""

from fastapi import APIRouter, HTTPException, Depends
from fastapi.responses import JSONResponse
from typing import Dict, Any
import asyncio
import logging

from core.health_checker import get_health_checker, run_health_checks, get_overall_health
from core.container import get_container
from core.circuit_breaker import get_breaker_manager

logger = logging.getLogger(__name__)

# Create router
router = APIRouter(prefix="/api/v1/health", tags=["health"])


@router.get("/")
async def health_check() -> Dict[str, Any]:
    """
    Basic health check endpoint.
    
    Returns:
        Dict with basic health information
    """
    try:
        overall_health = get_overall_health()
        return {
            "status": "ok" if overall_health["status"] == "healthy" else "error",
            "timestamp": overall_health["timestamp"],
            "message": overall_health["message"]
        }
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        raise HTTPException(status_code=500, detail=f"Health check failed: {e}")


@router.get("/detailed")
async def detailed_health_check() -> Dict[str, Any]:
    """
    Detailed health check endpoint with all service statuses.
    
    Returns:
        Dict with detailed health information for all services
    """
    try:
        # Run all health checks
        results = await run_health_checks()
        
        # Convert results to dict format
        detailed_results = {}
        for name, result in results.items():
            detailed_results[name] = {
                "status": result.status.value,
                "message": result.message,
                "timestamp": result.timestamp.isoformat(),
                "response_time_ms": result.response_time_ms,
                "error": result.error,
                "details": result.details
            }
        
        # Get overall health
        overall_health = get_overall_health()
        
        return {
            "overall_health": overall_health,
            "services": detailed_results,
            "timestamp": overall_health["timestamp"]
        }
        
    except Exception as e:
        logger.error(f"Detailed health check failed: {e}")
        raise HTTPException(status_code=500, detail=f"Detailed health check failed: {e}")


@router.get("/ready")
async def readiness_check() -> Dict[str, Any]:
    """
    Readiness check endpoint for Kubernetes.
    
    Returns:
        Dict with readiness status
    """
    try:
        # Check if all critical services are ready
        container = get_container()
        
        # Check database
        db_client = container.get_db_client()
        db_health = await db_client.health_check()
        
        # Check LLM client
        llm_client = container.get_llm_client()
        llm_info = llm_client.get_model_info()
        
        # Check FAISS client
        faiss_client = container.get_faiss_client()
        faiss_health = faiss_client.health_check()
        
        # Determine readiness
        ready = (
            db_health.get("status") == "healthy" and
            llm_info.get("llm_initialized", False) and
            faiss_health.get("status") == "healthy"
        )
        
        return {
            "ready": ready,
            "timestamp": get_overall_health()["timestamp"],
            "services": {
                "database": db_health.get("status"),
                "llm": "healthy" if llm_info.get("llm_initialized", False) else "unhealthy",
                "faiss": faiss_health.get("status")
            }
        }
        
    except Exception as e:
        logger.error(f"Readiness check failed: {e}")
        return {
            "ready": False,
            "error": str(e),
            "timestamp": get_overall_health()["timestamp"]
        }


@router.get("/live")
async def liveness_check() -> Dict[str, Any]:
    """
    Liveness check endpoint for Kubernetes.
    
    Returns:
        Dict with liveness status
    """
    try:
        # Simple liveness check - just verify the application is running
        return {
            "alive": True,
            "timestamp": get_overall_health()["timestamp"],
            "message": "Application is alive"
        }
        
    except Exception as e:
        logger.error(f"Liveness check failed: {e}")
        return {
            "alive": False,
            "error": str(e),
            "timestamp": get_overall_health()["timestamp"]
        }


@router.get("/metrics")
async def metrics() -> Dict[str, Any]:
    """
    Metrics endpoint for monitoring.
    
    Returns:
        Dict with system metrics
    """
    try:
        # Get container health
        container = get_container()
        container_health = await container.health_check()
        
        # Get circuit breaker states
        breaker_manager = get_breaker_manager()
        breaker_states = breaker_manager.get_all_states()
        
        # Get health checker status
        health_checker = get_health_checker()
        all_checks_status = health_checker.get_all_checks_status()
        
        return {
            "timestamp": get_overall_health()["timestamp"],
            "container_health": container_health,
            "circuit_breakers": breaker_states,
            "health_checks": all_checks_status,
            "system_info": {
                "python_version": "3.10+",
                "application": "database-assist"
            }
        }
        
    except Exception as e:
        logger.error(f"Metrics collection failed: {e}")
        raise HTTPException(status_code=500, detail=f"Metrics collection failed: {e}")


@router.get("/status/{service_name}")
async def service_status(service_name: str) -> Dict[str, Any]:
    """
    Get status of a specific service.
    
    Args:
        service_name: Name of the service
        
    Returns:
        Dict with service status
    """
    try:
        health_checker = get_health_checker()
        
        # Run specific health check
        result = await health_checker.run_check(service_name)
        
        return {
            "service": service_name,
            "status": result.status.value,
            "message": result.message,
            "timestamp": result.timestamp.isoformat(),
            "response_time_ms": result.response_time_ms,
            "error": result.error,
            "details": result.details
        }
        
    except KeyError:
        raise HTTPException(status_code=404, detail=f"Service '{service_name}' not found")
    except Exception as e:
        logger.error(f"Service status check failed for {service_name}: {e}")
        raise HTTPException(status_code=500, detail=f"Service status check failed: {e}")


@router.get("/history/{service_name}")
async def service_history(service_name: str, limit: int = 10) -> Dict[str, Any]:
    """
    Get health check history for a specific service.
    
    Args:
        service_name: Name of the service
        limit: Maximum number of results to return
        
    Returns:
        Dict with service health history
    """
    try:
        health_checker = get_health_checker()
        history = health_checker.get_check_history(service_name, limit)
        
        return {
            "service": service_name,
            "history": history,
            "limit": limit,
            "count": len(history)
        }
        
    except Exception as e:
        logger.error(f"Service history retrieval failed for {service_name}: {e}")
        raise HTTPException(status_code=500, detail=f"Service history retrieval failed: {e}")


# Example usage
if __name__ == "__main__":
    from fastapi import FastAPI
    
    app = FastAPI(title="Health Check API", version="1.0.0")
    app.include_router(router)
    
    print("Health Check API endpoints:")
    print("  GET /health/ - Basic health check")
    print("  GET /health/detailed - Detailed health check")
    print("  GET /health/ready - Readiness check")
    print("  GET /health/live - Liveness check")
    print("  GET /health/metrics - System metrics")
    print("  GET /health/status/{service_name} - Service status")
    print("  GET /health/history/{service_name} - Service history")
