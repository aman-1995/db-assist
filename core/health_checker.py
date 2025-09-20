"""
Comprehensive health check system for monitoring service health.

This module provides a health check system that monitors the health of all
services and provides endpoints for monitoring and alerting.
"""

import asyncio
import time
from typing import Dict, Any, List, Optional, Callable, Awaitable
from dataclasses import dataclass, field
from datetime import datetime, timezone, timedelta
from enum import Enum
import logging
import json

from core.container import get_container
from core.circuit_breaker import get_breaker_manager

logger = logging.getLogger(__name__)


class HealthStatus(Enum):
    """Health status levels."""
    HEALTHY = "healthy"
    DEGRADED = "degraded"
    UNHEALTHY = "unhealthy"
    UNKNOWN = "unknown"


@dataclass
class HealthCheckResult:
    """Result of a health check."""
    name: str
    status: HealthStatus
    message: str
    details: Dict[str, Any] = field(default_factory=dict)
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    response_time_ms: float = 0.0
    error: Optional[str] = None


@dataclass
class HealthCheckConfig:
    """Configuration for health checks."""
    timeout: int = 30
    retry_count: int = 3
    retry_delay: float = 1.0
    enabled: bool = True


class HealthChecker:
    """
    Health checker for monitoring service health.
    
    This class provides methods to register health checks and perform
    comprehensive health monitoring of all services.
    """
    
    def __init__(self):
        """Initialize the health checker."""
        self._checks: Dict[str, Callable[[], Awaitable[HealthCheckResult]]] = {}
        self._configs: Dict[str, HealthCheckConfig] = {}
        self._last_results: Dict[str, HealthCheckResult] = {}
        self._check_history: Dict[str, List[HealthCheckResult]] = {}
        self._max_history = 100
        
        # Register default health checks
        self._register_default_checks()
    
    def register_check(
        self, 
        name: str, 
        check_func: Callable[[], Awaitable[HealthCheckResult]],
        config: Optional[HealthCheckConfig] = None
    ) -> None:
        """
        Register a health check.
        
        Args:
            name: Name of the health check
            check_func: Async function that performs the health check
            config: Configuration for the health check
        """
        self._checks[name] = check_func
        self._configs[name] = config or HealthCheckConfig()
        self._check_history[name] = []
        logger.info(f"Registered health check: {name}")
    
    def unregister_check(self, name: str) -> bool:
        """
        Unregister a health check.
        
        Args:
            name: Name of the health check
            
        Returns:
            True if check was unregistered, False if not found
        """
        if name in self._checks:
            del self._checks[name]
            del self._configs[name]
            del self._last_results[name]
            del self._check_history[name]
            logger.info(f"Unregistered health check: {name}")
            return True
        return False
    
    async def run_check(self, name: str) -> HealthCheckResult:
        """
        Run a specific health check.
        
        Args:
            name: Name of the health check
            
        Returns:
            Health check result
            
        Raises:
            KeyError: If health check is not registered
        """
        if name not in self._checks:
            raise KeyError(f"Health check '{name}' is not registered")
        
        config = self._configs[name]
        if not config.enabled:
            return HealthCheckResult(
                name=name,
                status=HealthStatus.UNKNOWN,
                message="Health check is disabled"
            )
        
        start_time = time.time()
        last_error = None
        
        # Retry logic
        for attempt in range(config.retry_count):
            try:
                result = await asyncio.wait_for(
                    self._checks[name](),
                    timeout=config.timeout
                )
                
                # Update response time
                result.response_time_ms = (time.time() - start_time) * 1000
                
                # Store result
                self._last_results[name] = result
                self._add_to_history(name, result)
                
                return result
                
            except asyncio.TimeoutError:
                last_error = f"Health check timed out after {config.timeout} seconds"
                logger.warning(f"Health check {name} timed out (attempt {attempt + 1})")
                
            except Exception as e:
                last_error = str(e)
                logger.warning(f"Health check {name} failed (attempt {attempt + 1}): {e}")
            
            # Wait before retry
            if attempt < config.retry_count - 1:
                await asyncio.sleep(config.retry_delay)
        
        # All retries failed
        result = HealthCheckResult(
            name=name,
            status=HealthStatus.UNHEALTHY,
            message=f"Health check failed after {config.retry_count} attempts",
            error=last_error,
            response_time_ms=(time.time() - start_time) * 1000
        )
        
        self._last_results[name] = result
        self._add_to_history(name, result)
        
        return result
    
    async def run_all_checks(self) -> Dict[str, HealthCheckResult]:
        """
        Run all registered health checks.
        
        Returns:
            Dict with health check results
        """
        tasks = []
        for name in self._checks.keys():
            task = asyncio.create_task(self.run_check(name))
            tasks.append((name, task))
        
        results = {}
        for name, task in tasks:
            try:
                results[name] = await task
            except Exception as e:
                logger.error(f"Failed to run health check {name}: {e}")
                results[name] = HealthCheckResult(
                    name=name,
                    status=HealthStatus.UNHEALTHY,
                    message=f"Health check failed: {e}",
                    error=str(e)
                )
        
        return results
    
    def _add_to_history(self, name: str, result: HealthCheckResult) -> None:
        """Add result to history."""
        if name not in self._check_history:
            self._check_history[name] = []
        
        self._check_history[name].append(result)
        
        # Keep only recent results
        if len(self._check_history[name]) > self._max_history:
            self._check_history[name] = self._check_history[name][-self._max_history:]
    
    def _register_default_checks(self) -> None:
        """Register default health checks for core services."""
        
        # Database health check
        async def db_health_check() -> HealthCheckResult:
            try:
                container = get_container()
                db_client = container.get_db_client()
                health = await db_client.health_check()
                
                if health.get("status") == "healthy":
                    return HealthCheckResult(
                        name="database",
                        status=HealthStatus.HEALTHY,
                        message="Database connection is healthy",
                        details=health
                    )
                else:
                    return HealthCheckResult(
                        name="database",
                        status=HealthStatus.UNHEALTHY,
                        message="Database connection is unhealthy",
                        details=health
                    )
            except Exception as e:
                return HealthCheckResult(
                    name="database",
                    status=HealthStatus.UNHEALTHY,
                    message=f"Database health check failed: {e}",
                    error=str(e)
                )
        
        # LLM health check
        async def llm_health_check() -> HealthCheckResult:
            try:
                container = get_container()
                llm_client = container.get_llm_client()
                model_info = llm_client.get_model_info()
                
                if model_info.get("llm_initialized", False):
                    return HealthCheckResult(
                        name="llm",
                        status=HealthStatus.HEALTHY,
                        message="LLM client is healthy",
                        details=model_info
                    )
                else:
                    return HealthCheckResult(
                        name="llm",
                        status=HealthStatus.UNHEALTHY,
                        message="LLM client is not initialized",
                        details=model_info
                    )
            except Exception as e:
                return HealthCheckResult(
                    name="llm",
                    status=HealthStatus.UNHEALTHY,
                    message=f"LLM health check failed: {e}",
                    error=str(e)
                )
        
        # FAISS health check
        async def faiss_health_check() -> HealthCheckResult:
            try:
                container = get_container()
                faiss_client = container.get_faiss_client()
                health = faiss_client.health_check()
                
                if health.get("status") == "healthy":
                    return HealthCheckResult(
                        name="faiss",
                        status=HealthStatus.HEALTHY,
                        message="FAISS client is healthy",
                        details=health
                    )
                else:
                    return HealthCheckResult(
                        name="faiss",
                        status=HealthStatus.UNHEALTHY,
                        message="FAISS client is unhealthy",
                        details=health
                    )
            except Exception as e:
                return HealthCheckResult(
                    name="faiss",
                    status=HealthStatus.UNHEALTHY,
                    message=f"FAISS health check failed: {e}",
                    error=str(e)
                )
        
        # Circuit breaker health check
        async def circuit_breaker_health_check() -> HealthCheckResult:
            try:
                manager = get_breaker_manager()
                all_states = manager.get_all_states()
                
                unhealthy_breakers = []
                for name, state in all_states.items():
                    if state["state"] == "open":
                        unhealthy_breakers.append(name)
                
                if unhealthy_breakers:
                    return HealthCheckResult(
                        name="circuit_breakers",
                        status=HealthStatus.DEGRADED,
                        message=f"Circuit breakers open: {', '.join(unhealthy_breakers)}",
                        details={"open_breakers": unhealthy_breakers, "all_states": all_states}
                    )
                else:
                    return HealthCheckResult(
                        name="circuit_breakers",
                        status=HealthStatus.HEALTHY,
                        message="All circuit breakers are closed",
                        details={"all_states": all_states}
                    )
            except Exception as e:
                return HealthCheckResult(
                    name="circuit_breakers",
                    status=HealthStatus.UNHEALTHY,
                    message=f"Circuit breaker health check failed: {e}",
                    error=str(e)
                )
        
        # Register default checks
        self.register_check("database", db_health_check)
        self.register_check("llm", llm_health_check)
        self.register_check("faiss", faiss_health_check)
        self.register_check("circuit_breakers", circuit_breaker_health_check)
    
    def get_overall_health(self) -> Dict[str, Any]:
        """
        Get overall system health.
        
        Returns:
            Dict with overall health information
        """
        if not self._last_results:
            return {
                "status": HealthStatus.UNKNOWN.value,
                "message": "No health checks have been run",
                "timestamp": datetime.now(timezone.utc).isoformat()
            }
        
        # Count statuses
        status_counts = {}
        for result in self._last_results.values():
            status = result.status.value
            status_counts[status] = status_counts.get(status, 0) + 1
        
        # Determine overall status
        if status_counts.get(HealthStatus.UNHEALTHY.value, 0) > 0:
            overall_status = HealthStatus.UNHEALTHY
            message = "Some services are unhealthy"
        elif status_counts.get(HealthStatus.DEGRADED.value, 0) > 0:
            overall_status = HealthStatus.DEGRADED
            message = "Some services are degraded"
        elif status_counts.get(HealthStatus.HEALTHY.value, 0) > 0:
            overall_status = HealthStatus.HEALTHY
            message = "All services are healthy"
        else:
            overall_status = HealthStatus.UNKNOWN
            message = "Health status is unknown"
        
        return {
            "status": overall_status.value,
            "message": message,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "status_counts": status_counts,
            "total_checks": len(self._last_results)
        }
    
    def get_check_history(self, name: str, limit: int = 10) -> List[Dict[str, Any]]:
        """
        Get health check history for a specific check.
        
        Args:
            name: Name of the health check
            limit: Maximum number of results to return
            
        Returns:
            List of health check results
        """
        if name not in self._check_history:
            return []
        
        history = self._check_history[name][-limit:]
        return [
            {
                "name": result.name,
                "status": result.status.value,
                "message": result.message,
                "timestamp": result.timestamp.isoformat(),
                "response_time_ms": result.response_time_ms,
                "error": result.error,
                "details": result.details
            }
            for result in history
        ]
    
    def get_all_checks_status(self) -> Dict[str, Any]:
        """Get status of all health checks."""
        return {
            "overall_health": self.get_overall_health(),
            "individual_checks": {
                name: {
                    "status": result.status.value,
                    "message": result.message,
                    "timestamp": result.timestamp.isoformat(),
                    "response_time_ms": result.response_time_ms,
                    "error": result.error
                }
                for name, result in self._last_results.items()
            }
        }


# Global health checker instance
_health_checker: Optional[HealthChecker] = None


def get_health_checker() -> HealthChecker:
    """Get the global health checker instance."""
    global _health_checker
    if _health_checker is None:
        _health_checker = HealthChecker()
    return _health_checker


def register_health_check(
    name: str, 
    check_func: Callable[[], Awaitable[HealthCheckResult]],
    config: Optional[HealthCheckConfig] = None
) -> None:
    """Register a health check using the global health checker."""
    get_health_checker().register_check(name, check_func, config)


async def run_health_checks() -> Dict[str, HealthCheckResult]:
    """Run all health checks using the global health checker."""
    return await get_health_checker().run_all_checks()


def get_overall_health() -> Dict[str, Any]:
    """Get overall system health using the global health checker."""
    return get_health_checker().get_overall_health()


# Example usage and testing
if __name__ == "__main__":
    async def main():
        """Example usage of the health checker."""
        print("Health Check System")
        print("=" * 40)
        
        # Create health checker
        checker = HealthChecker()
        
        # Run all health checks
        print("Running health checks...")
        results = await checker.run_all_checks()
        
        # Print results
        for name, result in results.items():
            print(f"\n{name.upper()}:")
            print(f"  Status: {result.status.value}")
            print(f"  Message: {result.message}")
            print(f"  Response time: {result.response_time_ms:.2f}ms")
            if result.error:
                print(f"  Error: {result.error}")
        
        # Get overall health
        overall = checker.get_overall_health()
        print(f"\nOverall Health:")
        print(f"  Status: {overall['status']}")
        print(f"  Message: {overall['message']}")
        print(f"  Total checks: {overall['total_checks']}")
        
        # Get all checks status
        all_status = checker.get_all_checks_status()
        print(f"\nAll Checks Status:")
        print(json.dumps(all_status, indent=2))
    
    # Run example
    asyncio.run(main())
