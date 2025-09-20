"""
Circuit breaker pattern implementation for resilient service calls.

This module provides a circuit breaker implementation that helps prevent
cascading failures by monitoring service health and temporarily stopping
calls to failing services.
"""

import asyncio
import time
from typing import Callable, Any, Optional, Dict, List
from enum import Enum
import logging
from dataclasses import dataclass
from datetime import datetime, timezone, timedelta

logger = logging.getLogger(__name__)


class CircuitState(Enum):
    """Circuit breaker states."""
    CLOSED = "closed"      # Normal operation
    OPEN = "open"          # Circuit is open, calls are failing
    HALF_OPEN = "half_open"  # Testing if service is back


@dataclass
class CircuitBreakerConfig:
    """Configuration for circuit breaker."""
    failure_threshold: int = 5          # Number of failures before opening
    recovery_timeout: int = 60          # Seconds to wait before trying again
    success_threshold: int = 3          # Successes needed to close circuit
    timeout: int = 30                   # Timeout for individual calls
    expected_exception: type = Exception  # Exception type to catch


@dataclass
class CircuitBreakerStats:
    """Statistics for circuit breaker."""
    total_calls: int = 0
    successful_calls: int = 0
    failed_calls: int = 0
    circuit_opened_count: int = 0
    last_failure_time: Optional[datetime] = None
    last_success_time: Optional[datetime] = None


class CircuitBreaker:
    """
    Circuit breaker implementation for resilient service calls.
    
    The circuit breaker monitors service calls and opens the circuit when
    failures exceed the threshold, preventing cascading failures.
    """
    
    def __init__(self, name: str, config: Optional[CircuitBreakerConfig] = None):
        """
        Initialize the circuit breaker.
        
        Args:
            name: Name of the circuit breaker
            config: Configuration for the circuit breaker
        """
        self.name = name
        self.config = config or CircuitBreakerConfig()
        self.state = CircuitState.CLOSED
        self.failure_count = 0
        self.success_count = 0
        self.last_failure_time: Optional[datetime] = None
        self.stats = CircuitBreakerStats()
        self._lock = asyncio.Lock()
        
        logger.info(f"Initialized circuit breaker: {name}")
    
    async def call(self, func: Callable, *args, **kwargs) -> Any:
        """
        Execute a function with circuit breaker protection.
        
        Args:
            func: Function to execute
            *args: Function arguments
            **kwargs: Function keyword arguments
            
        Returns:
            Function result
            
        Raises:
            CircuitBreakerOpenException: If circuit is open
            TimeoutError: If call times out
            Exception: If function raises an exception
        """
        async with self._lock:
            self.stats.total_calls += 1
            
            # Check if circuit should be opened
            if self.state == CircuitState.CLOSED and self.failure_count >= self.config.failure_threshold:
                await self._open_circuit()
            
            # Check if circuit should be closed
            elif self.state == CircuitState.HALF_OPEN and self.success_count >= self.config.success_threshold:
                await self._close_circuit()
            
            # Check if circuit should transition from open to half-open
            elif self.state == CircuitState.OPEN:
                if self._should_attempt_reset():
                    await self._half_open_circuit()
                else:
                    raise CircuitBreakerOpenException(f"Circuit breaker {self.name} is open")
        
        # Execute the function
        try:
            if asyncio.iscoroutinefunction(func):
                result = await asyncio.wait_for(
                    func(*args, **kwargs), 
                    timeout=self.config.timeout
                )
            else:
                # Run sync function in thread pool
                loop = asyncio.get_event_loop()
                result = await asyncio.wait_for(
                    loop.run_in_executor(None, func, *args, **kwargs),
                    timeout=self.config.timeout
                )
            
            await self._on_success()
            return result
            
        except asyncio.TimeoutError:
            await self._on_failure()
            raise TimeoutError(f"Call to {self.name} timed out after {self.config.timeout} seconds")
        
        except self.config.expected_exception as e:
            await self._on_failure()
            logger.warning(f"Circuit breaker {self.name} caught expected exception: {e}")
            raise
        
        except Exception as e:
            await self._on_failure()
            logger.error(f"Circuit breaker {self.name} caught unexpected exception: {e}")
            raise
    
    async def _open_circuit(self) -> None:
        """Open the circuit breaker."""
        self.state = CircuitState.OPEN
        self.last_failure_time = datetime.now(timezone.utc)
        self.stats.circuit_opened_count += 1
        logger.warning(f"Circuit breaker {self.name} opened due to {self.failure_count} failures")
    
    async def _close_circuit(self) -> None:
        """Close the circuit breaker."""
        self.state = CircuitState.CLOSED
        self.failure_count = 0
        self.success_count = 0
        logger.info(f"Circuit breaker {self.name} closed - service is healthy")
    
    async def _half_open_circuit(self) -> None:
        """Set circuit breaker to half-open state."""
        self.state = CircuitState.HALF_OPEN
        self.success_count = 0
        logger.info(f"Circuit breaker {self.name} half-opened - testing service")
    
    def _should_attempt_reset(self) -> bool:
        """Check if enough time has passed to attempt reset."""
        if self.last_failure_time is None:
            return True
        
        time_since_failure = datetime.now(timezone.utc) - self.last_failure_time
        return time_since_failure.total_seconds() >= self.config.recovery_timeout
    
    async def _on_success(self) -> None:
        """Handle successful call."""
        async with self._lock:
            self.success_count += 1
            self.stats.successful_calls += 1
            self.stats.last_success_time = datetime.now(timezone.utc)
            
            if self.state == CircuitState.HALF_OPEN:
                logger.debug(f"Circuit breaker {self.name} success count: {self.success_count}")
    
    async def _on_failure(self) -> None:
        """Handle failed call."""
        async with self._lock:
            self.failure_count += 1
            self.stats.failed_calls += 1
            self.stats.last_failure_time = datetime.now(timezone.utc)
            logger.debug(f"Circuit breaker {self.name} failure count: {self.failure_count}")
    
    def get_state(self) -> Dict[str, Any]:
        """Get current circuit breaker state."""
        return {
            "name": self.name,
            "state": self.state.value,
            "failure_count": self.failure_count,
            "success_count": self.success_count,
            "last_failure_time": self.last_failure_time.isoformat() if self.last_failure_time else None,
            "stats": {
                "total_calls": self.stats.total_calls,
                "successful_calls": self.stats.successful_calls,
                "failed_calls": self.stats.failed_calls,
                "circuit_opened_count": self.stats.circuit_opened_count,
                "success_rate": (
                    self.stats.successful_calls / self.stats.total_calls * 100
                    if self.stats.total_calls > 0 else 0
                )
            }
        }
    
    def reset(self) -> None:
        """Reset the circuit breaker to initial state."""
        self.state = CircuitState.CLOSED
        self.failure_count = 0
        self.success_count = 0
        self.last_failure_time = None
        self.stats = CircuitBreakerStats()
        logger.info(f"Circuit breaker {self.name} reset")


class CircuitBreakerOpenException(Exception):
    """Exception raised when circuit breaker is open."""
    pass


class CircuitBreakerManager:
    """
    Manager for multiple circuit breakers.
    
    This class manages multiple circuit breakers and provides
    centralized monitoring and control.
    """
    
    def __init__(self):
        """Initialize the circuit breaker manager."""
        self._breakers: Dict[str, CircuitBreaker] = {}
        self._default_config = CircuitBreakerConfig()
    
    def create_breaker(
        self, 
        name: str, 
        config: Optional[CircuitBreakerConfig] = None
    ) -> CircuitBreaker:
        """
        Create a new circuit breaker.
        
        Args:
            name: Name of the circuit breaker
            config: Configuration for the circuit breaker
            
        Returns:
            Circuit breaker instance
        """
        if name in self._breakers:
            logger.warning(f"Circuit breaker {name} already exists, returning existing instance")
            return self._breakers[name]
        
        breaker = CircuitBreaker(name, config or self._default_config)
        self._breakers[name] = breaker
        logger.info(f"Created circuit breaker: {name}")
        return breaker
    
    def get_breaker(self, name: str) -> Optional[CircuitBreaker]:
        """
        Get a circuit breaker by name.
        
        Args:
            name: Name of the circuit breaker
            
        Returns:
            Circuit breaker instance or None if not found
        """
        return self._breakers.get(name)
    
    def get_all_breakers(self) -> Dict[str, CircuitBreaker]:
        """Get all circuit breakers."""
        return self._breakers.copy()
    
    def get_all_states(self) -> Dict[str, Dict[str, Any]]:
        """Get states of all circuit breakers."""
        return {name: breaker.get_state() for name, breaker in self._breakers.items()}
    
    def reset_all(self) -> None:
        """Reset all circuit breakers."""
        for breaker in self._breakers.values():
            breaker.reset()
        logger.info("Reset all circuit breakers")
    
    def reset_breaker(self, name: str) -> bool:
        """
        Reset a specific circuit breaker.
        
        Args:
            name: Name of the circuit breaker
            
        Returns:
            True if breaker was reset, False if not found
        """
        breaker = self._breakers.get(name)
        if breaker:
            breaker.reset()
            logger.info(f"Reset circuit breaker: {name}")
            return True
        return False


# Global circuit breaker manager
_breaker_manager: Optional[CircuitBreakerManager] = None


def get_breaker_manager() -> CircuitBreakerManager:
    """Get the global circuit breaker manager."""
    global _breaker_manager
    if _breaker_manager is None:
        _breaker_manager = CircuitBreakerManager()
    return _breaker_manager


def create_breaker(name: str, config: Optional[CircuitBreakerConfig] = None) -> CircuitBreaker:
    """Create a circuit breaker using the global manager."""
    return get_breaker_manager().create_breaker(name, config)


def get_breaker(name: str) -> Optional[CircuitBreaker]:
    """Get a circuit breaker using the global manager."""
    return get_breaker_manager().get_breaker(name)


# Decorator for easy circuit breaker usage
def circuit_breaker(
    name: str, 
    config: Optional[CircuitBreakerConfig] = None
) -> Callable:
    """
    Decorator to add circuit breaker protection to a function.
    
    Args:
        name: Name of the circuit breaker
        config: Configuration for the circuit breaker
        
    Returns:
        Decorated function
    """
    def decorator(func: Callable) -> Callable:
        breaker = create_breaker(name, config)
        
        async def async_wrapper(*args, **kwargs):
            return await breaker.call(func, *args, **kwargs)
        
        def sync_wrapper(*args, **kwargs):
            # For sync functions, we need to run in an event loop
            try:
                loop = asyncio.get_event_loop()
                return loop.run_until_complete(breaker.call(func, *args, **kwargs))
            except RuntimeError:
                # No event loop running, create one
                return asyncio.run(breaker.call(func, *args, **kwargs))
        
        if asyncio.iscoroutinefunction(func):
            return async_wrapper
        else:
            return sync_wrapper
    
    return decorator


# Example usage and testing
if __name__ == "__main__":
    async def main():
        """Example usage of circuit breakers."""
        print("Circuit Breaker System")
        print("=" * 40)
        
        # Create circuit breaker manager
        manager = CircuitBreakerManager()
        
        # Create a circuit breaker for a mock service
        config = CircuitBreakerConfig(
            failure_threshold=3,
            recovery_timeout=10,
            success_threshold=2,
            timeout=5
        )
        
        breaker = manager.create_breaker("mock_service", config)
        
        # Mock service that fails
        async def failing_service():
            await asyncio.sleep(0.1)
            raise Exception("Service is down")
        
        # Mock service that succeeds
        async def working_service():
            await asyncio.sleep(0.1)
            return "Service is working"
        
        # Test failing service
        print("Testing failing service...")
        for i in range(5):
            try:
                await breaker.call(failing_service)
            except Exception as e:
                print(f"Call {i+1}: {e}")
        
        print(f"Circuit state: {breaker.get_state()}")
        
        # Wait for recovery timeout
        print("Waiting for recovery timeout...")
        await asyncio.sleep(11)
        
        # Test working service
        print("Testing working service...")
        for i in range(3):
            try:
                result = await breaker.call(working_service)
                print(f"Call {i+1}: {result}")
            except Exception as e:
                print(f"Call {i+1}: {e}")
        
        print(f"Final circuit state: {breaker.get_state()}")
        
        # Get all breaker states
        all_states = manager.get_all_states()
        print(f"\nAll breaker states: {all_states}")
    
    # Run example
    asyncio.run(main())
