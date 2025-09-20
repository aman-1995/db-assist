"""
Dependency injection container for better SOLID principles.

This module provides a dependency injection container that manages the lifecycle
of services and their dependencies, following the Dependency Inversion Principle.
"""

import asyncio
from typing import Dict, Any, Type, TypeVar, Optional, Callable, Union
from abc import ABC, abstractmethod
import logging
from contextlib import asynccontextmanager

from core.config import Settings, get_settings
from core.llm_client import LLMClient
from core.db_client import DBClient
from core.faiss_client import FaissClient

logger = logging.getLogger(__name__)

T = TypeVar('T')


class ServiceInterface(ABC):
    """Base interface for all services."""
    
    @abstractmethod
    async def initialize(self) -> None:
        """Initialize the service."""
        pass
    
    @abstractmethod
    async def cleanup(self) -> None:
        """Cleanup the service."""
        pass
    
    @abstractmethod
    async def health_check(self) -> Dict[str, Any]:
        """Perform health check on the service."""
        pass


class ServiceRegistry:
    """Registry for managing service instances and their dependencies."""
    
    def __init__(self):
        self._services: Dict[str, Any] = {}
        self._factories: Dict[str, Callable] = {}
        self._singletons: Dict[str, bool] = {}
        self._initialized: Dict[str, bool] = {}
    
    def register_singleton(
        self, 
        name: str, 
        factory: Callable, 
        dependencies: Optional[list] = None
    ) -> None:
        """
        Register a singleton service.
        
        Args:
            name: Service name
            factory: Factory function to create the service
            dependencies: List of dependency names
        """
        self._services[name] = None
        self._factories[name] = factory
        self._singletons[name] = True
        self._initialized[name] = False
        logger.debug(f"Registered singleton service: {name}")
    
    def register_transient(
        self, 
        name: str, 
        factory: Callable, 
        dependencies: Optional[list] = None
    ) -> None:
        """
        Register a transient service.
        
        Args:
            name: Service name
            factory: Factory function to create the service
            dependencies: List of dependency names
        """
        self._factories[name] = factory
        self._singletons[name] = False
        self._initialized[name] = False
        logger.debug(f"Registered transient service: {name}")
    
    def get(self, name: str) -> Any:
        """
        Get a service instance.
        
        Args:
            name: Service name
            
        Returns:
            Service instance
            
        Raises:
            KeyError: If service is not registered
        """
        if name not in self._factories:
            raise KeyError(f"Service '{name}' is not registered")
        
        if self._singletons[name]:
            if self._services[name] is None:
                self._services[name] = self._factories[name]()
            return self._services[name]
        else:
            return self._factories[name]()
    
    def is_registered(self, name: str) -> bool:
        """Check if a service is registered."""
        return name in self._factories
    
    def get_all_services(self) -> Dict[str, Any]:
        """Get all registered service names."""
        return list(self._factories.keys())


class Container:
    """
    Dependency injection container that manages service lifecycle and dependencies.
    
    This container follows the Dependency Inversion Principle by providing
    abstractions for service creation and management.
    """
    
    def __init__(self, settings: Optional[Settings] = None):
        """
        Initialize the container.
        
        Args:
            settings: Configuration settings (optional, will use global settings if not provided)
        """
        self.settings = settings or get_settings()
        self.registry = ServiceRegistry()
        self._initialized = False
        self._cleanup_tasks = []
        
        # Register core services
        self._register_core_services()
    
    def _register_core_services(self) -> None:
        """Register core services with the container."""
        
        # Register LLM Client
        self.registry.register_singleton(
            "llm_client",
            lambda: LLMClient(
                project_id=self.settings.llm.google_cloud_project,
                location=self.settings.llm.google_cloud_location,
                model_name=self.settings.llm.model_name,
                temperature=self.settings.llm.temperature,
                max_output_tokens=self.settings.llm.max_output_tokens,
                max_retries=self.settings.llm.max_retries
            )
        )
        
        # Register Database Client
        self.registry.register_singleton(
            "db_client",
            lambda: DBClient(
                dsn=self.settings.database.oracle_dsn,
                user=self.settings.database.oracle_user,
                password=self.settings.database.oracle_password,
                host=self.settings.database.oracle_host,
                port=self.settings.database.oracle_port,
                service_name=self.settings.database.oracle_service_name,
                pool_min=self.settings.database.pool_min,
                pool_max=self.settings.database.pool_max,
                pool_increment=self.settings.database.pool_increment,
                pool_timeout=self.settings.database.pool_timeout,
                pool_ping_interval=self.settings.database.pool_ping_interval
            )
        )
        
        # Register FAISS Client
        self.registry.register_singleton(
            "faiss_client",
            lambda: FaissClient(
                index_path=self.settings.faiss.index_path,
                metadata_path=self.settings.faiss.metadata_path,
                embedding_model=self.settings.faiss.embedding_model,
                cache_dir=self.settings.faiss.cache_dir,
                max_cache_size=self.settings.faiss.max_cache_size
            )
        )
        
        logger.info("Registered core services with container")
    
    async def initialize(self) -> None:
        """Initialize all singleton services."""
        if self._initialized:
            return
        
        logger.info("Initializing container services...")
        
        # Initialize singleton services
        for service_name in self.registry.get_all_services():
            if self.registry._singletons[service_name]:
                try:
                    service = self.registry.get(service_name)
                    
                    # Initialize service if it has an initialize method
                    if hasattr(service, 'initialize'):
                        await service.initialize()
                        logger.info(f"Initialized service: {service_name}")
                    
                    self.registry._initialized[service_name] = True
                    
                except Exception as e:
                    logger.error(f"Failed to initialize service {service_name}: {e}")
                    raise
        
        self._initialized = True
        logger.info("Container initialization completed")
    
    async def cleanup(self) -> None:
        """Cleanup all services."""
        logger.info("Cleaning up container services...")
        
        # Cleanup singleton services
        for service_name in self.registry.get_all_services():
            if self.registry._singletons[service_name] and self.registry._initialized[service_name]:
                try:
                    service = self.registry.get(service_name)
                    
                    # Cleanup service if it has a cleanup method
                    if hasattr(service, 'cleanup'):
                        await service.cleanup()
                        logger.info(f"Cleaned up service: {service_name}")
                    
                except Exception as e:
                    logger.error(f"Failed to cleanup service {service_name}: {e}")
        
        # Run cleanup tasks
        for task in self._cleanup_tasks:
            try:
                await task()
            except Exception as e:
                logger.error(f"Cleanup task failed: {e}")
        
        self._cleanup_tasks.clear()
        self._initialized = False
        logger.info("Container cleanup completed")
    
    def get_llm_client(self) -> LLMClient:
        """Get the LLM client service."""
        return self.registry.get("llm_client")
    
    def get_db_client(self) -> DBClient:
        """Get the database client service."""
        return self.registry.get("db_client")
    
    def get_faiss_client(self) -> FaissClient:
        """Get the FAISS client service."""
        return self.registry.get("faiss_client")
    
    async def health_check(self) -> Dict[str, Any]:
        """
        Perform health check on all services.
        
        Returns:
            Dict with health check results for all services
        """
        health_results = {
            "container_status": "healthy" if self._initialized else "not_initialized",
            "services": {}
        }
        
        for service_name in self.registry.get_all_services():
            try:
                service = self.registry.get(service_name)
                
                if hasattr(service, 'health_check'):
                    health_results["services"][service_name] = await service.health_check()
                else:
                    health_results["services"][service_name] = {
                        "status": "unknown",
                        "error": "Service does not support health checks"
                    }
                    
            except Exception as e:
                health_results["services"][service_name] = {
                    "status": "unhealthy",
                    "error": str(e)
                }
        
        return health_results
    
    def register_cleanup_task(self, task: Callable) -> None:
        """Register a cleanup task to be executed during container cleanup."""
        self._cleanup_tasks.append(task)
    
    @asynccontextmanager
    async def service_context(self):
        """Context manager for container lifecycle."""
        try:
            await self.initialize()
            yield self
        finally:
            await self.cleanup()


# Global container instance
_container: Optional[Container] = None


def get_container() -> Container:
    """Get the global container instance."""
    global _container
    if _container is None:
        _container = Container()
    return _container


def set_container(container: Container) -> None:
    """Set the global container instance."""
    global _container
    _container = container


async def initialize_container() -> Container:
    """Initialize the global container."""
    container = get_container()
    await container.initialize()
    return container


async def cleanup_container() -> None:
    """Cleanup the global container."""
    global _container
    if _container is not None:
        await _container.cleanup()
        _container = None


# Convenience functions for getting services
def get_llm_client() -> LLMClient:
    """Get the LLM client from the global container."""
    return get_container().get_llm_client()


def get_db_client() -> DBClient:
    """Get the database client from the global container."""
    return get_container().get_db_client()


def get_faiss_client() -> FaissClient:
    """Get the FAISS client from the global container."""
    return get_container().get_faiss_client()


# Example usage and testing
if __name__ == "__main__":
    async def main():
        """Example usage of the dependency injection container."""
        print("Dependency Injection Container")
        print("=" * 40)
        
        # Create container
        container = Container()
        
        try:
            # Initialize container
            await container.initialize()
            
            # Get services
            llm_client = container.get_llm_client()
            db_client = container.get_db_client()
            faiss_client = container.get_faiss_client()
            
            print(f"LLM Client: {type(llm_client).__name__}")
            print(f"DB Client: {type(db_client).__name__}")
            print(f"FAISS Client: {type(faiss_client).__name__}")
            
            # Health check
            health = await container.health_check()
            print(f"\nHealth Check Results:")
            print(f"Container Status: {health['container_status']}")
            
            for service_name, service_health in health['services'].items():
                print(f"  {service_name}: {service_health.get('status', 'unknown')}")
            
        finally:
            # Cleanup
            await container.cleanup()
            print("\nContainer cleaned up successfully")
    
    # Run example
    asyncio.run(main())
