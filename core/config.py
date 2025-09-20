"""
Comprehensive configuration management system.

This module provides a centralized configuration system using Pydantic BaseSettings
for environment variable management, validation, and type safety.
"""

import os
from typing import Optional, List, Dict, Any
from pydantic import Field, validator
from pydantic_settings import BaseSettings
from pathlib import Path
import logging

logger = logging.getLogger(__name__)


class DatabaseConfig(BaseSettings):
    """Database configuration settings."""
    
    # Oracle Database settings
    oracle_user: str = Field(..., env="ORACLE_USER", description="Oracle database username")
    oracle_password: str = Field(..., env="ORACLE_PASSWORD", description="Oracle database password")
    oracle_host: str = Field("localhost", env="ORACLE_HOST", description="Oracle database host")
    oracle_port: int = Field(1521, env="ORACLE_PORT", description="Oracle database port")
    oracle_service_name: str = Field("XE", env="ORACLE_SERVICE_NAME", description="Oracle service name")
    oracle_dsn: Optional[str] = Field(None, env="ORACLE_DSN", description="Oracle connection string")
    
    # Connection pool settings
    pool_min: int = Field(1, env="DB_POOL_MIN", description="Minimum connections in pool")
    pool_max: int = Field(10, env="DB_POOL_MAX", description="Maximum connections in pool")
    pool_increment: int = Field(1, env="DB_POOL_INCREMENT", description="Connections to add when pool exhausted")
    pool_timeout: int = Field(60, env="DB_POOL_TIMEOUT", description="Timeout for getting connection from pool")
    pool_ping_interval: int = Field(60, env="DB_POOL_PING_INTERVAL", description="Interval to ping connections")
    
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


class LLMConfig(BaseSettings):
    """LLM configuration settings."""
    
    # Google Cloud settings
    google_cloud_project: str = Field(..., env="GOOGLE_CLOUD_PROJECT", description="Google Cloud project ID")
    google_cloud_location: str = Field("us-central1", env="GOOGLE_CLOUD_LOCATION", description="Google Cloud location")
    
    # Model settings
    model_name: str = Field("gemini-1.5-flash", env="LLM_MODEL_NAME", description="LLM model name")
    temperature: float = Field(0.0, env="LLM_TEMPERATURE", description="LLM temperature")
    max_output_tokens: int = Field(1024, env="LLM_MAX_OUTPUT_TOKENS", description="Maximum output tokens")
    max_retries: int = Field(3, env="LLM_MAX_RETRIES", description="Maximum retry attempts")
    
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


class FAISSConfig(BaseSettings):
    """FAISS configuration settings."""
    
    # File paths
    index_path: str = Field("resources/faiss_policy.index", env="FAISS_INDEX_PATH", description="Path to FAISS index file")
    metadata_path: str = Field("resources/faiss_policy_metadata.jsonl", env="FAISS_METADATA_PATH", description="Path to metadata file")
    
    # Model settings
    embedding_model: str = Field("sentence-transformers/all-MiniLM-L6-v2", env="FAISS_EMBEDDING_MODEL", description="Embedding model name")
    
    # Cache settings
    cache_dir: str = Field("cache", env="FAISS_CACHE_DIR", description="Cache directory")
    max_cache_size: int = Field(1000, env="FAISS_MAX_CACHE_SIZE", description="Maximum cache size")
    
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


class LoggingConfig(BaseSettings):
    """Logging configuration settings."""
    
    log_level: str = Field("INFO", env="LOG_LEVEL", description="Logging level")
    log_format: str = Field("json", env="LOG_FORMAT", description="Log format (json or text)")
    log_dir: str = Field("logs", env="LOG_DIR", description="Log directory")
    
    # Structured logging
    enable_structured_logging: bool = Field(True, env="ENABLE_STRUCTURED_LOGGING", description="Enable structured logging")
    correlation_id_header: str = Field("X-Correlation-ID", env="CORRELATION_ID_HEADER", description="Correlation ID header name")
    
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


class SecurityConfig(BaseSettings):
    """Security configuration settings."""
    
    # Authentication
    enable_auth: bool = Field(False, env="ENABLE_AUTH", description="Enable authentication")
    jwt_secret: Optional[str] = Field(None, env="JWT_SECRET", description="JWT secret key")
    jwt_algorithm: str = Field("HS256", env="JWT_ALGORITHM", description="JWT algorithm")
    jwt_expiration: int = Field(3600, env="JWT_EXPIRATION", description="JWT expiration in seconds")
    
    # Rate limiting
    enable_rate_limiting: bool = Field(True, env="ENABLE_RATE_LIMITING", description="Enable rate limiting")
    rate_limit_requests: int = Field(100, env="RATE_LIMIT_REQUESTS", description="Rate limit requests per minute")
    
    # CORS
    cors_origins: List[str] = Field(["*"], env="CORS_ORIGINS", description="CORS allowed origins")
    
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


class MonitoringConfig(BaseSettings):
    """Monitoring and observability configuration."""
    
    # Health checks
    enable_health_checks: bool = Field(True, env="ENABLE_HEALTH_CHECKS", description="Enable health checks")
    health_check_interval: int = Field(30, env="HEALTH_CHECK_INTERVAL", description="Health check interval in seconds")
    
    # Metrics
    enable_metrics: bool = Field(True, env="ENABLE_METRICS", description="Enable metrics collection")
    metrics_port: int = Field(8000, env="METRICS_PORT", description="Metrics server port")
    
    # Tracing
    enable_tracing: bool = Field(False, env="ENABLE_TRACING", description="Enable distributed tracing")
    jaeger_endpoint: Optional[str] = Field(None, env="JAEGER_ENDPOINT", description="Jaeger endpoint")
    
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


class ApplicationConfig(BaseSettings):
    """Application configuration settings."""
    
    # Application settings
    app_name: str = Field("database-assist", env="APP_NAME", description="Application name")
    app_version: str = Field("1.0.0", env="APP_VERSION", description="Application version")
    environment: str = Field("development", env="ENVIRONMENT", description="Environment (development, staging, production)")
    debug: bool = Field(False, env="DEBUG", description="Debug mode")
    
    # API settings
    api_host: str = Field("0.0.0.0", env="API_HOST", description="API host")
    api_port: int = Field(8000, env="API_PORT", description="API port")
    api_workers: int = Field(1, env="API_WORKERS", description="Number of API workers")
    
    # Timeout settings
    request_timeout: int = Field(30, env="REQUEST_TIMEOUT", description="Request timeout in seconds")
    pipeline_timeout: int = Field(300, env="PIPELINE_TIMEOUT", description="Pipeline timeout in seconds")
    
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


class Settings(BaseSettings):
    """Main settings class that combines all configuration sections."""
    
    # Configuration sections
    database: DatabaseConfig = Field(default_factory=DatabaseConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    faiss: FAISSConfig = Field(default_factory=FAISSConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)
    security: SecurityConfig = Field(default_factory=SecurityConfig)
    monitoring: MonitoringConfig = Field(default_factory=MonitoringConfig)
    application: ApplicationConfig = Field(default_factory=ApplicationConfig)
    
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = False
    
    @validator('environment')
    def validate_environment(cls, v):
        """Validate environment setting."""
        allowed_envs = ['development', 'staging', 'production']
        if v not in allowed_envs:
            raise ValueError(f'Environment must be one of: {allowed_envs}')
        return v
    
    def is_production(self) -> bool:
        """Check if running in production environment."""
        return self.application.environment == 'production'
    
    def is_development(self) -> bool:
        """Check if running in development environment."""
        return self.application.environment == 'development'
    
    def get_log_level(self) -> int:
        """Get logging level as integer."""
        level_map = {
            'DEBUG': 10,
            'INFO': 20,
            'WARNING': 30,
            'ERROR': 40,
            'CRITICAL': 50
        }
        return level_map.get(self.logging.log_level.upper(), 20)
    
    def validate_configuration(self) -> Dict[str, Any]:
        """
        Validate the entire configuration and return validation results.
        
        Returns:
            Dict with validation results
        """
        validation_results = {
            "valid": True,
            "errors": [],
            "warnings": []
        }
        
        try:
            # Check required directories
            required_dirs = [
                self.logging.log_dir,
                self.faiss.cache_dir,
                os.path.dirname(self.faiss.index_path),
                os.path.dirname(self.faiss.metadata_path)
            ]
            
            for dir_path in required_dirs:
                if dir_path and not os.path.exists(dir_path):
                    try:
                        os.makedirs(dir_path, exist_ok=True)
                        validation_results["warnings"].append(f"Created directory: {dir_path}")
                    except Exception as e:
                        validation_results["errors"].append(f"Cannot create directory {dir_path}: {e}")
                        validation_results["valid"] = False
            
            # Check file existence
            if not os.path.exists(self.faiss.index_path):
                validation_results["warnings"].append(f"FAISS index file not found: {self.faiss.index_path}")
            
            if not os.path.exists(self.faiss.metadata_path):
                validation_results["warnings"].append(f"FAISS metadata file not found: {self.faiss.metadata_path}")
            
            # Check environment variables
            if not self.llm.google_cloud_project:
                validation_results["errors"].append("GOOGLE_CLOUD_PROJECT is required")
                validation_results["valid"] = False
            
            if not self.database.oracle_user:
                validation_results["errors"].append("ORACLE_USER is required")
                validation_results["valid"] = False
            
            if not self.database.oracle_password:
                validation_results["errors"].append("ORACLE_PASSWORD is required")
                validation_results["valid"] = False
            
        except Exception as e:
            validation_results["errors"].append(f"Configuration validation failed: {e}")
            validation_results["valid"] = False
        
        return validation_results
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert settings to dictionary, excluding sensitive information."""
        settings_dict = self.dict()
        
        # Remove sensitive information
        if 'oracle_password' in settings_dict.get('database', {}):
            settings_dict['database']['oracle_password'] = '***'
        
        if 'jwt_secret' in settings_dict.get('security', {}):
            settings_dict['security']['jwt_secret'] = '***'
        
        return settings_dict


# Global settings instance
settings = Settings()


def get_settings() -> Settings:
    """Get the global settings instance."""
    return settings


def reload_settings() -> Settings:
    """Reload settings from environment variables."""
    global settings
    settings = Settings()
    return settings


def create_env_file_template() -> str:
    """Create a template .env file with all configuration options."""
    template = """# Database Configuration
ORACLE_USER=your_username
ORACLE_PASSWORD=your_password
ORACLE_HOST=localhost
ORACLE_PORT=1521
ORACLE_SERVICE_NAME=XE
ORACLE_DSN=localhost:1521/XE

# Database Connection Pool
DB_POOL_MIN=1
DB_POOL_MAX=10
DB_POOL_INCREMENT=1
DB_POOL_TIMEOUT=60
DB_POOL_PING_INTERVAL=60

# LLM Configuration
GOOGLE_CLOUD_PROJECT=your-project-id
GOOGLE_CLOUD_LOCATION=us-central1
LLM_MODEL_NAME=gemini-1.5-flash
LLM_TEMPERATURE=0.0
LLM_MAX_OUTPUT_TOKENS=1024
LLM_MAX_RETRIES=3

# FAISS Configuration
FAISS_INDEX_PATH=resources/faiss_policy.index
FAISS_METADATA_PATH=resources/faiss_policy_metadata.jsonl
FAISS_EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
FAISS_CACHE_DIR=cache
FAISS_MAX_CACHE_SIZE=1000

# Logging Configuration
LOG_LEVEL=INFO
LOG_FORMAT=json
LOG_DIR=logs
ENABLE_STRUCTURED_LOGGING=true
CORRELATION_ID_HEADER=X-Correlation-ID

# Security Configuration
ENABLE_AUTH=false
JWT_SECRET=your-jwt-secret
JWT_ALGORITHM=HS256
JWT_EXPIRATION=3600
ENABLE_RATE_LIMITING=true
RATE_LIMIT_REQUESTS=100
CORS_ORIGINS=*

# Monitoring Configuration
ENABLE_HEALTH_CHECKS=true
HEALTH_CHECK_INTERVAL=30
ENABLE_METRICS=true
METRICS_PORT=8000
ENABLE_TRACING=false
JAEGER_ENDPOINT=

# Application Configuration
APP_NAME=database-assist
APP_VERSION=1.0.0
ENVIRONMENT=development
DEBUG=false
API_HOST=0.0.0.0
API_PORT=8000
API_WORKERS=1
REQUEST_TIMEOUT=30
PIPELINE_TIMEOUT=300
"""
    return template


if __name__ == "__main__":
    # Example usage and validation
    print("Configuration Management System")
    print("=" * 40)
    
    # Load settings
    config = get_settings()
    
    # Validate configuration
    validation = config.validate_configuration()
    
    print(f"Configuration valid: {validation['valid']}")
    
    if validation['errors']:
        print("\nErrors:")
        for error in validation['errors']:
            print(f"  - {error}")
    
    if validation['warnings']:
        print("\nWarnings:")
        for warning in validation['warnings']:
            print(f"  - {warning}")
    
    # Print configuration (excluding sensitive data)
    print(f"\nConfiguration:")
    print(f"  Environment: {config.application.environment}")
    print(f"  Debug mode: {config.application.debug}")
    print(f"  Log level: {config.logging.log_level}")
    print(f"  Database host: {config.database.oracle_host}:{config.database.oracle_port}")
    print(f"  LLM model: {config.llm.model_name}")
    print(f"  FAISS index: {config.faiss.index_path}")
    
    # Create .env template if it doesn't exist
    env_file = Path(".env")
    if not env_file.exists():
        print(f"\nCreating .env template file...")
        with open(env_file, "w") as f:
            f.write(create_env_file_template())
        print(f"Created .env template file. Please update with your actual values.")
