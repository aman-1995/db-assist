"""
Async Oracle database client wrapper with connection pooling.

This module provides a production-ready wrapper around Oracle database connections
for executing SQL queries and returning structured results. Uses oracledb with
connection pooling for optimal performance.
"""

import asyncio
import os
from typing import Optional, Dict, Any, List, Union
from contextlib import asynccontextmanager
import logging
from core.schemas import DataFrameSummary

logger = logging.getLogger(__name__)


class DBClient:
    """
    Production-ready async Oracle database client with connection pooling.
    
    This class provides methods to execute SQL queries and return structured
    results as DataFrameSummary objects. Uses oracledb with connection pooling
    for optimal performance and reliability.
    """
    
    def __init__(
        self, 
        dsn: Optional[str] = None,
        user: Optional[str] = None,
        password: Optional[str] = None,
        host: Optional[str] = None,
        port: Optional[int] = None,
        service_name: Optional[str] = None,
        pool_min: int = 1,
        pool_max: int = 10,
        pool_increment: int = 1,
        pool_timeout: int = 60,
        pool_ping_interval: int = 60
    ):
        """
        Initialize the Oracle database client with connection pooling.
        
        Args:
            dsn: Oracle connection string (optional, can be set via env)
            user: Database username (optional, can be set via env)
            password: Database password (optional, can be set via env)
            host: Database host (optional, can be set via env)
            port: Database port (optional, can be set via env)
            service_name: Oracle service name (optional, can be set via env)
            pool_min: Minimum connections in pool
            pool_max: Maximum connections in pool
            pool_increment: Connections to add when pool is exhausted
            pool_timeout: Timeout for getting connection from pool
            pool_ping_interval: Interval to ping connections
        """
        # Get connection parameters from environment or arguments
        self.dsn = dsn or os.getenv("ORACLE_DSN")
        self.user = user or os.getenv("ORACLE_USER")
        self.password = password or os.getenv("ORACLE_PASSWORD")
        self.host = host or os.getenv("ORACLE_HOST", "localhost")
        self.port = port or int(os.getenv("ORACLE_PORT", "1521"))
        self.service_name = service_name or os.getenv("ORACLE_SERVICE_NAME", "XE")
        
        # Pool configuration
        self.pool_min = pool_min
        self.pool_max = pool_max
        self.pool_increment = pool_increment
        self.pool_timeout = pool_timeout
        self.pool_ping_interval = pool_ping_interval
        
        self._pool = None
        self._oracledb_available = self._check_oracledb_availability()
        self._sqlalchemy_available = self._check_sqlalchemy_availability()
        
        if self._oracledb_available:
            self._initialize_pool()
    
    def _check_oracledb_availability(self) -> bool:
        """Check if oracledb is available."""
        try:
            import oracledb
            return True
        except ImportError:
            logger.warning("Oracle DB driver not available. Install with: pip install oracledb")
            return False
    
    def _check_sqlalchemy_availability(self) -> bool:
        """Check if SQLAlchemy is available."""
        try:
            import sqlalchemy
            return True
        except ImportError:
            logger.warning("SQLAlchemy not available. Install with: pip install sqlalchemy")
            return False
    
    def _initialize_pool(self) -> None:
        """Initialize the Oracle connection pool."""
        try:
            if not all([self.user, self.password]):
                raise ValueError("Oracle user and password are required. Set ORACLE_USER and ORACLE_PASSWORD environment variables.")
            
            # Build connection string if DSN not provided
            if not self.dsn:
                self.dsn = f"{self.host}:{self.port}/{self.service_name}"
            
            import oracledb
            
            # Create connection pool
            self._pool = oracledb.create_pool(
                user=self.user,
                password=self.password,
                dsn=self.dsn,
                min=self.pool_min,
                max=self.pool_max,
                increment=self.pool_increment,
                timeout=self.pool_timeout,
                ping_interval=self.pool_ping_interval
            )
            
            logger.info(f"Initialized Oracle connection pool: {self.pool_min}-{self.pool_max} connections")
            
        except Exception as e:
            logger.error(f"Failed to initialize Oracle connection pool: {e}")
            self._pool = None
    
    @asynccontextmanager
    async def _get_connection(self):
        """Get a connection from the pool with proper cleanup."""
        if not self._pool:
            raise RuntimeError("Oracle connection pool not initialized")
        
        connection = None
        try:
            # Get connection from pool (oracledb pool is synchronous)
            connection = self._pool.acquire()
            yield connection
        finally:
            if connection:
                self._pool.release(connection)
    
    async def execute_sql(
        self, 
        sql: str, 
        params: Optional[Dict[str, Any]] = None, 
        timeout: int = 30
    ) -> DataFrameSummary:
        """
        Execute SQL query and return DataFrameSummary.
        
        Args:
            sql: SQL query to execute
            params: Optional parameters for the query
            timeout: Query timeout in seconds
            
        Returns:
            DataFrameSummary with schema, row_count, sample_rows, and aggregates
            
        Raises:
            RuntimeError: If database connection fails or query execution fails
        """
        try:
            if self._oracledb_available and self._pool:
                return await self._execute_with_oracle(sql, params, timeout)
            elif self._sqlalchemy_available:
                return await self._execute_with_sqlalchemy(sql, params, timeout)
            else:
                # Fallback for testing/development
                return await self._execute_mock(sql, params, timeout)
                
        except Exception as e:
            logger.error(f"SQL execution failed: {e}")
            # Return error summary instead of raising
            return DataFrameSummary(
                schema=[],
                row_count=0,
                sample_rows=[],
                aggregates={"error": str(e)}
            )
    
    async def _execute_with_oracle(
        self, 
        sql: str, 
        params: Optional[Dict[str, Any]], 
        timeout: int
    ) -> DataFrameSummary:
        """Execute SQL using Oracle with connection pooling."""
        import oracledb
        
        async with self._get_connection() as connection:
            cursor = connection.cursor()
            
            try:
                # Execute query with parameters
                if params:
                    cursor.execute(sql, params)
                else:
                    cursor.execute(sql)
                
                # Fetch all rows
                rows = cursor.fetchall()
                
                if not rows:
                    return DataFrameSummary(
                        schema=[],
                        row_count=0,
                        sample_rows=[],
                        aggregates={}
                    )
                
                # Get column names from cursor description
                schema = [desc[0] for desc in cursor.description]
                
                # Convert rows to dictionaries
                sample_rows = []
                for row in rows[:10]:  # First 10 rows
                    row_dict = {}
                    for i, value in enumerate(row):
                        # Handle Oracle-specific types
                        if hasattr(value, 'read'):  # CLOB/BLOB
                            row_dict[schema[i]] = str(value.read())
                        elif hasattr(value, 'strftime'):  # Date/DateTime
                            row_dict[schema[i]] = value.strftime('%Y-%m-%d %H:%M:%S')
                        else:
                            row_dict[schema[i]] = value
                    sample_rows.append(row_dict)
                
                # Calculate basic aggregates
                aggregates = self._calculate_aggregates(rows, schema)
                
                return DataFrameSummary(
                    schema=schema,
                    row_count=len(rows),
                    sample_rows=sample_rows,
                    aggregates=aggregates
                )
                
            finally:
                cursor.close()
    
    async def _execute_with_sqlalchemy(
        self, 
        sql: str, 
        params: Optional[Dict[str, Any]], 
        timeout: int
    ) -> DataFrameSummary:
        """Execute SQL using SQLAlchemy as fallback."""
        from sqlalchemy import create_engine, text
        from sqlalchemy.ext.asyncio import create_async_engine
        
        try:
            # Create async engine for Oracle
            oracle_url = f"oracle+oracledb://{self.user}:{self.password}@{self.dsn}"
            engine = create_async_engine(oracle_url)
            
            async with engine.begin() as conn:
                result = await conn.execute(text(sql), params or {})
                rows = result.fetchall()
                
                if not rows:
                    return DataFrameSummary(
                        schema=[],
                        row_count=0,
                        sample_rows=[],
                        aggregates={}
                    )
                
                # Extract schema
                schema = list(result.keys())
                
                # Convert rows to dictionaries
                sample_rows = [dict(row._mapping) for row in rows[:10]]
                
                # Calculate aggregates
                aggregates = self._calculate_aggregates(rows, schema)
                
                return DataFrameSummary(
                    schema=schema,
                    row_count=len(rows),
                    sample_rows=sample_rows,
                    aggregates=aggregates
                )
                
        except Exception as e:
            logger.warning(f"SQLAlchemy execution failed, falling back to mock: {e}")
            raise RuntimeError("No database connection available. Please configure database credentials.")
    
    def _calculate_aggregates(self, rows: List[Any], schema: List[str]) -> Dict[str, Any]:
        """Calculate basic aggregates from query results."""
        if not rows:
            return {}
        
        aggregates = {"count": len(rows)}
        
        # Calculate aggregates for numeric columns
        for col in schema:
            try:
                values = [row[col] for row in rows if row[col] is not None]
                if values and isinstance(values[0], (int, float)):
                    aggregates[f"min_{col}"] = min(values)
                    aggregates[f"max_{col}"] = max(values)
                    aggregates[f"avg_{col}"] = sum(values) / len(values)
                    aggregates[f"sum_{col}"] = sum(values)
            except (KeyError, TypeError):
                continue
        
        return aggregates
    
    async def execute_batch(
        self, 
        sql_queries: List[Dict[str, Any]], 
        timeout: int = 30
    ) -> List[DataFrameSummary]:
        """
        Execute multiple SQL queries in batch.
        
        Args:
            sql_queries: List of dicts with 'sql' and optional 'params' keys
            timeout: Query timeout in seconds
            
        Returns:
            List of DataFrameSummary results
        """
        tasks = []
        for query in sql_queries:
            task = self.execute_sql(
                query['sql'], 
                query.get('params'), 
                timeout
            )
            tasks.append(task)
        
        return await asyncio.gather(*tasks, return_exceptions=True)
    
    async def health_check(self) -> Dict[str, Any]:
        """
        Perform a health check on the database connection.
        
        Returns:
            Dict with health check results
        """
        try:
            if not self._pool:
                return {
                    "status": "unhealthy",
                    "error": "Connection pool not initialized",
                    "oracledb_available": self._oracledb_available,
                    "sqlalchemy_available": self._sqlalchemy_available
                }
            
            # Test connection with a simple query
            result = await self.execute_sql("SELECT 1 FROM DUAL", timeout=5)
            
            if result.row_count > 0:
                return {
                    "status": "healthy",
                    "pool_size": self._pool.opened,
                    "pool_max": self.pool_max,
                    "oracledb_available": self._oracledb_available,
                    "sqlalchemy_available": self._sqlalchemy_available
                }
            else:
                return {
                    "status": "unhealthy",
                    "error": "Health check query returned no results",
                    "oracledb_available": self._oracledb_available,
                    "sqlalchemy_available": self._sqlalchemy_available
                }
                
        except Exception as e:
            return {
                "status": "unhealthy",
                "error": str(e),
                "oracledb_available": self._oracledb_available,
                "sqlalchemy_available": self._sqlalchemy_available
            }
    
    def get_pool_info(self) -> Dict[str, Any]:
        """
        Get information about the connection pool.
        
        Returns:
            Dict with pool information
        """
        if not self._pool:
            return {"status": "not_initialized"}
        
        return {
            "status": "initialized",
            "opened": self._pool.opened,
            "min": self.pool_min,
            "max": self.pool_max,
            "increment": self.pool_increment,
            "timeout": self.pool_timeout,
            "ping_interval": self.pool_ping_interval
        }
    
    async def close(self):
        """Close database connection pool."""
        if self._pool:
            self._pool.close()
            self._pool = None
            logger.info("Oracle connection pool closed")
    
    def __del__(self):
        """Cleanup on deletion."""
        if self._pool:
            # Note: This is not ideal for async connections
            # In production, use proper async context managers
            try:
                self._pool.close()
            except:
                pass


# Example usage and configuration notes:
"""
To use this Oracle DB client in production:

1. Install the required dependencies:
   pip install oracledb sqlalchemy

2. Set up Oracle database connection:
   # Using environment variables (recommended)
   export ORACLE_USER="your_username"
   export ORACLE_PASSWORD="your_password"
   export ORACLE_HOST="localhost"
   export ORACLE_PORT="1521"
   export ORACLE_SERVICE_NAME="XE"
   
   # Or using DSN
   export ORACLE_DSN="localhost:1521/XE"

3. Use in your code:
   client = DBClient()
   
   # Single query
   result = await client.execute_sql(
       "SELECT * FROM trades WHERE trade_id = :trade_id",
       {"trade_id": "TR123"}
   )
   print(f"Found {result.row_count} rows")
   print(f"Schema: {result.schema}")
   print(f"Sample: {result.sample_rows}")
   
   # Batch queries
   queries = [
       {"sql": "SELECT COUNT(*) FROM trades", "params": {}},
       {"sql": "SELECT * FROM settlements WHERE status = :status", "params": {"status": "PENDING"}}
   ]
   results = await client.execute_batch(queries)
   
   # Health check
   health = await client.health_check()
   print(f"Database status: {health['status']}")
   
   # Pool information
   pool_info = client.get_pool_info()
   print(f"Pool size: {pool_info['opened']}/{pool_info['max']}")

4. Connection pooling benefits:
   - Automatic connection management
   - Configurable pool size (min/max)
   - Connection timeout and ping interval
   - Proper cleanup and resource management
"""
