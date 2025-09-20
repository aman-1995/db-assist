"""
Safe SQL query builder for constructing database queries using sqlglot.
"""

from typing import List, Dict, Any, Optional, Set
import sqlglot
from sqlglot import expressions as exp
from sqlglot.errors import SqlglotError


class SQLBuilderError(Exception):
    """Custom exception for SQL builder errors."""
    pass


class SafeSQLBuilder:
    """Safe SQL builder using sqlglot with schema validation."""
    
    def __init__(self, schema: Optional[Dict[str, List[str]]] = None):
        """
        Initialize the safe SQL builder.
        
        Args:
            schema: Dictionary mapping table names to their column lists.
                   If None, column validation is skipped.
        """
        self.schema = schema or {}
        self._validate_schema()
    
    def _validate_schema(self) -> None:
        """Validate the provided schema structure."""
        if not isinstance(self.schema, dict):
            raise SQLBuilderError("Schema must be a dictionary")
        
        for table_name, columns in self.schema.items():
            if not isinstance(table_name, str):
                raise SQLBuilderError(f"Table name must be a string, got {type(table_name)}")
            if not isinstance(columns, list):
                raise SQLBuilderError(f"Columns for table '{table_name}' must be a list, got {type(columns)}")
            for column in columns:
                if not isinstance(column, str):
                    raise SQLBuilderError(f"Column name must be a string, got {type(column)}")
    
    def _validate_table_exists(self, table_name: str) -> None:
        """Validate that a table exists in the schema."""
        if self.schema and table_name not in self.schema:
            raise SQLBuilderError(f"Table '{table_name}' not found in schema")
    
    def _validate_columns_exist(self, table_name: str, columns: List[str]) -> None:
        """Validate that columns exist in the specified table."""
        if not self.schema:
            return
        
        self._validate_table_exists(table_name)
        table_columns = set(self.schema[table_name])
        
        for column in columns:
            if column not in table_columns:
                raise SQLBuilderError(
                    f"Column '{column}' not found in table '{table_name}'. "
                    f"Available columns: {sorted(table_columns)}"
                )
    
    def _validate_join_columns(self, join_condition: str) -> None:
        """Validate columns in join conditions."""
        if not self.schema:
            return
        
        # Parse the join condition to extract column references
        try:
            # Simple parsing for basic join conditions like "table1.column1 = table2.column2"
            parts = join_condition.split('=')
            if len(parts) == 2:
                left_part = parts[0].strip()
                right_part = parts[1].strip()
                
                # Extract table.column references
                for part in [left_part, right_part]:
                    if '.' in part:
                        table_col = part.split('.')
                        if len(table_col) == 2:
                            table_name, column_name = table_col
                            self._validate_columns_exist(table_name.strip(), [column_name.strip()])
        except Exception:
            # If parsing fails, we'll let sqlglot handle the validation
            pass
    
    def build_sql(self, query_plan: Dict[str, Any]) -> str:
        """
        Build SQL query from a JSON query plan.
        
        Args:
            query_plan: Dictionary containing:
                - tables: List of table names
                - joins: List of join conditions
                - filters: List of WHERE conditions
                - group_by: List of columns for GROUP BY
                - aggregations: List of aggregation functions
                - select: List of columns to select (optional, defaults to all)
                - limit: Optional limit for results
        
        Returns:
            SQL query string
            
        Raises:
            SQLBuilderError: If the query plan is invalid or columns don't exist
        """
        try:
            # Validate query plan structure
            self._validate_query_plan(query_plan)
            
            # Extract components
            tables = query_plan.get('tables', [])
            joins = query_plan.get('joins', [])
            filters = query_plan.get('filters', [])
            group_by = query_plan.get('group_by', [])
            aggregations = query_plan.get('aggregations', [])
            select_columns = query_plan.get('select', [])
            limit = query_plan.get('limit')
            
            # Validate tables exist in schema
            for table in tables:
                self._validate_table_exists(table)
            
            # Validate join conditions
            for join in joins:
                self._validate_join_columns(join)
            
            # Build the query using sqlglot
            query = self._build_query_with_sqlglot(
                tables, joins, filters, group_by, aggregations, select_columns, limit
            )
            
            return query
            
        except SqlglotError as e:
            raise SQLBuilderError(f"SQL generation error: {str(e)}")
        except Exception as e:
            raise SQLBuilderError(f"Query plan validation error: {str(e)}")
    
    def _validate_query_plan(self, query_plan: Dict[str, Any]) -> None:
        """Validate the structure of the query plan."""
        required_fields = ['tables']
        for field in required_fields:
            if field not in query_plan:
                raise SQLBuilderError(f"Missing required field '{field}' in query plan")
        
        if not isinstance(query_plan['tables'], list) or not query_plan['tables']:
            raise SQLBuilderError("'tables' must be a non-empty list")
        
        # Validate optional fields
        optional_fields = ['joins', 'filters', 'group_by', 'aggregations', 'select', 'limit']
        for field in optional_fields:
            if field in query_plan:
                if field == 'limit':
                    if not isinstance(query_plan[field], int) or query_plan[field] <= 0:
                        raise SQLBuilderError("'limit' must be a positive integer")
                else:
                    if not isinstance(query_plan[field], list):
                        raise SQLBuilderError(f"'{field}' must be a list")
    
    def _build_query_with_sqlglot(
        self, 
        tables: List[str], 
        joins: List[str], 
        filters: List[str], 
        group_by: List[str], 
        aggregations: List[str], 
        select_columns: List[str], 
        limit: Optional[int]
    ) -> str:
        """Build the SQL query using sqlglot expressions."""
        
        # Start with FROM clause
        if not tables:
            raise SQLBuilderError("At least one table must be specified")
        
        # Build SELECT clause
        select_expressions = []
        
        # Add aggregations
        for agg in aggregations:
            # Parse aggregation (e.g., "COUNT(*)", "SUM(column)", "AVG(column)")
            if '(' in agg and ')' in agg:
                func_name = agg.split('(')[0].upper()
                column_part = agg.split('(')[1].split(')')[0]
                
                if column_part == '*':
                    select_expressions.append("COUNT(*)")
                else:
                    # Validate column exists in any of the tables
                    self._validate_column_in_tables(column_part, tables)
                    select_expressions.append(f"{func_name}({column_part})")
            else:
                raise SQLBuilderError(f"Invalid aggregation format: {agg}")
        
        # Add regular select columns
        if select_columns:
            for col in select_columns:
                # Validate column exists in any of the tables
                self._validate_column_in_tables(col, tables)
                select_expressions.append(col)
        elif not aggregations:
            # If no specific columns and no aggregations, select all from first table
            if self.schema and tables[0] in self.schema:
                for col in self.schema[tables[0]]:
                    select_expressions.append(col)
            else:
                select_expressions.append("*")
        
        # Start building the query
        if select_expressions:
            query = sqlglot.select(*select_expressions)
        else:
            query = sqlglot.select("*")
        
        # Add FROM clause
        query = query.from_(tables[0])
        
        # Add joins
        for join_condition in joins:
            # Parse join condition to extract table and condition
            # Expected format: "table_name ON condition"
            parts = join_condition.split(' ON ', 1)
            if len(parts) != 2:
                raise SQLBuilderError(f"Invalid join format: {join_condition}. Expected 'table ON condition'")
            
            join_table = parts[0].strip()
            join_condition_expr = parts[1].strip()
            
            # Validate join table exists
            self._validate_table_exists(join_table)
            
            # Add the join
            query = query.join(join_table, on=join_condition_expr)
        
        # Add WHERE clause
        if filters:
            where_conditions = []
            for filter_condition in filters:
                # Validate columns in filter conditions
                self._validate_filter_columns(filter_condition, tables)
                where_conditions.append(filter_condition)
            
            if where_conditions:
                # Combine multiple conditions with AND
                combined_condition = ' AND '.join(where_conditions)
                query = query.where(combined_condition)
        
        # Add GROUP BY clause
        if group_by:
            for col in group_by:
                self._validate_column_in_tables(col, tables)
            query = query.group_by(*group_by)
        
        # Add LIMIT clause
        if limit:
            query = query.limit(limit)
        
        # Generate SQL string
        return query.sql()
    
    def _validate_column_in_tables(self, column: str, tables: List[str]) -> None:
        """Validate that a column exists in at least one of the specified tables."""
        if not self.schema:
            return
        
        column_found = False
        
        # Check if column is qualified (table.column format)
        if '.' in column:
            table_name, col_name = column.split('.', 1)
            if table_name in self.schema and col_name in self.schema[table_name]:
                column_found = True
        else:
            # Check if column exists in any of the tables
            for table in tables:
                if table in self.schema and column in self.schema[table]:
                    column_found = True
                    break
        
        if not column_found:
            available_columns = {}
            for table in tables:
                if table in self.schema:
                    available_columns[table] = self.schema[table]
            raise SQLBuilderError(
                f"Column '{column}' not found in any of the specified tables. "
                f"Available columns: {available_columns}"
            )
    
    def _validate_filter_columns(self, filter_condition: str, tables: List[str]) -> None:
        """Validate columns in filter conditions."""
        if not self.schema:
            return
        
        # Simple validation - look for column references in the filter
        # This is a basic implementation and could be enhanced with proper SQL parsing
        words = filter_condition.split()
        for word in words:
            # Check if word looks like a column reference
            if word.isalnum() and not word.upper() in ['AND', 'OR', 'NOT', 'IN', 'LIKE', 'BETWEEN', 'IS', 'NULL']:
                # Check if it's a column in any of the tables
                try:
                    self._validate_column_in_tables(word, tables)
                except SQLBuilderError:
                    # If validation fails, it might be a value, not a column
                    # We'll let sqlglot handle the final validation
                    pass


# Legacy SQLBuilder class for backward compatibility
class SQLBuilder:
    """Builder class for constructing SQL queries."""
    
    def __init__(self):
        """Initialize the SQL builder."""
        self.query_parts = []
        self.conditions = []
        self.joins = []
    
    def select(self, columns: List[str]) -> 'SQLBuilder':
        """Add SELECT clause to the query."""
        columns_str = ', '.join(columns)
        self.query_parts.append(f"SELECT {columns_str}")
        return self
    
    def from_table(self, table: str) -> 'SQLBuilder':
        """Add FROM clause to the query."""
        self.query_parts.append(f"FROM {table}")
        return self
    
    def where(self, condition: str) -> 'SQLBuilder':
        """Add WHERE condition to the query."""
        self.conditions.append(condition)
        return self
    
    def join(self, table: str, condition: str) -> 'SQLBuilder':
        """Add JOIN clause to the query."""
        self.joins.append(f"JOIN {table} ON {condition}")
        return self
    
    def limit(self, count: int) -> 'SQLBuilder':
        """Add LIMIT clause to the query."""
        self.query_parts.append(f"LIMIT {count}")
        return self
    
    def build(self) -> str:
        """Build the final SQL query."""
        query = ' '.join(self.query_parts)
        
        if self.joins:
            # Insert joins after FROM clause
            from_index = next(i for i, part in enumerate(self.query_parts) 
                            if part.startswith('FROM'))
            for join in self.joins:
                self.query_parts.insert(from_index + 1, join)
        
        if self.conditions:
            where_clause = ' AND '.join(self.conditions)
            query = query.replace('FROM', f'WHERE {where_clause} FROM')
        
        return query
