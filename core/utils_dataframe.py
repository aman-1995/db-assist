"""
Utility functions for working with DataFrames and data processing.
"""

import pandas as pd
from typing import List, Dict, Any, Optional


class DataFrameUtils:
    """Utility class for DataFrame operations."""
    
    @staticmethod
    def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
        """Clean and preprocess a DataFrame."""
        # Remove duplicates
        df = df.drop_duplicates()
        
        # Handle missing values
        df = df.fillna('')
        
        return df
    
    @staticmethod
    def filter_by_columns(df: pd.DataFrame, columns: List[str]) -> pd.DataFrame:
        """Filter DataFrame to include only specified columns."""
        return df[columns]
    
    @staticmethod
    def convert_to_dict(df: pd.DataFrame) -> List[Dict[str, Any]]:
        """Convert DataFrame to list of dictionaries."""
        return df.to_dict('records')
    
    @staticmethod
    def search_in_dataframe(df: pd.DataFrame, search_term: str, 
                          columns: Optional[List[str]] = None) -> pd.DataFrame:
        """Search for a term in DataFrame columns."""
        if columns is None:
            columns = df.columns.tolist()
        
        mask = df[columns].astype(str).apply(
            lambda x: x.str.contains(search_term, case=False, na=False)
        ).any(axis=1)
        
        return df[mask]
