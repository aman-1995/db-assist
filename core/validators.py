"""
Deterministic helper functions for the Answer Agent.

This module provides business logic validation functions that can be used
for deterministic checks without relying on LLM responses.
"""

from typing import List, Optional, Dict, Any
from datetime import datetime, timedelta
import logging

logger = logging.getLogger(__name__)


def business_days_between(start_date: str, end_date: str, holidays: Optional[List[str]] = None) -> int:
    """
    Calculate the number of business days between two dates, excluding holidays.
    
    Args:
        start_date: Start date in ISO format (YYYY-MM-DD)
        end_date: End date in ISO format (YYYY-MM-DD)
        holidays: Optional list of holiday dates in ISO format (YYYY-MM-DD)
        
    Returns:
        Number of business days between the dates (inclusive)
        
    Raises:
        ValueError: If dates are in invalid format or start_date > end_date
    """
    try:
        start = datetime.fromisoformat(start_date)
        end = datetime.fromisoformat(end_date)
    except ValueError as e:
        raise ValueError(f"Invalid date format. Expected YYYY-MM-DD, got start_date={start_date}, end_date={end_date}") from e
    
    if start > end:
        raise ValueError(f"start_date ({start_date}) cannot be after end_date ({end_date})")
    
    # Convert holidays to datetime objects
    holiday_dates = set()
    if holidays:
        for holiday in holidays:
            try:
                holiday_dates.add(datetime.fromisoformat(holiday).date())
            except ValueError as e:
                logger.warning(f"Invalid holiday date format: {holiday}, skipping")
    
    # Count business days
    current = start.date()
    end_date_obj = end.date()
    business_days = 0
    
    while current <= end_date_obj:
        # Check if it's a weekday (Monday=0, Sunday=6)
        if current.weekday() < 5 and current not in holiday_dates:
            business_days += 1
        current += timedelta(days=1)
    
    return business_days


def is_within_t_plus_n(trade_date: str, settlement_date: str, n: int = 2, holidays: Optional[List[str]] = None) -> bool:
    """
    Check if settlement is within T+n business days of trade date.
    
    Args:
        trade_date: Trade date in ISO format (YYYY-MM-DD)
        settlement_date: Settlement date in ISO format (YYYY-MM-DD)
        n: Number of business days (default 2 for T+2)
        holidays: Optional list of holiday dates in ISO format
        
    Returns:
        True if settlement is within T+n business days, False otherwise
    """
    try:
        business_days = business_days_between(trade_date, settlement_date, holidays)
        return business_days <= n
    except ValueError as e:
        logger.error(f"Error calculating T+{n} check: {e}")
        return False


def normalize_confidence(value: float) -> float:
    """
    Clamp confidence value to valid range [0.0, 1.0].
    
    Args:
        value: Raw confidence value
        
    Returns:
        Confidence value clamped to [0.0, 1.0]
    """
    return max(0.0, min(1.0, value))


def evidence_confidence_from_retrievals(retrievals: List[Dict[str, Any]]) -> float:
    """
    Compute weighted confidence from retrieval outputs.
    
    Weights:
    - DB evidence: 0.6
    - Policy: 0.35
    - FAQ: 0.05
    
    Args:
        retrievals: List of retrieval output dictionaries
        
    Returns:
        Weighted confidence score normalized to [0.0, 1.0]
    """
    if not retrievals:
        return 0.0
    
    total_weighted_confidence = 0.0
    total_weight = 0.0
    
    for retrieval in retrievals:
        datasource = retrieval.get('datasource', '').lower()
        confidence = retrieval.get('confidence', 0.5)  # Default confidence if missing
        confidence = normalize_confidence(confidence)
        
        # Assign weights based on datasource
        if datasource == 'database':
            weight = 0.6
        elif datasource == 'policy':
            weight = 0.35
        elif datasource == 'faq':
            weight = 0.05
        else:
            # Unknown datasource, use minimal weight
            weight = 0.01
        
        total_weighted_confidence += confidence * weight
        total_weight += weight
    
    if total_weight == 0:
        return 0.0
    
    final_confidence = total_weighted_confidence / total_weight
    return normalize_confidence(final_confidence)


def extract_exception_keywords_from_policy(policy_chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Extract policy chunks that contain exception-related keywords.
    
    Args:
        policy_chunks: List of policy retrieval items
        
    Returns:
        List of chunks that contain exception keywords with their context
    """
    exception_keywords = [
        "failed confirmations",
        "counterparty default", 
        "cross-border holiday",
        "force majeure",
        "failed settlement",
        "exception",
        "exemption",
        "waiver"
    ]
    
    exception_chunks = []
    
    for chunk in policy_chunks:
        content = chunk.get('content', '').lower()
        
        # Check for any exception keywords
        found_keywords = [keyword for keyword in exception_keywords if keyword in content]
        
        if found_keywords:
            exception_chunks.append({
                'doc_id': chunk.get('doc_id', ''),
                'chunk_id': chunk.get('chunk_id', ''),
                'content': chunk.get('content', ''),
                'score': chunk.get('score', 0.0),
                'found_keywords': found_keywords
            })
    
    return exception_chunks


def compute_deterministic_checks(retrieval_outputs: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Perform deterministic checks on retrieval outputs.
    
    Args:
        retrieval_outputs: List of retrieval output dictionaries
        
    Returns:
        Dictionary containing deterministic check results
    """
    checks = {
        't_plus_n_compliance': None,
        'business_days_difference': None,
        'exception_keywords_found': [],
        'db_evidence_available': False,
        'policy_evidence_available': False,
        'faq_evidence_available': False
    }
    
    # Extract data from different datasources
    db_data = None
    policy_chunks = []
    faq_chunks = []
    
    for retrieval in retrieval_outputs:
        datasource = retrieval.get('datasource', '').lower()
        
        if datasource == 'database':
            checks['db_evidence_available'] = True
            db_data = retrieval.get('dataframe_summary', {})
        elif datasource == 'policy':
            checks['policy_evidence_available'] = True
            retrieved_items = retrieval.get('retrieved_items', [])
            policy_chunks.extend(retrieved_items)
        elif datasource == 'faq':
            checks['faq_evidence_available'] = True
            retrieved_items = retrieval.get('retrieved_items', [])
            faq_chunks.extend(retrieved_items)
    
    # Check T+2 compliance if we have trade and settlement dates
    if db_data and db_data.get('sample_rows'):
        sample_rows = db_data['sample_rows']
        for row in sample_rows:
            trade_date = row.get('trade_date')
            settlement_date = row.get('settlement_date')
            
            if trade_date and settlement_date:
                try:
                    business_days = business_days_between(trade_date, settlement_date)
                    checks['business_days_difference'] = business_days
                    checks['t_plus_n_compliance'] = is_within_t_plus_n(trade_date, settlement_date, n=2)
                    break  # Use first valid row
                except ValueError as e:
                    logger.warning(f"Invalid date format in DB row: {e}")
    
    # Check for exception keywords in policy chunks
    if policy_chunks:
        checks['exception_keywords_found'] = extract_exception_keywords_from_policy(policy_chunks)
    
    return checks
