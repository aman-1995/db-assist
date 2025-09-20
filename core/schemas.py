"""
Data schemas and models for the database assist system.
"""

from typing import Dict, List, Optional, Any, Union
from datetime import datetime
from pydantic import BaseModel, Field


# Base Models
class Provenance(BaseModel):
    """Base provenance information for all outputs."""
    timestamp: str = Field(..., description="ISO timestamp of when the output was generated")
    agent: str = Field(..., description="Name and version of the agent that generated the output")
    method: Optional[str] = Field(None, description="Specific method or algorithm used")


class DataSource(BaseModel):
    """Information about a data source."""
    name: str = Field(..., description="Name of the data source (policy, database, faq)")
    reasoning: str = Field(..., description="Reasoning for using this data source")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Confidence in this data source choice")


class SupportingRef(BaseModel):
    """Supporting reference from documents."""
    doc_id: str = Field(..., description="Document identifier")
    chunk_id: Optional[str] = Field(None, description="Specific chunk identifier within the document")


class DataEvidence(BaseModel):
    """Data evidence from database queries."""
    trade_id: Optional[str] = Field(None, description="Trade identifier")
    settlement_date: Optional[str] = Field(None, description="Settlement date")
    # Allow for flexible additional fields
    additional_data: Optional[Dict[str, Any]] = Field(None, description="Additional data fields")


# Legacy Models (keeping for backward compatibility)
class QueryRequest(BaseModel):
    """Schema for query requests."""
    query: str
    context: Optional[Dict[str, Any]] = None
    user_id: Optional[str] = None


class QueryResponse(BaseModel):
    """Schema for query responses."""
    answer: str
    sources: List[str]
    confidence: float
    execution_time: float


class DatabaseSchema(BaseModel):
    """Schema for database structure."""
    tables: List[str]
    columns: Dict[str, List[str]]
    relationships: Dict[str, List[str]]


class RetrievalResult(BaseModel):
    """Schema for retrieval results."""
    content: str
    source: str
    relevance_score: float
    metadata: Dict[str, Any]


# Agent Output Models
class OrchestratorOutput(BaseModel):
    """Output schema for the orchestrator agent."""
    datasources: List[DataSource] = Field(..., description="List of data sources to be used")
    overall_rationale: str = Field(..., description="Overall reasoning for the orchestration decision")
    provenance: Provenance = Field(..., description="Provenance information")


class SubQuestion(BaseModel):
    """Individual sub-question in the planner output."""
    id: str = Field(..., description="Unique identifier for the sub-question")
    datasource: str = Field(..., description="Data source to use for this question")
    question: str = Field(..., description="The actual question text")
    rationale: str = Field(..., description="Reasoning for this sub-question")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Confidence in this sub-question")


class PlannerOutput(BaseModel):
    """Output schema for the planner agent."""
    sub_questions: List[SubQuestion] = Field(..., description="List of sub-questions to be answered")
    overall_rationale: str = Field(..., description="Overall reasoning for the planning approach")
    provenance: Provenance = Field(..., description="Provenance information")


class RetrievedItem(BaseModel):
    """Individual retrieved item from policy/FAQ sources."""
    doc_id: str = Field(..., description="Document identifier")
    chunk_id: str = Field(..., description="Chunk identifier within the document")
    content: str = Field(..., description="Retrieved content text")
    score: float = Field(..., ge=0.0, le=1.0, description="Relevance score for this item")


class DataFrameSummary(BaseModel):
    """Summary of DataFrame results from database queries."""
    schema: List[str] = Field(..., description="Column names in the result")
    row_count: int = Field(..., ge=0, description="Number of rows returned")
    sample_rows: List[Dict[str, Any]] = Field(..., description="Sample rows from the result")
    aggregates: Optional[Dict[str, Any]] = Field(None, description="Aggregate statistics if applicable")


class RetrievalOutput(BaseModel):
    """Base output schema for retrieval agents."""
    question_id: str = Field(..., description="ID of the question being answered")
    datasource: str = Field(..., description="Data source used (policy, database, faq)")
    rationale: str = Field(..., description="Reasoning for the retrieval approach")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Confidence in the retrieval results")
    provenance: Provenance = Field(..., description="Provenance information")


class PolicyRetrievalOutput(RetrievalOutput):
    """Output schema for policy retrieval agent."""
    retrieved_items: List[RetrievedItem] = Field(..., description="List of retrieved policy items")


class DatabaseRetrievalOutput(RetrievalOutput):
    """Output schema for database retrieval agent."""
    dataframe_summary: DataFrameSummary = Field(..., description="Summary of the database query results")
    sql_used: str = Field(..., description="SQL query that was executed")


class FAQRetrievalOutput(RetrievalOutput):
    """Output schema for FAQ retrieval agent."""
    retrieved_items: List[RetrievedItem] = Field(..., description="List of retrieved FAQ items")


class AnswerOutput(BaseModel):
    """Output schema for the answer agent."""
    question_id: str = Field(..., description="ID of the question being answered")
    answer_text: str = Field(..., description="Generated answer text")
    supporting_refs: List[SupportingRef] = Field(default_factory=list, description="Supporting document references")
    data_evidence: List[DataEvidence] = Field(default_factory=list, description="Supporting data evidence")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Confidence in the answer")
    rationale: str = Field(..., description="Reasoning for the answer generation")
    provenance: Provenance = Field(..., description="Provenance information")


class SubAnswerSummary(BaseModel):
    """Summary of a sub-answer in the completion output."""
    question_id: str = Field(..., description="ID of the sub-question")
    summary: str = Field(..., description="Summary of the sub-answer")


class CompletionSource(BaseModel):
    """Source information in completion output."""
    doc_id: Optional[str] = Field(None, description="Document identifier")
    chunk_id: Optional[str] = Field(None, description="Chunk identifier")
    sql: Optional[str] = Field(None, description="SQL query used")


class CompletionOutput(BaseModel):
    """Output schema for the completion agent."""
    final_answer: str = Field(..., description="Final synthesized answer")
    sub_answers: List[SubAnswerSummary] = Field(..., description="Summaries of sub-answers")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Confidence in the final answer")
    overall_rationale: str = Field(..., description="Overall reasoning for the completion")
    provenance: Provenance = Field(..., description="Provenance information")
    sources: List[CompletionSource] = Field(..., description="All sources used in the final answer")


# Union type for all retrieval outputs
RetrievalOutputUnion = Union[PolicyRetrievalOutput, DatabaseRetrievalOutput, FAQRetrievalOutput]


# Pipeline State Schema for LangGraph workflow
class PipelineState(BaseModel):
    """State schema for the LangGraph pipeline workflow."""
    user_query: str = Field(..., description="Original user query")
    orchestrator_output: Optional[dict] = Field(None, description="Output from orchestrator agent")
    planner_output: Optional[dict] = Field(None, description="Output from planner agent")
    retrieval_output: Optional[List[dict]] = Field(None, description="List of retrieval outputs from retrieval agent")
    answer_output: Optional[List[dict]] = Field(None, description="List of answer outputs from answer agent")
    completion_output: Optional[dict] = Field(None, description="Final completion output")
    logs: List[dict] = Field(default_factory=list, description="Pipeline execution logs")
    error: Optional[str] = Field(None, description="Error message if any step fails")
