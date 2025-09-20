"""
Completion Agent utility functions.

This module provides helper functions for the Completion Agent to aggregate
answers, detect conflicts, and compose final responses.
"""

import re
from typing import Dict, List, Tuple, Any, Optional
from datetime import datetime, timezone


def _summarize_sub_answer(answer: dict) -> str:
    """
    Return a one-line summary of a sub-answer.
    
    Args:
        answer: AnswerOutput dict containing question_id, answer_text, confidence
        
    Returns:
        One-line summary string
    """
    question_id = answer.get('question_id', 'unknown')
    answer_text = answer.get('answer_text', 'No answer provided')
    confidence = answer.get('confidence', 0.0)
    
    # Truncate answer text to reasonable length
    if len(answer_text) > 100:
        answer_text = answer_text[:97] + "..."
    
    return f"{question_id}: {answer_text} — confidence {confidence:.2f}"


def _aggregate_confidences(answer_outputs: List[dict]) -> float:
    """
    Compute weighted mean of confidences from answer outputs.
    
    Args:
        answer_outputs: List of AnswerOutput dicts
        
    Returns:
        Aggregated confidence score (0.0-1.0)
    """
    if not answer_outputs:
        return 0.5  # Default confidence when no answers
    
    total_weight = 0.0
    weighted_sum = 0.0
    
    for answer in answer_outputs:
        confidence = answer.get('confidence', 0.0)
        # Use confidence as weight (higher confidence = higher weight)
        weight = confidence
        weighted_sum += confidence * weight
        total_weight += weight
    
    if total_weight == 0.0:
        return 0.5
    
    aggregated = weighted_sum / total_weight
    # Clamp to [0.0, 1.0]
    return max(0.0, min(1.0, aggregated))


def _detect_conflicts(answer_outputs: List[dict]) -> Tuple[bool, List[str]]:
    """
    Detect conflicts between high-confidence answers using heuristic keyword matching.
    
    Args:
        answer_outputs: List of AnswerOutput dicts
        
    Returns:
        Tuple of (conflict_present, conflict_descriptions)
    """
    if len(answer_outputs) < 2:
        return False, []
    
    # Keywords that indicate opposite verdicts
    positive_keywords = ["settled", "complies", "within", "meets", "satisfies", "valid", "correct", "requirement"]
    negative_keywords = ["not settled", "violates", "outside", "fails", "invalid", "incorrect", "exception", "pending", "not settled"]
    
    high_confidence_answers = [
        answer for answer in answer_outputs 
        if answer.get('confidence', 0.0) >= 0.7
    ]
    
    if len(high_confidence_answers) < 2:
        return False, []
    
    verdicts = []
    conflict_descriptions = []
    
    for answer in high_confidence_answers:
        answer_text = answer.get('answer_text', '').lower()
        question_id = answer.get('question_id', 'unknown')
        
        # Determine verdict based on keywords
        verdict = None
        if any(keyword in answer_text for keyword in positive_keywords):
            verdict = "positive"
        elif any(keyword in answer_text for keyword in negative_keywords):
            verdict = "negative"
        
        if verdict:
            verdicts.append((question_id, verdict, answer_text[:100]))
    
    # Check for conflicts
    positive_verdicts = [v for v in verdicts if v[1] == "positive"]
    negative_verdicts = [v for v in verdicts if v[1] == "negative"]
    
    if positive_verdicts and negative_verdicts:
        # Found conflicting verdicts
        pos_ids = [v[0] for v in positive_verdicts]
        neg_ids = [v[0] for v in negative_verdicts]
        
        conflict_desc = f"Conflicting verdicts: {', '.join(pos_ids)} indicate positive outcome, {', '.join(neg_ids)} indicate negative outcome"
        conflict_descriptions.append(conflict_desc)
        
        return True, conflict_descriptions
    
    return False, []


def _collect_provenance(
    answer_outputs: List[dict], 
    retrieval_outputs: Optional[List[dict]] = None,
    orchestrator_output: Optional[dict] = None
) -> List[dict]:
    """
    Collect and deduplicate provenance sources from all outputs.
    
    Args:
        answer_outputs: List of AnswerOutput dicts
        retrieval_outputs: Optional list of RetrievalOutput dicts
        orchestrator_output: Optional OrchestratorOutput dict
        
    Returns:
        List of unique source dictionaries
    """
    sources = []
    seen_sources = set()
    
    # Collect from answer outputs
    for answer in answer_outputs:
        # Supporting references (policy docs)
        supporting_refs = answer.get('supporting_refs', [])
        for ref in supporting_refs:
            if isinstance(ref, dict):
                source_key = f"doc:{ref.get('doc_id')}:{ref.get('chunk_id')}"
                if source_key not in seen_sources:
                    sources.append({
                        "doc_id": ref.get('doc_id'),
                        "chunk_id": ref.get('chunk_id')
                    })
                    seen_sources.add(source_key)
        
        # Data evidence (SQL queries)
        data_evidence = answer.get('data_evidence', [])
        for evidence in data_evidence:
            if isinstance(evidence, dict) and 'sql' in evidence:
                source_key = f"sql:{evidence['sql']}"
                if source_key not in seen_sources:
                    sources.append({"sql": evidence['sql']})
                    seen_sources.add(source_key)
    
    # Collect from retrieval outputs
    if retrieval_outputs:
        for retrieval in retrieval_outputs:
            # SQL queries
            sql_used = retrieval.get('sql_used')
            if sql_used:
                source_key = f"sql:{sql_used}"
                if source_key not in seen_sources:
                    sources.append({"sql": sql_used})
                    seen_sources.add(source_key)
            
            # Retrieved items (policy/FAQ docs)
            retrieved_items = retrieval.get('retrieved_items', [])
            for item in retrieved_items:
                if isinstance(item, dict):
                    source_key = f"doc:{item.get('doc_id')}:{item.get('chunk_id')}"
                    if source_key not in seen_sources:
                        sources.append({
                            "doc_id": item.get('doc_id'),
                            "chunk_id": item.get('chunk_id')
                        })
                        seen_sources.add(source_key)
    
    return sources


def _compose_overall_rationale(
    answer_outputs: List[dict],
    conflict_detected: bool,
    conflict_descriptions: List[str],
    orchestrator_output: Optional[dict] = None,
    retrieval_outputs: Optional[List[dict]] = None
) -> str:
    """
    Compose a human-readable overall rationale.
    
    Args:
        answer_outputs: List of AnswerOutput dicts
        conflict_detected: Whether conflicts were detected
        conflict_descriptions: List of conflict descriptions
        orchestrator_output: Optional OrchestratorOutput dict
        retrieval_outputs: Optional list of RetrievalOutput dicts
        
    Returns:
        Overall rationale string
    """
    rationale_parts = []
    
    # Evidence summary
    evidence_types = []
    if any(answer.get('supporting_refs') for answer in answer_outputs):
        evidence_types.append("policy")
    if any(answer.get('data_evidence') for answer in answer_outputs):
        evidence_types.append("database")
    if retrieval_outputs and any(r.get('retrieved_items') for r in retrieval_outputs):
        evidence_types.append("FAQ")
    
    if evidence_types:
        rationale_parts.append(f"Aggregated {', '.join(evidence_types)} evidence")
    else:
        rationale_parts.append("Limited evidence available")
    
    # Conflict handling
    if conflict_detected:
        rationale_parts.append("conflicts detected")
        if conflict_descriptions:
            rationale_parts.append(f"({'; '.join(conflict_descriptions)})")
        rationale_parts.append("recommendation: escalate to human review")
    else:
        rationale_parts.append("no conflicts")
    
    # Agents summary (concise)
    agents_summary = []
    if orchestrator_output:
        datasources = orchestrator_output.get('datasources', [])
        if datasources:
            source_names = [ds.get('name', 'unknown') for ds in datasources]
            agents_summary.append(f"orchestrator->{'+'.join(source_names)}")
    
    if answer_outputs:
        question_ids = [answer.get('question_id', 'unknown') for answer in answer_outputs]
        agents_summary.append(f"planner->{','.join(question_ids)}")
    
    if retrieval_outputs:
        retrieval_summary = []
        for retrieval in retrieval_outputs:
            datasource = retrieval.get('datasource', 'unknown')
            if datasource == 'policy':
                items = retrieval.get('retrieved_items', [])
                if items:
                    doc_chunks = [f"{item.get('doc_id', 'doc')}:{item.get('chunk_id', 'chunk')}" for item in items[:2]]
                    retrieval_summary.append(f"policy {','.join(doc_chunks)}")
            elif datasource == 'database':
                retrieval_summary.append("db rows")
            elif datasource == 'faq':
                retrieval_summary.append("faq items")
        if retrieval_summary:
            agents_summary.append(f"retrieval->{','.join(retrieval_summary)}")
    
    if answer_outputs:
        answer_summary = []
        for answer in answer_outputs:
            qid = answer.get('question_id', 'unknown')
            confidence = answer.get('confidence', 0.0)
            status = "ok" if confidence >= 0.7 else "low_conf"
            answer_summary.append(f"{qid} {status}")
        agents_summary.append(f"answer->{','.join(answer_summary)}")
    
    if agents_summary:
        rationale_parts.append(f"agents summary: {'; '.join(agents_summary)}")
    
    return "; ".join(rationale_parts)


async def _compose_user_text_with_llm(
    user_query: str,
    sub_answer_summaries: List[str],
    top_provenance: List[dict],
    aggregated_confidence: float,
    conflict_detected: bool,
    llm_client
) -> Tuple[str, str]:
    """
    Use LLM to compose polished final answer and rationale.
    
    Args:
        user_query: Original user query
        sub_answer_summaries: List of sub-answer summaries
        top_provenance: Top provenance sources
        aggregated_confidence: Aggregated confidence score
        conflict_detected: Whether conflicts were detected
        llm_client: LLMClient instance
        
    Returns:
        Tuple of (final_answer, overall_rationale)
    """
    # Prepare compact context for LLM
    context = {
        "user_query": user_query,
        "sub_answers": sub_answer_summaries,
        "top_sources": top_provenance[:5],  # Limit to top 5 sources
        "confidence": aggregated_confidence,
        "conflict_detected": conflict_detected
    }
    
    # Truncate long text
    context_str = str(context)
    if len(context_str) > 5000:
        context_str = context_str[:5000] + "... (truncated)"
    
    system_prompt = """You are composing a final answer for a database query system. Given the context, produce a concise final answer (1-3 sentences) and a brief rationale. Return ONLY a JSON object with "final_answer" and "overall_rationale" fields. Be factual and cite specific sources when available."""
    
    user_prompt = f"""Context: {context_str}

Produce a JSON response with:
- final_answer: Concise user-facing answer (1-3 sentences)
- overall_rationale: Brief explanation of reasoning

Example format:
{{"final_answer": "Trade TR123 settled on 2025-07-15, meeting T+2 requirement per policy doc.", "overall_rationale": "DB evidence shows settlement date; policy confirms T+2 rule applies."}}"""
    
    try:
        response = await llm_client.generate(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            model="gemini-flash-2.0",
            temperature=0.0,
            max_output_tokens=512
        )
        
        # Try to parse JSON response
        import json
        response_text = response.strip()
        start_idx = response_text.find('{')
        end_idx = response_text.rfind('}') + 1
        
        if start_idx != -1 and end_idx > start_idx:
            json_str = response_text[start_idx:end_idx]
            parsed = json.loads(json_str)
            return parsed.get('final_answer', ''), parsed.get('overall_rationale', '')
        
    except Exception as e:
        # Fallback to deterministic composition
        pass
    
    # Fallback composition
    final_answer = f"Based on available evidence: {user_query} was analyzed using {len(sub_answer_summaries)} sub-questions."
    if conflict_detected:
        final_answer += " Conflicting information was found and requires human review."
    else:
        final_answer += " Results are consistent across sources."
    
    overall_rationale = f"Confidence: {aggregated_confidence:.2f}. "
    if conflict_detected:
        overall_rationale += "Conflicts detected requiring review. "
    else:
        overall_rationale += "No conflicts found. "
    overall_rationale += f"Sources: {len(top_provenance)} items analyzed."
    
    return final_answer, overall_rationale


def _compute_overall_rationale(
    answer_outputs: List[dict],
    conflict_detected: bool,
    conflict_descriptions: List[str],
    orchestrator_output: Optional[dict] = None,
    retrieval_outputs: Optional[List[dict]] = None
) -> str:
    """
    Compute overall rationale using deterministic logic.
    
    This is a fallback when LLM composition is not available.
    """
    return _compose_overall_rationale(
        answer_outputs, conflict_detected, conflict_descriptions,
        orchestrator_output, retrieval_outputs
    )
