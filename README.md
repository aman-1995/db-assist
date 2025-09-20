# Database Assist API

A multi-agent LangGraph workflow API for processing natural language queries against Oracle databases and FAISS vector indexes.

## Overview

This system provides an intelligent query processing pipeline that uses multiple specialized agents to understand, plan, retrieve, and answer complex database queries. The workflow is orchestrated using LangGraph and integrates with Oracle databases and FAISS vector search for comprehensive data retrieval.

## Architecture

The system consists of five main agents working in sequence:

1. **Orchestrator Agent** - Determines which data sources are needed
2. **Planner Agent** - Breaks down queries into sub-questions
3. **Retrieval Agent** - Fetches relevant data from databases and vector indexes
4. **Answer Agent** - Generates answers for each sub-question
5. **Completion Agent** - Synthesizes final comprehensive response

## Features

- **Multi-Agent Workflow**: Coordinated processing using LangGraph
- **Oracle Database Integration**: Direct SQL query execution with connection pooling
- **FAISS Vector Search**: Semantic search across policy documents and FAQs
- **Comprehensive Logging**: Full audit trail of all processing steps
- **RESTful API**: Clean FastAPI interface for easy integration
- **Error Handling**: Robust fallback mechanisms and error recovery

## API Endpoints

### POST /api/v1/workflow/query

Process a natural language query through the multi-agent workflow.

**Parameters:**
- `tmid` (integer): Trade Manager ID
- `user_prompt` (string): Natural language query

**Headers:**
- `request-id` (string): Unique request identifier
- `session-id` (string): Session identifier
- `sm-universalid` (string): SM Universal identifier

**Response:**
```json
{
  "success": true,
  "data": {
    "final_answer": "Comprehensive answer to the query",
    "sub_answers": [...],
    "confidence": 0.95,
    "overall_rationale": "Explanation of the reasoning",
    "provenance": {...},
    "sources": [...]
  },
  "execution_time_ms": 1250.5,
  "request_id": "req-001",
  "session_id": "session-001",
  "sm_universalid": "sm-001",
  "timestamp": "2024-01-01T12:00:00Z"
}
```

### GET /api/v1/health/

Health check endpoint for monitoring.

## Installation

1. **Install Dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Configure Environment:**
   Create a `.env` file with your database and API credentials:
   ```env
   # Database Configuration
   DB_HOST=your-oracle-host
   DB_PORT=1521
   DB_SERVICE_NAME=your-service
   DB_USER=your-username
   DB_PASSWORD=your-password
   
   # Google Cloud Configuration
   GOOGLE_APPLICATION_CREDENTIALS=path/to/service-account.json
   GOOGLE_CLOUD_PROJECT=your-project-id
   GOOGLE_CLOUD_LOCATION=us-central1
   ```

3. **Start the Server:**
   ```bash
   uvicorn app:app --host 0.0.0.0 --port 8000 --reload
   ```

## Usage

### Basic Query Example

```bash
curl -X POST "http://localhost:8000/api/v1/workflow/query" \
     -H "Content-Type: application/json" \
     -H "request-id: req-001" \
     -H "session-id: session-001" \
     -H "sm-universalid: sm-001" \
     -d '{
       "tmid": 12345,
       "user_prompt": "What is the T+2 settlement rule for trade TR123?"
     }'
```

### Python Client Example

```python
import requests

url = "http://localhost:8000/api/v1/workflow/query"
headers = {
    "Content-Type": "application/json",
    "request-id": "req-001",
    "session-id": "session-001",
    "sm-universalid": "sm-001"
}
payload = {
    "tmid": 12345,
    "user_prompt": "What are the compliance requirements for equity trades?"
}

response = requests.post(url, json=payload, headers=headers)
result = response.json()
print(result["data"]["final_answer"])
```

## Configuration

The system uses environment variables for configuration. Key settings include:

- **Database**: Oracle connection parameters
- **LLM**: Google Cloud Vertex AI settings
- **FAISS**: Vector index configuration
- **Logging**: Log levels and output destinations

## Development

### Project Structure

```
database-assist/
├── agents/           # Agent implementations
├── api/             # FastAPI endpoints
├── core/            # Core utilities and clients
├── seeds/           # Prompt templates
├── app.py           # Main FastAPI application
├── main.py          # LangGraph workflow
└── requirements.txt # Dependencies
```

### Running Tests

```bash
# Install test dependencies
pip install pytest pytest-asyncio

# Run tests
pytest tests/
```

## Monitoring

The system provides comprehensive logging and monitoring:

- **Structured Logging**: JSON-formatted logs for easy parsing
- **Health Checks**: Multiple health check endpoints
- **Performance Metrics**: Execution time tracking
- **Error Tracking**: Detailed error logging and recovery

## License

This project is proprietary software. All rights reserved.

## Support

For technical support or questions, please contact the development team.
