# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Production-ready RAG (Retrieval-Augmented Generation) system with advanced retrieval techniques, built using FAISS, LangChain, and Groq LLM. The system implements a sophisticated pipeline with hybrid search (semantic + BM25), query rewriting, reranking, and comprehensive production features.

**Version**: 0.2.0

## Development Commands

### Running the Application

```bash
# Command-line interface
python app.py

# REST API server
python api/main.py

# Or with uvicorn (recommended for development)
uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
```

### Testing

```bash
# Install dev dependencies (first time only)
uv pip install -e ".[dev]"

# Run all tests
pytest

# Run with verbose output
pytest -v

# Run with coverage
pytest --cov=src --cov-report=html tests/

# Run specific test file
pytest tests/test_config.py -v

# Run specific test class
pytest tests/test_config.py::TestChunkerConfig -v

# Run specific test
pytest tests/test_config.py::TestChunkerConfig::test_negative_chunk_size -v
```

### Syntax Validation

```bash
# Check Python syntax
python -m py_compile app.py
python -m py_compile src/search.py

# Check all modules import
python -c "from src.config import AppConfig; from src.search import RAGSearch; print('✓ Imports work')"
```

### Logs

```bash
# View logs
cat logs/rag_system.log

# View errors only
cat logs/errors.log

# Follow logs in real-time
tail -f logs/rag_system.log
```

## Core Architecture

### Retrieval Pipeline Flow

The system implements a multi-stage retrieval pipeline:

```
Query → QueryRewriter (optional) → Hybrid/Semantic/BM25 Search → Reranker (optional) → LLM
```

**Detailed Flow:**

1. **Query Rewriting** (`src/query_rewriter.py`): Optimizes query using LLM before retrieval
   - Clarifies ambiguous phrases
   - Adds relevant terminology and synonyms
   - Removes unnecessary information

2. **Retrieval** (Three modes available):
   - **Semantic Search**: Vector similarity via FAISS (`src/vector_store.py`)
   - **BM25 Search**: Keyword-based ranking (`src/bm25_retriever.py`)
   - **Hybrid Search**: Combines both using Reciprocal Rank Fusion (`src/utils/rrf.py`)

3. **Reranking** (`src/reranker.py`): Cross-encoder reranking via Cohere API
   - Retrieves top-K candidates (e.g., 100)
   - Reranks to final top-N (e.g., 10)
   - Significantly improves relevance

4. **LLM Summarization** (`src/search.py`): Generates answer from retrieved context

### Component Details

**DataLoader** (`src/data_loader.py`):
- Supports PDF, TXT, CSV, XLSX, DOCX, JSON
- Streaming mode for large datasets
- Configurable error handling (fail-fast or continue)

**DocumentChunker** (`src/chunker.py`):
- Uses RecursiveCharacterTextSplitter
- Validates chunk_size > chunk_overlap
- Configurable separators

**EmbeddingManager** (`src/embedding.py`):
- SentenceTransformer-based embeddings
- Batch processing support
- Progress tracking

**FaissVectorStore** (`src/vector_store.py`):
- FAISS index management
- Batch and streaming index building
- Persistence to disk

**BM25Retriever** (`src/bm25_retriever.py`):
- Traditional keyword search using bm25s library
- Tokenization and inverted index
- BM25 scoring algorithm

**RRF Fusion** (`src/utils/rrf.py`):
- Reciprocal Rank Fusion algorithm
- Combines multiple ranking lists
- Formula: Score(d) = Σ [1 / (k + rank_r(d))]

**RAGSearch** (`src/search.py`):
- Orchestrates entire retrieval pipeline
- Supports all three search modes
- LLM integration with retry logic
- Optional query rewriting and reranking

## Configuration System

All components configured via `AppConfig` dataclass (`src/config.py`):

```python
from src.config import (
    AppConfig,
    SearchConfig,
    QueryRewriterConfig,
    RerankConfig
)

config = AppConfig(
    data_loader=DataLoaderConfig(data_dir="data"),
    chunker=ChunkerConfig(chunk_size=1000, chunk_overlap=200),
    embedding=EmbeddingConfig(model_name="all-MiniLM-L6-v2"),
    vectorstore=VectorStoreConfig(persist_dir="faiss_store"),
    llm=LLMConfig(),  # Reads GROQ_API_KEY from env

    # Search configuration
    search=SearchConfig(
        search_type="hybrid",  # Options: semantic, bm25, hybrid
        top_k=5,
        rrf_k=60
    ),

    # Query rewriting (optional)
    query_rewriter=QueryRewriterConfig(
        enable_rewriting=True,
        temperature=0.3,
        max_tokens=150
    ),

    # Reranking (optional)
    rerank=RerankConfig(
        enable_reranking=True,
        provider="cohere",
        model_name="rerank-english-v3.0",
        retrieval_k=100,  # Retrieve top 100
        final_k=10        # Rerank to top 10
    ),

    log_level="INFO"
)
```

### Environment Variables

**Required:**
- `GROQ_API_KEY`: For LLM access
- `COHERE_API_KEY`: For reranking (if `enable_reranking=True`)

**Optional:**
- `EMBEDDING_MODEL_NAME`: Override default embedding model
- `LLM_MODEL_NAME`: Override default LLM model

## REST API

The system includes a production-ready FastAPI application (`api/main.py`).

### Available Endpoints

- `GET /` - API information
- `GET /health` - Health check with component diagnostics
- `POST /query` - Query the RAG system
- `GET /index/stats` - Vector store statistics
- `POST /index/build` - Build index from data directory
- `POST /index/upload` - Upload and index a single document
- `DELETE /index/clear` - Clear the index

### API Usage Examples

```bash
# Health check
curl http://localhost:8000/health

# Build index (first time)
curl -X POST http://localhost:8000/index/build

# Query with hybrid search
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{
    "query": "What is attention mechanism?",
    "top_k": 5,
    "search_type": "hybrid"
  }'

# Upload a document
curl -X POST http://localhost:8000/index/upload \
  -F "file=@document.pdf"
```

**Interactive Documentation:**
- Swagger UI: http://localhost:8000/docs
- ReDoc: http://localhost:8000/redoc

## Key Implementation Patterns

### Search Type Selection

The system supports three search modes, configurable per-query:

```python
# Semantic search only (vector similarity)
result = rag_search.search_and_summarize(
    query="What is attention?",
    top_k=5,
    search_type="semantic"
)

# BM25 keyword search only
result = rag_search.search_and_summarize(
    query="attention mechanism",
    top_k=5,
    search_type="bm25"
)

# Hybrid search (combines both with RRF)
result = rag_search.search_and_summarize(
    query="What is attention mechanism?",
    top_k=5,
    search_type="hybrid"
)
```

### Query Rewriting + Reranking Pipeline

When both features are enabled:

```python
# Initialize with query rewriter and reranker
rag_search = RAGSearch(
    vectorstore=vector_store,
    search_type="hybrid",
    query_rewriter=query_rewriter,
    reranker=reranker,
    enable_reranking=True
)

# Build BM25 index (required for hybrid/bm25)
rag_search.build_bm25_index(documents)

# Query with full pipeline:
# 1. Original query rewritten by LLM
# 2. Hybrid search retrieves top 100 candidates
# 3. Reranker reranks to top 10
# 4. LLM generates answer from top 10
result = rag_search.search_and_summarize(
    query="what is attention?",
    top_k=10,          # Final number after reranking
    retrieval_k=100    # Number before reranking
)
```

### Streaming for Large Datasets

For memory-efficient processing of large document collections:

```python
# Stream documents in batches
loader = DataLoader("data")
stream = loader.load_documents_streaming(batch_size=100)
vector_store.build_from_documents_streaming(stream, save_interval=5)
```

### Error Handling Pattern

All custom exceptions inherit from `RAGException`:

```python
try:
    result = operation()
except ValidationError:
    # Re-raise validation errors
    raise
except Exception as e:
    # Wrap in specific exception with context
    raise SpecificError(f"Operation failed: {e}") from e
```

## Important Constraints and Known Issues

### Vector Store Double-Chunking Bug (Fixed)

**NEVER** pass pre-chunked documents to `build_from_documents()`:

```python
# WRONG - will double-chunk
chunks = chunker.chunk_documents(documents)
vector_store.build_from_documents(chunks)

# CORRECT - chunks internally
vector_store.build_from_documents(documents)
```

### LLM Response Format (Fixed)

ChatGroq returns response object, not dict:

```python
# WRONG
response = llm.invoke([prompt])  # Don't pass list
return response["choices"][0]["message"]["content"]

# CORRECT
response = llm.invoke(prompt)  # Pass string
return response.content
```

### Configuration Validation

- Chunk configuration: `0 <= chunk_overlap < chunk_size`
- Search type validation enforced in `SearchConfig.__post_init__()`
- Reranking requires: `0 < final_k <= retrieval_k`

### API Path Configuration

The API adds parent directory to Python path to resolve imports:

```python
# In api/main.py
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
```

This is required when running `python api/main.py` directly.

### FastAPI Lifespan Events

The API uses modern lifespan context manager (not deprecated `@app.on_event`):

```python
@asynccontextmanager
async def lifespan(_: FastAPI):
    # Startup logic
    yield
    # Shutdown logic

app = FastAPI(lifespan=lifespan)
```

## Utility Systems

### Logging (`src/utils/logging_config.py`)

- `setup_logging()`: Configures file rotation, console/file output
- `get_logger()`: Returns ContextLogger with persistent context
- Logs: `logs/rag_system.log` and `logs/errors.log` (10MB rotation)

### Retry Logic (`src/utils/retry.py`)

- `@retry_with_backoff`: Decorator for exponential backoff retries
- `RetryContext`: Context manager for manual retry control
- Used in LLM calls, reranking, and query rewriting

### Health Checks (`src/utils/health.py`)

- `HealthChecker`: Validates vector store, embedding manager, LLM, data loader
- Returns `HealthStatus` with component-level details
- Integrated into app.py startup and `/health` endpoint

## Exception Hierarchy

All exceptions in `src/exceptions.py` inherit from `RAGException`:

- `ValidationError`: Invalid input parameters
- `DocumentLoadError`: File loading failures (tracks file_path)
- `ChunkingError`: Document chunking issues
- `EmbeddingError`: Embedding creation failures (tracks model_name)
- `VectorStoreError`: Index operation failures
- `QueryError`: Search/query failures (tracks query)
- `LLMError`: LLM API failures

## Common Modifications

### Adding a New Search Strategy

1. Add method to `RAGSearch` in `src/search.py`:
```python
def _my_search(self, query: str, top_k: int) -> List[int]:
    # Implementation
    return indices
```

2. Update `search_and_summarize()` to handle new type
3. Add to `SearchConfig` validation in `src/config.py`

### Adding a New Reranking Provider

1. Create reranker class in `src/reranker.py` (follow `CohereReranker` pattern)
2. Add to `RerankingManager.create_reranker()` factory method
3. Update `RerankConfig` validation for new provider

### Customizing Query Rewriting

Modify the `system_prompt` in `QueryRewriterConfig`:

```python
config = AppConfig(
    query_rewriter=QueryRewriterConfig(
        system_prompt="Your custom rewriting instructions...",
        temperature=0.3,
        max_tokens=150
    )
)
```

### Adding Retry to a Function

```python
from src.utils.retry import retry_with_backoff

@retry_with_backoff(max_retries=3, base_delay=1.0, max_delay=30.0)
def my_function():
    # Will retry on any exception
    pass
```

## Testing Philosophy

Tests organized by component in `tests/`:
- `test_config.py`: Configuration validation
- `test_chunker.py`: Chunking logic
- `test_exceptions.py`: Exception hierarchy
- `test_utils.py`: Retry, logging, health checks
- `test_bm25.py`: BM25 retrieval (19 tests)
- `test_rrf.py`: Reciprocal rank fusion (26 tests)
- `test_api.py`: API endpoints

When adding features:
1. Add validation in config or component `__init__`
2. Create specific exception if needed
3. Add tests for happy path and error cases
4. Ensure backward compatibility

## Documentation

- `PHASE1_CHANGES.md`: Configuration, exceptions, validation, streaming
- `PHASE2_IMPLEMENTATION.md`: Logging, retry, health checks, tests
- `HYBRID_SEARCH_IMPLEMENTATION.md`: Hybrid search details
- `API_FIXES.md`: API implementation and fixes
- `DEVELOPMENT_ROADMAP.md`: Future enhancements
- `QUICK_START.md`: Phase 1 quick reference
- `PHASE2_QUICK_START.md`: Phase 2 quick reference
