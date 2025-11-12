"""
FastAPI REST API for the RAG system.

Provides HTTP endpoints for querying the RAG system, health checks,
and system management.
"""

import sys
from pathlib import Path

# Add parent directory to Python path
sys.path.insert(0, str(Path(__file__).parent.parent))

from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field, ConfigDict
from typing import Optional, List, Dict, Any
from contextlib import asynccontextmanager
import logging
import tempfile
import shutil
import json

from src.config import AppConfig, ChunkerConfig, EmbeddingConfig, VectorStoreConfig, LLMConfig, DataLoaderConfig, SearchConfig
from src.data_loader import DataLoader
from src.chunker import DocumentChunker
from src.embedding import EmbeddingManager
from src.vector_store import FaissVectorStore
from src.search import RAGSearch
from src.conversation_manager import ConversationManager
from src.utils.health import HealthChecker
from src.utils.logging_config import setup_logging
from src.exceptions import RAGException, ValidationError, QueryError

# Setup logging
setup_logging(log_level="INFO", log_dir="logs")
logger = logging.getLogger(__name__)

# Global state
rag_search: Optional[RAGSearch] = None
vector_store: Optional[FaissVectorStore] = None
embedding_manager: Optional[EmbeddingManager] = None
data_loader: Optional[DataLoader] = None
config: Optional[AppConfig] = None
conversation_manager: Optional[ConversationManager] = None


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Lifespan context manager for startup and shutdown events."""
    global rag_search, vector_store, embedding_manager, data_loader, config, conversation_manager

    # Startup
    try:
        logger.info("Starting RAG API...")

        # Load configuration
        config = AppConfig(
            data_loader=DataLoaderConfig(data_dir="data"),
            chunker=ChunkerConfig(chunk_size=1000, chunk_overlap=200),
            embedding=EmbeddingConfig(),
            vectorstore=VectorStoreConfig(persist_dir="faiss_store"),
            llm=LLMConfig(),
            search=SearchConfig(search_type="hybrid", top_k=5, rrf_k=60),
        )

        # Initialize components
        logger.info("Initializing components...")
        data_loader = DataLoader(data_dir=config.data_loader.data_dir)
        chunker = DocumentChunker(
            chunk_size=config.chunker.chunk_size,
            chunk_overlap=config.chunker.chunk_overlap
        )
        embedding_manager = EmbeddingManager(model_name=config.embedding.model_name)
        vector_store = FaissVectorStore(
            persist_dir=config.vectorstore.persist_dir,
            embedding_manager=embedding_manager,
            chunker=chunker
        )

        # Load existing index or notify
        try:
            vector_store.load()
            logger.info("✓ Loaded existing FAISS index")
        except Exception as e:
            logger.warning(f"No existing index found: {e}")
            logger.warning("Use /index/build endpoint to build the index")

        # Initialize RAG search with hybrid search
        rag_search = RAGSearch(
            embedding_manager=embedding_manager,
            chunker=chunker,
            vectorstore=vector_store,
            search_type=config.search.search_type,
            rrf_k=config.search.rrf_k,
        )

        # Initialize conversation manager for multi-turn dialogue
        conversation_manager = ConversationManager(
            max_history=5,
            session_ttl_minutes=30,
            enable_context_rewriting=False,  # Can be enabled if query_rewriter is available
            query_rewriter=None  # Add query_rewriter if available
        )
        logger.info("✓ Conversation manager initialized")

        # Build BM25 index if using hybrid or BM25 search
        if config.search.search_type in ["hybrid", "bm25"]:
            try:
                logger.info("Building BM25 index for keyword search...")
                # Load documents for BM25 indexing
                documents = data_loader.load_documents()
                rag_search.build_bm25_index(documents)
                logger.info(f"✓ BM25 index built with {len(documents)} documents")
            except Exception as e:
                logger.warning(f"Could not build BM25 index: {e}")
                logger.warning("BM25 search may not be available until index is built")

        logger.info("✓ RAG API started successfully")

    except Exception as e:
        logger.error(f"Failed to start API: {e}")
        raise

    yield

    # Shutdown
    logger.info("Shutting down RAG API...")


# Create FastAPI app with lifespan
app = FastAPI(
    title="RAG System API",
    description="Production-ready Retrieval-Augmented Generation API",
    version="0.2.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

# CORS middleware (allow requests from web browsers)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify actual origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Pydantic models for request/response
class QueryRequest(BaseModel):
    """Request model for query endpoint."""
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "query": "What is the attention mechanism?",
                "top_k": 5,
                "search_type": "hybrid"
            }
        }
    )

    query: str = Field(..., description="The question to ask", min_length=1, max_length=1000)
    top_k: int = Field(5, description="Number of documents to retrieve", ge=1, le=20)
    search_type: Optional[str] = Field(
        None,
        description="Search method: 'semantic', 'bm25', or 'hybrid'. If not specified, uses default from config.",
        pattern="^(semantic|bm25|hybrid)$"
    )


class QueryResponse(BaseModel):
    """Response model for query endpoint."""
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "query": "What is the attention mechanism?",
                "answer": "The attention mechanism is a neural network technique...",
                "sources_count": 5,
                "search_type": "hybrid"
            }
        }
    )

    query: str = Field(..., description="The original query")
    answer: str = Field(..., description="The generated answer")
    sources_count: int = Field(..., description="Number of sources used")
    search_type: str = Field(..., description="Search method used")


class HealthResponse(BaseModel):
    """Response model for health check."""
    healthy: bool
    components: dict
    message: str
    details: dict


class ErrorResponse(BaseModel):
    """Response model for errors."""
    error: str
    detail: Optional[str] = None


class IndexStatsResponse(BaseModel):
    """Response model for index statistics."""
    total_vectors: int
    total_documents: int
    persist_dir: str
    embedding_dimension: int
    model_name: str


# New models for conversation and sources
class SessionCreateRequest(BaseModel):
    """Request to create a new conversation session."""
    metadata: Optional[Dict[str, Any]] = Field(default_factory=dict, description="Optional metadata for the session")


class SessionCreateResponse(BaseModel):
    """Response after creating a session."""
    session_id: str = Field(..., description="Unique session identifier")
    message: str = Field(..., description="Success message")


class ConversationQueryRequest(BaseModel):
    """Request model for conversation query with session."""
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "session_id": "123e4567-e89b-12d3-a456-426614174000",
                "query": "What is attention mechanism?",
                "top_k": 5,
                "search_type": "hybrid"
            }
        }
    )

    session_id: str = Field(..., description="Session ID for conversation context")
    query: str = Field(..., description="The question to ask", min_length=1, max_length=1000)
    top_k: int = Field(5, description="Number of documents to retrieve", ge=1, le=20)
    search_type: Optional[str] = Field(
        None,
        description="Search method: 'semantic', 'bm25', or 'hybrid'",
        pattern="^(semantic|bm25|hybrid)$"
    )


class SourceModel(BaseModel):
    """Source document with attribution."""
    text: str = Field(..., description="Document text")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Document metadata")
    relevance_score: Optional[float] = Field(None, description="Relevance score (0-1)")
    rank: Optional[int] = Field(None, description="Rank in results")


class QueryWithSourcesResponse(BaseModel):
    """Response model for query with source attribution."""
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "query": "What is attention mechanism?",
                "answer": "The attention mechanism is...",
                "sources": [
                    {
                        "text": "Attention is a mechanism that...",
                        "metadata": {"source": "paper.pdf", "page": 1},
                        "relevance_score": 0.95,
                        "rank": 1
                    }
                ],
                "rewritten_query": "Explain the attention mechanism in neural networks...",
                "search_type": "hybrid",
                "total_sources": 5
            }
        }
    )

    query: str = Field(..., description="Original query")
    answer: str = Field(..., description="Generated answer")
    sources: List[SourceModel] = Field(..., description="Source documents with attribution")
    rewritten_query: Optional[str] = Field(None, description="Rewritten query if query rewriting was used")
    search_type: str = Field(..., description="Search method used")
    total_sources: int = Field(..., description="Number of sources")


class SessionSummaryResponse(BaseModel):
    """Response model for session summary."""
    session_id: str
    total_turns: int
    created_at: str
    last_accessed: str
    recent_queries: List[str]
    metadata: Dict[str, Any]


@app.get("/", tags=["Root"])
async def root():
    """Root endpoint with API information."""
    return {
        "message": "RAG System API",
        "version": "0.2.0",
        "docs": "/docs",
        "health": "/health"
    }


@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check():
    """
    Check the health of all system components.

    Returns detailed health information including:
    - Vector store status
    - Embedding model status
    - LLM status
    - Data loader status
    """
    try:
        checker = HealthChecker(
            vector_store=vector_store,
            embedding_manager=embedding_manager,
            llm=rag_search.llm if rag_search else None,
            data_loader=data_loader
        )
        status = checker.check_health()

        return HealthResponse(
            healthy=status.healthy,
            components=status.components,
            message=status.message,
            details=status.details
        )
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/query", response_model=QueryResponse, tags=["Query"])
async def query(request: QueryRequest):
    """
    Query the RAG system with configurable search type.

    Retrieves relevant documents and generates an answer using the LLM.

    - **query**: The question to ask (1-1000 characters)
    - **top_k**: Number of documents to retrieve (1-20)
    - **search_type**: Search method - 'semantic' (vector only), 'bm25' (keyword only),
                      or 'hybrid' (both with RRF fusion). Defaults to config setting.

    Returns the generated answer and metadata.
    """
    if not rag_search:
        raise HTTPException(
            status_code=503,
            detail="RAG system not initialized. Please wait or rebuild index."
        )

    if not vector_store or not vector_store.index:
        raise HTTPException(
            status_code=503,
            detail="Vector store not loaded. Use /index/build to build the index."
        )

    # Determine search type (use request param or fall back to config default)
    search_type = request.search_type or config.search.search_type

    # Validate BM25 availability for bm25/hybrid search
    if search_type in ["bm25", "hybrid"] and not rag_search.bm25_indexed:
        raise HTTPException(
            status_code=503,
            detail=f"BM25 search requested but index not built. Use 'semantic' search or rebuild index."
        )

    try:
        logger.info(
            f"Processing query with {search_type} search: {request.query[:100]}..."
        )

        # Perform search and summarization
        answer = rag_search.search_and_summarize(
            query=request.query,
            top_k=request.top_k,
            search_type=search_type
        )

        return QueryResponse(
            query=request.query,
            answer=answer,
            sources_count=request.top_k,
            search_type=search_type
        )

    except ValidationError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except QueryError as e:
        raise HTTPException(status_code=500, detail=str(e))
    except Exception as e:
        logger.error(f"Query failed: {e}")
        raise HTTPException(status_code=500, detail=f"Query failed: {str(e)}")


@app.post("/query/with-sources", response_model=QueryWithSourcesResponse, tags=["Query"])
async def query_with_sources(request: QueryRequest):
    """
    Query the RAG system with full source attribution.

    Returns the answer along with detailed source information including:
    - Source document text
    - Metadata (filename, page, etc.)
    - Relevance scores
    - Document ranking

    This is useful when you need to verify the answer against original sources.
    """
    if not rag_search:
        raise HTTPException(status_code=503, detail="RAG system not initialized")

    if not vector_store or not vector_store.index:
        raise HTTPException(status_code=503, detail="Vector store not loaded")

    search_type = request.search_type or config.search.search_type

    if search_type in ["bm25", "hybrid"] and not rag_search.bm25_indexed:
        raise HTTPException(
            status_code=503,
            detail="BM25 search requested but index not built"
        )

    try:
        logger.info(f"Processing query with sources: {request.query[:100]}...")

        # Use new method that returns sources
        response = rag_search.search_and_summarize_with_sources(
            query=request.query,
            top_k=request.top_k,
            search_type=search_type
        )

        # Convert to API response model
        sources = [
            SourceModel(
                text=source.text,
                metadata=source.metadata,
                relevance_score=source.relevance_score,
                rank=source.rank
            )
            for source in response.sources
        ]

        return QueryWithSourcesResponse(
            query=response.query,
            answer=response.answer,
            sources=sources,
            rewritten_query=response.rewritten_query,
            search_type=response.search_type,
            total_sources=response.total_sources
        )

    except ValidationError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except QueryError as e:
        raise HTTPException(status_code=500, detail=str(e))
    except Exception as e:
        logger.error(f"Query with sources failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/query/stream", tags=["Query"])
async def stream_query(request: QueryRequest):
    """
    Stream the RAG query process with real-time updates.

    Returns a Server-Sent Events (SSE) stream with:
    - Query rewriting progress
    - Document retrieval progress
    - Reranking progress
    - Token-by-token answer generation
    - Final response with sources

    Use this for better UX when showing progress to users.

    Example client-side JavaScript:
    ```javascript
    const eventSource = new EventSource('/query/stream');
    eventSource.onmessage = (event) => {
        const data = JSON.parse(event.data);
        if (data.stage === 'streaming_token') {
            appendToken(data.token);
        }
    };
    ```
    """
    if not rag_search:
        raise HTTPException(status_code=503, detail="RAG system not initialized")

    if not vector_store or not vector_store.index:
        raise HTTPException(status_code=503, detail="Vector store not loaded")

    search_type = request.search_type or config.search.search_type

    if search_type in ["bm25", "hybrid"] and not rag_search.bm25_indexed:
        raise HTTPException(status_code=503, detail="BM25 search not available")

    async def generate():
        """Generate SSE stream"""
        try:
            for update in rag_search.stream_search_and_summarize(
                query=request.query,
                top_k=request.top_k,
                search_type=search_type
            ):
                # Send as Server-Sent Event
                yield f"data: {json.dumps(update)}\n\n"

        except ValidationError as e:
            error_data = {"stage": "error", "error": "validation", "detail": str(e)}
            yield f"data: {json.dumps(error_data)}\n\n"
        except QueryError as e:
            error_data = {"stage": "error", "error": "query", "detail": str(e)}
            yield f"data: {json.dumps(error_data)}\n\n"
        except Exception as e:
            logger.error(f"Streaming failed: {e}")
            error_data = {"stage": "error", "error": "server", "detail": str(e)}
            yield f"data: {json.dumps(error_data)}\n\n"

    return StreamingResponse(generate(), media_type="text/event-stream")


@app.post("/sessions/create", response_model=SessionCreateResponse, tags=["Conversation"])
async def create_session(request: SessionCreateRequest = None):
    """
    Create a new conversation session.

    Sessions enable multi-turn conversations by maintaining context.
    Each session has:
    - Unique session ID
    - Conversation history (last N turns)
    - Automatic expiry (30 minutes of inactivity)
    - Optional metadata

    Use the returned session_id in /conversation/query to maintain context.
    """
    if not conversation_manager:
        raise HTTPException(status_code=503, detail="Conversation manager not initialized")

    try:
        metadata = request.metadata if request else {}
        session_id = conversation_manager.create_session(metadata=metadata)

        return SessionCreateResponse(
            session_id=session_id,
            message="Session created successfully"
        )

    except Exception as e:
        logger.error(f"Failed to create session: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/sessions/{session_id}", response_model=SessionSummaryResponse, tags=["Conversation"])
async def get_session(session_id: str):
    """
    Get information about a conversation session.

    Returns:
    - Total conversation turns
    - Creation and last access time
    - Recent queries
    - Session metadata
    """
    if not conversation_manager:
        raise HTTPException(status_code=503, detail="Conversation manager not initialized")

    try:
        summary = conversation_manager.get_session_summary(session_id)

        if not summary:
            raise HTTPException(status_code=404, detail="Session not found or expired")

        return SessionSummaryResponse(**summary)

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to get session: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/sessions/{session_id}", tags=["Conversation"])
async def delete_session(session_id: str):
    """Delete a conversation session."""
    if not conversation_manager:
        raise HTTPException(status_code=503, detail="Conversation manager not initialized")

    try:
        deleted = conversation_manager.delete_session(session_id)

        if not deleted:
            raise HTTPException(status_code=404, detail="Session not found")

        return {"message": "Session deleted successfully", "session_id": session_id}

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to delete session: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/conversation/query", response_model=QueryWithSourcesResponse, tags=["Conversation"])
async def conversation_query(request: ConversationQueryRequest):
    """
    Query with conversation context (multi-turn dialogue).

    This endpoint:
    1. Retrieves conversation history from session
    2. Optionally rewrites query using conversation context
    3. Performs RAG search
    4. Stores query and response in session history
    5. Returns answer with sources

    Perfect for chatbot-style interactions where context matters.

    Example conversation:
    - Turn 1: "What is attention mechanism?" → Answer about attention
    - Turn 2: "How is it used in transformers?" → Uses context from Turn 1
    """
    if not conversation_manager:
        raise HTTPException(status_code=503, detail="Conversation manager not initialized")

    if not rag_search:
        raise HTTPException(status_code=503, detail="RAG system not initialized")

    if not vector_store or not vector_store.index:
        raise HTTPException(status_code=503, detail="Vector store not loaded")

    search_type = request.search_type or config.search.search_type

    if search_type in ["bm25", "hybrid"] and not rag_search.bm25_indexed:
        raise HTTPException(status_code=503, detail="BM25 search not available")

    try:
        # Get context-aware query if available
        context_query, was_rewritten = conversation_manager.get_context_aware_query(
            session_id=request.session_id,
            current_query=request.query
        )

        if was_rewritten:
            logger.info(f"Context-aware rewrite: '{request.query}' → '{context_query}'")

        # Perform search with context-aware query
        response = rag_search.search_and_summarize_with_sources(
            query=context_query,
            top_k=request.top_k,
            search_type=search_type
        )

        # Store conversation turn
        conversation_manager.add_turn(
            session_id=request.session_id,
            user_query=request.query,  # Store original query
            assistant_response=response.answer,
            metadata={
                "search_type": search_type,
                "context_rewritten": was_rewritten,
                "sources_count": response.total_sources
            }
        )

        # Convert to API response
        sources = [
            SourceModel(
                text=source.text,
                metadata=source.metadata,
                relevance_score=source.relevance_score,
                rank=source.rank
            )
            for source in response.sources
        ]

        return QueryWithSourcesResponse(
            query=request.query,  # Return original query
            answer=response.answer,
            sources=sources,
            rewritten_query=context_query if was_rewritten else response.rewritten_query,
            search_type=response.search_type,
            total_sources=response.total_sources
        )

    except ValidationError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except QueryError as e:
        raise HTTPException(status_code=500, detail=str(e))
    except Exception as e:
        logger.error(f"Conversation query failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/index/stats", response_model=IndexStatsResponse, tags=["Index"])
async def index_stats():
    """
    Get statistics about the vector store index.

    Returns information about:
    - Total number of vectors
    - Total number of documents
    - Storage location
    - Embedding dimension
    - Model name
    """
    if not vector_store or not vector_store.index:
        raise HTTPException(
            status_code=404,
            detail="Index not found. Use /index/build to build the index."
        )

    try:
        return IndexStatsResponse(
            total_vectors=vector_store.index.ntotal,
            total_documents=len(vector_store.metadata),
            persist_dir=vector_store.persist_dir,
            embedding_dimension=embedding_manager.get_sentence_embedding_dimension(),
            model_name=embedding_manager.model_name
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/index/build", tags=["Index"])
async def build_index():
    """
    Build the vector store index from documents in the data directory.

    This endpoint:
    1. Loads all documents from the data directory
    2. Chunks them into smaller pieces
    3. Creates embeddings
    4. Builds the FAISS index
    5. Saves to disk

    **Note**: This can take several minutes for large datasets.
    """
    if not data_loader:
        raise HTTPException(status_code=503, detail="Data loader not initialized")

    try:
        logger.info("Building index from documents...")

        # Load documents
        documents = data_loader.load_documents()

        if not documents:
            raise HTTPException(
                status_code=400,
                detail="No documents found in data directory"
            )

        logger.info(f"Loaded {len(documents)} documents")

        # Build index
        vector_store.build_from_documents(documents)

        logger.info("✓ Index built successfully")

        return {
            "message": "Index built successfully",
            "total_documents": len(documents),
            "total_vectors": vector_store.index.ntotal if vector_store.index else 0
        }

    except RAGException as e:
        raise HTTPException(status_code=500, detail=str(e))
    except Exception as e:
        logger.error(f"Failed to build index: {e}")
        raise HTTPException(status_code=500, detail=f"Build failed: {str(e)}")


@app.post("/index/upload", tags=["Index"])
async def upload_document(file: UploadFile = File(...)):
    """
    Upload a single document and add it to the index.

    Supported formats: PDF, TXT, DOCX, CSV, XLSX, JSON

    The document will be processed and added to the existing index.
    """
    if not vector_store or not vector_store.index:
        raise HTTPException(
            status_code=503,
            detail="Index not initialized. Build index first."
        )

    # Check file extension
    file_ext = Path(file.filename).suffix.lower().lstrip('.')
    if file_ext not in data_loader.loaders.keys():
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type: {file_ext}. "
                   f"Supported: {', '.join(data_loader.loaders.keys())}"
        )

    try:
        # Save uploaded file temporarily
        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=f".{file_ext}"
        ) as tmp_file:
            shutil.copyfileobj(file.file, tmp_file)
            tmp_path = tmp_file.name

        # Load the document
        loader_class = data_loader.loaders[file_ext]
        loader = loader_class(tmp_path)
        documents = loader.load()

        # Process and add to index
        chunks = vector_store.chunker.chunk_documents(documents)
        texts = [chunk.page_content for chunk in chunks]
        embeddings = embedding_manager.create_embeddings(texts)
        metadatas = [{"text": chunk.page_content, "source": file.filename} for chunk in chunks]

        vector_store.add_embeddings(embeddings.astype("float32"), metadatas)
        vector_store.save()

        # Cleanup
        Path(tmp_path).unlink()

        logger.info(f"✓ Added document: {file.filename}")

        return {
            "message": "Document added successfully",
            "filename": file.filename,
            "chunks_added": len(chunks),
            "total_vectors": vector_store.index.ntotal
        }

    except Exception as e:
        logger.error(f"Failed to upload document: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/index/clear", tags=["Index"])
async def clear_index():
    """
    Clear the vector store index.

    **Warning**: This will delete all indexed documents.
    You will need to rebuild the index from scratch.
    """
    if not vector_store:
        raise HTTPException(status_code=503, detail="Vector store not initialized")

    try:
        # Clear index and metadata
        vector_store.index = None
        vector_store.metadata = []

        logger.info("✓ Index cleared")

        return {"message": "Index cleared successfully"}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
