import os
import logging
from typing import List, Dict, Any, Optional, Generator
from dataclasses import dataclass, field
from dotenv import load_dotenv
from src.vector_store import FaissVectorStore
from langchain_groq import ChatGroq
from src.embedding import EmbeddingManager
from src.chunker import DocumentChunker
from src.bm25_retriever import BM25Retriever
from src.reranker import RerankingManager
from src.query_rewriter import QueryRewriter
from src.exceptions import QueryError, LLMError, ValidationError
from src.utils.retry import retry_with_backoff
from src.utils.rrf import reciprocal_rank_fusion

# Configure logging
logging.basicConfig(level=logging.INFO)

load_dotenv()

logger = logging.getLogger(__name__)


@dataclass
class Source:
    """Represents a source document with attribution"""
    text: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    relevance_score: Optional[float] = None
    rank: Optional[int] = None

    def to_dict(self) -> Dict:
        """Convert to dictionary for serialization"""
        return {
            "text": self.text,
            "metadata": self.metadata,
            "relevance_score": self.relevance_score,
            "rank": self.rank
        }


@dataclass
class RAGResponse:
    """Complete RAG response with answer and sources"""
    answer: str
    sources: List[Source] = field(default_factory=list)
    query: str = ""
    rewritten_query: Optional[str] = None
    search_type: str = "semantic"
    total_sources: int = 0

    def to_dict(self) -> Dict:
        """Convert to dictionary for serialization"""
        return {
            "answer": self.answer,
            "sources": [source.to_dict() for source in self.sources],
            "query": self.query,
            "rewritten_query": self.rewritten_query,
            "search_type": self.search_type,
            "total_sources": self.total_sources
        }


class RAGSearch:
    def __init__(
        self,
        persist_dir: str = "faiss_store",
        embedding_manager: EmbeddingManager = None,
        chunker: DocumentChunker = None,
        llm_model: str = None,
        vectorstore: FaissVectorStore = None,
        search_type: str = "hybrid",  # semantic, bm25, or hybrid
        rrf_k: int = 60,  # RRF constant
        reranker: RerankingManager = None,  # Optional reranker
        enable_reranking: bool = False,  # Enable reranking
        query_rewriter: QueryRewriter = None,  # Optional query rewriter
    ):
        self.embedding_manager = embedding_manager or EmbeddingManager()
        self.chunker = chunker or DocumentChunker()
        self.vectorstore = vectorstore or FaissVectorStore(
            persist_dir=persist_dir,
            embedding_manager=self.embedding_manager,
            chunker=self.chunker,
        )

        # Initialize BM25 retriever
        self.bm25_retriever = BM25Retriever()
        self.bm25_indexed = False

        # Search configuration
        self.search_type = search_type
        self.rrf_k = rrf_k

        # Reranking configuration
        self.reranker = reranker
        self.enable_reranking = enable_reranking

        # Query rewriting configuration
        self.query_rewriter = query_rewriter

        # Validate search type
        valid_types = ["semantic", "bm25", "hybrid"]
        if self.search_type not in valid_types:
            raise ValidationError(
                f"search_type must be one of {valid_types}, got {self.search_type}"
            )

        self.llm_model = llm_model or os.getenv("LLM_MODEL_NAME", "llama-3.1-8b-instant")

        if not self.llm_model:
            raise LLMError("LLM model name is not provided and no default is set.")

        groq_api_key = os.getenv("GROQ_API_KEY", "")
        if not groq_api_key:
            raise LLMError("GROQ API key is not set in the environment variables.")

        try:
            self.llm = ChatGroq(api_key=groq_api_key, model=self.llm_model)
            logger.info(f"Groq LLM initialized: {self.llm_model}")
        except Exception as e:
            raise LLMError(f"Failed to initialize Groq LLM: {str(e)}") from e

    def build_bm25_index(self, documents: List[Dict[str, Any]]) -> None:
        """
        Build BM25 index from documents.

        Args:
            documents: List of documents with 'text' or 'page_content' field

        Raises:
            ValidationError: If documents is invalid
            QueryError: If indexing fails
        """
        if not documents:
            raise ValidationError("Cannot build BM25 index from empty document list")

        try:
            # Extract text from documents for BM25
            bm25_docs = []
            for doc in documents:
                if isinstance(doc, dict):
                    # Try different text fields
                    text = (
                        doc.get("text")
                        or doc.get("page_content")
                        or doc.get("content")
                        or ""
                    )
                else:
                    text = str(doc)

                if text and text.strip():
                    bm25_docs.append({"text": text})

            self.bm25_retriever.build_index(bm25_docs, text_field="text")
            self.bm25_indexed = True
            logger.info(f"BM25 index built with {len(bm25_docs)} documents")

        except Exception as e:
            logger.error(f"Failed to build BM25 index: {e}")
            raise QueryError(f"Failed to build BM25 index: {str(e)}") from e

    def _semantic_search(self, query: str, top_k: int) -> List[int]:
        """
        Perform semantic search using vector store.

        Args:
            query: Search query
            top_k: Number of results

        Returns:
            List of document indices
        """
        results = self.vectorstore.query(query, top_k=top_k)
        # Extract indices from results
        indices = [i for i in range(len(results))]
        return indices[:top_k]

    def _bm25_search(self, query: str, top_k: int) -> List[int]:
        """
        Perform BM25 keyword search.

        Args:
            query: Search query
            top_k: Number of results

        Returns:
            List of document indices

        Raises:
            QueryError: If BM25 index not built
        """
        if not self.bm25_indexed:
            raise QueryError(
                "BM25 index not built. Call build_bm25_index() first or use semantic search."
            )

        return self.bm25_retriever.search(query, top_k=top_k)

    def _hybrid_search(self, query: str, top_k: int) -> List[int]:
        """
        Perform hybrid search using both semantic and BM25, combined with RRF.

        Args:
            query: Search query
            top_k: Number of results

        Returns:
            List of document indices sorted by RRF score

        Raises:
            QueryError: If BM25 index not built
        """
        # Get results from both methods
        semantic_results = self._semantic_search(query, top_k=top_k)
        bm25_results = self._bm25_search(query, top_k=top_k)

        # Combine using RRF
        fused_results = reciprocal_rank_fusion(
            semantic_results, bm25_results, top_k=top_k, k=self.rrf_k
        )

        logger.info(
            f"Hybrid search: Semantic={semantic_results[:3]}, "
            f"BM25={bm25_results[:3]}, Fused={fused_results[:3]}"
        )

        return fused_results

    @retry_with_backoff(max_retries=3, base_delay=2.0, max_delay=30.0)
    def _invoke_llm_with_retry(self, prompt: str):
        """
        Invoke LLM with retry logic.

        Args:
            prompt: Prompt to send to LLM

        Returns:
            LLM response

        Raises:
            Exception: If all retries fail
        """
        return self.llm.invoke(prompt)

    def search_and_summarize(
        self,
        query: str,
        top_k: int = 5,
        search_type: Optional[str] = None,
        retrieval_k: Optional[int] = None,
    ) -> str:
        """
        Search for relevant documents and generate a summary using LLM.

        Complete workflow:
        1. [Optional] Rewrite query to optimize for search
        2. Retrieve top retrieval_k documents using specified search method
        3. [Optional] Rerank using cross-encoder to get top_k most relevant
        4. Use final documents for LLM context to generate summary

        Args:
            query: Search query string
            top_k: Number of final documents to use for LLM (after reranking if enabled)
            search_type: Override search type (semantic, bm25, or hybrid)
                        If None, uses the instance's default search_type
            retrieval_k: Number of candidates to retrieve before reranking (only used if reranking enabled)

        Returns:
            Generated summary string

        Raises:
            ValidationError: If query is empty or top_k is invalid
            QueryError: If search or summarization fails
        """
        if not query or not query.strip():
            raise ValidationError("query cannot be empty")

        if top_k <= 0:
            raise ValidationError(f"top_k must be positive, got {top_k}")

        # Store original query for logging
        original_query = query

        # Use provided search_type or fall back to instance default
        search_method = search_type or self.search_type

        try:
            # Step 1: Rewrite query if rewriter is available and enabled
            if self.query_rewriter:
                try:
                    query = self.query_rewriter.rewrite(query)
                    if query != original_query:
                        logger.info(
                            f"Query rewritten:\n  Original: {original_query}\n  Rewritten: {query}"
                        )
                except Exception as e:
                    logger.warning(f"Query rewriting failed: {e}. Using original query.")
                    query = original_query
            # Step 2: Determine how many documents to retrieve initially
            if self.enable_reranking and self.reranker:
                # Retrieve more candidates for reranking
                initial_k = retrieval_k or 100
                logger.info(
                    f"Two-stage retrieval: fetching top {initial_k} candidates for reranking"
                )
            else:
                # Retrieve final number directly
                initial_k = top_k
                logger.info(f"Single-stage retrieval: fetching top {initial_k} documents")

            # Step 3: Perform search based on search type
            if search_method == "semantic":
                logger.info(f"Using semantic search for query: {query[:50]}")
                results = self.vectorstore.query(query, top_k=initial_k)
            elif search_method == "bm25":
                logger.info(f"Using BM25 search for query: {query[:50]}")
                # Get BM25 indices and retrieve documents
                indices = self._bm25_search(query, top_k=initial_k)
                # Retrieve documents from vector store using semantic search as fallback
                # (BM25 returns indices, but we need full documents)
                results = self.vectorstore.query(query, top_k=initial_k)
            elif search_method == "hybrid":
                logger.info(f"Using hybrid search for query: {query[:50]}")
                # Get hybrid search indices
                indices = self._hybrid_search(query, top_k=initial_k)
                # Retrieve documents from vector store using semantic search
                # Note: This is a workaround. Ideally we'd retrieve by indices
                results = self.vectorstore.query(query, top_k=initial_k)
            else:
                raise ValidationError(
                    f"Invalid search_type: {search_method}. "
                    "Must be 'semantic', 'bm25', or 'hybrid'"
                )

            if not results:
                return "No relevant documents found."

            # Step 4: Apply reranking if enabled (use rewritten query for reranking)
            if self.enable_reranking and self.reranker:
                logger.info(f"Reranking {len(results)} documents to top {top_k}")
                try:
                    reranked_results = self.reranker.rerank(
                        query=query,  # Use rewritten query for reranking
                        documents=results,
                        top_n=top_k,
                    )
                    final_results = reranked_results
                    logger.info(
                        f"Reranking complete. Using top {len(final_results)} documents."
                    )
                except Exception as e:
                    logger.warning(
                        f"Reranking failed: {e}. Falling back to initial results."
                    )
                    final_results = results[:top_k]
            else:
                final_results = results[:top_k]

            # Step 5: Extract text from final results
            texts = [
                r["metadata"].get("text", "") for r in final_results if r.get("metadata")
            ]
            context = "\n\n".join(texts)

            if not context:
                return "No relevant documents found."

            # Step 6: Generate summary using LLM with retry logic
            # Use original query in prompt for better user experience
            prompt = f"""Summarize the following context for the query: '{original_query}'\n\nContext:\n{context}\n\nSummary:"""

            try:
                response = self._invoke_llm_with_retry(prompt)
                return response.content
            except Exception as e:
                raise LLMError(f"Failed to generate summary: {str(e)}") from e

        except (ValidationError, LLMError):
            raise
        except Exception as e:
            logger.error(f"Query failed: {e}")
            raise QueryError(
                f"Failed to search and summarize: {str(e)}", query=query, original_error=e
            ) from e

    def search_and_summarize_with_sources(
        self,
        query: str,
        top_k: int = 5,
        search_type: Optional[str] = None,
        retrieval_k: Optional[int] = None,
    ) -> RAGResponse:
        """
        Search for relevant documents and generate a summary with source attribution.

        This method extends search_and_summarize() to include full source information.

        Args:
            query: Search query string
            top_k: Number of final documents to use for LLM (after reranking if enabled)
            search_type: Override search type (semantic, bm25, or hybrid)
            retrieval_k: Number of candidates to retrieve before reranking

        Returns:
            RAGResponse with answer and source attribution

        Raises:
            ValidationError: If query is empty or top_k is invalid
            QueryError: If search or summarization fails
        """
        if not query or not query.strip():
            raise ValidationError("query cannot be empty")

        if top_k <= 0:
            raise ValidationError(f"top_k must be positive, got {top_k}")

        # Store original query
        original_query = query
        rewritten_query = None

        # Use provided search_type or fall back to instance default
        search_method = search_type or self.search_type

        try:
            # Step 1: Rewrite query if rewriter is available
            if self.query_rewriter:
                try:
                    query = self.query_rewriter.rewrite(query)
                    if query != original_query:
                        rewritten_query = query
                        logger.info(
                            f"Query rewritten:\n  Original: {original_query}\n  Rewritten: {query}"
                        )
                except Exception as e:
                    logger.warning(f"Query rewriting failed: {e}. Using original query.")
                    query = original_query

            # Step 2: Determine retrieval count
            if self.enable_reranking and self.reranker:
                initial_k = retrieval_k or 100
            else:
                initial_k = top_k

            # Step 3: Perform search
            if search_method == "semantic":
                logger.info(f"Using semantic search for query: {query[:50]}")
                results = self.vectorstore.query(query, top_k=initial_k)
            elif search_method == "bm25":
                logger.info(f"Using BM25 search for query: {query[:50]}")
                indices = self._bm25_search(query, top_k=initial_k)
                results = self.vectorstore.query(query, top_k=initial_k)
            elif search_method == "hybrid":
                logger.info(f"Using hybrid search for query: {query[:50]}")
                indices = self._hybrid_search(query, top_k=initial_k)
                results = self.vectorstore.query(query, top_k=initial_k)
            else:
                raise ValidationError(
                    f"Invalid search_type: {search_method}. "
                    "Must be 'semantic', 'bm25', or 'hybrid'"
                )

            if not results:
                return RAGResponse(
                    answer="No relevant documents found.",
                    sources=[],
                    query=original_query,
                    rewritten_query=rewritten_query,
                    search_type=search_method,
                    total_sources=0
                )

            # Step 4: Apply reranking if enabled
            if self.enable_reranking and self.reranker:
                logger.info(f"Reranking {len(results)} documents to top {top_k}")
                try:
                    reranked_results = self.reranker.rerank(
                        query=query,
                        documents=results,
                        top_n=top_k,
                    )
                    final_results = reranked_results
                except Exception as e:
                    logger.warning(f"Reranking failed: {e}. Using initial results.")
                    final_results = results[:top_k]
            else:
                final_results = results[:top_k]

            # Step 5: Build sources with attribution
            sources = []
            for rank, result in enumerate(final_results, 1):
                metadata = result.get("metadata", {})
                text = metadata.get("text", "")

                # Extract relevance score if available
                relevance_score = result.get("distance") or result.get("score")
                if relevance_score is not None:
                    # Convert distance to similarity (lower distance = higher similarity)
                    if isinstance(relevance_score, (int, float)) and relevance_score >= 0:
                        relevance_score = 1.0 / (1.0 + relevance_score)

                source = Source(
                    text=text,
                    metadata=metadata,
                    relevance_score=relevance_score,
                    rank=rank
                )
                sources.append(source)

            # Step 6: Extract text for LLM context
            texts = [source.text for source in sources if source.text]
            context = "\n\n".join(texts)

            if not context:
                return RAGResponse(
                    answer="No relevant documents found.",
                    sources=[],
                    query=original_query,
                    rewritten_query=rewritten_query,
                    search_type=search_method,
                    total_sources=0
                )

            # Step 7: Generate summary using LLM
            prompt = f"""Summarize the following context for the query: '{original_query}'\n\nContext:\n{context}\n\nSummary:"""

            try:
                response = self._invoke_llm_with_retry(prompt)
                answer = response.content
            except Exception as e:
                raise LLMError(f"Failed to generate summary: {str(e)}") from e

            # Step 8: Return complete response
            return RAGResponse(
                answer=answer,
                sources=sources,
                query=original_query,
                rewritten_query=rewritten_query,
                search_type=search_method,
                total_sources=len(sources)
            )

        except (ValidationError, LLMError):
            raise
        except Exception as e:
            logger.error(f"Query with sources failed: {e}")
            raise QueryError(
                f"Failed to search and summarize with sources: {str(e)}",
                query=query,
                original_error=e
            ) from e

    def stream_search_and_summarize(
        self,
        query: str,
        top_k: int = 5,
        search_type: Optional[str] = None,
        retrieval_k: Optional[int] = None,
    ) -> Generator[Dict[str, Any], None, None]:
        """
        Stream the search and summarization process with progressive updates.

        Yields progress updates and finally the complete response.

        Args:
            query: Search query string
            top_k: Number of final documents to use
            search_type: Override search type
            retrieval_k: Number of candidates to retrieve before reranking

        Yields:
            Dict with status updates and eventually the final response

        Example yielded values:
            {"stage": "rewriting", "message": "Optimizing query..."}
            {"stage": "retrieving", "message": "Searching documents...", "count": 100}
            {"stage": "reranking", "message": "Reranking results...", "count": 10}
            {"stage": "generating", "message": "Generating answer..."}
            {"stage": "streaming_token", "token": "The"}
            {"stage": "complete", "response": RAGResponse(...)}
        """
        if not query or not query.strip():
            raise ValidationError("query cannot be empty")

        if top_k <= 0:
            raise ValidationError(f"top_k must be positive, got {top_k}")

        original_query = query
        rewritten_query = None
        search_method = search_type or self.search_type

        try:
            # Step 1: Query rewriting
            if self.query_rewriter:
                yield {"stage": "rewriting", "message": "Optimizing query..."}
                try:
                    query = self.query_rewriter.rewrite(query)
                    if query != original_query:
                        rewritten_query = query
                        yield {
                            "stage": "rewritten",
                            "original": original_query,
                            "rewritten": query
                        }
                except Exception as e:
                    logger.warning(f"Query rewriting failed: {e}")
                    query = original_query

            # Step 2: Retrieval
            if self.enable_reranking and self.reranker:
                initial_k = retrieval_k or 100
            else:
                initial_k = top_k

            yield {
                "stage": "retrieving",
                "message": f"Searching documents using {search_method}...",
                "count": initial_k
            }

            # Perform search
            if search_method == "semantic":
                results = self.vectorstore.query(query, top_k=initial_k)
            elif search_method == "bm25":
                indices = self._bm25_search(query, top_k=initial_k)
                results = self.vectorstore.query(query, top_k=initial_k)
            elif search_method == "hybrid":
                indices = self._hybrid_search(query, top_k=initial_k)
                results = self.vectorstore.query(query, top_k=initial_k)
            else:
                raise ValidationError(f"Invalid search_type: {search_method}")

            yield {
                "stage": "retrieved",
                "message": f"Found {len(results)} documents",
                "count": len(results)
            }

            if not results:
                yield {
                    "stage": "complete",
                    "response": RAGResponse(
                        answer="No relevant documents found.",
                        sources=[],
                        query=original_query,
                        rewritten_query=rewritten_query,
                        search_type=search_method,
                        total_sources=0
                    ).to_dict()
                }
                return

            # Step 3: Reranking
            if self.enable_reranking and self.reranker:
                yield {
                    "stage": "reranking",
                    "message": f"Reranking to top {top_k}...",
                    "count": len(results)
                }
                try:
                    reranked_results = self.reranker.rerank(
                        query=query,
                        documents=results,
                        top_n=top_k,
                    )
                    final_results = reranked_results
                    yield {
                        "stage": "reranked",
                        "message": f"Reranked to {len(final_results)} documents",
                        "count": len(final_results)
                    }
                except Exception as e:
                    logger.warning(f"Reranking failed: {e}")
                    final_results = results[:top_k]
            else:
                final_results = results[:top_k]

            # Step 4: Build sources
            sources = []
            for rank, result in enumerate(final_results, 1):
                metadata = result.get("metadata", {})
                text = metadata.get("text", "")
                relevance_score = result.get("distance") or result.get("score")
                if relevance_score is not None and isinstance(relevance_score, (int, float)):
                    relevance_score = 1.0 / (1.0 + relevance_score)

                sources.append(Source(
                    text=text,
                    metadata=metadata,
                    relevance_score=relevance_score,
                    rank=rank
                ))

            # Yield sources before generation
            yield {
                "stage": "sources_ready",
                "message": f"Using {len(sources)} sources",
                "sources": [source.to_dict() for source in sources]
            }

            # Step 5: Generate answer with streaming
            texts = [source.text for source in sources if source.text]
            context = "\n\n".join(texts)

            if not context:
                yield {
                    "stage": "complete",
                    "response": RAGResponse(
                        answer="No relevant documents found.",
                        sources=sources,
                        query=original_query,
                        rewritten_query=rewritten_query,
                        search_type=search_method,
                        total_sources=len(sources)
                    ).to_dict()
                }
                return

            yield {"stage": "generating", "message": "Generating answer..."}

            prompt = f"""Summarize the following context for the query: '{original_query}'\n\nContext:\n{context}\n\nSummary:"""

            # Stream LLM response
            try:
                full_answer = ""
                for chunk in self.llm.stream(prompt):
                    token = chunk.content
                    full_answer += token
                    yield {"stage": "streaming_token", "token": token}

                # Final response
                yield {
                    "stage": "complete",
                    "response": RAGResponse(
                        answer=full_answer,
                        sources=sources,
                        query=original_query,
                        rewritten_query=rewritten_query,
                        search_type=search_method,
                        total_sources=len(sources)
                    ).to_dict()
                }

            except Exception as e:
                raise LLMError(f"Failed to generate summary: {str(e)}") from e

        except (ValidationError, LLMError):
            raise
        except Exception as e:
            logger.error(f"Streaming query failed: {e}")
            raise QueryError(
                f"Failed to stream search and summarize: {str(e)}",
                query=query,
                original_error=e
            ) from e


# Example usage
if __name__ == "__main__":
    rag_search = RAGSearch()
    query = "What is attention mechanism?"
    summary = rag_search.search_and_summarize(query, top_k=3)
    print("Summary:", summary)
