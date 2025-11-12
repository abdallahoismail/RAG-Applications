"""
Reranking module for RAG system.

This module provides reranking functionality using cross-encoders to improve
retrieval quality by reranking initial candidates.
"""

import logging
from typing import List, Dict, Any, Optional
import cohere
from src.exceptions import ValidationError, QueryError
from src.utils.retry import retry_with_backoff

logger = logging.getLogger(__name__)


class CohereReranker:
    """
    Reranker using Cohere's reranking API.

    Cohere's reranking models use cross-encoders that jointly encode
    query and document pairs, providing more accurate relevance scores
    compared to bi-encoder models used in semantic search.
    """

    def __init__(
        self,
        api_key: str,
        model_name: str = "rerank-english-v3.0",
        top_n: int = 10,
    ):
        """
        Initialize the Cohere reranker.

        Args:
            api_key: Cohere API key
            model_name: Cohere rerank model name
            top_n: Number of top documents to return after reranking

        Raises:
            ValidationError: If api_key is empty or invalid parameters
        """
        if not api_key or not api_key.strip():
            raise ValidationError("Cohere API key cannot be empty")

        if top_n <= 0:
            raise ValidationError(f"top_n must be positive, got {top_n}")

        try:
            self.client = cohere.Client(api_key)
            self.model_name = model_name
            self.top_n = top_n
            logger.info(f"Initialized Cohere reranker with model: {model_name}")
        except Exception as e:
            raise ValidationError(f"Failed to initialize Cohere client: {str(e)}") from e

    @retry_with_backoff(max_retries=3, base_delay=1.0, max_delay=10.0)
    def _rerank_with_retry(
        self,
        query: str,
        documents: List[str],
        top_n: int,
    ):
        """
        Call Cohere rerank API with retry logic.

        Args:
            query: Search query
            documents: List of document texts to rerank
            top_n: Number of top results to return

        Returns:
            Cohere rerank response

        Raises:
            Exception: If all retries fail
        """
        return self.client.rerank(
            query=query,
            documents=documents,
            top_n=top_n,
            model=self.model_name,
        )

    def rerank(
        self,
        query: str,
        documents: List[Dict[str, Any]],
        top_n: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """
        Rerank documents based on their relevance to the query.

        Args:
            query: Search query string
            documents: List of document dictionaries with 'metadata' containing 'text'
            top_n: Number of top documents to return (overrides instance default)

        Returns:
            List of reranked documents with updated relevance scores

        Raises:
            ValidationError: If query is empty or documents is invalid
            QueryError: If reranking fails
        """
        if not query or not query.strip():
            raise ValidationError("query cannot be empty")

        if not documents:
            raise ValidationError("documents list cannot be empty")

        top_n = top_n or self.top_n

        try:
            # Extract text from documents
            texts = []
            for doc in documents:
                if isinstance(doc, dict):
                    # Try to get text from metadata
                    if "metadata" in doc and isinstance(doc["metadata"], dict):
                        text = doc["metadata"].get("text", "")
                    else:
                        text = doc.get("text", "")
                else:
                    text = str(doc)

                if not text or not text.strip():
                    logger.warning("Empty document text found, skipping")
                    continue

                texts.append(text)

            if not texts:
                raise ValidationError("No valid texts found in documents")

            logger.info(
                f"Reranking {len(texts)} documents for query: '{query[:50]}...'"
            )

            # Call Cohere rerank API with retry logic
            response = self._rerank_with_retry(query, texts, top_n)

            # Create reranked documents with scores
            reranked_docs = []
            for result in response.results:
                # Get the original document using the index
                original_doc = documents[result.index]

                # Create new document with rerank score
                reranked_doc = {
                    "index": result.index,
                    "relevance_score": result.relevance_score,
                    "metadata": original_doc.get("metadata", {}),
                    "distance": original_doc.get("distance"),  # Keep original distance
                }

                reranked_docs.append(reranked_doc)

            logger.info(
                f"Reranking complete: returned {len(reranked_docs)} documents. "
                f"Top score: {reranked_docs[0]['relevance_score']:.4f}"
            )

            return reranked_docs

        except (ValidationError, QueryError):
            raise
        except Exception as e:
            logger.error(f"Reranking failed: {e}")
            raise QueryError(
                f"Failed to rerank documents: {str(e)}",
                query=query,
                original_error=e,
            ) from e


class RerankingManager:
    """
    Manager for reranking operations.

    Provides a unified interface for different reranking providers.
    Currently supports Cohere, but can be extended for other providers.
    """

    def __init__(
        self,
        provider: str = "cohere",
        api_key: str = None,
        model_name: str = "rerank-english-v3.0",
        top_n: int = 10,
    ):
        """
        Initialize the reranking manager.

        Args:
            provider: Reranking provider ('cohere')
            api_key: API key for the provider
            model_name: Model name for reranking
            top_n: Number of top results to return

        Raises:
            ValidationError: If provider is invalid or initialization fails
        """
        if provider == "cohere":
            self.reranker = CohereReranker(
                api_key=api_key,
                model_name=model_name,
                top_n=top_n,
            )
        else:
            raise ValidationError(
                f"Unsupported reranking provider: {provider}. "
                "Currently only 'cohere' is supported."
            )

        self.provider = provider
        logger.info(f"Initialized RerankingManager with provider: {provider}")

    def rerank(
        self,
        query: str,
        documents: List[Dict[str, Any]],
        top_n: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """
        Rerank documents using the configured provider.

        Args:
            query: Search query string
            documents: List of document dictionaries
            top_n: Number of top documents to return (overrides instance default)

        Returns:
            List of reranked documents

        Raises:
            ValidationError: If inputs are invalid
            QueryError: If reranking fails
        """
        return self.reranker.rerank(query, documents, top_n)


# Example usage
if __name__ == "__main__":
    import os
    from dotenv import load_dotenv

    load_dotenv()

    # Sample documents
    documents = [
        {"metadata": {"text": "Python is a high-level programming language."}},
        {"metadata": {"text": "Machine learning is a subset of artificial intelligence."}},
        {"metadata": {"text": "Deep learning uses neural networks with multiple layers."}},
    ]

    # Initialize reranker
    reranker = RerankingManager(
        provider="cohere",
        api_key=os.getenv("COHERE_API_KEY"),
        model_name="rerank-english-v3.0",
        top_n=2,
    )

    # Rerank
    query = "What is deep learning?"
    reranked = reranker.rerank(query, documents)

    print(f"Query: {query}\n")
    print("Reranked documents:")
    for i, doc in enumerate(reranked, 1):
        print(f"{i}. Score: {doc['relevance_score']:.4f}")
        print(f"   Text: {doc['metadata']['text']}\n")
