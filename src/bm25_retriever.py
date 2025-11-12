"""
BM25 Retriever Module

This module implements BM25-based keyword search for document retrieval.
BM25 is a probabilistic ranking function that scores documents based on
term frequency, inverse document frequency, and document length normalization.
"""

import logging
from typing import List, Dict, Any, Optional
import bm25s
from src.exceptions import ValidationError, QueryError

logger = logging.getLogger(__name__)


class BM25Retriever:
    """
    BM25-based keyword search retriever.

    Uses the bm25s library to perform efficient keyword-based document retrieval.
    Documents are indexed using term frequency statistics, and queries are scored
    based on the BM25 ranking function.

    Attributes:
        corpus: List of document texts
        retriever: BM25S retriever instance
        tokenized_corpus: Tokenized version of the corpus
        is_indexed: Whether the corpus has been indexed
    """

    def __init__(self):
        """Initialize the BM25 retriever."""
        self.corpus: List[str] = []
        self.retriever: Optional[bm25s.BM25] = None
        self.tokenized_corpus = None
        self.is_indexed = False
        logger.info("BM25Retriever initialized")

    def build_index(self, documents: List[Dict[str, Any]], text_field: str = "text") -> None:
        """
        Build BM25 index from documents.

        Args:
            documents: List of document dictionaries
            text_field: Field name containing the document text

        Raises:
            ValidationError: If documents is empty or invalid
            QueryError: If indexing fails
        """
        if not documents:
            raise ValidationError("Cannot build index from empty document list")

        if not isinstance(documents, list):
            raise ValidationError("documents must be a list")

        try:
            # Extract text from documents
            self.corpus = []
            for doc in documents:
                if isinstance(doc, dict):
                    text = doc.get(text_field, "")
                elif isinstance(doc, str):
                    text = doc
                else:
                    text = str(doc)

                if text and text.strip():
                    self.corpus.append(text)

            if not self.corpus:
                raise ValidationError("No valid text found in documents")

            logger.info(f"Building BM25 index with {len(self.corpus)} documents")

            # Create retriever instance
            self.retriever = bm25s.BM25(corpus=self.corpus)

            # Tokenize corpus
            self.tokenized_corpus = bm25s.tokenize(self.corpus)

            # Build index
            self.retriever.index(self.tokenized_corpus)

            self.is_indexed = True
            logger.info(f"BM25 index built successfully with {len(self.corpus)} documents")

        except ValidationError:
            raise
        except Exception as e:
            logger.error(f"Failed to build BM25 index: {e}")
            raise QueryError(f"Failed to build BM25 index: {str(e)}") from e

    def search(self, query: str, top_k: int = 5) -> List[int]:
        """
        Search for documents using BM25.

        Args:
            query: Search query string
            top_k: Number of top results to return

        Returns:
            List of document indices sorted by relevance

        Raises:
            ValidationError: If query is empty or top_k is invalid
            QueryError: If search fails or index not built
        """
        if not query or not query.strip():
            raise ValidationError("query cannot be empty")

        if top_k <= 0:
            raise ValidationError(f"top_k must be positive, got {top_k}")

        if not self.is_indexed or self.retriever is None:
            raise QueryError("BM25 index has not been built. Call build_index() first.")

        try:
            # Tokenize query
            tokenized_query = bm25s.tokenize(query)

            # Retrieve results
            results, scores = self.retriever.retrieve(tokenized_query, k=top_k)

            # Extract first result (bm25s returns batched results)
            results = results[0]

            # Convert documents to their indices in the corpus
            top_k_indices = [self.corpus.index(result) for result in results]

            logger.info(f"BM25 search found {len(top_k_indices)} results for query: {query[:50]}")

            return top_k_indices

        except ValidationError:
            raise
        except Exception as e:
            logger.error(f"BM25 search failed: {e}")
            raise QueryError(f"BM25 search failed: {str(e)}", query=query) from e

    def get_stats(self) -> Dict[str, Any]:
        """
        Get statistics about the BM25 index.

        Returns:
            Dictionary with index statistics
        """
        return {
            "is_indexed": self.is_indexed,
            "num_documents": len(self.corpus),
            "corpus_preview": self.corpus[:3] if self.corpus else []
        }


# Example usage
if __name__ == "__main__":
    # Example documents
    sample_docs = [
        {"text": "The quick brown fox jumps over the lazy dog"},
        {"text": "A fast brown fox leaps across a sleeping canine"},
        {"text": "Machine learning is a subset of artificial intelligence"},
        {"text": "Deep learning uses neural networks with multiple layers"},
    ]

    # Create retriever
    retriever = BM25Retriever()

    # Build index
    retriever.build_index(sample_docs)

    # Search
    query = "brown fox"
    results = retriever.search(query, top_k=2)
    print(f"Query: {query}")
    print(f"Results: {results}")
    print(f"Documents: {[sample_docs[i]['text'] for i in results]}")
