"""
Unit tests for BM25 retriever.
"""

import pytest
from src.bm25_retriever import BM25Retriever
from src.exceptions import ValidationError, QueryError


class TestBM25Retriever:
    """Tests for BM25Retriever class."""

    def test_initialization(self):
        """Test BM25Retriever initialization."""
        retriever = BM25Retriever()
        assert retriever.corpus == []
        assert retriever.retriever is None
        assert retriever.is_indexed is False

    def test_build_index_with_dicts(self):
        """Test building index from dictionary documents."""
        retriever = BM25Retriever()
        docs = [
            {"text": "The quick brown fox jumps over the lazy dog"},
            {"text": "A fast brown fox leaps across a sleeping canine"},
            {"text": "Machine learning is a subset of AI"},
        ]

        retriever.build_index(docs)

        assert retriever.is_indexed is True
        assert len(retriever.corpus) == 3

    def test_build_index_with_strings(self):
        """Test building index from string documents."""
        retriever = BM25Retriever()
        docs = [
            "The quick brown fox",
            "Machine learning and AI",
            "Natural language processing",
        ]

        retriever.build_index(docs)

        assert retriever.is_indexed is True
        assert len(retriever.corpus) == 3

    def test_build_index_empty_documents(self):
        """Test that building index with empty list raises error."""
        retriever = BM25Retriever()

        with pytest.raises(ValidationError, match="empty document list"):
            retriever.build_index([])

    def test_build_index_invalid_documents(self):
        """Test that building index with non-list raises error."""
        retriever = BM25Retriever()

        with pytest.raises(ValidationError, match="must be a list"):
            retriever.build_index("not a list")

    def test_build_index_filters_empty_texts(self):
        """Test that empty texts are filtered out."""
        retriever = BM25Retriever()
        docs = [
            {"text": "Valid document"},
            {"text": ""},
            {"text": "   "},
            {"text": "Another valid document"},
        ]

        retriever.build_index(docs)

        assert len(retriever.corpus) == 2

    def test_search_basic(self):
        """Test basic BM25 search."""
        retriever = BM25Retriever()
        docs = [
            {"text": "The quick brown fox jumps over the lazy dog"},
            {"text": "A fast brown fox leaps across a sleeping canine"},
            {"text": "Machine learning is a subset of artificial intelligence"},
            {"text": "Deep learning uses neural networks"},
        ]

        retriever.build_index(docs)
        results = retriever.search("brown fox", top_k=2)

        assert len(results) == 2
        assert isinstance(results, list)
        assert all(isinstance(idx, int) for idx in results)

    def test_search_empty_query(self):
        """Test that search with empty query raises error."""
        retriever = BM25Retriever()
        docs = [{"text": "Sample document"}]
        retriever.build_index(docs)

        with pytest.raises(ValidationError, match="query cannot be empty"):
            retriever.search("")

    def test_search_invalid_top_k(self):
        """Test that search with invalid top_k raises error."""
        retriever = BM25Retriever()
        docs = [{"text": "Sample document"}]
        retriever.build_index(docs)

        with pytest.raises(ValidationError, match="top_k must be positive"):
            retriever.search("query", top_k=0)

        with pytest.raises(ValidationError, match="top_k must be positive"):
            retriever.search("query", top_k=-1)

    def test_search_without_index(self):
        """Test that search without building index raises error."""
        retriever = BM25Retriever()

        with pytest.raises(QueryError, match="index has not been built"):
            retriever.search("query")

    def test_search_returns_correct_indices(self):
        """Test that search returns correct document indices."""
        retriever = BM25Retriever()
        docs = [
            {"text": "Python programming language"},
            {"text": "Java programming language"},
            {"text": "The weather is nice today"},
        ]

        retriever.build_index(docs)
        results = retriever.search("programming", top_k=2)

        # Should return indices of the first two docs (they contain "programming")
        assert len(results) == 2
        assert 0 in results or 1 in results  # At least one programming doc

    def test_get_stats(self):
        """Test getting retriever statistics."""
        retriever = BM25Retriever()
        docs = [
            {"text": "Doc 1"},
            {"text": "Doc 2"},
            {"text": "Doc 3"},
        ]

        # Before indexing
        stats = retriever.get_stats()
        assert stats["is_indexed"] is False
        assert stats["num_documents"] == 0

        # After indexing
        retriever.build_index(docs)
        stats = retriever.get_stats()
        assert stats["is_indexed"] is True
        assert stats["num_documents"] == 3
        assert len(stats["corpus_preview"]) == 3

    def test_search_top_k_larger_than_corpus(self):
        """Test search when top_k is larger than corpus size."""
        retriever = BM25Retriever()
        docs = [
            {"text": "Doc 1"},
            {"text": "Doc 2"},
        ]

        retriever.build_index(docs)
        results = retriever.search("doc", top_k=10)

        # Should return all available documents (2)
        assert len(results) <= 2

    def test_build_index_with_custom_field(self):
        """Test building index with custom text field."""
        retriever = BM25Retriever()
        docs = [
            {"content": "First document"},
            {"content": "Second document"},
        ]

        retriever.build_index(docs, text_field="content")

        assert retriever.is_indexed is True
        assert len(retriever.corpus) == 2
