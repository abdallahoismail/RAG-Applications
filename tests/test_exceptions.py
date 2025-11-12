"""
Unit tests for custom exceptions.
"""

import pytest
from src.exceptions import (
    RAGException,
    DocumentLoadError,
    ChunkingError,
    EmbeddingError,
    VectorStoreError,
    QueryError,
    LLMError,
    ValidationError,
)


class TestRAGException:
    """Tests for base RAGException."""

    def test_basic_exception(self):
        """Test basic exception creation."""
        exc = RAGException("test error")
        assert str(exc) == "test error"

    def test_exception_inheritance(self):
        """Test that RAGException inherits from Exception."""
        exc = RAGException("test")
        assert isinstance(exc, Exception)


class TestDocumentLoadError:
    """Tests for DocumentLoadError."""

    def test_basic_error(self):
        """Test basic document load error."""
        exc = DocumentLoadError("failed to load")
        assert "failed to load" in str(exc)

    def test_error_with_file_path(self):
        """Test error with file path."""
        exc = DocumentLoadError("failed", file_path="/path/to/file.pdf")
        assert "/path/to/file.pdf" in str(exc)

    def test_error_with_original_error(self):
        """Test error with original exception."""
        original = IOError("disk full")
        exc = DocumentLoadError("failed", original_error=original)
        assert "disk full" in str(exc)

    def test_error_with_all_fields(self):
        """Test error with all fields."""
        original = IOError("disk full")
        exc = DocumentLoadError(
            "failed to load", file_path="/path/to/file.pdf", original_error=original
        )

        error_str = str(exc)
        assert "failed to load" in error_str
        assert "/path/to/file.pdf" in error_str
        assert "disk full" in error_str


class TestEmbeddingError:
    """Tests for EmbeddingError."""

    def test_basic_error(self):
        """Test basic embedding error."""
        exc = EmbeddingError("failed to create embeddings")
        assert "failed to create embeddings" in str(exc)

    def test_error_with_model_name(self):
        """Test error with model name."""
        exc = EmbeddingError("failed", model_name="test-model")
        assert "test-model" in str(exc)

    def test_error_with_original_error(self):
        """Test error with original exception."""
        original = RuntimeError("CUDA out of memory")
        exc = EmbeddingError("failed", original_error=original)
        assert "CUDA out of memory" in str(exc)


class TestQueryError:
    """Tests for QueryError."""

    def test_basic_error(self):
        """Test basic query error."""
        exc = QueryError("query failed")
        assert "query failed" in str(exc)

    def test_error_with_query(self):
        """Test error with query text."""
        exc = QueryError("failed", query="What is AI?")
        assert "What is AI?" in str(exc)

    def test_error_with_long_query(self):
        """Test error with long query gets truncated."""
        long_query = "A" * 200
        exc = QueryError("failed", query=long_query)
        error_str = str(exc)
        # Should be truncated
        assert len(error_str) < len(long_query) + 50


class TestValidationError:
    """Tests for ValidationError."""

    def test_basic_error(self):
        """Test basic validation error."""
        exc = ValidationError("invalid input")
        assert "invalid input" in str(exc)


class TestExceptionInheritance:
    """Test exception inheritance hierarchy."""

    def test_all_inherit_from_rag_exception(self):
        """Test that all custom exceptions inherit from RAGException."""
        exceptions = [
            DocumentLoadError("test"),
            ChunkingError("test"),
            EmbeddingError("test"),
            VectorStoreError("test"),
            QueryError("test"),
            LLMError("test"),
            ValidationError("test"),
        ]

        for exc in exceptions:
            assert isinstance(exc, RAGException)
            assert isinstance(exc, Exception)
