"""
Unit tests for document chunker.
"""

import pytest
from langchain.schema import Document
from src.chunker import DocumentChunker
from src.exceptions import ChunkingError, ValidationError


class TestDocumentChunker:
    """Tests for DocumentChunker."""

    @pytest.fixture
    def chunker(self):
        """Create a default chunker for testing."""
        return DocumentChunker(chunk_size=100, chunk_overlap=20)

    def test_initialization_default(self):
        """Test chunker initialization with defaults."""
        chunker = DocumentChunker()
        assert chunker.chunk_size == 1000
        assert chunker.chunk_overlap == 200
        assert chunker.separators == ["\n\n", "\n", " ", ""]

    def test_initialization_custom(self):
        """Test chunker initialization with custom values."""
        chunker = DocumentChunker(chunk_size=500, chunk_overlap=100)
        assert chunker.chunk_size == 500
        assert chunker.chunk_overlap == 100

    def test_initialization_invalid_chunk_size(self):
        """Test that invalid chunk_size raises error."""
        with pytest.raises(ValidationError, match="chunk_size must be positive"):
            DocumentChunker(chunk_size=0)

        with pytest.raises(ValidationError):
            DocumentChunker(chunk_size=-1)

    def test_initialization_invalid_overlap(self):
        """Test that invalid overlap raises error."""
        with pytest.raises(ValidationError, match="chunk_overlap must be non-negative"):
            DocumentChunker(chunk_overlap=-1)

    def test_initialization_overlap_exceeds_size(self):
        """Test that overlap >= chunk_size raises error."""
        with pytest.raises(ValidationError):
            DocumentChunker(chunk_size=100, chunk_overlap=100)

    def test_chunk_empty_documents(self, chunker):
        """Test chunking empty document list."""
        result = chunker.chunk_documents([])
        assert result == []

    def test_chunk_single_document(self, chunker):
        """Test chunking a single document."""
        doc = Document(page_content="A" * 200)
        chunks = chunker.chunk_documents([doc])

        assert len(chunks) > 1
        # Each chunk should be at most chunk_size + chunk_overlap
        for chunk in chunks:
            assert len(chunk.page_content) <= 120  # 100 + 20

    def test_chunk_multiple_documents(self, chunker):
        """Test chunking multiple documents."""
        docs = [Document(page_content=f"Document {i}. " * 50) for i in range(3)]
        chunks = chunker.chunk_documents(docs)

        assert len(chunks) > len(docs)  # Should create multiple chunks

    def test_chunk_preserves_content(self, chunker):
        """Test that chunking preserves all content."""
        original_text = "This is a test document with some content."
        doc = Document(page_content=original_text)
        chunks = chunker.chunk_documents([doc])

        # Reconstruct text from chunks (accounting for overlap)
        reconstructed = chunks[0].page_content
        assert original_text in reconstructed

    def test_chunk_with_custom_separators(self):
        """Test chunking with custom separators."""
        chunker = DocumentChunker(
            chunk_size=100, chunk_overlap=20, separators=[".", " "]
        )
        doc = Document(page_content="Sentence one. Sentence two. Sentence three.")
        chunks = chunker.chunk_documents([doc])

        assert len(chunks) >= 1

    def test_chunk_short_document(self, chunker):
        """Test chunking document shorter than chunk_size."""
        doc = Document(page_content="Short text")
        chunks = chunker.chunk_documents([doc])

        assert len(chunks) == 1
        assert chunks[0].page_content == "Short text"

    def test_chunk_exact_size_document(self, chunker):
        """Test chunking document exactly chunk_size."""
        doc = Document(page_content="A" * 100)
        chunks = chunker.chunk_documents([doc])

        assert len(chunks) >= 1
        assert chunks[0].page_content == "A" * 100
