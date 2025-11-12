# import pandas as pd
from typing import List, Any
import logging

from langchain.text_splitter import RecursiveCharacterTextSplitter

from src.exceptions import ChunkingError, ValidationError


class DocumentChunker:
    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        separators: List[str] = None
    ):
        """
        Initialize the DocumentChunker.

        Args:
            chunk_size: Maximum size of each chunk
            chunk_overlap: Number of characters to overlap between chunks
            separators: List of separators to use for splitting (default: ["\\n\\n", "\\n", " ", ""])

        Raises:
            ValidationError: If chunk_size or chunk_overlap are invalid
        """
        self._validate_params(chunk_size, chunk_overlap)

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = separators or ["\n\n", "\n", " ", ""]

    def _validate_params(self, chunk_size: int, chunk_overlap: int):
        """
        Validate chunking parameters.

        Args:
            chunk_size: Maximum size of each chunk
            chunk_overlap: Number of characters to overlap between chunks

        Raises:
            ValidationError: If parameters are invalid
        """
        if chunk_size <= 0:
            raise ValidationError(
                f"chunk_size must be positive, got {chunk_size}"
            )

        if chunk_overlap < 0:
            raise ValidationError(
                f"chunk_overlap must be non-negative, got {chunk_overlap}"
            )

        if chunk_overlap >= chunk_size:
            raise ValidationError(
                f"chunk_overlap ({chunk_overlap}) must be less than "
                f"chunk_size ({chunk_size})"
            )

    def chunk_documents(self, documents: List[Any]) -> List[Any]:
        """
        Chunk the given documents into smaller pieces.

        Args:
            documents: List of documents to chunk

        Returns:
            List of chunked documents

        Raises:
            ChunkingError: If chunking fails
        """
        if not documents:
            logging.warning("No documents provided for chunking.")
            return []

        try:
            # Initialize the text splitter once
            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=self.chunk_size,
                chunk_overlap=self.chunk_overlap,
                separators=self.separators,
                length_function=len,
            )

            # Split the documents
            chunks = text_splitter.split_documents(documents)
            logging.info(f"Split {len(documents)} documents into {len(chunks)} chunks.")

            return chunks

        except Exception as e:
            raise ChunkingError(
                f"Failed to chunk documents: {str(e)}"
            ) from e
