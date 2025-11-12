"""
Custom exceptions for the RAG system.

This module defines a hierarchy of exceptions to provide better error handling
and debugging capabilities throughout the application.
"""


class RAGException(Exception):
    """
    Base exception for all RAG system errors.

    All custom exceptions in the RAG system should inherit from this class.
    This allows catching all RAG-related errors with a single except clause.
    """

    pass


class ConfigurationError(RAGException):
    """
    Raised when there's an error in configuration.

    Examples:
        - Missing required configuration values
        - Invalid configuration parameters
        - Configuration validation failures
    """

    pass


class DocumentLoadError(RAGException):
    """
    Raised when document loading fails.

    Examples:
        - File not found
        - Unsupported file format
        - Corrupted file
        - Permission denied
    """

    def __init__(self, message: str, file_path: str = None, original_error: Exception = None):
        self.file_path = file_path
        self.original_error = original_error
        super().__init__(message)

    def __str__(self):
        msg = super().__str__()
        if self.file_path:
            msg = f"{msg} (file: {self.file_path})"
        if self.original_error:
            msg = f"{msg} - Original error: {self.original_error}"
        return msg


class ChunkingError(RAGException):
    """
    Raised when document chunking fails.

    Examples:
        - Invalid chunk size configuration
        - Text splitting errors
        - Empty documents
    """

    pass


class EmbeddingError(RAGException):
    """
    Raised when embedding creation or management fails.

    Examples:
        - Model loading failure
        - Embedding dimension mismatch
        - Out of memory errors
        - Model inference errors
    """

    def __init__(self, message: str, model_name: str = None, original_error: Exception = None):
        self.model_name = model_name
        self.original_error = original_error
        super().__init__(message)

    def __str__(self):
        msg = super().__str__()
        if self.model_name:
            msg = f"{msg} (model: {self.model_name})"
        if self.original_error:
            msg = f"{msg} - Original error: {self.original_error}"
        return msg


class VectorStoreError(RAGException):
    """
    Raised when vector store operations fail.

    Examples:
        - Index build/load failures
        - Search errors
        - Persistence errors
        - Index corruption
    """

    pass


class QueryError(RAGException):
    """
    Raised when query execution fails.

    Examples:
        - Empty query
        - Search failures
        - LLM invocation errors
        - Result processing errors
    """

    def __init__(self, message: str, query: str = None, original_error: Exception = None):
        self.query = query
        self.original_error = original_error
        super().__init__(message)

    def __str__(self):
        msg = super().__str__()
        if self.query:
            msg = f"{msg} (query: '{self.query[:100]}...')" if len(self.query) > 100 else f"{msg} (query: '{self.query}')"
        if self.original_error:
            msg = f"{msg} - Original error: {self.original_error}"
        return msg


class LLMError(RAGException):
    """
    Raised when LLM operations fail.

    Examples:
        - API key missing/invalid
        - API request failures
        - Rate limiting
        - Model not available
    """

    pass


class ValidationError(RAGException):
    """
    Raised when input validation fails.

    Examples:
        - Invalid parameter values
        - Missing required parameters
        - Type mismatches
    """

    pass
