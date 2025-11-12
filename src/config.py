"""
Configuration management for RAG system.

This module provides centralized configuration using dataclasses with type safety.
All hardcoded values should be moved here for better maintainability.
"""

import os
from dataclasses import dataclass, field
from typing import Optional, List
from dotenv import load_dotenv

load_dotenv()


@dataclass
class EmbeddingConfig:
    """Configuration for embedding model."""

    model_name: str = "all-MiniLM-L6-v2"
    batch_size: int = 32
    show_progress: bool = True

    def __post_init__(self):
        # Allow environment variable override
        env_model = os.getenv("EMBEDDING_MODEL_NAME")
        if env_model:
            self.model_name = env_model


@dataclass
class ChunkerConfig:
    """Configuration for document chunking."""

    chunk_size: int = 1000
    chunk_overlap: int = 200
    separators: List[str] = field(default_factory=lambda: ["\n\n", "\n", " ", ""])

    def __post_init__(self):
        # Validate chunk configuration
        if self.chunk_size <= 0:
            raise ValueError(f"chunk_size must be positive, got {self.chunk_size}")
        if self.chunk_overlap < 0:
            raise ValueError(f"chunk_overlap must be non-negative, got {self.chunk_overlap}")
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError(
                f"chunk_overlap ({self.chunk_overlap}) must be less than "
                f"chunk_size ({self.chunk_size})"
            )


@dataclass
class VectorStoreConfig:
    """Configuration for FAISS vector store."""

    persist_dir: str = "faiss_store"
    index_type: str = "flat"  # Options: flat, ivf, hnsw
    nlist: int = 100  # For IVF index

    def __post_init__(self):
        # Validate index type
        valid_types = ["flat", "ivf", "hnsw"]
        if self.index_type not in valid_types:
            raise ValueError(
                f"index_type must be one of {valid_types}, got {self.index_type}"
            )


@dataclass
class LLMConfig:
    """Configuration for Language Model."""

    model_name: str = "llama-3.1-8b-instant"
    temperature: float = 0.7
    max_tokens: int = 512
    api_key: Optional[str] = None

    def __post_init__(self):
        # Get API key from environment if not provided
        if self.api_key is None:
            self.api_key = os.getenv("GROQ_API_KEY")

        # Validate API key exists
        if not self.api_key:
            raise ValueError(
                "GROQ API key is required. Set GROQ_API_KEY environment variable "
                "or provide api_key in LLMConfig."
            )

        # Allow environment variable override for model
        env_model = os.getenv("LLM_MODEL_NAME")
        if env_model:
            self.model_name = env_model

        # Validate parameters
        if not 0 <= self.temperature <= 2:
            raise ValueError(f"temperature must be between 0 and 2, got {self.temperature}")
        if self.max_tokens <= 0:
            raise ValueError(f"max_tokens must be positive, got {self.max_tokens}")


@dataclass
class DataLoaderConfig:
    """Configuration for data loading."""

    data_dir: str = "data"
    supported_extensions: List[str] = field(
        default_factory=lambda: ["pdf", "txt", "csv", "xlsx", "docx", "json"]
    )
    fail_on_error: bool = False  # If True, raise on first load error

    def __post_init__(self):
        # Validate data directory path
        if not self.data_dir:
            raise ValueError("data_dir cannot be empty")


@dataclass
class QueryRewriterConfig:
    """Configuration for query rewriting."""

    enable_rewriting: bool = True  # Enable query rewriting
    system_prompt: str = """The following prompt was submitted by a user in order to query a database of documents. Rewrite the prompt to optimize it for searching the database by doing the following:
- Clarify ambiguous phrases
- Use field-specific terminology where applicable
- Add synonyms that increase odds of finding matching documents
- Remove unnecessary or distracting information

Return ONLY the rewritten query without any explanations or additional text."""
    temperature: float = 0.3  # Lower temperature for more focused rewrites
    max_tokens: int = 150  # Maximum tokens for rewritten query

    def __post_init__(self):
        # Validate temperature
        if not 0 <= self.temperature <= 2:
            raise ValueError(f"temperature must be between 0 and 2, got {self.temperature}")
        if self.max_tokens <= 0:
            raise ValueError(f"max_tokens must be positive, got {self.max_tokens}")


@dataclass
class RerankConfig:
    """Configuration for reranking."""

    enable_reranking: bool = True  # Enable reranking
    provider: str = "cohere"  # Reranking provider (currently only cohere supported)
    model_name: str = "rerank-english-v3.0"  # Cohere rerank model
    api_key: Optional[str] = None  # Cohere API key
    retrieval_k: int = 100  # Number of candidates to retrieve before reranking
    final_k: int = 10  # Number of results after reranking

    def __post_init__(self):
        # Get API key from environment if not provided
        if self.enable_reranking:
            if self.api_key is None:
                self.api_key = os.getenv("COHERE_API_KEY")

            # Validate API key exists
            if not self.api_key:
                raise ValueError(
                    "Cohere API key is required for reranking. Set COHERE_API_KEY environment variable "
                    "or provide api_key in RerankConfig, or disable reranking with enable_reranking=False."
                )

        # Validate provider
        valid_providers = ["cohere"]
        if self.provider not in valid_providers:
            raise ValueError(
                f"provider must be one of {valid_providers}, got {self.provider}"
            )

        # Validate retrieval_k and final_k
        if self.retrieval_k <= 0:
            raise ValueError(f"retrieval_k must be positive, got {self.retrieval_k}")
        if self.final_k <= 0:
            raise ValueError(f"final_k must be positive, got {self.final_k}")
        if self.final_k > self.retrieval_k:
            raise ValueError(
                f"final_k ({self.final_k}) cannot be greater than retrieval_k ({self.retrieval_k})"
            )


@dataclass
class SearchConfig:
    """Configuration for search and retrieval."""

    search_type: str = "hybrid"  # Options: semantic, bm25, hybrid
    top_k: int = 5  # Number of results to retrieve (used when reranking is disabled)
    rrf_k: int = 60  # RRF constant for rank fusion
    enable_bm25: bool = True  # Enable BM25 keyword search
    enable_semantic: bool = True  # Enable semantic vector search

    def __post_init__(self):
        # Validate search type
        valid_types = ["semantic", "bm25", "hybrid"]
        if self.search_type not in valid_types:
            raise ValueError(
                f"search_type must be one of {valid_types}, got {self.search_type}"
            )

        # Validate top_k
        if self.top_k <= 0:
            raise ValueError(f"top_k must be positive, got {self.top_k}")

        # Validate rrf_k
        if self.rrf_k < 0:
            raise ValueError(f"rrf_k must be non-negative, got {self.rrf_k}")

        # Validate hybrid search requirements
        if self.search_type == "hybrid":
            if not self.enable_bm25 or not self.enable_semantic:
                raise ValueError(
                    "Hybrid search requires both BM25 and semantic search to be enabled"
                )


@dataclass
class AppConfig:
    """Main application configuration container."""

    data_loader: DataLoaderConfig = field(default_factory=DataLoaderConfig)
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    chunker: ChunkerConfig = field(default_factory=ChunkerConfig)
    vectorstore: VectorStoreConfig = field(default_factory=VectorStoreConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    search: SearchConfig = field(default_factory=SearchConfig)
    query_rewriter: QueryRewriterConfig = field(default_factory=QueryRewriterConfig)
    rerank: RerankConfig = field(default_factory=RerankConfig)

    # Additional app-level settings
    enable_cache: bool = True
    log_level: str = "INFO"

    def __post_init__(self):
        # Validate log level
        valid_levels = ["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]
        if self.log_level.upper() not in valid_levels:
            raise ValueError(
                f"log_level must be one of {valid_levels}, got {self.log_level}"
            )

    @classmethod
    def from_dict(cls, config_dict: dict) -> "AppConfig":
        """
        Create AppConfig from dictionary.

        Args:
            config_dict: Dictionary with configuration values

        Returns:
            AppConfig instance

        Example:
            >>> config = AppConfig.from_dict({
            ...     "chunker": {"chunk_size": 500},
            ...     "llm": {"temperature": 0.5},
            ...     "search": {"search_type": "hybrid"},
            ...     "rerank": {"enable_reranking": True, "retrieval_k": 100}
            ... })
        """
        data_loader = DataLoaderConfig(**config_dict.get("data_loader", {}))
        embedding = EmbeddingConfig(**config_dict.get("embedding", {}))
        chunker = ChunkerConfig(**config_dict.get("chunker", {}))
        vectorstore = VectorStoreConfig(**config_dict.get("vectorstore", {}))
        llm = LLMConfig(**config_dict.get("llm", {}))
        search = SearchConfig(**config_dict.get("search", {}))
        query_rewriter = QueryRewriterConfig(**config_dict.get("query_rewriter", {}))
        rerank = RerankConfig(**config_dict.get("rerank", {}))

        return cls(
            data_loader=data_loader,
            embedding=embedding,
            chunker=chunker,
            vectorstore=vectorstore,
            llm=llm,
            search=search,
            query_rewriter=query_rewriter,
            rerank=rerank,
            enable_cache=config_dict.get("enable_cache", True),
            log_level=config_dict.get("log_level", "INFO"),
        )

    def to_dict(self) -> dict:
        """
        Convert configuration to dictionary.

        Returns:
            Dictionary representation of configuration
        """
        return {
            "data_loader": {
                "data_dir": self.data_loader.data_dir,
                "supported_extensions": self.data_loader.supported_extensions,
                "fail_on_error": self.data_loader.fail_on_error,
            },
            "embedding": {
                "model_name": self.embedding.model_name,
                "batch_size": self.embedding.batch_size,
                "show_progress": self.embedding.show_progress,
            },
            "chunker": {
                "chunk_size": self.chunker.chunk_size,
                "chunk_overlap": self.chunker.chunk_overlap,
                "separators": self.chunker.separators,
            },
            "vectorstore": {
                "persist_dir": self.vectorstore.persist_dir,
                "index_type": self.vectorstore.index_type,
                "nlist": self.vectorstore.nlist,
            },
            "llm": {
                "model_name": self.llm.model_name,
                "temperature": self.llm.temperature,
                "max_tokens": self.llm.max_tokens,
            },
            "search": {
                "search_type": self.search.search_type,
                "top_k": self.search.top_k,
                "rrf_k": self.search.rrf_k,
                "enable_bm25": self.search.enable_bm25,
                "enable_semantic": self.search.enable_semantic,
            },
            "query_rewriter": {
                "enable_rewriting": self.query_rewriter.enable_rewriting,
                "temperature": self.query_rewriter.temperature,
                "max_tokens": self.query_rewriter.max_tokens,
            },
            "rerank": {
                "enable_reranking": self.rerank.enable_reranking,
                "provider": self.rerank.provider,
                "model_name": self.rerank.model_name,
                "retrieval_k": self.rerank.retrieval_k,
                "final_k": self.rerank.final_k,
            },
            "enable_cache": self.enable_cache,
            "log_level": self.log_level,
        }
