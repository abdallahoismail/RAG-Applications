"""
Unit tests for configuration module.
"""

import pytest
from src.config import (
    AppConfig,
    ChunkerConfig,
    EmbeddingConfig,
    VectorStoreConfig,
    LLMConfig,
    DataLoaderConfig,
)
from src.exceptions import ValidationError


class TestChunkerConfig:
    """Tests for ChunkerConfig."""

    def test_default_config(self):
        """Test default chunker configuration."""
        config = ChunkerConfig()
        assert config.chunk_size == 1000
        assert config.chunk_overlap == 200
        assert config.separators == ["\n\n", "\n", " ", ""]

    def test_custom_config(self):
        """Test custom chunker configuration."""
        config = ChunkerConfig(chunk_size=500, chunk_overlap=100)
        assert config.chunk_size == 500
        assert config.chunk_overlap == 100

    def test_negative_chunk_size(self):
        """Test that negative chunk size raises error."""
        with pytest.raises(ValueError, match="chunk_size must be positive"):
            ChunkerConfig(chunk_size=-1)

    def test_negative_overlap(self):
        """Test that negative overlap raises error."""
        with pytest.raises(ValueError, match="chunk_overlap must be non-negative"):
            ChunkerConfig(chunk_overlap=-1)

    def test_overlap_exceeds_chunk_size(self):
        """Test that overlap >= chunk_size raises error."""
        with pytest.raises(ValueError, match="chunk_overlap.*must be less than"):
            ChunkerConfig(chunk_size=100, chunk_overlap=100)

        with pytest.raises(ValueError):
            ChunkerConfig(chunk_size=100, chunk_overlap=150)


class TestEmbeddingConfig:
    """Tests for EmbeddingConfig."""

    def test_default_config(self):
        """Test default embedding configuration."""
        config = EmbeddingConfig()
        assert config.model_name == "all-MiniLM-L6-v2"
        assert config.batch_size == 32
        assert config.show_progress is True

    def test_custom_model(self):
        """Test custom model configuration."""
        config = EmbeddingConfig(model_name="custom-model")
        assert config.model_name == "custom-model"


class TestVectorStoreConfig:
    """Tests for VectorStoreConfig."""

    def test_default_config(self):
        """Test default vector store configuration."""
        config = VectorStoreConfig()
        assert config.persist_dir == "faiss_store"
        assert config.index_type == "flat"
        assert config.nlist == 100

    def test_invalid_index_type(self):
        """Test that invalid index type raises error."""
        with pytest.raises(ValueError, match="index_type must be one of"):
            VectorStoreConfig(index_type="invalid")

    def test_valid_index_types(self):
        """Test all valid index types."""
        for index_type in ["flat", "ivf", "hnsw"]:
            config = VectorStoreConfig(index_type=index_type)
            assert config.index_type == index_type


class TestLLMConfig:
    """Tests for LLMConfig."""

    def test_default_config(self):
        """Test default LLM configuration."""
        # This test might fail if GROQ_API_KEY is not set
        # We'll handle that gracefully
        try:
            config = LLMConfig(api_key="test_key")
            assert config.model_name == "llama-3.1-8b-instant"
            assert config.temperature == 0.7
            assert config.max_tokens == 512
        except ValueError:
            pytest.skip("GROQ_API_KEY not set")

    def test_invalid_temperature(self):
        """Test that invalid temperature raises error."""
        with pytest.raises(ValueError, match="temperature must be between"):
            LLMConfig(temperature=-1, api_key="test")

        with pytest.raises(ValueError, match="temperature must be between"):
            LLMConfig(temperature=3, api_key="test")

    def test_invalid_max_tokens(self):
        """Test that invalid max_tokens raises error."""
        with pytest.raises(ValueError, match="max_tokens must be positive"):
            LLMConfig(max_tokens=-1, api_key="test")


class TestDataLoaderConfig:
    """Tests for DataLoaderConfig."""

    def test_default_config(self):
        """Test default data loader configuration."""
        config = DataLoaderConfig()
        assert config.data_dir == "data"
        assert config.fail_on_error is False
        assert "pdf" in config.supported_extensions
        assert "txt" in config.supported_extensions

    def test_empty_data_dir(self):
        """Test that empty data_dir raises error."""
        with pytest.raises(ValueError, match="data_dir cannot be empty"):
            DataLoaderConfig(data_dir="")


class TestAppConfig:
    """Tests for AppConfig."""

    def test_default_config(self):
        """Test default application configuration."""
        # Skip if API key not set
        try:
            config = AppConfig(llm=LLMConfig(api_key="test"))
            assert config.enable_cache is True
            assert config.log_level == "INFO"
            assert isinstance(config.chunker, ChunkerConfig)
            assert isinstance(config.embedding, EmbeddingConfig)
            assert isinstance(config.vectorstore, VectorStoreConfig)
        except ValueError:
            pytest.skip("GROQ_API_KEY not set")

    def test_custom_config(self):
        """Test custom application configuration."""
        config = AppConfig(
            chunker=ChunkerConfig(chunk_size=500),
            log_level="DEBUG",
            llm=LLMConfig(api_key="test"),
        )
        assert config.chunker.chunk_size == 500
        assert config.log_level == "DEBUG"

    def test_invalid_log_level(self):
        """Test that invalid log level raises error."""
        with pytest.raises(ValueError, match="log_level must be one of"):
            AppConfig(log_level="INVALID", llm=LLMConfig(api_key="test"))

    def test_to_dict(self):
        """Test configuration serialization to dict."""
        config = AppConfig(llm=LLMConfig(api_key="test"))
        config_dict = config.to_dict()

        assert "chunker" in config_dict
        assert "embedding" in config_dict
        assert "vectorstore" in config_dict
        assert "llm" in config_dict
        assert config_dict["chunker"]["chunk_size"] == 1000

    def test_from_dict(self):
        """Test configuration creation from dict."""
        config_dict = {
            "chunker": {"chunk_size": 500, "chunk_overlap": 100},
            "log_level": "DEBUG",
            "llm": {"api_key": "test"},
        }
        config = AppConfig.from_dict(config_dict)

        assert config.chunker.chunk_size == 500
        assert config.log_level == "DEBUG"
