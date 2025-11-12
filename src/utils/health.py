"""
Health check system for the RAG application.

Provides health monitoring for all critical components.
"""

import logging
from dataclasses import dataclass, field
from typing import Dict, Any, Optional
from datetime import datetime

logger = logging.getLogger(__name__)


@dataclass
class HealthStatus:
    """
    Health status for a component or the entire system.

    Attributes:
        healthy: Overall health status
        components: Health status of individual components
        message: Summary message
        details: Additional details about health status
        timestamp: When the health check was performed
    """

    healthy: bool
    components: Dict[str, bool] = field(default_factory=dict)
    message: str = ""
    details: Dict[str, Any] = field(default_factory=dict)
    timestamp: str = field(default_factory=lambda: datetime.utcnow().isoformat())

    def to_dict(self) -> Dict[str, Any]:
        """Convert health status to dictionary."""
        return {
            "healthy": self.healthy,
            "components": self.components,
            "message": self.message,
            "details": self.details,
            "timestamp": self.timestamp,
        }


class HealthChecker:
    """
    Health checker for RAG system components.

    Checks the health of vector store, embedding manager, and LLM.
    """

    def __init__(
        self,
        vector_store=None,
        embedding_manager=None,
        llm=None,
        data_loader=None,
    ):
        """
        Initialize health checker.

        Args:
            vector_store: FaissVectorStore instance
            embedding_manager: EmbeddingManager instance
            llm: LLM instance (ChatGroq)
            data_loader: DataLoader instance
        """
        self.vector_store = vector_store
        self.embedding_manager = embedding_manager
        self.llm = llm
        self.data_loader = data_loader

    def check_health(self) -> HealthStatus:
        """
        Perform comprehensive health check.

        Returns:
            HealthStatus with results for all components

        Example:
            >>> checker = HealthChecker(vector_store, embedding_manager, llm)
            >>> status = checker.check_health()
            >>> if status.healthy:
            ...     print("System healthy")
        """
        components = {}
        details = {}

        # Check each component
        if self.vector_store:
            components["vector_store"] = self._check_vector_store()
            details["vector_store"] = self._get_vector_store_details()

        if self.embedding_manager:
            components["embedding_manager"] = self._check_embedding_manager()
            details["embedding_manager"] = self._get_embedding_manager_details()

        if self.llm:
            components["llm"] = self._check_llm()
            details["llm"] = {"available": components.get("llm", False)}

        if self.data_loader:
            components["data_loader"] = self._check_data_loader()
            details["data_loader"] = self._get_data_loader_details()

        # Overall health is True if all components are healthy
        healthy = all(components.values()) if components else False

        # Generate message
        if healthy:
            message = "All systems operational"
        else:
            unhealthy = [name for name, status in components.items() if not status]
            message = f"Unhealthy components: {', '.join(unhealthy)}"

        return HealthStatus(
            healthy=healthy, components=components, message=message, details=details
        )

    def _check_vector_store(self) -> bool:
        """
        Check vector store health.

        Returns:
            True if healthy, False otherwise
        """
        try:
            if self.vector_store is None:
                return False

            # Check if index exists
            if self.vector_store.index is None:
                logger.warning("Vector store index is not initialized")
                return False

            # Check if index has vectors
            if self.vector_store.index.ntotal == 0:
                logger.warning("Vector store index is empty")
                return False

            return True

        except Exception as e:
            logger.error(f"Vector store health check failed: {e}")
            return False

    def _check_embedding_manager(self) -> bool:
        """
        Check embedding manager health.

        Returns:
            True if healthy, False otherwise
        """
        try:
            if self.embedding_manager is None:
                return False

            # Check if model is loaded
            if self.embedding_manager.model is None:
                logger.warning("Embedding model is not loaded")
                return False

            # Test embedding creation with simple text
            test_text = ["health check"]
            embeddings = self.embedding_manager.create_embeddings(test_text)

            # Check if embeddings were created
            if embeddings is None or len(embeddings) == 0:
                logger.warning("Failed to create test embeddings")
                return False

            return True

        except Exception as e:
            logger.error(f"Embedding manager health check failed: {e}")
            return False

    def _check_llm(self) -> bool:
        """
        Check LLM health.

        Returns:
            True if healthy, False otherwise
        """
        try:
            if self.llm is None:
                return False

            # For now, just check if LLM object exists
            # Could add a test query here, but that might be expensive
            return True

        except Exception as e:
            logger.error(f"LLM health check failed: {e}")
            return False

    def _check_data_loader(self) -> bool:
        """
        Check data loader health.

        Returns:
            True if healthy, False otherwise
        """
        try:
            if self.data_loader is None:
                return False

            # Check if data directory exists
            from pathlib import Path

            data_path = Path(self.data_loader.data_dir)
            if not data_path.exists():
                logger.warning(f"Data directory does not exist: {data_path}")
                return False

            return True

        except Exception as e:
            logger.error(f"Data loader health check failed: {e}")
            return False

    def _get_vector_store_details(self) -> Dict[str, Any]:
        """Get detailed information about vector store."""
        if not self.vector_store:
            return {}

        try:
            return {
                "index_type": "FAISS",
                "total_vectors": (
                    self.vector_store.index.ntotal if self.vector_store.index else 0
                ),
                "metadata_count": len(self.vector_store.metadata),
                "persist_dir": self.vector_store.persist_dir,
            }
        except Exception as e:
            logger.error(f"Failed to get vector store details: {e}")
            return {"error": str(e)}

    def _get_embedding_manager_details(self) -> Dict[str, Any]:
        """Get detailed information about embedding manager."""
        if not self.embedding_manager:
            return {}

        try:
            return {
                "model_name": self.embedding_manager.model_name,
                "embedding_dimension": (
                    self.embedding_manager.get_sentence_embedding_dimension()
                    if self.embedding_manager.model
                    else None
                ),
                "model_loaded": self.embedding_manager.model is not None,
            }
        except Exception as e:
            logger.error(f"Failed to get embedding manager details: {e}")
            return {"error": str(e)}

    def _get_data_loader_details(self) -> Dict[str, Any]:
        """Get detailed information about data loader."""
        if not self.data_loader:
            return {}

        try:
            from pathlib import Path

            data_path = Path(self.data_loader.data_dir)
            return {
                "data_dir": str(data_path),
                "exists": data_path.exists(),
                "fail_on_error": self.data_loader.fail_on_error,
            }
        except Exception as e:
            logger.error(f"Failed to get data loader details: {e}")
            return {"error": str(e)}


def quick_health_check(vector_store=None, embedding_manager=None) -> bool:
    """
    Quick health check that returns boolean.

    Useful for simple health checks without detailed information.

    Args:
        vector_store: FaissVectorStore instance
        embedding_manager: EmbeddingManager instance

    Returns:
        True if system is healthy, False otherwise

    Example:
        >>> if quick_health_check(vector_store, embedding_manager):
        ...     print("System ready")
    """
    checker = HealthChecker(
        vector_store=vector_store, embedding_manager=embedding_manager
    )
    status = checker.check_health()
    return status.healthy
