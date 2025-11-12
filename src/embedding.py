import os
import logging
from sentence_transformers import SentenceTransformer
import numpy as np
import uuid
from typing import List, Dict

from src.exceptions import EmbeddingError, ValidationError


class EmbeddingManager:
    """
    Class to create and manage vector embeddings and store in a vector database (e.g., ChromaDB).
    """

    def __init__(
        self,
        model_name: str = None,
        collection=None,
        show_progress: bool = True
    ):
        """
        Initialize the EmbeddingManager.

        Args:
            model_name: Name of the sentence transformer model to load.
            collection: Vector database collection for storing and querying embeddings.
            show_progress: Whether to show progress bar during embedding creation

        Raises:
            EmbeddingError: If model loading fails
        """
        self.model = None
        self.model_name = model_name or os.getenv(
            "EMBEDDING_MODEL_NAME", "all-MiniLM-L6-v2"
        )
        self.collection = collection
        self.show_progress = show_progress
        self._load_model()

    def _load_model(self):
        """
        Load the sentence transformer model.

        Raises:
            EmbeddingError: If model loading fails
        """
        try:
            logging.info(f"Loading embedding model: {self.model_name}")
            self.model = SentenceTransformer(self.model_name)
            logging.info(
                f"Model loaded successfully. Embedding dimension: {self.model.get_sentence_embedding_dimension()}"
            )
        except Exception as e:
            error_msg = f"Failed to load model {self.model_name}: {str(e)}"
            logging.error(error_msg)
            raise EmbeddingError(
                error_msg,
                model_name=self.model_name,
                original_error=e
            ) from e

    def create_embeddings(self, texts: List[str]) -> np.ndarray:
        """
        Create embeddings for a list of texts.

        Args:
            texts: List of text strings to embed.

        Returns:
            Array of embeddings.

        Raises:
            ValidationError: If texts is empty or invalid
            EmbeddingError: If embedding creation fails
        """
        if not self.model:
            raise EmbeddingError(
                "Model not loaded. Cannot create embeddings.",
                model_name=self.model_name
            )

        if not texts:
            raise ValidationError("Cannot create embeddings for empty text list")

        if not isinstance(texts, list):
            raise ValidationError(f"texts must be a list, got {type(texts)}")

        # Validate all items are strings
        for i, text in enumerate(texts):
            if not isinstance(text, str):
                raise ValidationError(
                    f"All items in texts must be strings. Item at index {i} is {type(text)}"
                )

        try:
            logging.info(f"Creating embeddings for {len(texts)} texts...")
            embeddings = self.model.encode(
                texts,
                convert_to_numpy=True,
                show_progress_bar=self.show_progress
            )
            logging.info(f"Created embeddings with shape: {embeddings.shape}")
            return embeddings
        except Exception as e:
            raise EmbeddingError(
                f"Failed to create embeddings: {str(e)}",
                model_name=self.model_name,
                original_error=e
            ) from e

    def get_sentence_embedding_dimension(self) -> int:
        """
        Get the dimension of the sentence embeddings.

        Returns:
            int: Dimension of the embeddings.
        """
        return self.model.get_sentence_embedding_dimension()

    def store_embeddings(self, texts: List[str], metadatas: List[Dict]):
        """
        Store embeddings and associated metadata in the vector database.

        Args:
            texts (List[str]): List of text strings to embed and store.
            metadatas (List[Dict]): List of metadata dictionaries for each text.
        """
        if not self.collection:
            raise ValueError("Vector database collection is not initialized.")

        embeddings = self.create_embeddings(texts)
        ids = [str(uuid.uuid4()) for _ in range(len(texts))]

        try:
            self.collection.add(
                documents=texts,
                embeddings=embeddings.tolist(),
                metadatas=metadatas,
                ids=ids,
            )
            logging.info(f"Stored {len(texts)} embeddings in the vector database.")
        except Exception as e:
            logging.error(f"Failed to store embeddings: {e}")
            raise e

    def query_similar(self, query: str, top_k: int = 5) -> List[Dict]:
        """
        Query the vector database for similar documents.

        Args:
            query (str): Query string to search for similar documents.
            top_k (int): Number of top results to return.

        Returns:
            List[Dict]: List of dictionaries containing documents, metadata, and distances.
        """
        if not self.collection:
            raise ValueError("Vector database collection is not initialized.")

        query_embedding = self.create_embeddings([query])[0]

        try:
            results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=top_k,
            )
            return (
                results["documents"][0],
                results["metadatas"][0],
                results["distances"][0],
            )
        except Exception as e:
            logging.error(f"Failed to query vector database: {e}")
            raise e

    def get_model_name(self) -> str:
        """
        Get the name of the embedding model being used.

        Returns:
            str: The name of the embedding model.
        """
        return self.model_name
