import os
import faiss
import numpy as np
import pickle
import logging
from typing import List, Dict, Any, Iterator
from pathlib import Path

from src.embedding import EmbeddingManager
from src.chunker import DocumentChunker
from src.data_loader import DataLoader
from src.exceptions import VectorStoreError, ValidationError


class FaissVectorStore:
    def __init__(
        self,
        persist_dir: str = "faiss_store",
        embedding_manager: EmbeddingManager = None,
        chunker: DocumentChunker = None,
    ):
        """
        Initialize the FaissVectorStore.

        Args:
            persist_dir (str): Directory to save/load the FAISS index and metadata.
            embedding_manager (EmbeddingManager): Instance of EmbeddingManager for embedding generation.
            chunker (DocumentChunker): Instance of DocumentChunker for document chunking.
        """
        self.persist_dir = persist_dir
        os.makedirs(self.persist_dir, exist_ok=True)
        self.index = None
        self.metadata = []
        self.embedding_manager = embedding_manager or EmbeddingManager()
        self.chunker = chunker or DocumentChunker()
        logging.info(f"[INFO] Initialized FaissVectorStore with persist_dir: {persist_dir}")

    def build_from_documents(self, documents: List[Any]):
        """
        Build the vector store from raw documents.

        Args:
            documents: List of documents to process.

        Raises:
            ValidationError: If documents is empty or invalid
            VectorStoreError: If building fails
        """
        if not documents:
            raise ValidationError("Cannot build vector store from empty document list")

        try:
            logging.info(f"Building vector store from {len(documents)} raw documents...")
            chunks = self.chunker.chunk_documents(documents)

            if not chunks:
                raise VectorStoreError("No chunks created from documents")

            texts = [chunk.page_content for chunk in chunks]
            embeddings = self.embedding_manager.create_embeddings(texts)
            metadatas = [{"text": chunk.page_content} for chunk in chunks]
            self.add_embeddings(np.array(embeddings).astype("float32"), metadatas)
            self.save()
            logging.info(f"Vector store built and saved to {self.persist_dir}")
        except (ValidationError, VectorStoreError):
            raise
        except Exception as e:
            logging.error(f"Failed to build vector store: {e}")
            raise VectorStoreError(f"Failed to build vector store: {str(e)}") from e

    def build_from_documents_streaming(
        self, document_stream: Iterator[List[Any]], save_interval: int = 5
    ):
        """
        Build the vector store incrementally from a document stream.
        Useful for large datasets that don't fit in memory.

        Args:
            document_stream: Generator yielding batches of documents
            save_interval: Save index after processing this many batches

        Raises:
            VectorStoreError: If building fails

        Example:
            >>> loader = DataLoader("data")
            >>> stream = loader.load_documents_streaming(batch_size=100)
            >>> vector_store.build_from_documents_streaming(stream)
        """
        try:
            total_processed = 0
            batch_count = 0

            logging.info("Building vector store from document stream...")

            for batch in document_stream:
                if not batch:
                    continue

                # Process batch
                chunks = self.chunker.chunk_documents(batch)
                if not chunks:
                    logging.warning(f"No chunks created from batch {batch_count + 1}")
                    continue

                texts = [chunk.page_content for chunk in chunks]
                embeddings = self.embedding_manager.create_embeddings(texts)
                metadatas = [{"text": chunk.page_content} for chunk in chunks]

                self.add_embeddings(np.array(embeddings).astype("float32"), metadatas)

                total_processed += len(batch)
                batch_count += 1

                # Periodic save
                if batch_count % save_interval == 0:
                    self.save()
                    logging.info(
                        f"Processed {batch_count} batches ({total_processed} documents), "
                        f"saved checkpoint"
                    )

            # Final save
            self.save()
            logging.info(
                f"Vector store built from stream: {batch_count} batches, "
                f"{total_processed} documents, {self.index.ntotal} vectors"
            )

        except Exception as e:
            logging.error(f"Failed to build vector store from stream: {e}")
            raise VectorStoreError(f"Failed to build vector store from stream: {str(e)}") from e

    def add_embeddings(self, embeddings: np.ndarray, metadatas: List[Dict[str, Any]] = None):
        """
        Add embeddings and metadata to the FAISS index.

        Args:
            embeddings (np.ndarray): Array of embeddings to add.
            metadatas (List[Dict[str, Any]]): List of metadata dictionaries.
        """
        try:
            dim = embeddings.shape[1]
            if self.index is None:
                self.index = faiss.IndexFlatL2(dim)
            self.index.add(embeddings)
            if metadatas:
                self.metadata.extend(metadatas)
            logging.info(f"[INFO] Added {embeddings.shape[0]} vectors to Faiss index.")
        except Exception as e:
            logging.error(f"[ERROR] Failed to add embeddings: {e}")
            raise e

    def save(self):
        """
        Save the FAISS index and metadata to disk.
        """
        try:
            faiss_path = os.path.join(self.persist_dir, "faiss.index")
            meta_path = os.path.join(self.persist_dir, "metadata.pkl")
            faiss.write_index(self.index, faiss_path)
            with open(meta_path, "wb") as f:
                pickle.dump(self.metadata, f)
            logging.info(f"[INFO] Saved Faiss index and metadata to {self.persist_dir}")
        except Exception as e:
            logging.error(f"[ERROR] Failed to save Faiss index and metadata: {e}")
            raise e

    def load(self):
        """
        Load the FAISS index and metadata from disk.
        """
        try:
            faiss_path = os.path.join(self.persist_dir, "faiss.index")
            meta_path = os.path.join(self.persist_dir, "metadata.pkl")
            self.index = faiss.read_index(faiss_path)
            with open(meta_path, "rb") as f:
                self.metadata = pickle.load(f)
            logging.info(f"[INFO] Loaded Faiss index and metadata from {self.persist_dir}")
        except Exception as e:
            logging.error(f"[ERROR] Failed to load Faiss index and metadata: {e}")
            raise e

    def search(self, query_embedding: np.ndarray, top_k: int = 5) -> List[Dict[str, Any]]:
        """
        Search the FAISS index for similar embeddings.

        Args:
            query_embedding (np.ndarray): Query embedding.
            top_k (int): Number of top results to return.

        Returns:
            List[Dict[str, Any]]: List of search results with metadata and distances.
        """
        if self.index is None:
            raise ValueError(
                "FAISS index is not initialized. Please build or load the index before searching."
            )

        try:
            distances, indices = self.index.search(query_embedding, top_k)
            results = []
            for idx, dist in zip(indices[0], distances[0]):
                meta = self.metadata[idx] if idx < len(self.metadata) else None
                results.append({"index": idx, "distance": dist, "metadata": meta})
            return results
        except Exception as e:
            logging.error(f"[ERROR] Failed to search Faiss index: {e}")
            raise e

    def query(self, query_text: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """
        Query the vector store with a text query.

        Args:
            query_text: Query string.
            top_k: Number of top results to return.

        Returns:
            List of search results with metadata and distances.

        Raises:
            ValidationError: If query_text is empty or top_k is invalid
            VectorStoreError: If index not initialized or query fails
        """
        if not query_text or not query_text.strip():
            raise ValidationError("query_text cannot be empty")

        if top_k <= 0:
            raise ValidationError(f"top_k must be positive, got {top_k}")

        if self.index is None:
            raise VectorStoreError(
                "FAISS index is not initialized. Please build or load the index before querying."
            )

        try:
            logging.info(f"Querying vector store for: '{query_text[:100]}...'")
            query_emb = self.embedding_manager.create_embeddings([query_text]).astype("float32")
            return self.search(query_emb, top_k=top_k)
        except (ValidationError, VectorStoreError):
            raise
        except Exception as e:
            logging.error(f"Failed to query vector store: {e}")
            raise VectorStoreError(f"Failed to query vector store: {str(e)}") from e


if __name__ == "__main__":
    # Load documents
    data_loader = DataLoader(data_dir="data")
    documents = data_loader.load_documents()

    # Initialize components
    embedding_manager = EmbeddingManager()
    chunker = DocumentChunker()
    vector_store = FaissVectorStore(embedding_manager=embedding_manager, chunker=chunker)

    # Build vector store
    vector_store.build_from_documents(documents)

    # Query the vector store
    results = vector_store.query("What is attention mechanism?", top_k=3)
    print(results)
