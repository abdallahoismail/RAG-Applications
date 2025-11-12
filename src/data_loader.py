# import pandas as pd

from pathlib import Path
from typing import List, Any, Tuple
import logging

from langchain_community.document_loaders import PyPDFLoader, TextLoader, CSVLoader
from langchain_community.document_loaders import Docx2txtLoader
from langchain_community.document_loaders.excel import UnstructuredExcelLoader
from langchain_community.document_loaders import JSONLoader

from src.exceptions import DocumentLoadError, ValidationError


class DataLoader:
    def __init__(self, data_dir: str, fail_on_error: bool = False):
        """
        Initialize the DataLoader.

        Args:
            data_dir: Directory containing documents to load
            fail_on_error: If True, raise exception on first error;
                          if False, log errors and continue

        Raises:
            ValidationError: If data_dir is invalid
        """
        self.data_dir = data_dir
        self.fail_on_error = fail_on_error
        self._validate_directory()

    def _validate_directory(self):
        """
        Validate that the data directory exists and is accessible.

        Raises:
            ValidationError: If directory doesn't exist or is not a directory
        """
        if not self.data_dir:
            raise ValidationError("data_dir cannot be empty")

        data_path = Path(self.data_dir).resolve()

        if not data_path.exists():
            raise ValidationError(
                f"Data directory does not exist: {data_path}"
            )

        if not data_path.is_dir():
            raise ValidationError(
                f"Path is not a directory: {data_path}"
            )

    def load_documents(self) -> List[Any]:
        """
        Load all supported files from the data directory and convert to LangChain document structure.

        Returns:
            List of loaded documents

        Raises:
            DocumentLoadError: If fail_on_error=True and a document fails to load
        """
        data_path = Path(self.data_dir).resolve()
        logging.info(f"Loading documents from: {data_path}")
        documents = []
        errors = []

        loaders = {
            "pdf": PyPDFLoader,
            "txt": TextLoader,
            "csv": CSVLoader,
            "xlsx": UnstructuredExcelLoader,
            "docx": Docx2txtLoader,
            "json": JSONLoader,
        }

        for ext, loader_class in loaders.items():
            files = list(data_path.glob(f"**/*.{ext}"))
            logging.debug(
                f"Found {len(files)} {ext.upper()} files: {[str(f) for f in files]}"
            )
            for file in files:
                logging.debug(f"Loading {ext.upper()}: {file}")
                try:
                    loader = loader_class(str(file))
                    loaded = loader.load()

                    if not loaded:
                        logging.warning(f"No content loaded from {file.name}")
                        continue

                    logging.info(
                        f"✓ Loaded {len(loaded)} documents from {file.name}"
                    )
                    documents.extend(loaded)

                except Exception as e:
                    error_msg = f"Failed to load {file.name}: {str(e)}"
                    logging.error(f"✗ {error_msg}")
                    errors.append((file, e))

                    if self.fail_on_error:
                        raise DocumentLoadError(
                            error_msg,
                            file_path=str(file),
                            original_error=e
                        )

        # Log summary
        if errors:
            logging.warning(
                f"Loaded {len(documents)} documents with {len(errors)} failures"
            )
        else:
            logging.info(f"Successfully loaded {len(documents)} documents")

        # Check if we got any documents
        if not documents and errors:
            raise DocumentLoadError(
                f"Failed to load all {len(errors)} documents. No documents available."
            )

        return documents

    def load_documents_streaming(self, batch_size: int = 100):
        """
        Generator for streaming document loading in batches.
        Useful for large datasets that don't fit in memory.

        Args:
            batch_size: Number of documents per batch

        Yields:
            Batches of documents

        Example:
            >>> loader = DataLoader("data")
            >>> for batch in loader.load_documents_streaming(batch_size=50):
            ...     process_batch(batch)
        """
        data_path = Path(self.data_dir).resolve()
        logging.info(f"Streaming documents from: {data_path}")

        batch = []
        total_processed = 0
        errors = 0

        loaders = {
            "pdf": PyPDFLoader,
            "txt": TextLoader,
            "csv": CSVLoader,
            "xlsx": UnstructuredExcelLoader,
            "docx": Docx2txtLoader,
            "json": JSONLoader,
        }

        for ext, loader_class in loaders.items():
            files = list(data_path.glob(f"**/*.{ext}"))

            for file in files:
                try:
                    loader = loader_class(str(file))
                    loaded = loader.load()

                    if not loaded:
                        logging.warning(f"No content loaded from {file.name}")
                        continue

                    batch.extend(loaded)

                    # Yield when batch is full
                    while len(batch) >= batch_size:
                        yield_batch = batch[:batch_size]
                        batch = batch[batch_size:]
                        total_processed += len(yield_batch)
                        logging.info(f"Yielded batch of {len(yield_batch)} documents (total: {total_processed})")
                        yield yield_batch

                except Exception as e:
                    error_msg = f"Failed to load {file.name}: {str(e)}"
                    logging.error(f"✗ {error_msg}")
                    errors += 1

                    if self.fail_on_error:
                        raise DocumentLoadError(
                            error_msg,
                            file_path=str(file),
                            original_error=e
                        )

        # Yield remaining documents
        if batch:
            total_processed += len(batch)
            logging.info(f"Yielded final batch of {len(batch)} documents (total: {total_processed})")
            yield batch

        logging.info(f"Streaming completed: {total_processed} documents processed, {errors} errors")
