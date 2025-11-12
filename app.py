import logging
from dotenv import load_dotenv
from src.config import (
    AppConfig,
    ChunkerConfig,
    EmbeddingConfig,
    VectorStoreConfig,
    LLMConfig,
    DataLoaderConfig,
    SearchConfig,
    QueryRewriterConfig,
    RerankConfig,
)
from src.data_loader import DataLoader
from src.chunker import DocumentChunker
from src.embedding import EmbeddingManager
from src.vector_store import FaissVectorStore
from src.search import RAGSearch
from src.query_rewriter import QueryRewriter
from src.reranker import RerankingManager
from src.exceptions import RAGException
from src.utils.logging_config import setup_logging, get_logger
from src.utils.health import HealthChecker
from langchain_groq import ChatGroq


def main():
    """Main application entry point."""
    # Load environment variables
    load_dotenv()

    # Initialize configuration
    # You can customize config here or load from a file
    config = AppConfig(
        data_loader=DataLoaderConfig(data_dir="data", fail_on_error=False),
        chunker=ChunkerConfig(chunk_size=1000, chunk_overlap=200),
        embedding=EmbeddingConfig(),
        vectorstore=VectorStoreConfig(persist_dir="faiss_store"),
        llm=LLMConfig(),
        search=SearchConfig(search_type="hybrid", top_k=5, rrf_k=60),  # Hybrid search
        query_rewriter=QueryRewriterConfig(
            enable_rewriting=True,  # Enable query rewriting
            temperature=0.3,  # Lower temperature for focused rewrites
            max_tokens=150,  # Max tokens for rewritten query
        ),
        rerank=RerankConfig(
            enable_reranking=True,
            provider="cohere",
            model_name="rerank-english-v3.0",
            retrieval_k=100,  # Retrieve top 100 candidates
            final_k=10,  # Rerank to top 10
        ),
        log_level="INFO",
    )

    # Setup enhanced logging with file output
    setup_logging(
        log_level=config.log_level,
        log_dir="logs",
        log_to_file=True,
        log_to_console=True,
        structured=False,  # Set to True for JSON logs
    )

    logger = get_logger(__name__)
    logger.info("Starting the RAG pipeline")
    logger.info("Configuration loaded", config=config.to_dict())

    try:
        # Step 1: Load documents
        logging.info("Loading documents from the data directory.")
        loader = DataLoader(
            data_dir=config.data_loader.data_dir, fail_on_error=config.data_loader.fail_on_error
        )
        all_documents = loader.load_documents()
        logging.info(f"Total documents loaded: {len(all_documents)}")

        # Step 2: Initialize chunker and embedding manager
        logging.info("Initializing chunker and embedding manager.")
        chunker = DocumentChunker(
            chunk_size=config.chunker.chunk_size,
            chunk_overlap=config.chunker.chunk_overlap,
            separators=config.chunker.separators,
        )
        embedding_manager = EmbeddingManager(
            model_name=config.embedding.model_name, show_progress=config.embedding.show_progress
        )

        # Step 3: Initialize vector store
        logging.info("Initializing the vector store.")
        vector_store = FaissVectorStore(
            persist_dir=config.vectorstore.persist_dir,
            embedding_manager=embedding_manager,
            chunker=chunker,
        )

        # Step 4: Build or Load Vector Store
        logging.info("Checking if FAISS index exists.")
        try:
            vector_store.load()
            logging.info("FAISS index loaded successfully.")
        except Exception as e:
            logging.warning(
                f"Could not load FAISS index: {e}. Building the vector store from documents."
            )
            vector_store.build_from_documents(all_documents)

        # Step 5: Initialize query rewriter if enabled
        query_rewriter = None
        if config.query_rewriter.enable_rewriting:
            logging.info("Initializing query rewriter")
            try:
                # Create LLM instance for query rewriting
                rewriter_llm = ChatGroq(
                    api_key=config.llm.api_key,
                    model=config.llm.model_name,
                )

                query_rewriter = QueryRewriter(
                    llm=rewriter_llm,
                    system_prompt=config.query_rewriter.system_prompt,
                    temperature=config.query_rewriter.temperature,
                    max_tokens=config.query_rewriter.max_tokens,
                    enabled=config.query_rewriter.enable_rewriting,
                )
                logger.info(
                    f"✓ Query rewriter initialized (temp={config.query_rewriter.temperature}, "
                    f"max_tokens={config.query_rewriter.max_tokens})"
                )
            except Exception as e:
                logger.warning(f"Failed to initialize query rewriter: {e}. Continuing without query rewriting.")
                config.query_rewriter.enable_rewriting = False

        # Step 6: Initialize reranker if enabled
        reranker = None
        if config.rerank.enable_reranking:
            logging.info(f"Initializing reranker: {config.rerank.provider}")
            try:
                reranker = RerankingManager(
                    provider=config.rerank.provider,
                    api_key=config.rerank.api_key,
                    model_name=config.rerank.model_name,
                    top_n=config.rerank.final_k,
                )
                logger.info(
                    f"✓ Reranker initialized: {config.rerank.provider} ({config.rerank.model_name})"
                )
            except Exception as e:
                logger.warning(f"Failed to initialize reranker: {e}. Continuing without reranking.")
                config.rerank.enable_reranking = False

        # Step 7: Initialize RAGSearch with hybrid search, query rewriting, and reranking
        logging.info("Initializing the RAGSearch system with hybrid search.")
        rag_search = RAGSearch(
            embedding_manager=embedding_manager,
            chunker=chunker,
            vectorstore=vector_store,
            llm_model=config.llm.model_name,
            search_type=config.search.search_type,
            rrf_k=config.search.rrf_k,
            query_rewriter=query_rewriter,
            reranker=reranker,
            enable_reranking=config.rerank.enable_reranking,
        )

        # Step 8: Build BM25 index if using hybrid or BM25 search
        if config.search.search_type in ["hybrid", "bm25"]:
            logging.info("Building BM25 index for keyword search.")
            rag_search.build_bm25_index(all_documents)
            logging.info("BM25 index built successfully.")

        # Step 9: Perform health check
        logger.info("Performing system health check")
        health_checker = HealthChecker(
            vector_store=vector_store,
            embedding_manager=embedding_manager,
            llm=rag_search.llm,
            data_loader=loader,
        )
        health_status = health_checker.check_health()

        if health_status.healthy:
            logger.info("✓ All systems healthy", details=health_status.details)
        else:
            logger.warning(
                f"⚠ Health check issues: {health_status.message}",
                components=health_status.components,
            )

        # Step 10: Query the RAG system with query rewriting, hybrid search, and reranking
        query = "what is the attention mechanism?"

        # Determine top_k based on reranking configuration
        if config.rerank.enable_reranking:
            final_k = config.rerank.final_k
            retrieval_k = config.rerank.retrieval_k
            logger.info(
                "Querying the RAG system with query rewriting and reranking",
                query=query,
                retrieval_k=retrieval_k,
                final_k=final_k,
                search_type=config.search.search_type,
            )
            summary = rag_search.search_and_summarize(
                query,
                top_k=final_k,
                search_type=config.search.search_type,
                retrieval_k=retrieval_k,
            )
        else:
            logger.info(
                "Querying the RAG system",
                query=query,
                top_k=config.search.top_k,
                search_type=config.search.search_type,
            )
            summary = rag_search.search_and_summarize(
                query, top_k=config.search.top_k, search_type=config.search.search_type
            )

        # Step 11: Output the summary
        logger.info("Query completed successfully")
        print("\n" + "=" * 80)
        print(f"Query: {query}")
        print(f"Search Type: {config.search.search_type}")
        print(f"Query Rewriting: {'Enabled' if config.query_rewriter.enable_rewriting else 'Disabled'}")
        if config.rerank.enable_reranking:
            print(f"Reranking: Enabled ({config.rerank.provider})")
            print(f"Retrieval Pipeline: Top {config.rerank.retrieval_k} → Reranked to Top {config.rerank.final_k}")
        else:
            print("Reranking: Disabled")
        print("=" * 80)
        print(f"Summary:\n{summary}")
        print("=" * 80 + "\n")

        logger.info("RAG pipeline completed successfully")

    except RAGException as e:
        logging.error(f"RAG pipeline failed: {e}")
        raise
    except Exception as e:
        logging.error(f"Unexpected error: {e}")
        raise


if __name__ == "__main__":
    main()
