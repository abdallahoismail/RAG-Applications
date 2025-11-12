"""
Query rewriting module for RAG system.

This module provides query rewriting functionality to improve retrieval quality
by optimizing user queries before they are sent to the retrieval pipeline.
"""

import logging
from langchain_groq import ChatGroq
from src.exceptions import ValidationError
from src.utils.retry import retry_with_backoff

logger = logging.getLogger(__name__)


class QueryRewriter:
    """
    Rewrites user queries to optimize them for search.

    Uses an LLM to analyze and improve queries by:
    - Clarifying ambiguous phrases
    - Using field-specific terminology
    - Adding relevant synonyms
    - Removing unnecessary information
    """

    def __init__(
        self,
        llm: ChatGroq,
        system_prompt: str,
        temperature: float = 0.3,
        max_tokens: int = 150,
        enabled: bool = True,
    ):
        """
        Initialize the query rewriter.

        Args:
            llm: ChatGroq LLM instance to use for rewriting
            system_prompt: System prompt to guide query rewriting
            temperature: LLM temperature (lower = more focused)
            max_tokens: Maximum tokens for rewritten query
            enabled: Whether query rewriting is enabled

        Raises:
            ValidationError: If parameters are invalid
        """
        if not llm:
            raise ValidationError("LLM instance is required")

        if not system_prompt or not system_prompt.strip():
            raise ValidationError("system_prompt cannot be empty")

        if not 0 <= temperature <= 2:
            raise ValidationError(f"temperature must be between 0 and 2, got {temperature}")

        if max_tokens <= 0:
            raise ValidationError(f"max_tokens must be positive, got {max_tokens}")

        self.llm = llm
        self.system_prompt = system_prompt
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.enabled = enabled

        logger.info(
            f"Initialized QueryRewriter (enabled={enabled}, temp={temperature}, "
            f"max_tokens={max_tokens})"
        )

    @retry_with_backoff(max_retries=3, base_delay=1.0, max_delay=10.0)
    def _rewrite_with_retry(self, query: str) -> str:
        """
        Rewrite query with retry logic.

        Args:
            query: Original user query

        Returns:
            Rewritten query

        Raises:
            Exception: If all retries fail
        """
        # Create prompt with system instructions and user query
        prompt = f"{self.system_prompt}\n\nUser prompt: {query}"

        # Call LLM with specific parameters for query rewriting
        response = self.llm.invoke(
            prompt,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )

        return response.content.strip()

    def rewrite(self, query: str) -> str:
        """
        Rewrite a user query to optimize it for search.

        If rewriting is disabled, returns the original query unchanged.
        If rewriting fails, logs a warning and returns the original query.

        Args:
            query: Original user query

        Returns:
            Rewritten query (or original if disabled/failed)

        Raises:
            ValidationError: If query is empty
        """
        if not query or not query.strip():
            raise ValidationError("query cannot be empty")

        # If rewriting is disabled, return original query
        if not self.enabled:
            logger.debug("Query rewriting is disabled, using original query")
            return query

        try:
            logger.info(f"Rewriting query: '{query[:100]}...'")

            # Rewrite the query
            rewritten_query = self._rewrite_with_retry(query)

            # Validate rewritten query
            if not rewritten_query or not rewritten_query.strip():
                logger.warning("Rewritten query is empty, using original query")
                return query

            logger.info(f"Rewritten query: '{rewritten_query[:100]}...'")

            # Log the rewrite for analysis
            if query != rewritten_query:
                logger.debug(
                    f"Query rewrite:\n  Original: {query}\n  Rewritten: {rewritten_query}"
                )
            else:
                logger.debug("Query unchanged after rewriting")

            return rewritten_query

        except ValidationError:
            raise
        except Exception as e:
            logger.warning(
                f"Query rewriting failed: {e}. Using original query.",
                exc_info=True,
            )
            # Fallback to original query on failure
            return query

    def rewrite_batch(self, queries: list[str]) -> list[str]:
        """
        Rewrite multiple queries.

        Args:
            queries: List of user queries

        Returns:
            List of rewritten queries

        Raises:
            ValidationError: If queries list is invalid
        """
        if not queries:
            raise ValidationError("queries list cannot be empty")

        rewritten = []
        for query in queries:
            try:
                rewritten.append(self.rewrite(query))
            except Exception as e:
                logger.error(f"Failed to rewrite query '{query}': {e}")
                rewritten.append(query)  # Fallback to original

        return rewritten


# Example usage
if __name__ == "__main__":
    import os
    from dotenv import load_dotenv

    load_dotenv()

    # Initialize LLM
    groq_api_key = os.getenv("GROQ_API_KEY")
    llm = ChatGroq(api_key=groq_api_key, model="llama-3.1-8b-instant")

    # Create query rewriter
    system_prompt = """The following prompt was submitted by a user in order to query a database of documents. Rewrite the prompt to optimize it for searching the database by doing the following:
- Clarify ambiguous phrases
- Use field-specific terminology where applicable
- Add synonyms that increase odds of finding matching documents
- Remove unnecessary or distracting information

Return ONLY the rewritten query without any explanations or additional text."""

    rewriter = QueryRewriter(
        llm=llm,
        system_prompt=system_prompt,
        temperature=0.3,
        max_tokens=150,
        enabled=True,
    )

    # Test query rewriting
    test_queries = [
        "what is attention?",
        "how does git work",
        "tell me about embeddings",
    ]

    print("Query Rewriting Examples:\n")
    for query in test_queries:
        rewritten = rewriter.rewrite(query)
        print(f"Original:  {query}")
        print(f"Rewritten: {rewritten}\n")
