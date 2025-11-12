"""
Retry logic with exponential backoff for the RAG system.

Provides decorators and utilities for retrying operations that may fail transiently.
"""

import time
import logging
from functools import wraps
from typing import Callable, Type, Tuple, Optional

logger = logging.getLogger(__name__)


def retry_with_backoff(
    max_retries: int = 3,
    base_delay: float = 1.0,
    max_delay: float = 60.0,
    exponential_base: float = 2.0,
    exceptions: Tuple[Type[Exception], ...] = (Exception,),
    on_retry: Optional[Callable] = None,
):
    """
    Decorator for retrying functions with exponential backoff.

    Args:
        max_retries: Maximum number of retry attempts
        base_delay: Initial delay between retries in seconds
        max_delay: Maximum delay between retries in seconds
        exponential_base: Base for exponential backoff calculation
        exceptions: Tuple of exceptions to catch and retry
        on_retry: Optional callback called on each retry

    Returns:
        Decorated function that retries on failure

    Example:
        >>> @retry_with_backoff(max_retries=3, base_delay=1.0)
        ... def unreliable_api_call():
        ...     return requests.get("https://api.example.com")
        >>>
        >>> result = unreliable_api_call()

    Algorithm:
        delay = min(base_delay * (exponential_base ** attempt), max_delay)
        - Attempt 0: 1.0s
        - Attempt 1: 2.0s
        - Attempt 2: 4.0s
        - Attempt 3: 8.0s
    """

    def decorator(func: Callable) -> Callable:
        @wraps(func)
        def wrapper(*args, **kwargs):
            delay = base_delay

            for attempt in range(max_retries + 1):
                try:
                    return func(*args, **kwargs)

                except exceptions as e:
                    # Last attempt - re-raise the exception
                    if attempt == max_retries:
                        logger.error(
                            f"Function {func.__name__} failed after {max_retries} retries: {e}"
                        )
                        raise

                    # Calculate next delay with exponential backoff
                    current_delay = min(delay, max_delay)

                    logger.warning(
                        f"Attempt {attempt + 1}/{max_retries} failed for {func.__name__}: {e}. "
                        f"Retrying in {current_delay:.2f}s..."
                    )

                    # Call retry callback if provided
                    if on_retry:
                        try:
                            on_retry(attempt, e, current_delay)
                        except Exception as callback_error:
                            logger.error(f"Retry callback failed: {callback_error}")

                    # Wait before retrying
                    time.sleep(current_delay)

                    # Increase delay for next attempt
                    delay *= exponential_base

            # This should never be reached, but just in case
            return func(*args, **kwargs)

        return wrapper

    return decorator


class RetryContext:
    """
    Context manager for retry logic.

    Provides a more flexible retry mechanism when decorators aren't suitable.

    Example:
        >>> retry_ctx = RetryContext(max_retries=3, base_delay=1.0)
        >>> for attempt in retry_ctx:
        ...     try:
        ...         result = unreliable_operation()
        ...         break  # Success
        ...     except SomeException as e:
        ...         if not retry_ctx.should_retry(e):
        ...             raise
    """

    def __init__(
        self,
        max_retries: int = 3,
        base_delay: float = 1.0,
        max_delay: float = 60.0,
        exponential_base: float = 2.0,
        exceptions: Tuple[Type[Exception], ...] = (Exception,),
    ):
        """
        Initialize retry context.

        Args:
            max_retries: Maximum number of retry attempts
            base_delay: Initial delay between retries in seconds
            max_delay: Maximum delay between retries in seconds
            exponential_base: Base for exponential backoff calculation
            exceptions: Tuple of exceptions to catch and retry
        """
        self.max_retries = max_retries
        self.base_delay = base_delay
        self.max_delay = max_delay
        self.exponential_base = exponential_base
        self.exceptions = exceptions
        self.attempt = 0
        self.delay = base_delay

    def __iter__(self):
        """Make the context iterable."""
        return self

    def __next__(self):
        """Get next retry attempt."""
        if self.attempt > self.max_retries:
            raise StopIteration

        attempt = self.attempt
        self.attempt += 1
        return attempt

    def should_retry(self, exception: Exception) -> bool:
        """
        Check if the exception should trigger a retry.

        Args:
            exception: Exception that was raised

        Returns:
            True if should retry, False otherwise
        """
        if not isinstance(exception, self.exceptions):
            return False

        if self.attempt > self.max_retries:
            return False

        return True

    def wait(self):
        """Wait before next retry with exponential backoff."""
        current_delay = min(self.delay, self.max_delay)

        logger.info(
            f"Waiting {current_delay:.2f}s before retry "
            f"(attempt {self.attempt}/{self.max_retries})"
        )

        time.sleep(current_delay)
        self.delay *= self.exponential_base


def retry_on_exception(
    func: Callable,
    max_retries: int = 3,
    base_delay: float = 1.0,
    exceptions: Tuple[Type[Exception], ...] = (Exception,),
    *args,
    **kwargs,
):
    """
    Functional approach to retrying operations.

    Use this when you can't use the decorator (e.g., lambda functions).

    Args:
        func: Function to retry
        max_retries: Maximum number of retry attempts
        base_delay: Initial delay between retries in seconds
        exceptions: Tuple of exceptions to catch and retry
        *args: Arguments to pass to func
        **kwargs: Keyword arguments to pass to func

    Returns:
        Result of func

    Raises:
        Last exception if all retries fail

    Example:
        >>> result = retry_on_exception(
        ...     lambda: api.get_data(),
        ...     max_retries=3,
        ...     exceptions=(RequestException,)
        ... )
    """
    retry_ctx = RetryContext(max_retries=max_retries, base_delay=base_delay, exceptions=exceptions)

    last_exception = None

    for attempt in retry_ctx:
        try:
            return func(*args, **kwargs)
        except exceptions as e:
            last_exception = e
            if retry_ctx.should_retry(e):
                logger.warning(f"Attempt {attempt + 1} failed: {e}")
                retry_ctx.wait()
            else:
                raise

    # If we exhausted retries, raise the last exception
    if last_exception:
        raise last_exception


# Predefined retry strategies
def retry_llm_call(func: Callable) -> Callable:
    """
    Retry decorator specifically for LLM API calls.

    Configured with settings appropriate for API rate limits and transient failures.
    """
    return retry_with_backoff(
        max_retries=3,
        base_delay=2.0,
        max_delay=30.0,
        exponential_base=2.0,
        exceptions=(Exception,),  # Catch all but could be more specific
    )(func)


def retry_embedding_creation(func: Callable) -> Callable:
    """
    Retry decorator for embedding creation.

    Configured for operations that might fail due to memory or model issues.
    """
    return retry_with_backoff(
        max_retries=2,
        base_delay=1.0,
        max_delay=10.0,
        exponential_base=2.0,
        exceptions=(Exception,),
    )(func)


def retry_file_operation(func: Callable) -> Callable:
    """
    Retry decorator for file operations.

    Configured for operations that might fail due to I/O issues.
    """
    return retry_with_backoff(
        max_retries=3,
        base_delay=0.5,
        max_delay=5.0,
        exponential_base=2.0,
        exceptions=(IOError, OSError),
    )(func)
