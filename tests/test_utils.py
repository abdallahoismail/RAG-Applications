"""
Unit tests for utility modules.
"""

import pytest
import time
from src.utils.retry import retry_with_backoff, RetryContext


class TestRetryWithBackoff:
    """Tests for retry_with_backoff decorator."""

    def test_successful_first_attempt(self):
        """Test that successful function doesn't retry."""
        call_count = 0

        @retry_with_backoff(max_retries=3, base_delay=0.1)
        def success_func():
            nonlocal call_count
            call_count += 1
            return "success"

        result = success_func()
        assert result == "success"
        assert call_count == 1

    def test_retry_on_failure(self):
        """Test that function retries on failure."""
        call_count = 0

        @retry_with_backoff(max_retries=3, base_delay=0.1)
        def failing_func():
            nonlocal call_count
            call_count += 1
            if call_count < 3:
                raise ValueError("temporary error")
            return "success"

        result = failing_func()
        assert result == "success"
        assert call_count == 3

    def test_max_retries_exceeded(self):
        """Test that exception is raised after max retries."""
        call_count = 0

        @retry_with_backoff(max_retries=2, base_delay=0.1)
        def always_fails():
            nonlocal call_count
            call_count += 1
            raise ValueError("permanent error")

        with pytest.raises(ValueError, match="permanent error"):
            always_fails()

        assert call_count == 3  # 1 initial + 2 retries

    def test_exponential_backoff(self):
        """Test that delay increases exponentially."""
        call_times = []

        @retry_with_backoff(max_retries=3, base_delay=0.1, exponential_base=2.0)
        def timing_func():
            call_times.append(time.time())
            if len(call_times) < 3:
                raise ValueError("retry")
            return "done"

        timing_func()

        # Check that delays are increasing
        if len(call_times) >= 3:
            delay1 = call_times[1] - call_times[0]
            delay2 = call_times[2] - call_times[1]
            # Second delay should be roughly 2x first delay
            assert delay2 > delay1

    def test_specific_exceptions(self):
        """Test that only specific exceptions trigger retry."""

        @retry_with_backoff(max_retries=2, base_delay=0.1, exceptions=(ValueError,))
        def specific_exception_func():
            raise TypeError("different error")

        # Should not retry on TypeError
        with pytest.raises(TypeError):
            specific_exception_func()


class TestRetryContext:
    """Tests for RetryContext."""

    def test_iteration(self):
        """Test that context can be iterated."""
        ctx = RetryContext(max_retries=3, base_delay=0.1)
        attempts = list(ctx)
        assert attempts == [0, 1, 2, 3]

    def test_should_retry(self):
        """Test should_retry method."""
        ctx = RetryContext(max_retries=2, exceptions=(ValueError,))

        # Should retry ValueError
        assert ctx.should_retry(ValueError("test"))

        # Should not retry TypeError
        assert not ctx.should_retry(TypeError("test"))

    def test_wait_method(self):
        """Test wait method."""
        ctx = RetryContext(max_retries=2, base_delay=0.1)
        ctx.attempt = 1

        start = time.time()
        ctx.wait()
        elapsed = time.time() - start

        # Should wait at least base_delay
        assert elapsed >= 0.1
