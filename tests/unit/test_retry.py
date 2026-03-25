"""
Unit tests for retry utilities.
"""
from unittest.mock import patch

import pytest

from src.utils.retry import RetryHandler, retry_with_backoff


class TestRetryWithBackoffDecorator:
    """Tests for the retry_with_backoff decorator."""

    def test_succeeds_on_first_attempt(self):
        """Function that succeeds immediately is called once."""

        @retry_with_backoff(max_attempts=3, base_delay=0, max_delay=0)
        def succeeds():
            return "ok"

        assert succeeds() == "ok"

    def test_retries_on_failure_then_succeeds(self):
        """Function retried after failure, succeeds on second attempt."""
        attempt_counter = {"n": 0}

        @retry_with_backoff(max_attempts=3, base_delay=0, max_delay=0)
        def flaky():
            attempt_counter["n"] += 1
            if attempt_counter["n"] < 2:
                raise RuntimeError("temporary failure")
            return "ok"

        with patch("src.utils.retry.time.sleep"):
            result = flaky()

        assert result == "ok"
        assert attempt_counter["n"] == 2

    def test_raises_after_max_attempts_exhausted(self):
        """Exception is re-raised after all attempts fail."""

        @retry_with_backoff(max_attempts=2, base_delay=0, max_delay=0)
        def always_fails():
            raise ValueError("always bad")

        with patch("src.utils.retry.time.sleep"), pytest.raises(ValueError, match="always bad"):
            always_fails()

    def test_only_catches_specified_exceptions(self):
        """Only the specified exception types trigger retry."""

        @retry_with_backoff(max_attempts=3, base_delay=0, max_delay=0, exceptions=(ValueError,))
        def raises_runtime():
            raise RuntimeError("not retried")

        with pytest.raises(RuntimeError, match="not retried"):
            raises_runtime()

    def test_exponential_backoff_delay(self):
        """Delays increase exponentially with each retry."""
        delays = []

        @retry_with_backoff(max_attempts=3, base_delay=1.0, max_delay=10.0)
        def always_fails():
            raise RuntimeError("fail")

        with patch("src.utils.retry.time.sleep", side_effect=lambda d: delays.append(d)):
            with pytest.raises(RuntimeError):
                always_fails()

        # Delays: attempt 1 → 1.0s, attempt 2 → 2.0s
        assert len(delays) == 2
        assert delays[0] == 1.0
        assert delays[1] == 2.0

    def test_delay_capped_at_max(self):
        """Delay is capped at max_delay."""
        delays = []

        @retry_with_backoff(max_attempts=4, base_delay=5.0, max_delay=8.0)
        def always_fails():
            raise RuntimeError("fail")

        with patch("src.utils.retry.time.sleep", side_effect=lambda d: delays.append(d)):
            with pytest.raises(RuntimeError):
                always_fails()

        # Without cap: 5, 10, 20 — with cap: 5, 8, 8
        assert max(delays) <= 8.0

    def test_preserves_function_name(self):
        """Decorated function retains its original name."""

        @retry_with_backoff()
        def my_function():
            return 1

        assert my_function.__name__ == "my_function"


class TestRetryHandler:
    """Tests for the RetryHandler class."""

    def test_execute_succeeds_on_first_attempt(self):
        """Execute returns result when function succeeds."""
        handler = RetryHandler(max_attempts=3, base_delay=0, max_delay=0)
        result = handler.execute(lambda: "result")
        assert result == "result"

    def test_execute_passes_args_to_function(self):
        """Execute passes positional and keyword args correctly."""
        handler = RetryHandler(max_attempts=1, base_delay=0, max_delay=0)
        result = handler.execute(lambda x, y=0: x + y, 3, y=4)
        assert result == 7

    def test_execute_retries_on_exception(self):
        """Execute retries the function on failure."""
        handler = RetryHandler(max_attempts=3, base_delay=0, max_delay=0)
        call_count = {"n": 0}

        def flaky():
            call_count["n"] += 1
            if call_count["n"] < 3:
                raise RuntimeError("not yet")
            return "done"

        with patch("src.utils.retry.time.sleep"):
            result = handler.execute(flaky)

        assert result == "done"
        assert call_count["n"] == 3

    def test_execute_raises_after_max_attempts(self):
        """Execute raises after all attempts are exhausted."""
        handler = RetryHandler(max_attempts=2, base_delay=0, max_delay=0)

        with patch("src.utils.retry.time.sleep"), pytest.raises(ValueError):
            handler.execute(lambda: (_ for _ in ()).throw(ValueError("permanent")))

    def test_execute_only_catches_specified_exceptions(self):
        """Execute re-raises exceptions not in the exceptions tuple."""
        handler = RetryHandler(max_attempts=3, base_delay=0, max_delay=0)

        def raises_type_error():
            raise TypeError("wrong type")

        with pytest.raises(TypeError):
            handler.execute(raises_type_error, exceptions=(ValueError,))

    def test_default_configuration(self):
        """RetryHandler initializes with correct defaults."""
        handler = RetryHandler()
        assert handler.max_attempts == 3
        assert handler.base_delay == 1.0
        assert handler.max_delay == 10.0
