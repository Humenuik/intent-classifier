"""
Retry utilities with exponential backoff.
"""

import logging
import time
from functools import wraps
from typing import Callable, Tuple, Type

logger = logging.getLogger(__name__)


def retry_with_backoff(
    max_attempts: int = 3,
    base_delay: float = 1.0,
    max_delay: float = 10.0,
    exceptions: Tuple[Type[Exception], ...] = (Exception,),
) -> Callable:
    """
    Decorator that retries a function with exponential backoff.

    Args:
        max_attempts: Maximum number of retry attempts.
        base_delay: Initial delay in seconds.
        max_delay: Maximum delay in seconds.
        exceptions: Tuple of exception types to catch and retry.

    Returns:
        Decorated function with retry logic.
    """

    def decorator(func: Callable) -> Callable:
        @wraps(func)
        def wrapper(*args, **kwargs):
            attempt = 1
            while attempt <= max_attempts:
                try:
                    return func(*args, **kwargs)
                except exceptions as e:
                    if attempt == max_attempts:
                        logger.error(
                            f"Function {func.__name__} failed after {max_attempts} attempts: {e}"
                        )
                        raise

                    # Calculate delay with exponential backoff
                    delay = min(base_delay * (2 ** (attempt - 1)), max_delay)

                    logger.warning(
                        f"Function {func.__name__} failed on attempt {attempt}/{max_attempts}. "
                        f"Retrying in {delay:.1f}s... Error: {e}"
                    )

                    time.sleep(delay)
                    attempt += 1

        return wrapper

    return decorator


class RetryHandler:
    """Handles retry logic for operations."""

    def __init__(
        self,
        max_attempts: int = 3,
        base_delay: float = 1.0,
        max_delay: float = 10.0,
    ):
        """
        Initialize retry handler.

        Args:
            max_attempts: Maximum number of retry attempts.
            base_delay: Initial delay in seconds.
            max_delay: Maximum delay in seconds.
        """
        self.max_attempts = max_attempts
        self.base_delay = base_delay
        self.max_delay = max_delay

    def execute(
        self,
        func: Callable,
        *args,
        exceptions: Tuple[Type[Exception], ...] = (Exception,),
        **kwargs,
    ):
        """
        Execute a function with retry logic.

        Args:
            func: Function to execute.
            *args: Positional arguments for the function.
            exceptions: Tuple of exception types to catch and retry.
            **kwargs: Keyword arguments for the function.

        Returns:
            Result of the function call.

        Raises:
            Exception: If all retry attempts fail.
        """
        attempt = 1
        while attempt <= self.max_attempts:
            try:
                return func(*args, **kwargs)
            except exceptions as e:
                if attempt == self.max_attempts:
                    logger.error(
                        f"Operation failed after {self.max_attempts} attempts: {e}"
                    )
                    raise

                delay = min(self.base_delay * (2 ** (attempt - 1)), self.max_delay)

                logger.warning(
                    f"Operation failed on attempt {attempt}/{self.max_attempts}. "
                    f"Retrying in {delay:.1f}s... Error: {e}"
                )

                time.sleep(delay)
                attempt += 1
