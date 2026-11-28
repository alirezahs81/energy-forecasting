"""
Decorators for energy forecasting.
"""
import functools
import time
import logging
from typing import Callable, Any, Optional, Dict, List
from datetime import datetime
from contextlib import contextmanager

logger = logging.getLogger(__name__)


def timer(func: Callable) -> Callable:
    """Decorator to time function execution."""
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        result = func(*args, **kwargs)
        elapsed = time.perf_counter() - start
        logger.debug(f"{func.__name__} executed in {elapsed:.4f}s")
        return result
    return wrapper


def log_calls(func: Callable) -> Callable:
    """Decorator to log function calls with arguments."""
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        args_repr = [repr(a) for a in args]
        kwargs_repr = [f"{k}={v!r}" for k, v in kwargs.items()]
        signature = ", ".join(args_repr + kwargs_repr)
        logger.debug(f"Calling {func.__name__}({signature})")
        
        try:
            result = func(*args, **kwargs)
            logger.debug(f"{func.__name__} returned {type(result).__name__}")
            return result
        except Exception as e:
            logger.error(f"{func.__name__} raised {type(e).__name__}: {e}")
            raise
    return wrapper


def retry(
    max_attempts: int = 3,
    delay: float = 1.0,
    backoff: float = 2.0,
    exceptions: tuple = (Exception,),
    on_retry: Optional[Callable] = None
) -> Callable:
    """Decorator to retry function on failure."""
    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            attempts = 0
            current_delay = delay
            
            while attempts < max_attempts:
                try:
                    return func(*args, **kwargs)
                except exceptions as e:
                    attempts += 1
                    if attempts >= max_attempts:
                        logger.error(f"{func.__name__} failed after {max_attempts} attempts")
                        raise
                    
                    logger.warning(
                        f"{func.__name__} attempt {attempts} failed: {e}. "
                        f"Retrying in {current_delay:.1f}s..."
                    )
                    
                    if on_retry:
                        on_retry(attempts, e)
                    
                    time.sleep(current_delay)
                    current_delay *= backoff
            
            return None
        return wrapper
    return decorator


def cache_result(
    ttl: int = 300,
    key_func: Optional[Callable] = None
) -> Callable:
    """Simple in-memory cache decorator with TTL."""
    cache: Dict[str, tuple] = {}  # key -> (value, expiry)
    
    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            # Generate cache key
            if key_func:
                cache_key = key_func(*args, **kwargs)
            else:
                cache_key = f"{func.__name__}:{args}:{kwargs}"
            
            now = time.time()
            
            # Check cache
            if cache_key in cache:
                value, expiry = cache[cache_key]
                if now < expiry:
                    logger.debug(f"Cache hit for {cache_key}")
                    return value
                else:
                    del cache[cache_key]
            
            # Compute and cache
            result = func(*args, **kwargs)
            cache[cache_key] = (result, now + ttl)
            logger.debug(f"Cached result for {cache_key}")
            return result
        
        def clear_cache():
            cache.clear()
        
        wrapper.clear_cache = clear_cache
        return wrapper
    return decorator


def deprecated(
    reason: str,
    version: str = None,
    alternative: str = None
) -> Callable:
    """Decorator to mark functions as deprecated."""
    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            msg = f"{func.__name__} is deprecated"
            if version:
                msg += f" since version {version}"
            msg += f": {reason}"
            if alternative:
                msg += f". Use {alternative} instead."
            
            logger.warning(msg)
            return func(*args, **kwargs)
        return wrapper
    return decorator


def validate_args(
    validators: Dict[str, Callable],
    on_error: str = 'raise'  # 'raise', 'warn', 'default'
) -> Callable:
    """Decorator to validate function arguments."""
    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            import inspect
            sig = inspect.signature(func)
            bound = sig.bind(*args, **kwargs)
            bound.apply_defaults()
            
            errors = []
            for param_name, validator in validators.items():
                if param_name in bound.arguments:
                    value = bound.arguments[param_name]
                    try:
                        validator(value)
                    except Exception as e:
                        errors.append(f"{param_name}: {e}")
            
            if errors:
                msg = f"Validation failed for {func.__name__}: {'; '.join(errors)}"
                if on_error == 'raise':
                    raise ValueError(msg)
                elif on_error == 'warn':
                    logger.warning(msg)
            
            return func(*args, **kwargs)
        return wrapper
    return decorator


def singleton(cls: type) -> type:
    """Decorator to make a class a singleton."""
    instances = {}
    
    @functools.wraps(cls)
    def get_instance(*args, **kwargs):
        if cls not in instances:
            instances[cls] = cls(*args, **kwargs)
        return instances[cls]
    
    return get_instance


def abstract_method(func: Callable) -> Callable:
    """Mark method as abstract (must be overridden)."""
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        raise NotImplementedError(
            f"{func.__name__} must be implemented in subclass"
        )
    return wrapper


@contextmanager
def timed_section(name: str, logger: Optional[logging.Logger] = None):
    """Context manager to time a code section."""
    log = logger or logging.getLogger(__name__)
    start = time.perf_counter()
    log.debug(f"Starting: {name}")
    try:
        yield
    finally:
        elapsed = time.perf_counter() - start
        log.debug(f"Completed: {name} in {elapsed:.4f}s")


@contextmanager
def suppress_logging(level: int = logging.WARNING):
    """Context manager to temporarily suppress logging."""
    root_logger = logging.getLogger()
    original_level = root_logger.level
    root_logger.setLevel(level)
    try:
        yield
    finally:
        root_logger.setLevel(original_level)


def memoize(func: Callable) -> Callable:
    """Simple memoization decorator (no TTL)."""
    cache = {}
    
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        key = str(args) + str(sorted(kwargs.items()))
        if key not in cache:
            cache[key] = func(*args, **kwargs)
        return cache[key]
    
    wrapper.cache = cache
    wrapper.clear_cache = lambda: cache.clear()
    return wrapper


def async_timed(func: Callable) -> Callable:
    """Decorator for timing async functions."""
    @functools.wraps(func)
    async def wrapper(*args, **kwargs):
        start = time.perf_counter()
        result = await func(*args, **kwargs)
        elapsed = time.perf_counter() - start
        logger.debug(f"{func.__name__} executed in {elapsed:.4f}s")
        return result
    return wrapper


def rate_limit(calls_per_second: float) -> Callable:
    """Decorator to rate limit function calls."""
    min_interval = 1.0 / calls_per_second
    last_call = [0.0]
    
    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            elapsed = time.perf_counter() - last_call[0]
            if elapsed < min_interval:
                time.sleep(min_interval - elapsed)
            last_call[0] = time.perf_counter()
            return func(*args, **kwargs)
        return wrapper
    return decorator


if __name__ == "__main__":
    import logging
    logging.basicConfig(level=logging.DEBUG)
    
    # Test timer
    @timer
    def slow_function():
        time.sleep(0.1)
        return "done"
    
    print(slow_function())
    
    # Test retry
    @retry(max_attempts=3, delay=0.1)
    def flaky_function():
        import random
        if random.random() < 0.7:
            raise ValueError("Random failure")
        return "success"
    
    print(flaky_function())
    
    # Test cache
    @cache_result(ttl=60)
    def expensive_computation(x):
        time.sleep(0.1)
        return x * 2
    
    print(expensive_computation(5))  # Slow
    print(expensive_computation(5))  # Fast (cached)