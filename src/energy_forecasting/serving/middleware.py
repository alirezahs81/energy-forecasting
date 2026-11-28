"""
Middleware for FastAPI serving.
"""
import time
import logging
from typing import Callable
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response

logger = logging.getLogger(__name__)


class RequestLoggingMiddleware(BaseHTTPMiddleware):
    """Log all HTTP requests."""
    
    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        start_time = time.time()
        
        # Log request
        logger.info(f"Request: {request.method} {request.url.path}")
        
        try:
            response = await call_next(request)
            duration = time.time() - start_time
            
            # Log response
            logger.info(
                f"Response: {request.method} {request.url.path} - "
                f"Status: {response.status_code} - "
                f"Duration: {duration:.3f}s"
            )
            
            # Add timing header
            response.headers["X-Process-Time"] = str(duration)
            
            return response
        except Exception as e:
            duration = time.time() - start_time
            logger.error(
                f"Error: {request.method} {request.url.path} - "
                f"Duration: {duration:.3f}s - Error: {e}"
            )
            raise


class RateLimitMiddleware(BaseHTTPMiddleware):
    """Simple rate limiting middleware."""
    
    def __init__(self, app, requests_per_minute: int = 100):
        super().__init__(app)
        self.requests_per_minute = requests_per_minute
        self.requests = {}  # In production, use Redis
    
    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        client_ip = request.client.host
        current_time = time.time()
        
        # Clean old entries
        self.requests = {
            ip: times for ip, times in self.requests.items()
            if any(t > current_time - 60 for t in times)
        }
        
        # Check rate limit
        if client_ip in self.requests:
            recent_requests = [t for t in self.requests[client_ip] if t > current_time - 60]
            if len(recent_requests) >= self.requests_per_minute:
                return Response(
                    content="Rate limit exceeded",
                    status_code=429,
                    headers={"Retry-After": "60"}
                )
            self.requests[client_ip] = recent_requests + [current_time]
        else:
            self.requests[client_ip] = [current_time]
        
        return await call_next(request)


class MetricsMiddleware(BaseHTTPMiddleware):
    """Prometheus metrics middleware."""
    
    def __init__(self, app, metrics_collector=None):
        super().__init__(app)
        self.metrics_collector = metrics_collector
    
    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        start_time = time.time()
        
        try:
            response = await call_next(request)
        except Exception as e:
            # Record error
            if self.metrics_collector:
                self.metrics_collector.record_error(request.method, request.url.path)
            raise
        
        duration = time.time() - start_time
        
        # Record metrics
        if self.metrics_collector:
            self.metrics_collector.record_request(
                method=request.method,
                path=request.url.path,
                status=response.status_code,
                duration=duration
            )
        
        return response


class CORSMiddleware(BaseHTTPMiddleware):
    """Custom CORS middleware with configurable options."""
    
    def __init__(
        self,
        app,
        allow_origins: list = None,
        allow_methods: list = None,
        allow_headers: list = None,
        allow_credentials: bool = True,
        max_age: int = 600
    ):
        super().__init__(app)
        self.allow_origins = allow_origins or ["*"]
        self.allow_methods = allow_methods or ["GET", "POST", "PUT", "DELETE", "OPTIONS"]
        self.allow_headers = allow_headers or ["*"]
        self.allow_credentials = allow_credentials
        self.max_age = max_age
    
    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        if request.method == "OPTIONS":
            response = Response()
        else:
            response = await call_next(request)
        
        origin = request.headers.get("origin")
        
        if origin and (self.allow_origins == ["*"] or origin in self.allow_origins):
            response.headers["Access-Control-Allow-Origin"] = origin
            response.headers["Access-Control-Allow-Credentials"] = "true"
            response.headers["Access-Control-Allow-Methods"] = ", ".join(self.allow_methods)
            response.headers["Access-Control-Allow-Headers"] = ", ".join(self.allow_headers)
            response.headers["Access-Control-Max-Age"] = str(self.max_age)
        
        return response


def create_middleware_stack(app, config: dict):
    """Create middleware stack from config."""
    # Add in reverse order (last added = outermost)
    
    # CORS
    if config.get('cors_enabled', True):
        app.add_middleware(
            CORSMiddleware,
            allow_origins=config.get('cors_origins', ["*"]),
            allow_methods=config.get('cors_methods'),
            allow_headers=config.get('cors_headers'),
            allow_credentials=config.get('cors_credentials', True),
        )
    
    # Rate limiting
    if config.get('rate_limit_enabled', False):
        app.add_middleware(
            RateLimitMiddleware,
            requests_per_minute=config.get('rate_limit_rpm', 100)
        )
    
    # Metrics
    if config.get('metrics_enabled', True):
        app.add_middleware(MetricsMiddleware)
    
    # Request logging
    if config.get('request_logging', True):
        app.add_middleware(RequestLoggingMiddleware)
    
    return app