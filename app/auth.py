"""
Authentication Middleware
=========================
API key authentication with rate limiting support.
"""

from typing import Optional, Callable
from fastapi import Request, HTTPException, Security
from fastapi.security import APIKeyHeader
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import JSONResponse
import time
from collections import defaultdict
import structlog

from app.config import settings

logger = structlog.get_logger(__name__)


# API Key header extractor
api_key_header = APIKeyHeader(name=settings.api.api_key_header, auto_error=False)


class RateLimiter:
    """Simple in-memory rate limiter."""
    
    def __init__(self, requests_per_minute: int = 60):
        self.requests_per_minute = requests_per_minute
        self.requests: dict[str, list[float]] = defaultdict(list)
    
    def is_allowed(self, key: str) -> bool:
        """Check if request is allowed for given key."""
        now = time.time()
        minute_ago = now - 60
        
        # Clean old requests
        self.requests[key] = [t for t in self.requests[key] if t > minute_ago]
        
        # Check limit
        if len(self.requests[key]) >= self.requests_per_minute:
            return False
        
        # Record request
        self.requests[key].append(now)
        return True
    
    def get_remaining(self, key: str) -> int:
        """Get remaining requests for key."""
        now = time.time()
        minute_ago = now - 60
        current = len([t for t in self.requests[key] if t > minute_ago])
        return max(0, self.requests_per_minute - current)


# Global rate limiter
rate_limiter = RateLimiter(settings.api.rate_limit_per_minute)


async def verify_api_key(api_key: Optional[str] = Security(api_key_header)) -> str:
    """
    Verify API key from header.
    
    Args:
        api_key: API key from header
        
    Returns:
        Validated API key
        
    Raises:
        HTTPException: If key is missing or invalid
    """
    if not api_key:
        logger.warning("Missing API key")
        raise HTTPException(
            status_code=401,
            detail={
                "error": "UNAUTHORIZED",
                "message": f"Missing API key. Include '{settings.api.api_key_header}' header."
            }
        )
    
    if api_key not in settings.api.api_keys:
        logger.warning("Invalid API key", key_prefix=api_key[:8] + "...")
        raise HTTPException(
            status_code=401,
            detail={
                "error": "UNAUTHORIZED",
                "message": "Invalid API key"
            }
        )
    
    # Check rate limit
    if not rate_limiter.is_allowed(api_key):
        remaining = rate_limiter.get_remaining(api_key)
        logger.warning("Rate limit exceeded", key_prefix=api_key[:8] + "...")
        raise HTTPException(
            status_code=429,
            detail={
                "error": "RATE_LIMITED",
                "message": f"Rate limit exceeded. {remaining} requests remaining.",
                "retry_after_seconds": 60
            }
        )
    
    logger.debug("API key verified", key_prefix=api_key[:8] + "...")
    return api_key


class AuthMiddleware(BaseHTTPMiddleware):
    """
    Middleware for authentication and request logging.
    """
    
    def __init__(self, app, exclude_paths: list[str] = None):
        super().__init__(app)
        self.exclude_paths = exclude_paths or ["/health", "/docs", "/redoc", "/openapi.json"]
    
    async def dispatch(self, request: Request, call_next: Callable):
        """Process request through middleware."""
        start_time = time.time()
        
        # Skip auth for excluded paths
        if request.url.path in self.exclude_paths:
            response = await call_next(request)
            return response
        
        # Log request
        logger.info(
            "Request received",
            method=request.method,
            path=request.url.path,
            client=request.client.host if request.client else "unknown"
        )
        
        # Process request
        try:
            response = await call_next(request)
            
            # Calculate duration
            duration = (time.time() - start_time) * 1000
            
            logger.info(
                "Request completed",
                method=request.method,
                path=request.url.path,
                status=response.status_code,
                duration_ms=round(duration, 2)
            )
            
            # Add timing header
            response.headers["X-Response-Time"] = f"{duration:.2f}ms"
            
            return response
            
        except Exception as e:
            duration = (time.time() - start_time) * 1000
            logger.error(
                "Request failed",
                method=request.method,
                path=request.url.path,
                error=str(e),
                duration_ms=round(duration, 2)
            )
            raise


class RequestSizeLimitMiddleware(BaseHTTPMiddleware):
    """Middleware to limit request body size."""
    
    def __init__(self, app, max_size_mb: float = 25.0):
        super().__init__(app)
        self.max_size = int(max_size_mb * 1024 * 1024)
    
    async def dispatch(self, request: Request, call_next: Callable):
        """Check request size before processing."""
        content_length = request.headers.get("content-length")
        
        if content_length:
            if int(content_length) > self.max_size:
                return JSONResponse(
                    status_code=413,
                    content={
                        "error": "PAYLOAD_TOO_LARGE",
                        "message": f"Request body exceeds maximum size of {settings.api.max_request_size_mb}MB"
                    }
                )
        
        return await call_next(request)
