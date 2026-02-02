# -*- coding: utf-8 -*-
"""
Location: ./mcpgateway/middleware/detailed_request_logging_middleware.py
Copyright 2025
SPDX-License-Identifier: Apache-2.0

Detailed Request Logging Middleware.

This middleware provides comprehensive logging of all HTTP requests and responses
when enabled via the ENABLE_DETAILED_REQUEST_LOGGING environment variable.
It logs detailed request/response information with sensitive data masking.
"""

# Standard
import logging
import time
from typing import Callable, Optional

# Third-Party
from fastapi.security import HTTPAuthorizationCredentials
import orjson
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response

# First-Party
from mcpgateway.auth import get_current_user
from mcpgateway.middleware.path_filter import should_skip_request_logging
from mcpgateway.services.logging_service import LoggingService
from mcpgateway.services.structured_logger import get_structured_logger
from mcpgateway.utils.correlation_id import get_correlation_id

# Initialize logging service first
logging_service = LoggingService()
logger = logging_service.get_logger(__name__)

# Initialize structured logger for detailed gateway logging
structured_logger = get_structured_logger("detailed_http_gateway")

SENSITIVE_KEYS = frozenset({"password", "secret", "token", "apikey", "access_token", "refresh_token", "client_secret", "authorization", "jwt_token"})


def mask_sensitive_data(data, max_depth: int = 10):
    """Recursively mask sensitive keys in dict/list payloads with depth limit.

    Args:
        data: The data structure to mask (dict, list, or other)
        max_depth: Maximum recursion depth to prevent stack overflow on deeply nested payloads

    Returns:
        The data structure with sensitive values masked
    """
    if max_depth <= 0:
        return "<nested too deep>"

    if isinstance(data, dict):
        return {k: ("******" if k.lower() in SENSITIVE_KEYS else mask_sensitive_data(v, max_depth - 1)) for k, v in data.items()}
    if isinstance(data, list):
        return [mask_sensitive_data(i, max_depth - 1) for i in data]
    return data


def mask_jwt_in_cookies(cookie_header):
    """Mask JWT tokens in cookie header while preserving other cookies.

    Args:
        cookie_header: The cookie header string to process

    Returns:
        Cookie header string with JWT tokens masked
    """
    if not cookie_header:
        return cookie_header

    # Split cookies by semicolon
    cookies = []
    for cookie in cookie_header.split(";"):
        cookie = cookie.strip()
        if "=" in cookie:
            name, _ = cookie.split("=", 1)
            name = name.strip()
            # Mask JWT tokens and other sensitive cookies
            if any(sensitive in name.lower() for sensitive in ["jwt", "token", "auth", "session"]):
                cookies.append(f"{name}=******")
            else:
                cookies.append(cookie)
        else:
            cookies.append(cookie)

    return "; ".join(cookies)


def mask_sensitive_headers(headers):
    """Mask sensitive headers like Authorization.

    Args:
        headers: Dictionary of HTTP headers to mask

    Returns:
        Dictionary of headers with sensitive values masked
    """
    masked_headers = {}
    for key, value in headers.items():
        key_lower = key.lower()
        if key_lower in SENSITIVE_KEYS or "auth" in key_lower or "jwt" in key_lower:
            masked_headers[key] = "******"
        elif key_lower == "cookie":
            # Special handling for cookies to mask only JWT tokens
            masked_headers[key] = mask_jwt_in_cookies(value)
        else:
            masked_headers[key] = value
    return masked_headers


class DetailedRequestLoggingMiddleware(BaseHTTPMiddleware):
    """Middleware for detailed logging of all HTTP requests and responses.

    This middleware provides comprehensive logging of requests and responses
    including full payloads, headers, timing, and response details.
    Only enabled when ENABLE_DETAILED_REQUEST_LOGGING=true.
    """

    def __init__(
        self,
        app,
        max_body_size: int = 65536,  # 64KB default
        max_response_size: int = 65536,  # 64KB default for response logging
        log_response_body: bool = True,
    ):
        """Initialize the detailed request logging middleware.

        Args:
            app: The FastAPI application instance
            max_body_size: Maximum request body size to log in bytes
            max_response_size: Maximum response body size to log in bytes
            log_response_body: Whether to log response body content
        """
        super().__init__(app)
        self.max_body_size = max_body_size
        self.max_response_size = max_response_size
        self.log_response_body = log_response_body

    async def _resolve_user_identity(self, request: Request):
        """Best-effort extraction of user identity for request logs.

        Args:
            request: The incoming HTTP request

        Returns:
            Tuple[Optional[str], Optional[str]]: User ID and email
        """
        # Prefer context injected by upstream middleware
        if hasattr(request.state, "user") and request.state.user is not None:
            raw_user_id = getattr(request.state.user, "id", None)
            user_email = getattr(request.state.user, "email", None)
            return (str(raw_user_id) if raw_user_id is not None else None, user_email)

        # Fallback: try to authenticate using cookies/headers (matches AuthContextMiddleware)
        token = None
        if request.cookies:
            token = request.cookies.get("jwt_token") or request.cookies.get("access_token") or request.cookies.get("token")

        if not token:
            auth_header = request.headers.get("authorization")
            if auth_header and auth_header.startswith("Bearer "):
                token = auth_header.replace("Bearer ", "")

        if not token:
            return (None, None)

        try:
            credentials = HTTPAuthorizationCredentials(scheme="Bearer", credentials=token)
            # get_current_user now uses fresh DB sessions internally
            user = await get_current_user(credentials)
            raw_user_id = getattr(user, "id", None)
            user_email = getattr(user, "email", None)
            return (str(raw_user_id) if raw_user_id is not None else None, user_email)
        except Exception:
            return (None, None)

    async def _log_response_body(self, response: Response) -> str:
        """Extract and mask response body for logging.

        Args:
            response: The HTTP response

        Returns:
            Masked response body as string
        """
        if not self.log_response_body:
            return "<response body logging disabled>"

        try:
            # Try to get response body
            if hasattr(response, 'body'):
                body = response.body
            else:
                # For streaming responses, we can't easily get the body
                return "<streaming response>"

            if len(body) > self.max_response_size:
                return f"<response too large: {len(body)} bytes>"

            body_str = body.decode("utf-8", errors="ignore")
            try:
                json_body = orjson.loads(body_str)
                masked_body = mask_sensitive_data(json_body)
                return orjson.dumps(masked_body).decode()
            except orjson.JSONDecodeError:
                return body_str

        except Exception as e:
            return f"<error reading response body: {e}>"

    async def dispatch(self, request: Request, call_next: Callable):
        """Process incoming request and log comprehensive details.

        Args:
            request: The incoming HTTP request
            call_next: Function to call the next middleware/handler

        Returns:
            Response: The HTTP response from downstream handlers
        """
        start_time = time.time()

        # Get basic request metadata
        path = request.url.path
        method = request.method
        correlation_id = get_correlation_id()
        user_agent = request.headers.get("user-agent", "unknown")
        client_ip = request.client.host if request.client else "unknown"

        # Resolve user identity
        user_id, user_email = await self._resolve_user_identity(request)

        # Skip logging for filtered paths
        if should_skip_request_logging(path):
            return await call_next(request)

        # Read and mask request body
        body = b""
        request_body_log = "<empty>"

        try:
            body = await request.body()

            if len(body) > self.max_body_size:
                request_body_log = f"<request body too large: {len(body)} bytes>"
            else:
                body_str = body.decode("utf-8", errors="ignore").strip()
                if body_str:
                    try:
                        json_body = orjson.loads(body_str)
                        masked_body = mask_sensitive_data(json_body)
                        request_body_log = orjson.dumps(masked_body).decode()
                    except orjson.JSONDecodeError:
                        request_body_log = body_str
                else:
                    request_body_log = "<empty>"
        except Exception as e:
            request_body_log = f"<error reading request body: {e}>"

        # Mask request headers
        masked_headers = mask_sensitive_headers(dict(request.headers))

        # Log incoming request
        try:
            structured_logger.log(
                level="INFO",
                message=f"Detailed request: {method} {path}",
                correlation_id=correlation_id,
                user_email=user_email,
                user_id=user_id,
                operation_type="detailed_http_request",
                request_method=method,
                request_path=path,
                request_url=str(request.url),
                request_headers=masked_headers,
                request_body=request_body_log,
                request_query_params=dict(request.query_params),
                user_agent=user_agent,
                client_ip=client_ip,
                metadata={"event": "detailed_request_started"},
            )
        except Exception as e:
            logger.warning(f"Failed to log detailed request: {e}")

        # Recreate request stream for downstream handlers
        async def receive():
            return {"type": "http.request", "body": body, "more_body": False}

        new_scope = request.scope.copy()
        new_request = Request(new_scope, receive=receive)

        # Process request
        try:
            response: Response = await call_next(new_request)
            status_code = response.status_code
        except Exception as e:
            duration_ms = (time.time() - start_time) * 1000

            # Log request failure
            try:
                structured_logger.log(
                    level="ERROR",
                    message=f"Detailed request failed: {method} {path}",
                    correlation_id=correlation_id,
                    user_email=user_email,
                    user_id=user_id,
                    operation_type="detailed_http_request",
                    request_method=method,
                    request_path=path,
                    user_agent=user_agent,
                    client_ip=client_ip,
                    duration_ms=duration_ms,
                    error=str(e),
                    metadata={"event": "detailed_request_failed"},
                )
            except Exception as log_error:
                logger.warning(f"Failed to log detailed request failure: {log_error}")

            raise

        # Calculate duration
        duration_ms = (time.time() - start_time) * 1000

        # Get response body for logging
        response_body_log = await self._log_response_body(response)

        # Get response headers
        response_headers = dict(response.headers)

        # Log completed request with response details
        try:
            log_level = "ERROR" if status_code >= 500 else "WARNING" if status_code >= 400 else "INFO"

            structured_logger.log(
                level=log_level,
                message=f"Detailed request completed: {method} {path} - {status_code}",
                correlation_id=correlation_id,
                user_email=user_email,
                user_id=user_id,
                operation_type="detailed_http_request",
                request_method=method,
                request_path=path,
                response_status_code=status_code,
                response_headers=response_headers,
                response_body=response_body_log,
                user_agent=user_agent,
                client_ip=client_ip,
                duration_ms=duration_ms,
                metadata={
                    "event": "detailed_request_completed",
                    "response_time_category": self._categorize_response_time(duration_ms)
                },
            )
        except Exception as e:
            logger.warning(f"Failed to log detailed request completion: {e}")

        return response

    @staticmethod
    def _categorize_response_time(duration_ms: float) -> str:
        """Categorize response time for analytics.

        Args:
            duration_ms: Response time in milliseconds

        Returns:
            Category string
        """
        if duration_ms < 100:
            return "fast"
        if duration_ms < 500:
            return "normal"
        if duration_ms < 2000:
            return "slow"
        return "very_slow"