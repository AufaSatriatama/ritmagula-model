"""Authentication and bounded in-process rate limiting for the MVP APIs.

The limiter is deliberately process-local: it protects a single-worker MVP and is
also useful behind an API gateway. Multi-replica deployments must enforce the same
policy at the gateway or use a shared limiter.
"""

import hashlib
import hmac
import math
import os
import threading
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import jwt
from fastapi import HTTPException, Request, Response, Security
from fastapi.security import APIKeyHeader, HTTPAuthorizationCredentials, HTTPBearer


AuthMode = Literal["disabled", "api_key", "jwt", "either"]
_API_KEY = APIKeyHeader(name="X-API-Key", auto_error=False)
_BEARER = HTTPBearer(auto_error=False, scheme_name="BearerJWT")


class SecurityConfigurationError(RuntimeError):
    """Raised when a production service is started without safe credentials."""


def _read_secret(name: str) -> str:
    direct = os.getenv(name, "").strip()
    file_name = os.getenv(f"{name}_FILE", "").strip()
    if direct and file_name:
        raise SecurityConfigurationError(f"configure only one of {name} or {name}_FILE")
    if not file_name:
        return direct
    path = Path(file_name)
    try:
        if path.stat().st_size > 4096:
            raise SecurityConfigurationError(f"{name}_FILE is unexpectedly large")
        return path.read_text(encoding="utf-8").strip()
    except OSError as exc:
        raise SecurityConfigurationError(f"cannot read {name}_FILE") from exc


@dataclass(frozen=True)
class SecuritySettings:
    environment: str
    auth_mode: AuthMode
    api_key: str
    jwt_secret: str
    jwt_issuer: str | None
    jwt_audience: str | None
    rate_limit_requests: int
    rate_limit_window_seconds: int

    @classmethod
    def from_env(cls) -> "SecuritySettings":
        environment = os.getenv("RITMAGULA_ENV", "development").strip().lower()
        if environment not in {"development", "test", "staging", "production"}:
            raise SecurityConfigurationError("RITMAGULA_ENV must be development, test, staging, or production")
        api_key = _read_secret("RITMAGULA_API_KEY")
        jwt_secret = _read_secret("RITMAGULA_JWT_SECRET")
        configured_mode = os.getenv("RITMAGULA_AUTH_MODE", "").strip().lower()
        if configured_mode:
            if configured_mode not in {"disabled", "api_key", "jwt", "either"}:
                raise SecurityConfigurationError("invalid RITMAGULA_AUTH_MODE")
            auth_mode: AuthMode = configured_mode  # type: ignore[assignment]
        elif api_key and jwt_secret:
            auth_mode = "either"
        elif jwt_secret:
            auth_mode = "jwt"
        elif api_key:
            auth_mode = "api_key"
        else:
            auth_mode = "disabled"

        if auth_mode in {"api_key", "either"} and not api_key:
            raise SecurityConfigurationError("API-key authentication selected but no key is configured")
        if auth_mode in {"jwt", "either"} and not jwt_secret:
            raise SecurityConfigurationError("JWT authentication selected but no JWT secret is configured")
        if environment in {"staging", "production"}:
            if auth_mode == "disabled":
                raise SecurityConfigurationError("authentication cannot be disabled outside development/test")
            if api_key and len(api_key) < 32:
                raise SecurityConfigurationError("production API key must contain at least 32 characters")
            if jwt_secret and len(jwt_secret) < 32:
                raise SecurityConfigurationError("production JWT secret must contain at least 32 characters")

        try:
            rate_limit = int(os.getenv("RITMAGULA_RATE_LIMIT_REQUESTS", "60"))
            rate_window = int(os.getenv("RITMAGULA_RATE_LIMIT_WINDOW_SECONDS", "60"))
        except ValueError as exc:
            raise SecurityConfigurationError("rate-limit settings must be integers") from exc
        if not 1 <= rate_limit <= 100_000 or not 1 <= rate_window <= 3600:
            raise SecurityConfigurationError("rate-limit settings are outside safe bounds")
        return cls(
            environment=environment,
            auth_mode=auth_mode,
            api_key=api_key,
            jwt_secret=jwt_secret,
            jwt_issuer=os.getenv("RITMAGULA_JWT_ISSUER") or None,
            jwt_audience=os.getenv("RITMAGULA_JWT_AUDIENCE") or None,
            rate_limit_requests=rate_limit,
            rate_limit_window_seconds=rate_window,
        )


class SlidingWindowLimiter:
    def __init__(self, limit: int, window_seconds: int):
        self.limit = limit
        self.window_seconds = window_seconds
        self._events: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def consume(self, identity: str) -> tuple[bool, int, int]:
        now = time.monotonic()
        cutoff = now - self.window_seconds
        with self._lock:
            events = self._events[identity]
            while events and events[0] <= cutoff:
                events.popleft()
            if len(events) >= self.limit:
                retry_after = max(1, math.ceil(self.window_seconds - (now - events[0])))
                return False, 0, retry_after
            events.append(now)
            remaining = max(self.limit - len(events), 0)
            # Bound stale identities without retaining request or health data.
            if len(self._events) > 10_000:
                stale = [key for key, values in self._events.items() if not values or values[-1] <= cutoff]
                for key in stale[:1000]:
                    self._events.pop(key, None)
            return True, remaining, self.window_seconds


class SecurityGuard:
    def __init__(self, settings: SecuritySettings):
        self.settings = settings
        self.limiter = SlidingWindowLimiter(
            settings.rate_limit_requests,
            settings.rate_limit_window_seconds,
        )

    @classmethod
    def from_env(cls) -> "SecurityGuard":
        return cls(SecuritySettings.from_env())

    def _decode_jwt(self, token: str) -> str | None:
        options = {
            "require": ["exp", "iat", "sub"],
            "verify_aud": self.settings.jwt_audience is not None,
            "verify_iss": self.settings.jwt_issuer is not None,
        }
        try:
            claims = jwt.decode(
                token,
                self.settings.jwt_secret,
                algorithms=["HS256"],
                audience=self.settings.jwt_audience,
                issuer=self.settings.jwt_issuer,
                leeway=30,
                options=options,
            )
        except jwt.PyJWTError:
            return None
        subject = claims.get("sub")
        if not isinstance(subject, str) or not subject or len(subject) > 128:
            return None
        return f"jwt:{subject}"

    async def __call__(
        self,
        request: Request,
        response: Response,
        api_key: str | None = Security(_API_KEY),
        bearer: HTTPAuthorizationCredentials | None = Security(_BEARER),
    ) -> str:
        mode = self.settings.auth_mode
        identity: str | None = None
        if mode == "disabled":
            host = request.client.host if request.client else "unknown"
            identity = f"development:{host}"
        if mode in {"api_key", "either"} and api_key:
            if hmac.compare_digest(api_key.encode("utf-8"), self.settings.api_key.encode("utf-8")):
                digest = hashlib.sha256(api_key.encode("utf-8")).hexdigest()[:16]
                identity = f"api:{digest}"
        if identity is None and mode in {"jwt", "either"} and bearer and bearer.scheme.lower() == "bearer":
            identity = self._decode_jwt(bearer.credentials)
        if identity is None:
            raise HTTPException(
                status_code=401,
                detail="authentication required",
                headers={"WWW-Authenticate": "Bearer" if mode in {"jwt", "either"} else "ApiKey"},
            )

        allowed, remaining, retry_after = self.limiter.consume(identity)
        headers = {
            "RateLimit-Limit": str(self.settings.rate_limit_requests),
            "RateLimit-Remaining": str(remaining),
            "RateLimit-Reset": str(retry_after),
        }
        if not allowed:
            headers["Retry-After"] = str(retry_after)
            raise HTTPException(status_code=429, detail="rate limit exceeded", headers=headers)
        for name, value in headers.items():
            response.headers[name] = value
        request.state.authenticated_subject = identity
        return identity
