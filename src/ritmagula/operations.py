"""Privacy headers, bounded request metadata, and PII-free service metrics."""

from __future__ import annotations

import re
import threading
import time
import uuid
from collections import Counter
from dataclasses import dataclass, field

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse


_SAFE_REQUEST_ID = re.compile(r"^[A-Za-z0-9._:-]{1,64}$")
_LATENCY_BUCKETS = (0.01, 0.05, 0.1, 0.5, 1.0, 3.0)


def request_id_from_header(value: str | None) -> str:
    return value if value and _SAFE_REQUEST_ID.fullmatch(value) else str(uuid.uuid4())


def _apply_privacy_headers(response, request_id: str, production: bool) -> None:
    response.headers["Cache-Control"] = "no-store"
    response.headers["Pragma"] = "no-cache"
    response.headers["X-Request-ID"] = response.headers.get("X-Request-ID", request_id)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
    response.headers["Content-Security-Policy"] = "default-src 'none'; frame-ancestors 'none'"
    if production:
        response.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"


@dataclass
class ServiceMetrics:
    service: str
    started_monotonic: float = field(default_factory=time.monotonic)
    requests: Counter[str] = field(default_factory=Counter)
    latency_buckets: Counter[str] = field(default_factory=Counter)
    model_events: Counter[str] = field(default_factory=Counter)
    active_requests: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def start(self) -> None:
        with self._lock:
            self.active_requests += 1

    def observe(self, method: str, route: str, status_code: int, latency_seconds: float) -> None:
        key = f"{method} {route} {status_code}"
        bucket = "+Inf"
        for threshold in _LATENCY_BUCKETS:
            if latency_seconds <= threshold:
                bucket = str(threshold)
                break
        with self._lock:
            self.active_requests = max(self.active_requests - 1, 0)
            self.requests[key] += 1
            self.latency_buckets[f"{method} {route} le={bucket}"] += 1

    def snapshot(self) -> dict[str, object]:
        with self._lock:
            return {
                "service": self.service,
                "uptime_seconds": round(time.monotonic() - self.started_monotonic, 3),
                "active_requests": self.active_requests,
                "requests_total": dict(sorted(self.requests.items())),
                "latency_bucket_total": dict(sorted(self.latency_buckets.items())),
                "model_event_total": dict(sorted(self.model_events.items())),
                "privacy": "aggregate_only_no_payloads_or_identifiers",
            }

    def event(self, name: str) -> None:
        # Callers use only bounded enumerations such as status/quality codes.
        if not re.fullmatch(r"[a-z0-9_.:-]{1,80}", name):
            raise ValueError("metric event name is not a bounded enumeration")
        with self._lock:
            self.model_events[name] += 1


def install_operational_controls(
    app: FastAPI,
    *,
    service: str,
    max_content_length: int,
    production: bool,
) -> ServiceMetrics:
    metrics = ServiceMetrics(service)
    app.state.metrics = metrics

    @app.middleware("http")
    async def operational_middleware(request: Request, call_next):
        request_id = request_id_from_header(request.headers.get("X-Request-ID"))
        request.state.request_id = request_id
        content_length = request.headers.get("Content-Length")
        if content_length:
            try:
                declared_size = int(content_length)
            except ValueError:
                response = JSONResponse(
                    status_code=400,
                    content={"request_id": request_id, "detail": "invalid Content-Length"},
                )
                _apply_privacy_headers(response, request_id, production)
                return response
            if declared_size < 0 or declared_size > max_content_length:
                response = JSONResponse(
                    status_code=413,
                    content={"request_id": request_id, "detail": "request body exceeds service limit"},
                )
                _apply_privacy_headers(response, request_id, production)
                return response
        elif request.method in {"POST", "PUT", "PATCH"}:
            # Chunked transfer has no declared size. Buffer only up to the service
            # limit and let Starlette replay the bounded body to the downstream
            # parser. This avoids trusting a client-controlled header.
            bounded = bytearray()
            async for chunk in request.stream():
                if len(bounded) + len(chunk) > max_content_length:
                    response = JSONResponse(
                        status_code=413,
                        content={"request_id": request_id, "detail": "request body exceeds service limit"},
                    )
                    _apply_privacy_headers(response, request_id, production)
                    return response
                bounded.extend(chunk)
            request._body = bytes(bounded)  # Starlette's cached-request replay contract.

        metrics.start()
        started = time.perf_counter()
        try:
            response = await call_next(request)
            status_code = response.status_code
        except Exception:
            status_code = 500
            raise
        finally:
            route_object = request.scope.get("route")
            route = getattr(route_object, "path", "__unmatched__")
            metrics.observe(request.method, route, status_code, time.perf_counter() - started)

        _apply_privacy_headers(response, request_id, production)
        return response

    return metrics
