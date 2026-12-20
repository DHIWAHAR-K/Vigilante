"""Vigilante Phase 01 API surface.

Endpoints:
- GET  /health      -> 200 {"status": "ok"}
- POST /v1/validate  -> 200 with the unchanged bundle, or 422 with error code and path

Interactive docs are disabled because they load remote assets.
"""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response

from app.errors import E_PARSE
from app.validate import validate_document

app = FastAPI(
    title="Vigilante API",
    version="0.1.0",
    docs_url=None,
    redoc_url=None,
    openapi_url=None,
)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/v1/validate")
async def validate(request: Request) -> Response:
    try:
        body = (await request.body()).decode("utf-8")
    except UnicodeDecodeError:
        return _error(E_PARSE, "/")
    result: dict[str, Any] = validate_document(body)
    if not result["valid"]:
        return _error(result["code"], result["path"])
    return Response(content=body, media_type="application/json")


def _error(code: str, path: str) -> JSONResponse:
    return JSONResponse({"error": {"code": code, "path": path}}, status_code=422)
