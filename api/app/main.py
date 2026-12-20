"""Vigilante Phase 01 API: offline proof that a citation travels to the browser."""

import os

from fastapi import FastAPI

from app.routes.dev import router as dev_router

SCHEMA_VERSION = "v1"
API_VERSION = "0.1.0"


def create_app(env: str | None = None) -> FastAPI:
    """Build the app. The fixture route mounts only in development mode."""
    environment = env if env is not None else os.environ.get("VIGILANTE_ENV", "")
    app = FastAPI(title="vigilante-api", version=API_VERSION)

    @app.get("/health")
    def health() -> dict[str, str]:
        return {
            "status": "ok",
            "api_version": API_VERSION,
            "schema_version": SCHEMA_VERSION,
            "environment": environment or "unspecified",
        }

    if environment == "development":
        app.include_router(dev_router, prefix="/api/dev")

    return app


app = create_app()
