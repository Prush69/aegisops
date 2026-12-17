from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI

from services.gateway.auth import router as auth_router
from services.gateway.config import Settings, get_settings
from services.gateway.db import create_engine_and_sessionmaker, init_db


def create_app(settings: Settings | None = None) -> FastAPI:
    cfg = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        engine, session_factory = create_engine_and_sessionmaker(cfg.database_url)
        await init_db(engine)
        app.state.settings = cfg
        app.state.engine = engine
        app.state.session_factory = session_factory
        try:
            yield
        finally:
            await engine.dispose()

    app = FastAPI(title="AegisOps DriftGate Gateway", version="0.1.0", lifespan=lifespan)
    app.include_router(auth_router)

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok", "service": "aegisops-gateway"}

    return app
