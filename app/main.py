"""
FastAPI application factory — healthcare-payer-rag.
Mirrors Ensemble Health Partners' payer policy intelligence API.
"""
import logging
import logging.config
from contextlib import asynccontextmanager
from typing import AsyncGenerator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware

from app.config import get_settings

settings = get_settings()

LOGGING_CONFIG = {
    "version": 1,
    "disable_existing_loggers": False,
    "formatters": {
        "json": {
            "format": '{"time":"%(asctime)s","level":"%(levelname)s","name":"%(name)s","msg":"%(message)s"}'
        }
    },
    "handlers": {"console": {"class": "logging.StreamHandler", "formatter": "json"}},
    "root": {"level": "INFO", "handlers": ["console"]},
    "loggers": {
        "app": {"level": "DEBUG" if settings.debug else "INFO", "propagate": True},
    },
}
logging.config.dictConfig(LOGGING_CONFIG)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    logger.info("Starting %s v%s [%s]", settings.app_name, settings.app_version, settings.app_env)

    if settings.app_env in ("development", "testing"):
        from app.db.session import create_tables
        await create_tables()

    # Ensure Qdrant collections exist
    try:
        from app.core.vectorstore import ensure_collections
        ensure_collections()
        logger.info("Qdrant collections ready")
    except Exception as exc:
        logger.warning("Qdrant setup failed: %s", exc)

    yield
    logger.info("Shutting down %s", settings.app_name)


def create_app() -> FastAPI:
    app = FastAPI(
        title="Healthcare Payer Policy RAG API",
        description=(
            "Production-grade RAG pipeline for healthcare payer policy Q&A, "
            "prior authorization checks, and denial management. "
            "Powered by LlamaIndex + GPT-4o + Qdrant + Cohere Rerank."
        ),
        version=settings.app_version,
        docs_url="/docs",
        redoc_url="/redoc",
        lifespan=lifespan,
    )

    app.add_middleware(GZipMiddleware, minimum_size=1000)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    from app.api.v1.health import router as health_router
    from app.api.v1.policies import router as policies_router
    from app.api.v1.search import router as search_router

    API_PREFIX = "/api/v1"
    app.include_router(health_router)
    app.include_router(policies_router, prefix=API_PREFIX)
    app.include_router(search_router, prefix=API_PREFIX)

    @app.get("/", include_in_schema=False)
    async def root():
        return {
            "service": settings.app_name,
            "version": settings.app_version,
            "docs": "/docs",
            "stack": "LlamaIndex + GPT-4o + Qdrant + Cohere Rerank",
        }

    return app


app = create_app()
