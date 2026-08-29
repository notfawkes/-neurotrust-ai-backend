"""Main FastAPI Application entrypoint for NeuroTrust AI."""

import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings
from app.api.routes import router as ai_router

logging.basicConfig(
    level=getattr(logging, settings.LOG_LEVEL.upper(), logging.INFO),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("neurotrust-ai")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan events for startup and shutdown."""
    logger.info("Starting NeuroTrust AI Intelligence Service...")
    logger.info("Mock Mode: %s", settings.USE_MOCK_DATA)
    logger.info("Alpha Vantage API Key configured: %s", bool(settings.ALPHA_VANTAGE_API_KEY))
    logger.info("OpenAI / OpenRouter configured: %s", bool(settings.OPENAI_API_KEY))
    
    # Ensure all directories exist
    settings.DATA_RAW_DIR.mkdir(parents=True, exist_ok=True)
    settings.DATA_NORMALIZED_DIR.mkdir(parents=True, exist_ok=True)
    settings.DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    settings.MODELS_DIR.mkdir(parents=True, exist_ok=True)

    yield

    logger.info("Shutting down NeuroTrust AI Intelligence Service.")


app = FastAPI(
    title="NeuroTrust AI Market Intelligence Service",
    description=(
        "Production-structured AI/ML intelligence service providing regime detection, "
        "probabilistic direction forecasting, volatility modeling, options edge analysis, "
        "and explainable trading intelligence signals."
    ),
    version="1.0.0",
    lifespan=lifespan
)

# Enable CORS for cross-origin backend calls
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include AI intelligence endpoints under /ai
app.include_router(ai_router)


@app.get("/", tags=["General"])
def root():
    """Root metadata endpoint."""
    return {
        "service": "NeuroTrust AI Intelligence Service",
        "status": "ONLINE",
        "docs_url": "/docs",
        "health_url": "/ai/health",
        "analyze_endpoint": "/ai/analyze"
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host=settings.HOST, port=settings.PORT, reload=True)
