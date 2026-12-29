"""FastAPI APIRouter modules grouped by functional domain."""

from src.api.routers import datasets, housekeeper, query, tts

__all__ = ["datasets", "housekeeper", "query", "tts"]
