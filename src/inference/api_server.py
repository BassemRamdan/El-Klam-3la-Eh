"""Optional FastAPI inference server exposing Models 1-3 for remote Vercel proxy (INFERENCE_API_URL)."""

import os
from typing import Any, Dict, Optional

from src.inference.pipeline import UnifiedComparisonPipeline

try:
    from fastapi import FastAPI
    from fastapi.middleware.cors import CORSMiddleware
    from pydantic import BaseModel
except ImportError as exc:
    raise ImportError("Install fastapi and uvicorn to run the optional GPU API server.") from exc

def _parse_cors_origins() -> list[str]:
    raw = os.environ.get("CORS_ALLOW_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000")
    origins = [origin.strip() for origin in raw.split(",") if origin.strip()]
    return origins or ["http://localhost:3000", "http://127.0.0.1:3000"]


_CORS_ORIGINS = _parse_cors_origins()

app = FastAPI(title="El-Klam-3la-Eh Inference Backend", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=_CORS_ORIGINS,
    allow_credentials="*" not in _CORS_ORIGINS,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization"],
)

_PIPELINE: Optional[UnifiedComparisonPipeline] = None


def get_pipeline() -> UnifiedComparisonPipeline:
    """Lazily initialize UnifiedComparisonPipeline so module import never blocks on heavy checkpoints."""
    global _PIPELINE
    if _PIPELINE is None:
        _PIPELINE = UnifiedComparisonPipeline()
    return _PIPELINE


class AnalyzeRequest(BaseModel):
    text: str


@app.get("/health")
def health() -> Dict[str, Any]:
    if _PIPELINE is None:
        return {"status": "ok", "initialized": False, "loaded_models": []}
    return {"status": "ok", "initialized": True, "loaded_models": list(_PIPELINE.models.keys())}


@app.post("/analyze")
def analyze(req: AnalyzeRequest) -> Dict[str, Any]:
    return get_pipeline().analyze(req.text)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "8000")))
