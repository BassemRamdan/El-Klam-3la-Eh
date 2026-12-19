"""Optional FastAPI inference server exposing Models 1-3 for remote Vercel proxy (INFERENCE_API_URL)."""

import os
from typing import Any, Dict

from src.inference.pipeline import UnifiedComparisonPipeline

try:
    from fastapi import FastAPI
    from fastapi.middleware.cors import CORSMiddleware
    from pydantic import BaseModel
except ImportError as exc:
    raise ImportError("Install fastapi and uvicorn to run the optional GPU API server.") from exc

app = FastAPI(title="El-Klam-3la-Eh Inference Backend", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_PIPELINE = UnifiedComparisonPipeline()


class AnalyzeRequest(BaseModel):
    text: str


@app.get("/health")
def health() -> Dict[str, Any]:
    return {"status": "ok", "loaded_models": list(_PIPELINE.models.keys())}


@app.post("/analyze")
def analyze(req: AnalyzeRequest) -> Dict[str, Any]:
    return _PIPELINE.analyze(req.text)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "8000")))
