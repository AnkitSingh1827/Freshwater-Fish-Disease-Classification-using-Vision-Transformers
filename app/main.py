"""FastAPI server for the Freshwater Fish Disease Classification Web App."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import List

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles

from app.inference import FishDiseaseService
from src.config import PLOTS

APP_DIR = Path(__file__).resolve().parent
STATIC_DIR = APP_DIR / "static"

app = FastAPI(
    title="AquaVision ViT-GWO — Fish Disease Diagnostic Platform",
    version="1.0.0",
    description="Vision Transformer + Binary Grey Wolf Optimization Freshwater Fish Disease Classifier",
)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
app.mount("/plots", StaticFiles(directory=str(PLOTS)), name="plots")

_service: FishDiseaseService | None = None


def get_service() -> FishDiseaseService:
    global _service
    if _service is None:
        _service = FishDiseaseService()
    return _service


@app.on_event("startup")
def _startup_load_model() -> None:
    get_service()


@app.get("/")
def serve_index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def health():
    return get_service().get_health_info()


@app.get("/api/samples")
def samples():
    return {"samples": get_service().get_samples()}


@app.get("/api/sample-image/{sample_id}")
def sample_image(sample_id: int):
    try:
        data = get_service().get_sample_image_bytes(sample_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    return Response(content=data, media_type="image/png")


@app.get("/api/benchmarks")
def benchmarks():
    return get_service().get_benchmarks()


@app.post("/api/predict")
async def predict(
    file: UploadFile = File(...),
    use_tta: bool = Form(True),
    use_gradcam_pp: bool = Form(True),
    use_sam2: bool = Form(False),
):
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Empty file uploaded.")
    try:
        result = get_service().predict(
            raw,
            filename=file.filename or "image.png",
            use_tta=use_tta,
            use_gradcam_pp=use_gradcam_pp,
            use_sam2=use_sam2,
        )
        return result
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/predict-batch")
async def predict_batch(
    files: List[UploadFile] = File(...),
    use_tta: bool = Form(True),
):
    svc = get_service()
    results = []
    for f in files[:25]:
        raw = await f.read()
        if not raw:
            continue
        try:
            res = svc.predict(
                raw,
                filename=f.filename or "image.png",
                use_tta=use_tta,
                use_gradcam_pp=False,
                use_sam2=False,
            )
            results.append(
                {
                    "filename": res["filename"],
                    "predicted_class": res["predicted_class"],
                    "confidence": res["confidence"],
                    "severity": res["guidance"]["severity"],
                    "badge": res["guidance"]["badge"],
                    "inference_ms": res["inference_ms"],
                    "thumbnail": res["images"]["input_224"],
                }
            )
        except Exception as exc:
            results.append(
                {
                    "filename": f.filename or "image",
                    "predicted_class": "Error",
                    "confidence": 0.0,
                    "severity": str(exc),
                    "badge": "error",
                    "inference_ms": 0.0,
                    "thumbnail": "",
                }
            )
    return {"count": len(results), "results": results}
