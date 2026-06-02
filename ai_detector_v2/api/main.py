import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from api.model_cache import predict_bytes

app = FastAPI(
    title="AI Face Detector API",
    description="Detects whether a face image is REAL or AI-generated.",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

class PredictionResponse(BaseModel):
    label:           str
    confidence:      float
    probabilities:   dict
    processing_ms:   float

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict", response_model=PredictionResponse)
async def predict(file: UploadFile = File(...)):
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image.")

    contents = await file.read()
    if len(contents) > 10 * 1024 * 1024:    # 10 MB limit
        raise HTTPException(status_code=413, detail="Image too large (max 10 MB).")

    try:
        result = predict_bytes(contents)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    return result

# ── Run: uvicorn api.main:app --reload ──────────────────────────────────────
