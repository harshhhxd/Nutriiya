import os
import cv2
import numpy as np
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse
from meal_pipeline import MealAnalyzer

MODEL_PATH = os.getenv("MODEL_PATH", "best.pt")
MAX_BYTES = 10 * 1024 * 1024
ALLOWED = {"image/jpeg", "image/png", "image/webp"}

app = FastAPI(title="Nutriiya Indian Meal Analyzer", version="1.0")
analyzer = MealAnalyzer(MODEL_PATH)


def err(status, msg):
    return JSONResponse(status_code=status, content={"success": False, "error": msg})


@app.get("/health")
def health():
    return {"status": "ok", "classes": len(analyzer.names)}


@app.post("/analyze-meal")
async def analyze_meal(image: UploadFile = File(...)):
    if image.content_type not in ALLOWED:
        return err(415, f"Unsupported file type '{image.content_type}'. Use JPEG, PNG or WebP.")
    data = await image.read()
    if not data:
        return err(400, "Empty file.")
    if len(data) > MAX_BYTES:
        return err(413, "Image larger than 10 MB.")
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return err(400, "Could not decode image.")
    try:
        return analyzer.analyze(img)
    except Exception as e:  # keep the API alive on unexpected model errors
        return err(500, f"Inference failed: {type(e).__name__}")
