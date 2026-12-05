"""
Production API: ছবি + টেক্সট দুটো মডেল একসাথে সার্ভ করে
চালাও:  uvicorn serve:app --host 0.0.0.0 --port 8000
টেস্ট:   curl -F "file=@shirt.png" localhost:8000/predict/image
        curl -X POST localhost:8000/predict/text -H "Content-Type: application/json" -d '{"text":"great movie"}'
Swagger UI: http://localhost:8000/docs
"""
import io, os, time, logging
from pathlib import Path
import torch
from fastapi import FastAPI, File, UploadFile, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from PIL import Image

from common import get_device, build_model, make_eval_tf

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("serve")
IMG_CKPT = os.getenv("IMG_MODEL", "outputs/cnn/model.pt")
TXT_DIR = os.getenv("TXT_MODEL", "outputs/text")
device = get_device()

app = FastAPI(title="Advanced ML API", version="1.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])  # production-এ নির্দিষ্ট ডোমেইন দাও

_state = {}


def load_image_model():
    if "img" not in _state:
        if not Path(IMG_CKPT).exists():
            raise HTTPException(503, f"ছবির মডেল নেই: {IMG_CKPT} (আগে train_cnn.py চালাও)")
        ck = torch.load(IMG_CKPT, map_location=device)
        m = build_model(ck["arch"], len(ck["classes"]), ck["meta"]["in_ch"]).to(device)
        m.load_state_dict(ck["state_dict"]); m.eval()
        _state["img"] = (m, ck["classes"], make_eval_tf(ck["meta"]))
    return _state["img"]


def load_text_model():
    if "txt" not in _state:
        if not Path(TXT_DIR, "config.json").exists():
            raise HTTPException(503, f"টেক্সট মডেল নেই: {TXT_DIR} (আগে finetune_text.py চালাও)")
        from transformers import pipeline
        _state["txt"] = pipeline("text-classification", model=TXT_DIR, top_k=None,
                                 device=0 if torch.cuda.is_available() else -1)
    return _state["txt"]


@app.middleware("http")
async def timing(request: Request, call_next):          # প্রতি রিকোয়েস্টের latency মাপা (monitoring-এর প্রথম ধাপ)
    t = time.perf_counter()
    resp = await call_next(request)
    ms = (time.perf_counter() - t) * 1000
    resp.headers["X-Process-Time-ms"] = f"{ms:.1f}"
    log.info("%s %s -> %s  %.1fms", request.method, request.url.path, resp.status_code, ms)
    return resp


class TextIn(BaseModel):
    text: str = Field(min_length=1, max_length=5000)


@app.get("/health")
def health():
    return {"status": "ok", "device": str(device),
            "image_model": Path(IMG_CKPT).exists(), "text_model": Path(TXT_DIR, "config.json").exists()}


@app.post("/predict/image")
async def predict_image(file: UploadFile = File(...)):
    if not (file.content_type or "").startswith("image/"):
        raise HTTPException(400, "শুধু ছবি আপলোড করো")
    model, classes, tf = load_image_model()
    img = Image.open(io.BytesIO(await file.read()))
    x = tf(img).unsqueeze(0).to(device)
    with torch.no_grad():
        prob = torch.softmax(model(x), dim=1)[0]
    top = prob.topk(min(3, len(classes)))
    return {"predictions": [{"label": classes[i], "probability": round(float(v), 4)}
                            for v, i in zip(top.values.tolist(), top.indices.tolist())]}


@app.post("/predict/text")
def predict_text(body: TextIn):
    scores = load_text_model()([body.text], truncation=True, max_length=256)[0]
    scores = sorted(scores, key=lambda d: -d["score"])
    return {"predictions": [{"label": d["label"], "probability": round(d["score"], 4)} for d in scores]}
