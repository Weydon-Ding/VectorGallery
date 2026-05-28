# server.py
import io
import os
from typing import List

import cn_clip.clip as clip
import torch
from cn_clip.clip import load_from_name
from fastapi import FastAPI, File, Form, UploadFile
from PIL import Image
from pydantic import BaseModel

app = FastAPI()

# 加载模型（一次即可）
device = "cuda" if torch.cuda.is_available() else "cpu"
model, preprocess = load_from_name(
    "ViT-B-16",
    device=device,
    download_root=os.getenv("MODEL_DOWNLOAD_ROOT", "./"),
    use_modelscope=True,
)
model.eval()


class TextList(BaseModel):
    texts: List[str]


@app.get("/health")
def health():
    return {"status": "healthy", "device": device}


@app.post("/embedding/image")
async def image_embedding(file: UploadFile = File(...)):
    img = Image.open(io.BytesIO(await file.read())).convert("RGB")
    img_input = preprocess(img).unsqueeze(0).to(device)
    with torch.no_grad():
        img_feat = model.encode_image(img_input)
        img_feat = img_feat / img_feat.norm(dim=-1, keepdim=True)
        feat = img_feat.cpu().tolist()[0]
    return {"embedding": feat}


@app.post("/embedding/text")
def text_embedding(data: TextList):
    texts = data.texts
    tokenized = clip.tokenize(texts).to(device)
    with torch.no_grad():
        text_feat = model.encode_text(tokenized)
        text_feat = text_feat / text_feat.norm(dim=-1, keepdim=True)
        feats = text_feat.cpu().tolist()
    return {"embeddings": feats}


@app.post("/similarity")
async def similarity(file: UploadFile = File(...), data: TextList = Form(...)):
    # note: UploadFile + Form 混合用法，这里仅示意；实际可能要 JSON body + base64 图像
    img = Image.open(io.BytesIO(await file.read())).convert("RGB")
    img_input = preprocess(img).unsqueeze(0).to(device)
    texts = data.texts
    tokenized = clip.tokenize(texts).to(device)
    with torch.no_grad():
        image_features = model.encode_image(img_input)
        text_features = model.encode_text(tokenized)
        image_features /= image_features.norm(dim=-1, keepdim=True)
        text_features /= text_features.norm(dim=-1, keepdim=True)
        logits_per_image, logits_per_text = model.get_similarity(img_input, tokenized)
        probs = logits_per_image.softmax(dim=-1).cpu().tolist()[0]
    return {"scores": probs}
