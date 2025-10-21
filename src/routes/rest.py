from fastapi import APIRouter, UploadFile
from fastapi.responses import JSONResponse
import tempfile

import numpy as np

from config import LABELS
from src.pipelines.inference import Inference


rest = APIRouter()


@rest.post("/predict")
async def predict(file: UploadFile):
    inference = Inference()
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name
    prediction = inference.predict(audio_path=tmp_path)
    print("--------->prediction is " , prediction)
    INV_LABELS = {v: k for k, v in LABELS.items()}
    label = INV_LABELS[prediction]
    return JSONResponse(content={"prediction": label})