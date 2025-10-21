from fastapi import APIRouter, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse
import tempfile

import numpy as np

from config import LABELS, SAMPLE_RATE
from src.pipelines.inference import Inference


socket = APIRouter()


@socket.websocket("/ws/predict")
async def websocket_endpoint(websocket: WebSocket):
    inference = Inference()
    await websocket.accept()
    audio_buffer = bytes()
    try:
        while True:
            data = await websocket.receive_bytes()
            audio_buffer += data
            if len(audio_buffer) > SAMPLE_RATE * 5:
                with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
                    tmp.write(audio_buffer)
                    tmp_path = tmp.name

                prediction = inference.predict(audio_path=tmp_path)
                label = LABELS[int(np.argmax(prediction))]
                await websocket.send_json({"prediction": label})
                audio_buffer = bytes()
    except WebSocketDisconnect:
        return
