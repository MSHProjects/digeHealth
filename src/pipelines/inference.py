import os
import librosa
import numpy as np
import torch
from config import CHECKPOINTS
from src.model.cnn import DeepCNN


class Inference:
    def __init__(self, model_path: str = os.path.join(CHECKPOINTS, "model_latest.pt")):
        self.model = DeepCNN.load_model(model_path)
        self.model.eval()

    def preprocess_audio(self, audio_path: str, sample_rate=22050, n_mfcc=40, max_length=100):
        audio, sr = librosa.load(audio_path, sr=sample_rate)
        mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=n_mfcc)

        mfcc = (mfcc - np.mean(mfcc)) / (np.std(mfcc) + 1e-6)

        if mfcc.shape[1] < max_length:
            pad_width = max_length - mfcc.shape[1]
            mfcc = np.pad(mfcc, ((0, 0), (0, pad_width)), mode="constant")
        else:
            mfcc = mfcc[:, :max_length]

        return torch.tensor(mfcc, dtype=torch.float32).unsqueeze(0).unsqueeze(0)

    def predict(self, audio_path: str) -> str:
        try:
            mfcc = self.preprocess_audio(audio_path)
            with torch.no_grad():
                out = self.model(mfcc)
                pred = out.argmax(dim=1).item()
            return pred
        finally:
            os.remove(audio_path)
