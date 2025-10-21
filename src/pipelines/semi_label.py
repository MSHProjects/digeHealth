import librosa
import numpy as np
import torch
import os
from .inference import Inference
from src.handlers.data import BucketManager
from config import CHECKPOINTS, LABELING_FOLDER, LABELS, MAX_LEN

INV_LABELS = {v: k for k, v in LABELS.items()}


class SemiLabeling:
    def __init__(self, audio_path: str, audio_label: str):
        self.audio_path = audio_path
        self.audio_label = audio_label
        print(audio_label)
        os.makedirs(LABELING_FOLDER, exist_ok=True)

        self.manager = BucketManager()

        # Download model if not exists
        model_path = os.path.join(CHECKPOINTS, "model_latest.pt")
        if not os.path.exists(model_path):
            self.manager.download_file(model_path, model_path)

        # Download audio and label files
        self.manager.download_file(self.audio_path, self.audio_path)
        self.manager.download_file(self.audio_label, self.audio_label)

        self.inference = Inference()

    def _pad_or_trim(self, mel):
        if mel.shape[1] < MAX_LEN:
            pad = MAX_LEN - mel.shape[1]
            mel = np.pad(mel, ((0, 0), (0, pad)))
        return mel[:, :MAX_LEN]

    def label_data(self):
        labeled_lines = []

        y, sr = librosa.load(self.audio_path, sr=None)
        duration = len(y) / sr

        with open(self.audio_label) as f:
            for line in f:
                try:
                    start, end = line.strip().split()
                    start, end = float(start), float(end)
                    if start >= end or start >= duration:
                        continue

                    end = min(end, duration)
                    segment = y[int(start * sr):int(end * sr)]

                    if len(segment) < 512:
                        continue

                    mel = librosa.feature.melspectrogram(
                        y=segment, sr=sr, n_mels=128)
                    mel_db = librosa.power_to_db(mel, ref=np.max)
                    mel_db = self._pad_or_trim(mel_db)

                    mel_tensor = torch.tensor(mel_db, dtype=torch.float32).unsqueeze(0).unsqueeze(0)

                    with torch.no_grad():
                        output = self.inference.model(mel_tensor)
                        pred = output.argmax(dim=1).item()
                        label = INV_LABELS[pred]
                    
                    labeled_lines.append(f"{start:.2f} {end:.2f} {label}\n")

                except Exception as e:
                    print(f"⚠️ Error processing line: {line.strip()} — {e}")
                    continue

        # Save to same file (you may want to save to _labeled.txt instead to preserve original)
        with open(self.audio_label, "w") as out:
            out.writelines(labeled_lines)

        print(f"✅ Labeled: {self.audio_label}")
