
from config import LABELS, MAX_LEN
from torch.utils.data import Dataset
import librosa
import torch
import numpy as np

class AudioEventDataset(Dataset):
    def __init__(self, audio_label_pairs):
        self.samples = []
        for audio_file, label_file in audio_label_pairs:
            self._load_samples(audio_file, label_file)

    def _load_samples(self, audio_path, label_path):
        y, sr = librosa.load(audio_path, sr=None)
        duration = len(y) / sr
        with open(label_path) as f:
            for line in f:
                try:
                    start, end, label = line.strip().split()
                    if label not in LABELS:
                        continue
                    start, end = float(start), float(end)
                    if start >= end or start >= duration:
                        continue
                    end = min(end, duration)
                    segment = y[int(start*sr):int(end*sr)]
                    if len(segment) < 512:
                        continue
                    mel = librosa.feature.melspectrogram(
                        y=segment, sr=sr, n_mels=128)
                    mel_db = librosa.power_to_db(mel, ref=np.max)
                    mel_db = self._pad_or_trim(mel_db)
                    self.samples.append((mel_db, LABELS[label]))
                except:
                    continue

    def _pad_or_trim(self, mel):
        if mel.shape[1] < MAX_LEN:
            pad = MAX_LEN - mel.shape[1]
            mel = np.pad(mel, ((0, 0), (0, pad)))
        return mel[:, :MAX_LEN]

    def __len__(self): return len(self.samples)

    def __getitem__(self, idx):
        mel, label = self.samples[idx]
        mel_tensor = torch.tensor(mel, dtype=torch.float32).unsqueeze(0)
        return mel_tensor, torch.tensor(label)
