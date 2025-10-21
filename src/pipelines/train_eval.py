
import os
import librosa
import numpy as np
import torch
from torch.utils.data import Dataset
from config import LABELS, MAX_LEN, CHECKPOINTS, RESULTS_FOLDER
from collections import Counter
from src.model.cnn import DeepCNN
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, WeightedRandomSampler, random_split
from src.handlers.data_loader import TrainingLoader, EvaluationLoader
from src.handlers.data import BucketManager
from datetime import datetime
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_fscore_support
import seaborn as sns
import matplotlib.pyplot as plt
os.makedirs(RESULTS_FOLDER, exist_ok=True)

INV_LABELS = {v: k for k, v in LABELS.items()}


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


class TrainingEval:
    def __init__(self):
        self.bucket_manager = BucketManager()

    def create_pairs_data(self, dataset: str):
        files = os.listdir(dataset)
        pairs = list(
            map(
                lambda f: (os.path.join(dataset, f),
                           os.path.join(dataset, os.path.splitext(f)[0] + ".txt")),
                filter(
                    lambda f: f.endswith(".wav") and os.path.splitext(f)[
                        0] + ".txt" in files,
                    files
                )
            )
        )
        return pairs

    def compute_sampler(self, dataset):
        labels = [label.item() for _, label in dataset]
        class_counts = Counter(labels)
        weights = [1.0 / class_counts[label] for label in labels]
        return WeightedRandomSampler(weights, len(weights))

    def train_model(self, audio_label_pairs, epochs=15, batch_size=16, lr=0.001):
        dataset = AudioEventDataset(audio_label_pairs)
        train_size = int(0.8 * len(dataset))
        val_size = len(dataset) - train_size
        train_ds, val_ds = random_split(dataset, [train_size, val_size])
        sampler = self.compute_sampler(train_ds)

        train_loader = DataLoader(
            train_ds, batch_size=batch_size, sampler=sampler)
        val_loader = DataLoader(val_ds, batch_size=batch_size)

        model = DeepCNN()
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=lr)

        for epoch in range(epochs):
            model.train()
            total_loss = 0
            for x, y in train_loader:
                optimizer.zero_grad()
                out = model(x)
                loss = criterion(out, y)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
            print(
                f"Epoch {epoch+1}: Loss = {total_loss / len(train_loader):.4f}")

            model.eval()
            correct, total = 0, 0
            with torch.no_grad():
                for x, y in val_loader:
                    pred = model(x).argmax(dim=1)
                    correct += (pred == y).sum().item()
                    total += y.size(0)
            print(f"Validation Acc: {100 * correct / total:.2f}%")
        os.makedirs(CHECKPOINTS, exist_ok=True)
        current_version = datetime.now().strftime("%Y%m%d")
        checkpoint_path = os.path.join(
            CHECKPOINTS, f"model_{current_version}.pt")
        torch.save(model.state_dict(), checkpoint_path)
        torch.save(model.state_dict(), os.path.join(
            CHECKPOINTS, "model_latest.pt"))
        print("✅ Model saved.")
        return checkpoint_path

    def evaluate_model(self, checkpoint_path: str,  audio_label_pairs: tuple[str]) -> None:
        dataset = AudioEventDataset(audio_label_pairs)
        loader = DataLoader(dataset, batch_size=16)

        model = DeepCNN()
        model.load_state_dict(torch.load(
            checkpoint_path, map_location=torch.device("cpu")))
        model.eval()

        all_preds = []
        all_labels = []

        with torch.no_grad():
            for inputs, labels in loader:
                outputs = model(inputs)
                _, preds = torch.max(outputs, 1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

        target_names = [INV_LABELS[i] for i in range(3)]
        labels = list(range(len(target_names)))
        report = classification_report(
            all_labels, all_preds, target_names=target_names, labels=labels,
        )
        with open(f"{RESULTS_FOLDER}/classification_report.txt", "w") as f:
            f.write("Classification Report:\n\n")
            f.write(report)

        cm = confusion_matrix(all_labels, all_preds, labels=labels)

        plt.figure(figsize=(6, 5))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                    xticklabels=target_names, yticklabels=target_names)
        plt.title("Confusion Matrix")
        plt.xlabel("Predicted")
        plt.ylabel("True")
        plt.tight_layout()
        plt.savefig(f"{RESULTS_FOLDER}/confusion_matrix.png")
        plt.close()

        precision, recall, f1, _ = precision_recall_fscore_support(
            all_labels, all_preds, zero_division=0)

        x = np.arange(len(target_names))
        width = 0.25

        plt.figure(figsize=(8, 5))
        plt.bar(x - width, precision, width, label='Precision')
        plt.bar(x, recall, width, label='Recall')
        plt.bar(x + width, f1, width, label='F1-score')

        plt.xticks(x, target_names)
        plt.ylim(0, 1)
        plt.ylabel("Score")
        plt.title("Per-Class Precision / Recall / F1-score")
        plt.legend()
        plt.tight_layout()
        plt.savefig(f"{RESULTS_FOLDER}/per_class_metrics.png")
        plt.close()

    def main(self):
        training_loader = TrainingLoader()
        evaluation_loader = EvaluationLoader()
        training_data = training_loader.download_data()
        pairs = self.create_pairs_data(dataset=training_data)
        checkpoint_path = self.train_model(audio_label_pairs=pairs)
        self.bucket_manager.upload_file(checkpoint_path, checkpoint_path)
        self.bucket_manager.upload_file(os.path.join(
            CHECKPOINTS, "model_latest.pt"), os.path.join(CHECKPOINTS, "model_latest.pt"))

        evaluation_data = evaluation_loader.download_data()
        evaluation_pairs = self.create_pairs_data(evaluation_data)
        self.evaluate_model(
            checkpoint_path=os.path.join(CHECKPOINTS, "model_latest.pt"),  audio_label_pairs=evaluation_pairs
        )
        files = [os.path.join(RESULTS_FOLDER, file)
                 for file in os.listdir(RESULTS_FOLDER)]
        for file in files:
            self.bucket_manager.upload_file(file, file)
