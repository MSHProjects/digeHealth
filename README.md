# digeHealth

Deep learning audio event classification project for clinical/digital health use-cases.

This repository contains tools to train, evaluate and serve a small convolutional neural network that classifies short audio events into three labels: `b`, `mb`, and `h`.

The codebase includes data handling (S3-compatible bucket helpers), preprocessing, training and evaluation pipelines, an inference module, and a FastAPI-based REST + WebSocket server for online prediction.

---

## Quick facts

- Language: Python
- Deep learning: PyTorch
- Web/API: FastAPI (REST + WebSocket)
- Audio: librosa, torchaudio
- Storage: S3-compatible object storage via boto3
- Labels: `b`, `mb`, `h` (see `config.py`)

## Repository layout

Top-level files

- `main.py` — FastAPI application entrypoint (includes REST and WebSocket routes)
- `command.py` — CLI wrapper for training and semi-labeling flows
- `config.py` — project configuration (labels, sample rate, folders, and credentials via environment)
- `requirements.txt` — Python dependencies
- `checkpoints/` — saved model weights (`model_latest.pt`, `model_YYYYMMDD.pt`, ...)
- `results/` — evaluation artifacts (classification report, confusion matrix, per-class metrics)

Source code (src/)

- `src/model/cnn.py` — PyTorch model definition (DeepCNN)
- `src/pipelines/train_eval.py` — training, evaluation, and orchestration pipeline
- `src/pipelines/inference.py` — inference helper class for single-file prediction
- `src/pipelines/semi_label.py` — semi-labeling pipeline (used by the CLI)
- `src/handlers/data.py` — `BucketManager` for S3-compatible storage operations
- `src/handlers/data_loader.py` — download helpers (`TrainingLoader`, `EvaluationLoader`)
- `src/handlers/audio_processor.py` — audio dataset preprocessing utilities
- `src/routes/rest.py` — REST endpoint `/predict` for file upload predictions
- `src/routes/ws.py` — WebSocket endpoint `/ws/predict` for streaming audio

## Configuration

Configuration relies on environment variables, loaded with `python-dotenv` if a `.env` file is present.

Key variables (set in environment or `.env`):

- `STORAGE_ACCESS_KEY` — S3 access key
- `STORAGE_SECRET_KEY` — S3 secret
- `STORAGE_ENDPOINT` — S3 endpoint (e.g., MinIO or AWS)

Other constants are in `config.py`:

- `BUCKET_NAME` — default `dataset`
- `TRAINING_FOLDER`, `VALIDATION_FOLDER`, `RESULTS_FOLDER`, `CHECKPOINTS` — folder names used when downloading/uploading data
- `LABELS` — mapping of string labels to integer classes: `{'b': 0, 'mb': 1, 'h': 2}`
- `MAX_LEN` — spectrogram time frames (64)
- `SAMPLE_RATE` — 22050

## Installation

Create a virtual environment and install dependencies from `requirements.txt`.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

If you use GPU PyTorch builds, replace `torch`/`torchaudio` installation with a CUDA-enabled wheel following PyTorch instructions.

## Data format and expected structure

- Audio files: `.wav` files stored in the S3 bucket under `training/` and `validation/` folders.
- Annotation files: plain text files with the same basename as the `.wav` file and extension `.txt`.

Each annotation `.txt` must contain one event per line with three whitespace-separated fields:

```
<start_seconds> <end_seconds> <label>
```

Example:

```
0.12 0.35 b
1.10 1.45 mb
```

Only labels in `config.LABELS` are considered. Audio segments shorter than ~512 samples are ignored. The code extracts mel-spectrogram features (n_mels=128) and trims/pads to `MAX_LEN` frames.

## Training

The training pipeline is invoked via the CLI in `command.py` or by importing `src.pipelines.train_eval.TrainingEval`.

CLI example (will download training data from configured S3 bucket):

```bash
python command.py --perform train
```

What training does

- Downloads dataset from `TRAINING_FOLDER` using `BucketManager`.
- Converts annotated segments into mel-spectrogram tensors.
- Splits dataset into 80/20 train/validation.
- Uses a WeightedRandomSampler to balance classes during training.
- Model: `DeepCNN` (see `src/model/cnn.py`) — a small 3-stage CNN with batchnorm and adaptive pooling.
- Loss: CrossEntropyLoss, Optimizer: Adam (lr=0.001 by default).
- Default: 15 epochs, batch size 16 (modifiable in code).
- At the end of training a checkpoint is saved to `checkpoints/model_YYYYMMDD.pt` and `checkpoints/model_latest.pt`. The checkpoint files are uploaded back to the configured bucket.

Training outputs

- Checkpoints in `checkpoints/`.
- Evaluation artifacts saved to `results/` and uploaded to the bucket: `classification_report.txt`, `confusion_matrix.png`, `per_class_metrics.png`.

## Evaluation

After training the pipeline runs evaluation on the `validation` dataset. The evaluation script produces:

- `results/classification_report.txt` — sklearn-style classification report
- `results/confusion_matrix.png` — heatmap image
- `results/per_class_metrics.png` — precision/recall/f1 bar chart

Example evaluation metrics output is already present in `results/classification_report.txt`.

## Inference (programmatic and API)

Programmatic usage

```python
from src.pipelines.inference import Inference

inf = Inference(model_path='checkpoints/model_latest.pt')
pred = inf.predict('/path/to/temp.wav')
# returns integer class index (0,1,2) — use config.INV_LABELS mapping to convert to string label
```

REST API

Start the server:

```bash
python main.py
# or: uvicorn main:app --host 0.0.0.0 --port 8000
```

POST /predict — multipart/form-data file upload (field name `file`). Returns JSON `{ "prediction": "b" }`.

WebSocket

Connect to `ws://<host>:8000/ws/predict` and stream raw WAV bytes. The endpoint buffers approximately `SAMPLE_RATE * 5` bytes and then runs prediction, sending back a JSON message with the label. Note: this WebSocket endpoint is simple and may need framing/format adjustments for production.

## Model architecture

`DeepCNN` (in `src/model/cnn.py`):

- Input: single-channel mel-spectrogram shaped (1, 128, MAX_LEN)
- Conv block 1: Conv2d(1->32), BatchNorm, ReLU, MaxPool2d(2)
- Conv block 2: Conv2d(32->64), BatchNorm, ReLU, MaxPool2d(2)
- Conv block 3: Conv2d(64->128), BatchNorm, ReLU, AdaptiveAvgPool2d((4,4))
- Classifier: Flatten -> Dropout(0.3) -> Linear(128*4*4 -> 64) -> ReLU -> Linear(64 -> 3)

The model includes a `load_model` helper to load weights to a specified device.

## Checkpoints

- Checkpoints are saved to the `checkpoints/` folder as `model_YYYYMMDD.pt` and `model_latest.pt`.
- The training pipeline uploads checkpoints to the configured S3 bucket.

## Semi-labeling helper

`command.py --perform semi-label` uses `src/pipelines/semi_label.SemiLabeling` to process pairs in the `LABELING_FOLDER`. It expects `.wav` files and their associated `.txt` label files. After labeling, the generated `.txt` is uploaded to the configured bucket.

## Local development notes

- To run locally without S3, you can stub `BucketManager` or set up a MinIO instance and populate the buckets/folders.
- Ensure the `.env` file contains correct `STORAGE_*` variables when using remote storage.

## Known limitations and TODOs

- WebSocket streaming expects raw WAV bytes and buffers by size; it does not handle audio framing or partial decoding robustly.
- Inference removes the input audio file after prediction (see `src/pipelines/inference.py`) — be careful when passing non-temporary paths.
- No unit tests are included; adding a few tests for preprocessing and inference would help reliability.
- Add configurable hyperparameters (epochs, batch size, lr) to the CLI or config.
- Add CICD pipeline using github actions triggered when we want to perform training / evaluation or semi-labeleing