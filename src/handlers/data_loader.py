from src.handlers.data import BucketManager
from config import *
import os


class DataLoader:
    def __init__(self, local_loader: str, remote_folder: str):
        self.bucket = BucketManager()
        self.local_folder = local_loader
        self.remote_folder = remote_folder
        os.makedirs(self.local_folder, exist_ok=True)

    def download_data(self) -> str:
        files: list[str] = self.bucket.list_files(self.remote_folder)
        for file in files:
            self.bucket.download_file(file, os.path.join(
                self.local_folder, file.replace(f"{self.remote_folder}/", "")))
        return self.local_folder


class TrainingLoader(DataLoader):
    def __init__(self):
        super().__init__("training", TRAINING_FOLDER)
        


class EvaluationLoader(DataLoader):
    def __init__(self):
        super().__init__("validation", VALIDATION_FOLDER)
