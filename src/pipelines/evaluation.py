import os
import torch
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_fscore_support

from src.model.cnn import DeepCNN
from src.handlers.audio_processor import AudioEventDataset
from config import LABELS , CHECKPOINTS



# if __name__ == "__main__":
#     evaluate_model([
#     ("../data/AS_1.wav", "../data/AS_1.txt"),
#     ("../data/23M74M.wav", "../data/23M74M.txt")
# ])