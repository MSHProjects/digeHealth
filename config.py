from os import getenv
from dotenv import load_dotenv
load_dotenv()
STORAGE_ACCESS_KEY = getenv("STORAGE_ACCESS_KEY")
STORAGE_SECRET_KEY = getenv("STORAGE_SECRET_KEY")
STORAGE_ENDPOINT = getenv("STORAGE_ENDPOINT")
BUCKET_NAME = "dataset"
TRAINING_FOLDER = "training"
VALIDATION_FOLDER = "validation"
RESULTS_FOLDER = "results"
LABELING_FOLDER = "semiLabeling"
CHECKPOINTS = "checkpoints"
LABELS = {'b': 0, 'mb': 1, 'h': 2}
MAX_LEN = 64
SAMPLE_RATE = 22050