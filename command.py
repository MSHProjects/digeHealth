import argparse
import os
from src.handlers.data import BucketManager
from config import LABELING_FOLDER
from rich import print
manager = BucketManager()
parser = argparse.ArgumentParser(description="Train Eval Model / Semi Labeling")


parser.add_argument('--perform', required=True, choices=['train', 'semi-label'], help='Choose the operation: train or semi-label')



def main():
    args = parser.parse_args()
    if args.perform == "train":
        from src.pipelines.train_eval import TrainingEval
        train_eval = TrainingEval()
        train_eval.main()
    elif args.perform == "semi-label":
        from src.pipelines.semi_label import SemiLabeling
        files  = manager.list_files(LABELING_FOLDER)
        pairs = list(
            map(
                lambda f: (f,os.path.splitext(f)[0] + ".txt"),
                filter(
                    lambda f: f.endswith(".wav") and os.path.splitext(f)[
                        0] + ".txt" in files,
                    files
                )
            )
        )
        for pair in pairs :
            print(pair)
            labeler = SemiLabeling(audio_path=pair[0], audio_label=pair[1])
            labeler.label_data()
            print("Completed This pair" , pair)
            
            manager.upload_file(pair[1], pair[1])
            
if __name__  == "__main__":
    main()