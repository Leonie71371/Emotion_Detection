import re
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score


class Evaluate:
    def __init__(self, emotions: list[str]) -> None:
        self.emotions = emotions
        self.index = {emo: i for i, emo in enumerate(emotions)}

    def get_y_true(self, df: pd.DataFrame):
        return df[self.emotions].to_numpy(dtype=int)

    def get_y_pred(self, predictions: list[str]):
        y_pred = np.zeros((len(predictions), len(self.emotions)), dtype=int)
        for row, text in enumerate(predictions):
            for token in re.findall(r"[^\W\d_]+", str(text).lower()):
                if token in self.index:
                    y_pred[row, self.index[token]] = 1
        return y_pred

    def compute_metrics(self, y_true: np.ndarray, y_pred: np.ndarray):
        per_class = f1_score(y_true, y_pred, average=None, zero_division=0)
        return {
            "micro_f1": f1_score(y_true, y_pred, average="micro", zero_division=0),
            "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
            "sample_f1": f1_score(y_true, y_pred, average="samples", zero_division=0),
            "exact_match": accuracy_score(y_true, y_pred),
            **{f"f1_{emo}": score for emo, score in zip(self.emotions, per_class)},
        }

    # make a method that runs k number of times and then save the results for each run 
    # then after all runs calculate the mean and the standard deviation of all the results and save those somewhere as well