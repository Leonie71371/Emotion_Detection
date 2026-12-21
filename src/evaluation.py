import numpy as np
import pandas as pd
from sklearn.metrics import (
    f1_score,
    hamming_loss,
    jaccard_score,
    precision_score,
    recall_score,
)


class Evaluate:
    def __init__(self, emotions: list[str]) -> None:
        self.emotions = emotions
        self.index = {emo: i for i, emo in enumerate(emotions)}

    def get_y_true(self, df: pd.DataFrame):
        return df[self.emotions].to_numpy(dtype=int)

    def get_y_pred(self, predictions: list[str], parse):
        y_pred = np.zeros((len(predictions), len(self.emotions)), dtype=int)
        valid = np.ones(len(predictions), dtype=bool)
        for row, text in enumerate(predictions):
            labels = parse(text)
            if labels is None:
                valid[row] = False
                continue
            for label in labels:
                if label in self.index:
                    y_pred[row, self.index[label]] = 1
        return y_pred, valid
    

    def compute_metrics(self, y_true: np.ndarray, y_pred: np.ndarray, valid):
        per_class_f1 = f1_score(y_true, y_pred, average=None, zero_division=0)
        per_class_p = precision_score(y_true, y_pred, average=None, zero_division=0)
        per_class_r = recall_score(y_true, y_pred, average=None, zero_division=0)

        exact = ((y_true == y_pred).all(axis=1) & valid).mean()
        n_pred = y_pred.sum(axis=1)
        n_gold = y_true.sum(axis=1)

        return {
            "exact_match": exact,
            "sample_f1": f1_score(y_true, y_pred, average="samples", zero_division=1),
            "micro_f1": f1_score(y_true, y_pred, average="micro", zero_division=0),
            "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),

            "sample_precision": precision_score(y_true, y_pred, average="samples", zero_division=1),
            "sample_recall": recall_score(y_true, y_pred, average="samples", zero_division=1),
            "jaccard": jaccard_score(y_true, y_pred, average="samples", zero_division=1),
            "hamming_loss": hamming_loss(y_true, y_pred),

            "parse_failure_rate": 1 - valid.mean(),
            "empty_pred_rate": ((n_pred == 0) & valid).mean(),
            "empty_gold_rate": (n_gold == 0).mean(),
            "avg_pred_labels": n_pred[valid].mean() if valid.any() else 0.0,
            "avg_gold_labels": n_gold.mean(),

            **{f"f1_{emotion}": score for emotion, score in zip(self.emotions, per_class_f1)},
            **{f"precision_{emotion}": score for emotion, score in zip(self.emotions, per_class_p)},
            **{f"recall_{emotion}": score for emotion, score in zip(self.emotions, per_class_r)},
            **{f"support_{emotion}": int(y_true[:, i].sum()) for i, emotion in enumerate(self.emotions)}
        }