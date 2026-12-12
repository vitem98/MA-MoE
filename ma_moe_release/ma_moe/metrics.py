"""Metric definitions used by the conference experiments."""
import numpy as np
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score

def compute_metrics(y: np.ndarray, p: np.ndarray, actions: list[str], loss_val=None) -> dict:
    pred = (p >= 0.5).astype(np.int32)
    metrics = {
        "loss": loss_val,
        "mAP": float(average_precision_score(y, p, average="macro")),
        "mAP_micro": float(average_precision_score(y, p, average="micro")),
        "accuracy": float((y.argmax(axis=1) == p.argmax(axis=1)).mean()),
        "f1_macro": float(f1_score(y, pred, average="macro", zero_division=0)),
        "f1_micro": float(f1_score(y, pred, average="micro", zero_division=0)),
        "precision_macro": float(precision_score(y, pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y, pred, average="macro", zero_division=0)),
        "per_class": {},
    }
    for i, name in enumerate(actions):
        support = int(y[:, i].sum())
        if support == 0:
            metrics["per_class"][name] = {
                "ap": None, "f1": None, "precision": None, "recall": None, "support": 0
            }
            continue
        metrics["per_class"][name] = {
            "ap": float(average_precision_score(y[:, i], p[:, i])),
            "f1": float(f1_score(y[:, i], pred[:, i], zero_division=0)),
            "precision": float(precision_score(y[:, i], pred[:, i], zero_division=0)),
            "recall": float(recall_score(y[:, i], pred[:, i], zero_division=0)),
            "support": support,
        }
    return metrics
