from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, precision_recall_fscore_support, roc_auc_score


def ece_score(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    quantiles = np.quantile(y_prob, np.linspace(0.0, 1.0, n_bins + 1))
    quantiles[0] = 0.0
    quantiles[-1] = 1.0
    ece = 0.0
    for i in range(n_bins):
        lo, hi = quantiles[i], quantiles[i + 1]
        if i == n_bins - 1:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)
        if mask.sum() == 0:
            continue
        acc = y_true[mask].mean()
        conf = y_prob[mask].mean()
        ece += np.abs(acc - conf) * mask.mean()
    return float(ece)


def find_best_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    best_t = 0.5
    best_f1 = -1.0
    for t in np.linspace(0.05, 0.95, 91):
        pred = (y_prob >= t).astype(int)
        _, _, f1, _ = precision_recall_fscore_support(y_true, pred, average="binary", zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_t = float(t)
    return best_t


def summarize_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float, uncertainty: np.ndarray) -> dict:
    pred = (y_prob >= threshold).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, pred, average="binary", zero_division=0)
    return {
        "auroc": float(roc_auc_score(y_true, y_prob)),
        "auprc": float(average_precision_score(y_true, y_prob)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "brier": float(brier_score_loss(y_true, y_prob)),
        "ece": float(ece_score(y_true, y_prob)),
        "threshold": float(threshold),
        "uncertainty_mean": float(np.mean(uncertainty)),
    }


def get_uncertainty_cutoffs(uncertainty: np.ndarray, coverage_levels: tuple[int, ...] = (90, 80)) -> dict[int, float]:
    return {cov: float(np.quantile(uncertainty, cov / 100.0)) for cov in coverage_levels}


def add_selective_metrics(
    metrics: dict,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    uncertainty: np.ndarray,
    coverage_levels: tuple[int, ...] = (90, 80),
    cutoffs: dict[int, float] | None = None,
) -> None:
    pred = (y_prob >= threshold).astype(int)
    if cutoffs is None:
        cutoffs = get_uncertainty_cutoffs(uncertainty, coverage_levels)
    for cov in coverage_levels:
        cutoff = cutoffs[cov]
        keep = uncertainty <= cutoff
        metrics[f"coverage_keep_{cov}"] = float(keep.mean())
        if keep.sum() == 0 or len(np.unique(y_true[keep])) < 2:
            metrics[f"f1_keep_{cov}"] = float("nan")
            metrics[f"recall_keep_{cov}"] = float("nan")
            continue
        _, recall_k, f1_k, _ = precision_recall_fscore_support(y_true[keep], pred[keep], average="binary", zero_division=0)
        metrics[f"f1_keep_{cov}"] = float(f1_k)
        metrics[f"recall_keep_{cov}"] = float(recall_k)
