from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score
from torch.utils.data import DataLoader, WeightedRandomSampler

from src.food_service_edl_demo.data import InspectionDataset, load_demo_bundle
from src.food_service_edl_demo.metrics import add_selective_metrics, find_best_threshold, get_uncertainty_cutoffs, summarize_metrics
from src.food_service_edl_demo.model import EDLMLP, edl_loss


ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"
RESULTS_JSON = RESULTS_DIR / "demo_results.json"
RESULTS_TXT = RESULTS_DIR / "demo_results.txt"
PREDICTIONS_CSV = RESULTS_DIR / "demo_predictions.csv"
CHECKPOINT_PT = RESULTS_DIR / "demo_model.pt"


def seed_everything(seed: int = 2026) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@torch.no_grad()
def predict(model: torch.nn.Module, loader: DataLoader, device: torch.device):
    model.eval()
    ys, probs, uncs = [], [], []
    for x_cat, x_num, x_txt, y in loader:
        x_cat = x_cat.to(device)
        x_num = x_num.to(device)
        x_txt = x_txt.to(device)
        alpha = model(x_cat, x_num, x_txt)
        s = alpha.sum(dim=1, keepdim=True)
        prob = (alpha / s)[:, 1]
        unc = 2.0 / s.squeeze(1)
        ys.append(y.numpy())
        probs.append(prob.cpu().numpy())
        uncs.append(unc.cpu().numpy())
    return np.concatenate(ys), np.concatenate(probs), np.concatenate(uncs)


def main() -> None:
    seed_everything(2026)
    RESULTS_DIR.mkdir(exist_ok=True)
    device = torch.device("cpu")

    bundle = load_demo_bundle(ROOT)

    train_ds = InspectionDataset(bundle.train_cat, bundle.train_num, bundle.train_txt, bundle.y_train)
    valid_ds = InspectionDataset(bundle.valid_cat, bundle.valid_num, bundle.valid_txt, bundle.y_valid)
    test_ds = InspectionDataset(bundle.test_cat, bundle.test_num, bundle.test_txt, bundle.y_test)

    class_counts = np.bincount(bundle.y_train)
    class_weights = 1.0 / class_counts
    sample_weights = class_weights[bundle.y_train]
    sampler = WeightedRandomSampler(torch.DoubleTensor(sample_weights), num_samples=len(sample_weights), replacement=True)

    train_loader = DataLoader(train_ds, batch_size=256, sampler=sampler)
    valid_loader = DataLoader(valid_ds, batch_size=512, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=512, shuffle=False)

    model = EDLMLP(
        cat_cards=bundle.cat_cards,
        num_dim=bundle.train_num.shape[1],
        text_dim=bundle.text_dim,
        text_proj_dim=128,
        hidden_dims=(256, 128),
        dropout=0.2,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)

    best_state = None
    best_valid_auprc = -1.0
    bad_epochs = 0
    patience = 6

    for epoch in range(1, 31):
        model.train()
        for x_cat, x_num, x_txt, y in train_loader:
            x_cat = x_cat.to(device)
            x_num = x_num.to(device)
            x_txt = x_txt.to(device)
            y = y.to(device)
            target = torch.nn.functional.one_hot(y, num_classes=2).float()
            alpha = model(x_cat, x_num, x_txt)
            loss = edl_loss(alpha, target, epoch=epoch, anneal_step=10)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        y_valid, p_valid, u_valid = predict(model, valid_loader, device)
        valid_auprc = average_precision_score(y_valid, p_valid)
        if valid_auprc > best_valid_auprc:
            best_valid_auprc = valid_auprc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
        if bad_epochs >= patience:
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    y_valid, p_valid, u_valid = predict(model, valid_loader, device)
    y_test, p_test, u_test = predict(model, test_loader, device)
    threshold = find_best_threshold(y_valid, p_valid)
    uncertainty_cutoffs = get_uncertainty_cutoffs(u_valid)

    valid_metrics = summarize_metrics(y_valid, p_valid, threshold, u_valid)
    test_metrics = summarize_metrics(y_test, p_test, threshold, u_test)
    add_selective_metrics(valid_metrics, y_valid, p_valid, threshold, u_valid, cutoffs=uncertainty_cutoffs)
    add_selective_metrics(test_metrics, y_test, p_test, threshold, u_test, cutoffs=uncertainty_cutoffs)

    results = {
        "demo_subset": "restaurant_hist_text",
        "train_rows": int(len(bundle.y_train)),
        "valid_rows": int(len(bundle.y_valid)),
        "test_rows": int(len(bundle.y_test)),
        "text_dim": int(bundle.text_dim),
        "valid_uncertainty_cutoffs": uncertainty_cutoffs,
        "valid": valid_metrics,
        "test": test_metrics,
    }
    RESULTS_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")

    checkpoint = {
        "model_state_dict": model.state_dict(),
        "cat_cards": bundle.cat_cards,
        "num_dim": int(bundle.train_num.shape[1]),
        "text_dim": int(bundle.text_dim),
        "text_proj_dim": 128,
        "hidden_dims": (256, 128),
        "dropout": 0.2,
        "threshold": float(threshold),
        "valid_uncertainty_cutoffs": uncertainty_cutoffs,
    }
    torch.save(checkpoint, CHECKPOINT_PT)

    pred_df = []
    for split_name, y, p, u in [("valid", y_valid, p_valid, u_valid), ("test", y_test, p_test, u_test)]:
        split_df = {
            "split": split_name,
            "y_true": y,
            "prob": p,
            "uncertainty": u,
            "threshold": np.repeat(threshold, len(y)),
        }
        pred_df.append(pd.DataFrame(split_df))

    pd.concat(pred_df, axis=0).to_csv(PREDICTIONS_CSV, index=False)

    lines = [
        "Demo run completed.",
        "",
        f"subset: restaurant_hist_text",
        f"text_dim: {bundle.text_dim}",
        f"selected_threshold_from_valid: {threshold:.4f}",
        f"valid_uncertainty_cutoffs: {uncertainty_cutoffs}",
        f"checkpoint: {CHECKPOINT_PT.name}",
        "",
        "test metrics:",
    ]
    for key, value in test_metrics.items():
        lines.append(f"  {key}: {value:.4f}" if isinstance(value, float) else f"  {key}: {value}")
    RESULTS_TXT.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
