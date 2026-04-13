from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.food_service_edl_demo.data import InspectionDataset, load_demo_bundle
from src.food_service_edl_demo.model import EDLMLP


ROOT = Path(__file__).resolve().parent
CHECKPOINT_PT = ROOT / "results" / "demo_model.pt"


@torch.no_grad()
def predict(model: torch.nn.Module, loader: DataLoader, device: torch.device):
    model.eval()
    probs, uncs = [], []
    for x_cat, x_num, x_txt, _ in loader:
        x_cat = x_cat.to(device)
        x_num = x_num.to(device)
        x_txt = x_txt.to(device)
        alpha = model(x_cat, x_num, x_txt)
        s = alpha.sum(dim=1, keepdim=True)
        probs.append((alpha / s)[:, 1].cpu().numpy())
        uncs.append((2.0 / s.squeeze(1)).cpu().numpy())
    return np.concatenate(probs), np.concatenate(uncs)


def main() -> None:
    if not CHECKPOINT_PT.exists():
        raise FileNotFoundError("Missing results/demo_model.pt. Run `python train_demo.py` first.")

    device = torch.device("cpu")
    bundle = load_demo_bundle(ROOT)
    checkpoint = torch.load(CHECKPOINT_PT, map_location=device)

    model = EDLMLP(
        cat_cards=checkpoint["cat_cards"],
        num_dim=checkpoint["num_dim"],
        text_dim=checkpoint["text_dim"],
        text_proj_dim=checkpoint["text_proj_dim"],
        hidden_dims=tuple(checkpoint["hidden_dims"]),
        dropout=checkpoint["dropout"],
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])

    test_mask = bundle.full_df["split"] == "test"
    test_ds = InspectionDataset(bundle.test_cat, bundle.test_num, bundle.test_txt, bundle.y_test)
    test_loader = DataLoader(test_ds, batch_size=512, shuffle=False)
    prob, unc = predict(model, test_loader, device)

    test_df = bundle.full_df.loc[test_mask, [
        "nys_health_operation_id",
        "insp_dt",
        "county",
        "facility_city",
        "food_service_description",
        "inspection_type",
        "risk_high",
    ]].reset_index(drop=True)
    test_df["prob"] = prob
    test_df["uncertainty"] = unc
    test_df["pred"] = (prob >= checkpoint["threshold"]).astype(int)

    top = test_df.sort_values(["prob", "uncertainty"], ascending=[False, True]).head(10)
    print("Top 10 predicted high-risk demo examples")
    print("")
    print(top.to_string(index=False))


if __name__ == "__main__":
    main()
