from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


CAT_COLS = [
    "county",
    "facility_city",
    "food_service_type",
    "food_service_description",
    "inspection_type",
]

NUM_COLS = [
    "year",
    "month",
    "month_sin",
    "month_cos",
    "is_reinsp",
    "prev_inspections",
    "days_since_prev",
    "prev_total_critical_violations",
    "prev_total_crit_not_corrected",
    "prev_total_noncritical_violations",
    "prev_risk_anycrit",
    "prev_risk_high",
    "prev_is_reinsp",
    "avg_total_critical_violations_hist",
    "avg_total_crit_not_corrected_hist",
    "avg_total_noncritical_violations_hist",
    "avg_risk_anycrit_hist",
    "avg_risk_high_hist",
    "avg_is_reinsp_hist",
    "last3_total_critical_violations_sum",
    "last3_total_noncritical_violations_sum",
    "last3_risk_high_sum",
    "hist_text_len",
]


@dataclass
class DemoBundle:
    full_df: pd.DataFrame
    train_cat: np.ndarray
    valid_cat: np.ndarray
    test_cat: np.ndarray
    train_num: np.ndarray
    valid_num: np.ndarray
    test_num: np.ndarray
    train_txt: np.ndarray
    valid_txt: np.ndarray
    test_txt: np.ndarray
    y_train: np.ndarray
    y_valid: np.ndarray
    y_test: np.ndarray
    cat_cards: list[int]
    cat_cols: list[str]
    num_cols: list[str]
    text_dim: int


class InspectionDataset(Dataset):
    def __init__(self, x_cat: np.ndarray, x_num: np.ndarray, x_txt: np.ndarray, y: np.ndarray):
        self.x_cat = torch.as_tensor(x_cat, dtype=torch.long)
        self.x_num = torch.as_tensor(x_num, dtype=torch.float32)
        self.x_txt = torch.as_tensor(x_txt, dtype=torch.float32)
        self.y = torch.as_tensor(y, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int):
        return self.x_cat[idx], self.x_num[idx], self.x_txt[idx], self.y[idx]


def encode_categoricals(train_df: pd.DataFrame, valid_df: pd.DataFrame, test_df: pd.DataFrame, cat_cols: list[str]):
    train_enc = pd.DataFrame(index=train_df.index)
    valid_enc = pd.DataFrame(index=valid_df.index)
    test_enc = pd.DataFrame(index=test_df.index)
    cat_cards: list[int] = []

    for col in cat_cols:
        vals = train_df[col].fillna("__MISSING__").astype(str)
        uniq = pd.Index(sorted(vals.unique()))
        mapping = {v: i + 1 for i, v in enumerate(uniq)}

        def enc(series: pd.Series) -> pd.Series:
            return series.fillna("__MISSING__").astype(str).map(mapping).fillna(0).astype(int)

        train_enc[col] = enc(train_df[col])
        valid_enc[col] = enc(valid_df[col])
        test_enc[col] = enc(test_df[col])
        cat_cards.append(len(mapping))

    return train_enc.values, valid_enc.values, test_enc.values, cat_cards


def scale_numerics(train_df: pd.DataFrame, valid_df: pd.DataFrame, test_df: pd.DataFrame, num_cols: list[str]):
    train_num = train_df[num_cols].copy()
    valid_num = valid_df[num_cols].copy()
    test_num = test_df[num_cols].copy()

    med = train_num.median()
    train_num = train_num.fillna(med)
    valid_num = valid_num.fillna(med)
    test_num = test_num.fillna(med)

    mean = train_num.mean()
    std = train_num.std().replace(0, 1)

    train_num = ((train_num - mean) / std).values.astype(np.float32)
    valid_num = ((valid_num - mean) / std).values.astype(np.float32)
    test_num = ((test_num - mean) / std).values.astype(np.float32)
    return train_num, valid_num, test_num


def load_demo_bundle(root: str | Path) -> DemoBundle:
    root = Path(root)
    data_dir = root / "data"
    df = pd.read_csv(data_dir / "demo_modeling.csv")
    text_arr = np.load(data_dir / "demo_text_embeddings.npz")["tvec"].astype(np.float32)

    train_mask = df["split"] == "train"
    valid_mask = df["split"] == "valid"
    test_mask = df["split"] == "test"

    train_df = df.loc[train_mask].copy()
    valid_df = df.loc[valid_mask].copy()
    test_df = df.loc[test_mask].copy()

    train_cat, valid_cat, test_cat, cat_cards = encode_categoricals(train_df, valid_df, test_df, CAT_COLS)
    train_num, valid_num, test_num = scale_numerics(train_df, valid_df, test_df, NUM_COLS)

    return DemoBundle(
        full_df=df,
        train_cat=train_cat,
        valid_cat=valid_cat,
        test_cat=test_cat,
        train_num=train_num,
        valid_num=valid_num,
        test_num=test_num,
        train_txt=text_arr[train_mask.to_numpy()],
        valid_txt=text_arr[valid_mask.to_numpy()],
        test_txt=text_arr[test_mask.to_numpy()],
        y_train=train_df["risk_high"].to_numpy(dtype=int),
        y_valid=valid_df["risk_high"].to_numpy(dtype=int),
        y_test=test_df["risk_high"].to_numpy(dtype=int),
        cat_cards=cat_cards,
        cat_cols=CAT_COLS,
        num_cols=NUM_COLS,
        text_dim=int(text_arr.shape[1]),
    )
