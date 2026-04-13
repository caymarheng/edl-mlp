from __future__ import annotations

import unittest
from pathlib import Path

import torch

from src.food_service_edl_demo.data import load_demo_bundle
from src.food_service_edl_demo.model import EDLMLP, edl_loss


ROOT = Path(__file__).resolve().parents[1]


class TestFoodServiceEDLDemo(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.bundle = load_demo_bundle(ROOT)

    def test_demo_bundle_shapes(self) -> None:
        bundle = self.bundle
        self.assertGreater(bundle.train_cat.shape[0], 0)
        self.assertEqual(bundle.train_cat.shape[0], bundle.train_num.shape[0])
        self.assertEqual(bundle.train_cat.shape[0], bundle.train_txt.shape[0])
        self.assertEqual(bundle.train_cat.shape[0], bundle.y_train.shape[0])
        self.assertGreater(bundle.text_dim, 0)

    def test_model_forward_and_loss(self) -> None:
        bundle = self.bundle
        model = EDLMLP(
            cat_cards=bundle.cat_cards,
            num_dim=bundle.train_num.shape[1],
            text_dim=bundle.text_dim,
            text_proj_dim=64,
            hidden_dims=(128, 64),
            dropout=0.1,
        )
        x_cat = torch.as_tensor(bundle.train_cat[:32], dtype=torch.long)
        x_num = torch.as_tensor(bundle.train_num[:32], dtype=torch.float32)
        x_txt = torch.as_tensor(bundle.train_txt[:32], dtype=torch.float32)
        y = torch.as_tensor(bundle.y_train[:32], dtype=torch.long)
        target = torch.nn.functional.one_hot(y, num_classes=2).float()

        alpha = model(x_cat, x_num, x_txt)
        loss = edl_loss(alpha, target, epoch=1, anneal_step=10)

        self.assertEqual(alpha.shape, (32, 2))
        self.assertTrue(torch.all(alpha > 1.0))
        self.assertTrue(torch.isfinite(loss).item())


if __name__ == "__main__":
    unittest.main()
