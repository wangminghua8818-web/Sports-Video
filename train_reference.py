from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from bssta_core import FeatureLevelBSSTADetector


def main():
    torch.manual_seed(42)

    output_dir = Path("outputs")
    output_dir.mkdir(exist_ok=True)

    num_samples = 64
    clip_len = 8
    channels = 32
    height = 7
    width = 7
    num_classes = 15

    features = torch.randn(num_samples, clip_len, channels, height, width)
    labels = torch.randint(0, num_classes, (num_samples,))
    boxes = torch.rand(num_samples, 4)
    ball_xy = torch.rand(num_samples, clip_len, 2)
    ball_xy[..., 0] *= width - 1
    ball_xy[..., 1] *= height - 1
    visibility = torch.ones(num_samples, clip_len)

    loader = DataLoader(
        TensorDataset(features, labels, boxes, ball_xy, visibility),
        batch_size=8,
        shuffle=True,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = FeatureLevelBSSTADetector(channels=channels, num_classes=num_classes).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.05)

    history = []

    for epoch in range(2):
        model.train()
        total_loss = 0.0
        for feat, label, box, bxy, vis in loader:
            feat = feat.to(device)
            label = label.to(device)
            box = box.to(device)
            bxy = bxy.to(device)
            vis = vis.to(device)

            optimizer.zero_grad(set_to_none=True)
            out = model(feat, ball_xy=bxy, ball_visibility=vis)

            cls_loss = F.cross_entropy(out["logits"], label)
            box_loss = F.smooth_l1_loss(out["boxes"], box)
            bpa_loss = out["aux"].get("bpa_loss", torch.tensor(0.0, device=device))
            lb_loss = out["aux"].get("load_balance_loss", torch.tensor(0.0, device=device))
            loss = cls_loss + 5.0 * box_loss + 0.2 * bpa_loss + lb_loss

            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach().cpu())

        metrics = {"epoch": epoch + 1, "loss": total_loss / len(loader)}
        history.append(metrics)
        print(json.dumps(metrics))

    torch.save(model.state_dict(), output_dir / "bssta_core_state_dict.pt")
    (output_dir / "train_metrics.json").write_text(json.dumps(history, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
