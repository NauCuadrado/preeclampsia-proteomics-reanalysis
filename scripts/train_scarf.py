"""Stage I — Self-supervised contrastive pre-training (SCARF).

Trains an encoder on the union of unlabeled proteomic samples from both
cohorts. The resulting encoder weights become the initialization for
Stages II (pathway encoder) and III (IRM fine-tuning).

Usage
-----
    python scripts/train_scarf.py

Outputs (results/stage1_scarf/):
    encoder.pt       PyTorch state_dict of the encoder + projector
    train_log.csv    per-epoch InfoNCE loss
    stats.npz        the log2+z-score mean/std used to preprocess
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.loader import load_all, common_proteins
from src.preprocessing.transforms import build_matrix
from src.data.torch_dataset import make_pretraining_dataset
from src.models.scarf import SCARF, SCARFConfig, FeatureCorruption, info_nce_loss


DATA_PATH = ROOT / "data" / "raw" / "registry_proteomic_models_preeclampsia.xlsx"
OUT_DIR = ROOT / "results" / "stage1_scarf"


def main(
    epochs: int = 200,
    batch_size: int = 64,
    lr: float = 1e-3,
    weight_decay: float = 1e-5,
    patience: int = 25,
    seed: int = 0,
) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed); np.random.seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    # ---- Load + preprocess ---------------------------------------------
    cohorts = load_all(DATA_PATH)
    feats = common_proteins(cohorts)
    matrices = {n: build_matrix(c, features=feats) for n, c in cohorts.items()}
    dataset, stats = make_pretraining_dataset(matrices)
    n, p = dataset.X.shape
    print(f"Pre-training samples: {n}  |  proteins: {p}")
    np.savez(OUT_DIR / "stats.npz", **stats)

    # ---- Split: 90% train / 10% val for early stopping ------------------
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    cut = int(0.9 * n)
    train_idx, val_idx = idx[:cut], idx[cut:]
    X_train = torch.from_numpy(dataset.X[train_idx])
    X_val = torch.from_numpy(dataset.X[val_idx])

    # ---- Build model + corruption augmenter ----------------------------
    cfg = SCARFConfig(in_dim=p)
    model = SCARF(cfg).to(device)
    corrupt = FeatureCorruption(X_train, corruption_rate=cfg.corruption_rate,
                                seed=seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    print(f"Encoder params: {sum(p.numel() for p in model.parameters()):,}")

    # ---- Training loop --------------------------------------------------
    log: list[dict] = []
    best_val = float("inf")
    best_state = None
    bad_epochs = 0

    train_loader = DataLoader(
        torch.utils.data.TensorDataset(X_train),
        batch_size=batch_size, shuffle=True, drop_last=True,
    )

    t0 = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        running = 0.0
        for (xb,) in train_loader:
            xb = xb.to(device)
            v1 = corrupt(xb).to(device)
            v2 = corrupt(xb).to(device)
            z1, z2 = model(v1), model(v2)
            loss = info_nce_loss(z1, z2, temperature=cfg.temperature)
            opt.zero_grad()
            loss.backward()
            opt.step()
            running += loss.item() * xb.size(0)
        train_loss = running / len(train_loader.dataset)

        # Validation loss (no dropout, no grad)
        model.eval()
        with torch.no_grad():
            v1 = corrupt(X_val).to(device)
            v2 = corrupt(X_val).to(device)
            z1, z2 = model(v1), model(v2)
            val_loss = info_nce_loss(z1, z2, temperature=cfg.temperature).item()

        log.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})
        if epoch % 10 == 0 or epoch == 1:
            print(f"  epoch {epoch:3d}  train {train_loss:.4f}  val {val_loss:.4f}")

        if val_loss < best_val - 1e-4:
            best_val = val_loss
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                print(f"Early stopping at epoch {epoch} (no val improvement "
                      f"for {patience} epochs).")
                break

    # ---- Save -----------------------------------------------------------
    torch.save({"state_dict": best_state, "cfg": cfg.__dict__},
               OUT_DIR / "encoder.pt")
    pd.DataFrame(log).to_csv(OUT_DIR / "train_log.csv", index=False)
    elapsed = time.time() - t0
    print(f"\nDone. Best val loss = {best_val:.4f}. Elapsed {elapsed/60:.1f} min.")
    print(f"Saved encoder to {OUT_DIR / 'encoder.pt'}")


if __name__ == "__main__":
    main()
