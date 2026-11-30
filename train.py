"""Training and evaluation -- single-node graph enforced, with progress bars."""
import os
import time
import json
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

from utils import (
    ESGEventDataset, set_seed, weighted_f1, auc_i_e,
    rmse, mape, build_samples_from_dir,
)
from model import DIPGNN


# ------------------------------------------------------------------ #
#  Enforce single-node graph:
#     x -> (1,T,F), adj/lags -> (1,1), labels -> (1,T)
# ------------------------------------------------------------------ #
def _prepare_batch(batch, device):
    x = batch["x"].to(device).float()
    labels = batch["labels"].to(device).long()

    while x.dim() > 3 and x.size(0) == 1:
        x = x.squeeze(0)
    if x.dim() == 2:
        x = x.unsqueeze(0)
    x = x[0:1]
    T = x.size(1)

    adj = torch.ones(1, 1, device=device, dtype=torch.float32)
    lags = torch.zeros(1, 1, device=device, dtype=torch.float32)

    if labels.dim() == 1:
        labels = labels.unsqueeze(0)
    if labels.dim() > 2:
        labels = labels.reshape(1, -1)
    labels = labels[0:1, :T]

    return x, adj, lags, labels


# ------------------------------------------------------------------ #
#  Loss function (Eq. 9)
# ------------------------------------------------------------------ #
def compute_loss(model, batch, cfg, device):
    x, adj, lags, labels = _prepare_batch(batch, device)

    P, H, X = model(x, adj, lags)

    log_p = torch.log(P.clamp(min=1e-8))
    l_state = F.nll_loss(
        log_p.reshape(-1, 6),
        labels.reshape(-1),
        reduction="mean",
    )

    recon = model.decoder(H.reshape(-1, H.size(-1)))
    l_recon = F.mse_loss(recon, X.reshape(-1, X.size(-1)))

    if P.size(1) > 1:
        l_smooth = F.mse_loss(P[:, 1:, :], P[:, :-1, :])
    else:
        l_smooth = torch.tensor(0.0, device=device)

    total = l_state + cfg.train.alpha_recon * l_recon + cfg.train.beta_smooth * l_smooth
    return total, {"state": l_state.item(), "recon": l_recon.item(), "smooth": l_smooth.item()}


# ------------------------------------------------------------------ #
#  Train one epoch (with tqdm progress bar)
# ------------------------------------------------------------------ #
def train_one_epoch(model, loader, optimizer, cfg, device, epoch):
    model.train()
    total_loss = 0.0
    n_batches = 0
    pbar = tqdm(loader, desc=f"Epoch {epoch:03d} [Train]", ncols=100, leave=False)
    for batch in pbar:
        optimizer.zero_grad()
        loss, parts = compute_loss(model, batch, cfg, device)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip)
        optimizer.step()
        total_loss += loss.item()
        n_batches += 1
        if n_batches % cfg.train.log_interval == 0:
            pbar.set_postfix({
                "loss": f"{total_loss / n_batches:.4f}",
                "state": f"{parts['state']:.4f}",
                "recon": f"{parts['recon']:.4f}",
                "smooth": f"{parts['smooth']:.4f}",
            })
    return total_loss / max(n_batches, 1)


# ------------------------------------------------------------------ #
#  Evaluation (with tqdm progress bar)
# ------------------------------------------------------------------ #
@torch.no_grad()
def evaluate(model, loader, cfg, device, tag="Val"):
    model.eval()
    y_true_all, y_pred_all, prob_all = [], [], []
    macros, macro_true = [], []
    state_w = np.array(cfg.model.state_weights, dtype=np.float32)

    pbar = tqdm(loader, desc=f"{tag:>5} [Eval] ", ncols=100, leave=False)
    for batch in pbar:
        x, adj, lags, labels = _prepare_batch(batch, device)
        P, H, X = model(x, adj, lags)
        _, macro = model.decode_situational(P)

        y_true_all.append(labels.cpu().numpy().reshape(-1))
        y_pred_all.append(P.argmax(-1).cpu().numpy().reshape(-1))
        prob_all.append(P.cpu().numpy().reshape(-1, 6))
        macros.append(macro.cpu().numpy())

        lab_np = labels.cpu().numpy()
        w_seq = state_w[lab_np]
        macro_true.append(w_seq.mean(axis=0))

    y_true = np.concatenate(y_true_all)
    y_pred = np.concatenate(y_pred_all)
    prob = np.concatenate(prob_all, 0)

    L = min(min(len(m) for m in macros), min(len(m) for m in macro_true))
    macro_pred = np.mean(np.stack([m[:L] for m in macros], 0), axis=0)
    macro_gt = np.mean(np.stack([m[:L] for m in macro_true], 0), axis=0)

    return {
        "weighted_f1": weighted_f1(y_true, y_pred),
        "auc_ie": auc_i_e(y_true, prob),
        "macro_rmse": rmse(macro_pred, macro_gt),
        "macro_mape": mape(macro_pred, macro_gt),
    }


# ------------------------------------------------------------------ #
#  Main training loop
# ------------------------------------------------------------------ #
def run_training(cfg):
    set_seed(cfg.train.seed)
    device = torch.device(
        cfg.train.device if torch.cuda.is_available() else "cpu"
    )
    print(f"[DIPGNN] Device: {device}")

    print("[DIPGNN] Loading data ...")
    train_samples = build_samples_from_dir(cfg, "train")
    val_samples = build_samples_from_dir(cfg, "val")
    test_samples = build_samples_from_dir(cfg, "test")
    print(f"[DIPGNN] Samples: train={len(train_samples)} "
          f"val={len(val_samples)} test={len(test_samples)}")

    if len(train_samples) == 0:
        raise RuntimeError("Train samples empty.")

    if cfg.model.input_dim == 0:
        cfg.model.input_dim = train_samples[0]["x"].shape[-1]
        cfg.data.input_dim = cfg.model.input_dim
    print(f"[DIPGNN] Input dim = {cfg.model.input_dim}")

    train_ds = ESGEventDataset(train_samples)
    val_ds = ESGEventDataset(val_samples)
    test_ds = ESGEventDataset(test_samples)

    def _collate(b):
        return b[0] if isinstance(b, list) else b

    train_loader = DataLoader(train_ds, batch_size=1, shuffle=True,
                              collate_fn=_collate, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False,
                            collate_fn=_collate, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=1, shuffle=False,
                             collate_fn=_collate, num_workers=0)

    model = DIPGNN(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[DIPGNN] Trainable parameters: {n_params:,}")

    optimizer = AdamW(model.parameters(), lr=cfg.train.lr,
                      weight_decay=cfg.train.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=cfg.train.epochs,
                                  eta_min=cfg.train.min_lr)

    best_f1 = -1.0
    best_path = os.path.join(cfg.train.save_dir, "dipgnn_best.pt")

    for epoch in range(1, cfg.train.epochs + 1):
        t0 = time.time()
        train_loss = train_one_epoch(model, train_loader, optimizer, cfg, device, epoch)
        scheduler.step()
        val_metrics = evaluate(model, val_loader, cfg, device, tag="Val")
        dt = time.time() - t0

        lr_now = optimizer.param_groups[0]["lr"]
        print(f"Epoch {epoch:03d} | loss={train_loss:.4f} | "
              f"val_F1={val_metrics['weighted_f1']:.4f} | "
              f"val_AUC_IE={val_metrics['auc_ie']:.4f} | "
              f"val_RMSE={val_metrics['macro_rmse']:.4f} | "
              f"lr={lr_now:.2e} | {dt:.1f}s")

        if val_metrics["weighted_f1"] > best_f1:
            best_f1 = val_metrics["weighted_f1"]
            # Save only serializable primitives (no cfg object)
            torch.save(
                {
                    "model": model.state_dict(),
                    "input_dim": cfg.model.input_dim,
                    "hidden_dim": cfg.model.hidden_dim,
                    "num_states": cfg.model.num_states,
                    "epoch": epoch,
                    "val_metrics": val_metrics,
                },
                best_path,
            )
            print(f"  -> saved best model (F1={best_f1:.4f})")

    # Load best checkpoint (weights_only=False for PyTorch 2.6+ compatibility)
    if os.path.exists(best_path):
        best_ckpt = torch.load(best_path, map_location=device, weights_only=False)
        model.load_state_dict(best_ckpt["model"])

    test_metrics = evaluate(model, test_loader, cfg, device, tag="Test")
    print("\n===== Test Results =====")
    for k, v in test_metrics.items():
        print(f"  {k}: {v:.4f}")

    out_path = os.path.join(cfg.train.output_dir, "test_metrics.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(test_metrics, f, indent=2)
    print(f"[DIPGNN] Metrics saved to {out_path}")
    return test_metrics