from __future__ import annotations

from typing import Optional

from pathlib import Path
import json
import numpy as np
import torch

from ..utils.progress import make_pbar
from ..utils.logging import get_logger
import torch.nn.functional as F

from .transformer_ae import TransformerAutoEncoder, prior_kl_per_sample
from .train_transformer_ae import pick_device

logger = get_logger(__name__)

def load_transformer(model_path: Path, cfg_path: Path, n_features: int, device: str = "auto"):
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    dev = pick_device(device)
    model = TransformerAutoEncoder(
        n_features=n_features,
        d_model=cfg["d_model"],
        nhead=cfg["nhead"],
        num_layers=cfg["num_layers"],
        dim_feedforward=cfg["dim_feedforward"],
        dropout=cfg["dropout"],
    ).to(dev)
    model.load_state_dict(torch.load(model_path, map_location=dev))
    model.eval()
    return model, cfg, dev

def score_transformer_ae(
    model_path: Path,
    cfg_path: Path,
    X: np.ndarray,
    window: "Optional[int]" = None,
    device: str = "auto",
    log_every_batches: int | None = None,
    batch_size: int = 256,
    discrepancy_weight: float = 0.0,
    return_components: bool = False,
    progress_desc: str = "Scoring TransformerAE",
) -> np.ndarray:
    model, cfg, dev = load_transformer(model_path, cfg_path, n_features=X.shape[1], device=device)
    cfg_window = int(cfg["window"])
    if window is not None and int(window) != cfg_window:
        # Use the window the model was trained with; mismatch can break scoring.
        logger.warning(f"Provided window={int(window)} does not match model window={cfg_window}. Using model window.")
    window = cfg_window
    N = X.shape[0]
    if N <= window:
        raise ValueError(f"N={N} too small for window={window}")

    # Efficient sliding-window scoring using torch.unfold (much faster than Python/np.stack loops)
    Xt = torch.from_numpy(X.astype(np.float32)).to(dev)
    # NOTE: torch.unfold appends the window dimension at the end.
    # For Xt with shape (N, n_features), Xt.unfold(0, window, 1) returns
    # (n_windows, n_features, window). Our model expects (batch, window, n_features).
    windows = Xt.unfold(0, window, 1)
    n_windows = windows.shape[0]
    recon_scores = np.zeros((N,), dtype=np.float32)
    disc_scores = np.zeros((N,), dtype=np.float32)
    total_batches = int(np.ceil(n_windows / float(batch_size)))
    pbar = make_pbar(total=total_batches, desc=progress_desc)
    for start in range(0, n_windows, batch_size):
        end = min(start + batch_size, n_windows)
        xb = windows[start:end]
        if xb.dim() == 3 and xb.shape[1] == X.shape[1] and xb.shape[2] == window:
            xb = xb.permute(0, 2, 1).contiguous()
        with torch.no_grad():
            recon, attn = model(xb)
            err = F.mse_loss(recon, xb, reduction="none").mean(dim=(1, 2))
            # Attention discrepancy (Anomaly Transformer style): KL(attn || Gaussian prior)
            if cfg.get("use_prior_kl", False):
                disc = prior_kl_per_sample(attn, sigma=float(cfg.get("prior_sigma", 6.0)))
            else:
                disc = torch.zeros((err.shape[0],), device=err.device)
            err = err.detach().cpu().numpy().astype(np.float32)
            disc = disc.detach().cpu().numpy().astype(np.float32)
        last_idxs = np.arange(start, end, dtype=np.int64) + window - 1
        recon_scores[last_idxs] = err
        disc_scores[last_idxs] = disc

        pbar.update(1)
    pbar.close()
    recon_scores[: window - 1] = recon_scores[window - 1]
    disc_scores[: window - 1] = disc_scores[window - 1]

    combined = recon_scores + float(discrepancy_weight) * disc_scores
    if return_components:
        return combined, recon_scores, disc_scores
    return combined