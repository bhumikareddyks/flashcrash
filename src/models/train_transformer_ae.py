from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json
import numpy as np
import torch
from torch.utils.data import DataLoader

from ..utils.progress import make_pbar
import torch.nn.functional as F

from .transformer_ae import TransformerAutoEncoder, prior_kl
from .window_dataset import RandomWindowDataset
from ..utils.seed import set_global_seed
from ..utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class TransformerArtifacts:
    model_path: Path
    config_path: Path

def pick_device(device_pref: str) -> torch.device:
    if device_pref == "cpu":
        return torch.device("cpu")
    if device_pref == "cuda":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

def train_transformer_ae(
    X_train: np.ndarray,
    model_dir: Path,
    seed: int,
    window: int,
    d_model: int,
    nhead: int,
    num_layers: int,
    dim_feedforward: int,
    dropout: float,
    lr: float,
    batch_size: int,
    epochs: int,
    steps_per_epoch: int,
    use_prior_kl: bool,
    prior_sigma: float,
    prior_kl_weight: float,
    valid_starts: np.ndarray | None = None,
    device: str = "auto",
    log_every_steps: int = 100,
    auto_cpu_speedup: bool = True,
    progress_desc: str = "Training TransformerAE",
) -> TransformerArtifacts:
    set_global_seed(seed)
    model_dir.mkdir(parents=True, exist_ok=True)
    dev = pick_device(device)
    if str(dev) == "cpu":
        if auto_cpu_speedup:
            if epochs > 6:
                logger.info(f"CPU speedup: reducing epochs {epochs} -> 6")
                epochs = 6
            if steps_per_epoch > 600:
                logger.info(f"CPU speedup: reducing steps_per_epoch {steps_per_epoch} -> 600")
                steps_per_epoch = 600

    dataset = RandomWindowDataset(X=X_train, window=window, n_samples=steps_per_epoch * epochs, seed=seed, valid_starts=valid_starts)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, drop_last=True, num_workers=0)

    model = TransformerAutoEncoder(
        n_features=X_train.shape[1],
        d_model=d_model,
        nhead=nhead,
        num_layers=num_layers,
        dim_feedforward=dim_feedforward,
        dropout=dropout,
    ).to(dev)

    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    model.train()

    it = iter(loader)

    pbar = make_pbar(total=epochs, desc=progress_desc)
    try:
        for ep in range(1, epochs + 1):
            ep_start_t = __import__('time').time()
            losses = []
            for step in range(1, steps_per_epoch + 1):
                try:
                    xb = next(it)
                except StopIteration:
                    it = iter(loader)
                    xb = next(it)
                xb = xb.to(dev).float()
                recon, attn = model(xb)
                mse = F.mse_loss(recon, xb)
                loss = mse + (prior_kl_weight * prior_kl(attn, sigma=prior_sigma) if use_prior_kl else 0.0)

                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                losses.append(float(loss.detach().cpu().item()))
                if (log_every_steps is not None) and (log_every_steps > 0) and (step % log_every_steps == 0):
                    avg = float(np.mean(losses[-log_every_steps:]))
                    elapsed = __import__('time').time() - ep_start_t
                    rate = step / max(elapsed, 1e-6)
                    eta = (steps_per_epoch - step) / max(rate, 1e-6)

            pbar.update(1)
    finally:
        pbar.close()


    model_path = model_dir / "transformer_ae.pt"
    torch.save(model.state_dict(), model_path)

    cfg = {
        "window": window,
        "d_model": d_model,
        "nhead": nhead,
        "num_layers": num_layers,
        "dim_feedforward": dim_feedforward,
        "dropout": dropout,
        "use_prior_kl": use_prior_kl,
        "prior_sigma": prior_sigma,
        "prior_kl_weight": prior_kl_weight,
    }
    config_path = model_dir / "transformer_ae_config.json"
    config_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    return TransformerArtifacts(model_path=model_path, config_path=config_path)