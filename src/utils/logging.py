from __future__ import annotations

import logging
import os
import sys
from pathlib import Path


def get_logger(name: str = "flashcrash") -> logging.Logger:
    """Project logger.

    - Console: only ERROR (keeps runs clean; progress bars stay readable)
    - File: INFO+ (for debugging; defaults to results/logs/flashcrash.log)
    """
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger

    logger.setLevel(logging.INFO)
    logger.propagate = False

    # Console handler (quiet)
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.ERROR)
    ch.setFormatter(logging.Formatter("[%(levelname)s] %(message)s"))
    logger.addHandler(ch)

    # File handler (verbose)
    try:
        log_path = Path(os.environ.get("FLASHCRASH_LOG_FILE", "results/logs/flashcrash.log"))
        log_path.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_path, encoding="utf-8")
        fh.setLevel(logging.INFO)
        fh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s"))
        logger.addHandler(fh)
    except Exception:
        # If filesystem is read-only, just run with console handler.
        pass

    return logger
