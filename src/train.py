"""Training entry point and experiment logging.  (Owners: Tech Lead, Experimentation Engineer)

Now: `append_log` and `make_run_id`, used by the baselines and by every later run.
Phase 4: the neural-network training loop (one config file per run, EarlyStopping on
val_loss, model selection on validation macro-F1).

Checklist items: X1 (experiment log) now; M5, M6, X2-X10 in Phases 4-5.
"""

from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path

from src.config import REPO_ROOT

LOG_PATH = REPO_ROOT / "experiments" / "log.csv"
LOG_COLUMNS = ["run_id", "date", "author", "model", "hyperparameters", "seed", "train_time_sec", "params",
               "train_loss", "train_macro_f1", "val_loss", "val_macro_f1", "val_mel_recall", "notes"]


def make_run_id(tag: str) -> str:
    """Unique, sortable run id: <YYYYMMDD-HHMMSS>_<tag>, e.g. 20261126-231500_B2_logreg."""
    return f"{datetime.now().strftime('%Y%m%d-%H%M%S')}_{tag}"


def append_log(row: dict, path: str | Path = LOG_PATH) -> None:
    """Append one run to the experiment log (spec 3.5), writing the header if the file is new.

    `row` must contain exactly LOG_COLUMNS. Dict values (hyperparameters) are stored as JSON.
    """
    missing = [c for c in LOG_COLUMNS if c not in row]
    extra = [c for c in row if c not in LOG_COLUMNS]
    if missing or extra:
        raise KeyError(f"log row mismatch; missing={missing} extra={extra}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not path.exists() or path.stat().st_size == 0
    with open(path, "a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=LOG_COLUMNS)
        if new_file:
            writer.writeheader()
        writer.writerow({k: json.dumps(v, sort_keys=True) if isinstance(v, dict) else v for k, v in row.items()})
