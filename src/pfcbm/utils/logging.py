"""Unified logger: writes JSONL to disk and optionally mirrors to WandB.

Keeping the interface small keeps the trainer readable. If the WandB import
fails (offline environment, unit tests) we fall back gracefully to JSONL
only.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, Optional

try:
    import wandb  # type: ignore
except ImportError:  # pragma: no cover
    wandb = None


class RunLogger:
    def __init__(
        self,
        output_dir: str,
        use_wandb: bool = False,
        wandb_project: str = "pfcbm",
        config: Optional[Dict[str, Any]] = None,
        run_name: Optional[str] = None,
    ) -> None:
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        self.jsonl = open(os.path.join(output_dir, "metrics.jsonl"), "a")
        self.use_wandb = use_wandb and wandb is not None
        if self.use_wandb:
            wandb.init(
                project=wandb_project,
                name=run_name,
                config=config or {},
                dir=output_dir,
                reinit=True,
            )

    def log(self, data: Dict[str, Any], step: Optional[int] = None) -> None:
        payload = {"step": step, **data}
        self.jsonl.write(json.dumps(payload) + "\n")
        self.jsonl.flush()
        if self.use_wandb:
            wandb.log(data, step=step)

    def close(self) -> None:
        self.jsonl.close()
        if self.use_wandb:
            wandb.finish()
