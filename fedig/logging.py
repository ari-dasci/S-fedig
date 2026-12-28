"""Weights & Biases only logging for FedIG (no TensorBoard)."""

import os
from typing import Any

import wandb

from fedig.config import ExperimentConfig


class WandbLogger:
    """Weights & Biases logger for tracking federated and centralized experiments."""

    def __init__(
        self,
        config: ExperimentConfig,
        wandb_name: str | None = None,
        wandb_group: str | None = None,
        wandb_tags: list[str] | None = None,
        extra_config: dict[str, Any] | None = None,
    ):
        self.config = config
        self.enabled = not config.no_log

        if not self.enabled:
            self.run = None
            return

        # Handle offline mode or custom mode
        mode = os.environ.get("WANDB_MODE", config.wandb_mode)
        name = wandb_name or config.wandb_name or f"{config.method}_{config.dataset}_seed{config.seed}"
        group = wandb_group or config.wandb_group or f"{config.method}_{config.dataset}"
        tags = (wandb_tags or config.wandb_tags).copy()
        if config.method not in tags:
            tags.append(config.method)
        if config.dataset not in tags:
            tags.append(config.dataset)

        cfg_dict = vars(config).copy()
        if extra_config:
            cfg_dict.update(extra_config)

        try:
            self.run = wandb.init(
                project=config.wandb_project,
                group=group,
                name=name,
                tags=tags,
                config=cfg_dict,
                mode=mode,
                reinit="finish_previous",
            )
        except (TypeError, ValueError):
            self.run = wandb.init(
                project=config.wandb_project,
                group=group,
                name=name,
                tags=tags,
                config=cfg_dict,
                mode=mode,
                reinit=True,
            )

    def log(self, metrics: dict[str, Any], step: int | None = None) -> None:
        """Log metrics dictionary at a specific communication round or epoch step."""
        if not self.enabled or self.run is None:
            return

        # Ensure all numpy / jax scalars are converted to standard python float/int
        clean_metrics = {}
        for k, v in metrics.items():
            if v is None:
                continue
            if hasattr(v, "item"):
                clean_metrics[k] = v.item()
            elif isinstance(v, (float, int, str, bool)):
                clean_metrics[k] = v
            else:
                try:
                    clean_metrics[k] = float(v)
                except (ValueError, TypeError):
                    clean_metrics[k] = str(v)

        if step is not None:
            self.run.log(clean_metrics, step=step)
        else:
            self.run.log(clean_metrics)

    def log_summary(self, summary_dict: dict[str, Any]) -> None:
        """Update summary metrics for the run."""
        if not self.enabled or self.run is None:
            return

        for k, v in summary_dict.items():
            if v is None:
                continue
            if hasattr(v, "item"):
                self.run.summary[k] = v.item()
            elif isinstance(v, (float, int, str, bool)):
                self.run.summary[k] = v
            else:
                try:
                    self.run.summary[k] = float(v)
                except (ValueError, TypeError):
                    self.run.summary[k] = str(v)

    def finish(self) -> None:
        """Finalize and close the Weights & Biases run."""
        if self.enabled and self.run is not None:
            self.run.finish()
            self.run = None
