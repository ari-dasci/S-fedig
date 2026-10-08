"""Schedulers for optimization learning rates and lambda bounds."""

import math
from collections.abc import Callable

import optax


def get_lr_scheduler(
    learning_rate: float,
    total_steps: int,
    warmup_steps: int = 0,
    schedule_type: str = "constant",
) -> Callable[[int], float] | optax.Schedule:
    """Return an Optax learning rate schedule."""
    if schedule_type == "constant" or total_steps <= 0:
        return optax.constant_schedule(learning_rate)
    elif schedule_type == "cosine":
        if warmup_steps > 0:
            return optax.warmup_cosine_decay_schedule(
                init_value=0.0,
                peak_value=learning_rate,
                warmup_steps=warmup_steps,
                decay_steps=total_steps,
                end_value=learning_rate * 0.01,
            )
        return optax.cosine_decay_schedule(
            init_value=learning_rate,
            decay_steps=total_steps,
            alpha=0.01,
        )
    else:
        return optax.constant_schedule(learning_rate)


def cosine_annealed_lambda_min(
    round_idx: int,
    total_rounds: int,
    initial_lambda_min: float,
    final_lambda_min: float = 0.0,
) -> float:
    """Cosine anneal lambda_min from initial towards final over rounds."""
    if total_rounds <= 1:
        return initial_lambda_min
    progress = min(max(round_idx / float(total_rounds - 1), 0.0), 1.0)
    cosine_factor = 0.5 * (1.0 + math.cos(math.pi * progress))
    return final_lambda_min + (initial_lambda_min - final_lambda_min) * cosine_factor
