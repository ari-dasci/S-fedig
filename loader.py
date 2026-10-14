"""Root-level export for loader module."""

from fedig.data.loader import (
    H100PrefetchIterator,
    build_fl_dataloader,
    create_fl_dataloader,
    get_default_accelerator_device,
    prefetch_to_device,
)

__all__ = [
    "H100PrefetchIterator",
    "build_fl_dataloader",
    "create_fl_dataloader",
    "get_default_accelerator_device",
    "prefetch_to_device",
]
