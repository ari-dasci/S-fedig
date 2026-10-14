"""Root-level export for offline_sorter module."""

from fedig.data.offline_sorter import (
    main,
    repack_array_record_by_client,
)

__all__ = [
    "main",
    "repack_array_record_by_client",
]

if __name__ == "__main__":
    main()
