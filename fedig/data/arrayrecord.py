"""Discovery and loading of physically contiguous ArrayRecord dataset bundles.

A bundle is ``<prefix>_train.arrayrecord`` + ``<prefix>_partition.npz`` (CSR client offsets plus
metadata) and optionally ``<prefix>_val.arrayrecord`` / ``<prefix>_test.arrayrecord``. Records are
encoded with :func:`fedig.data.fl_datasource.encode_image_record` (int32 label + raw uint8 pixels).
"""

import concurrent.futures
import os
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Any

import grain.python as grain
import numpy as np

from fedig.data.base import DatasetSplit
from fedig.data.fl_datasource import FLRoundDataSource, make_image_decoder
from fedig.data.loader import build_fl_dataloader
from fedig.data.partitioners import PrecomputedCSRPartitioner

# Virtual length of the round-indexed training source; loaders are recreated if it is ever exhausted.
TRAIN_ROUNDS_PER_PASS = 100_000


@dataclass
class ArrayRecordBundle:
    train: str
    partition: str
    val: str | None
    test: str | None


def _meta_matches(partition_path: str, required_meta: dict[str, Any]) -> tuple[bool, str]:
    meta = np.load(partition_path, allow_pickle=False)
    for key, expected in required_meta.items():
        if key not in meta:
            return False, f"missing '{key}'"
        saved = meta[key].item() if meta[key].ndim == 0 else meta[key]
        if str(saved).lower() != str(expected).lower():
            return False, f"{key}={saved!r} (expected {expected!r})"
    return True, ""


def find_arrayrecord_bundle(
    search_dirs: Sequence[str | None],
    prefixes: Sequence[str],
    required_meta: dict[str, Any] | None = None,
) -> ArrayRecordBundle | None:
    """Return the first bundle whose partition metadata matches ``required_meta``.

    Bundles found with mismatching metadata (e.g. another test domain, image size or split protocol)
    are skipped with a warning naming the mismatch, so stale conversions are never used silently.
    """
    for d in dict.fromkeys(d for d in search_dirs if d is not None and os.path.isdir(d)):
        for prefix in prefixes:
            train = os.path.join(d, f"{prefix}_train.arrayrecord")
            partition = os.path.join(d, f"{prefix}_partition.npz")
            if not (os.path.isfile(train) and os.path.isfile(partition)):
                continue
            ok, reason = _meta_matches(partition, required_meta or {})
            if not ok:
                print(f"[fedig] Skipping ArrayRecord bundle {partition}: {reason}. Re-run the converter.")
                continue
            val = os.path.join(d, f"{prefix}_val.arrayrecord")
            test = os.path.join(d, f"{prefix}_test.arrayrecord")
            return ArrayRecordBundle(
                train, partition, val if os.path.isfile(val) else None, test if os.path.isfile(test) else None
            )
    return None


def load_arrayrecord_split(
    path: str | None,
    image_shape: tuple[int, int, int],
    max_samples: int | None = None,
    num_threads: int = 16,
    groups: np.ndarray | None = None,
    indices: np.ndarray | None = None,
) -> DatasetSplit:
    """Read an evaluation split fully into host memory as uint8 using parallel threaded reads.

    ``indices`` selects (sorted) records of the file instead of all of them; ``groups`` (one id per selected record,
    e.g. from the bundle metadata) is attached for worst-group accuracy.
    """
    if path is None:
        return DatasetSplit(x=np.empty((0, *image_shape), np.uint8), y=np.empty((0,), np.int32))
    src = grain.ArrayRecordDataSource(path)
    record_ids = np.arange(len(src)) if indices is None else np.asarray(indices, np.int64)
    n = len(record_ids) if max_samples is None else min(len(record_ids), max_samples)
    imgs = np.empty((n, *image_shape), dtype=np.uint8)
    lbls = np.empty(n, dtype=np.int32)
    decode = make_image_decoder(image_shape)

    def read_range(start: int) -> None:
        stop = min(start + 512, n)
        for i in range(start, stop):
            d = decode(src[int(record_ids[i])])
            imgs[i], lbls[i] = d["x"], d["y"]

    with concurrent.futures.ThreadPoolExecutor(max_workers=min(num_threads, os.cpu_count() or 4)) as ex:
        list(ex.map(read_range, range(0, n, 512)))
    return DatasetSplit(x=imgs, y=lbls, groups=None if groups is None else np.asarray(groups[:n], np.int32))


def write_csr_partition(path: str, client_indices: Sequence[Sequence[int]]) -> str:
    """Write client index lists as a CSR partition file readable by :class:`PrecomputedCSRPartitioner`.

    Written atomically (temporary file + rename) so concurrent runs sharing a cache never read a partial file.
    """
    sizes = [len(c) for c in client_indices]
    indices = np.concatenate([np.asarray(c, np.int64) for c in client_indices]) if sum(sizes) else np.zeros(0, np.int64)
    tmp = f"{path.removesuffix('.npz')}.tmp{os.getpid()}.npz"
    np.savez(tmp, indices=indices, offsets=np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64))
    os.replace(tmp, path)
    return path


class RoundLoader:
    """Iterable over FL rounds backed by a Grain DataLoader on an ArrayRecord :class:`FLRoundDataSource`."""

    def __init__(self, dataloader: grain.DataLoader, num_clients: int):
        self.dataloader = dataloader
        self.num_clients = num_clients

    def __iter__(self) -> Iterator[dict[str, np.ndarray]]:
        return iter(self.dataloader)


def build_arrayrecord_train_loader(
    bundle: ArrayRecordBundle,
    image_shape: tuple[int, int, int],
    batch_size: int,
    num_clients: int | None,
    seed: int,
    worker_count: int,
    num_threads: int,
    prefetch_buffer_size: int,
    partition_path: str | None = None,
    label_map: np.ndarray | None = None,
) -> RoundLoader:
    partitioner = PrecomputedCSRPartitioner(partition_path or bundle.partition)
    clients = min(num_clients or partitioner.num_clients, partitioner.num_clients)
    source = FLRoundDataSource(
        array_record_paths=bundle.train,
        partitioner=partitioner,
        decode_fn=make_image_decoder(image_shape),
        clients_per_round=clients,
        local_steps=1,
        batch_size=batch_size,
        num_rounds=TRAIN_ROUNDS_PER_PASS,
        seed=seed,
        squeeze_steps=True,
        reader_threads=num_threads or 8,
        label_map=label_map,
    )
    loader = build_fl_dataloader(source, worker_count=worker_count, worker_buffer_size=prefetch_buffer_size)
    return RoundLoader(loader, clients)


def load_arrayrecord_federated(
    bundle: ArrayRecordBundle,
    image_shape: tuple[int, int, int],
    batch_size: int,
    num_clients: int | None,
    seed: int,
    worker_count: int,
    num_threads: int,
    prefetch_buffer_size: int,
    max_samples_eval: int | None = None,
    partition_path: str | None = None,
    val_groups: np.ndarray | None = None,
    test_groups: np.ndarray | None = None,
) -> tuple[RoundLoader, DatasetSplit, DatasetSplit]:
    """(train loader, val split, test split) for an ArrayRecord bundle.

    ``partition_path`` overrides the bundle's client partition (e.g. a seed-dependent skewed split cached with
    :func:`write_csr_partition`); ``val_groups`` / ``test_groups`` attach group ids to the evaluation splits.
    """
    loader = build_arrayrecord_train_loader(
        bundle,
        image_shape,
        batch_size,
        num_clients,
        seed,
        worker_count,
        num_threads,
        prefetch_buffer_size,
        partition_path=partition_path,
    )
    val = load_arrayrecord_split(bundle.val, image_shape, max_samples_eval, groups=val_groups)
    test = load_arrayrecord_split(bundle.test, image_shape, max_samples_eval, groups=test_groups)
    return loader, val, test
