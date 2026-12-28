"""CivilComments as in Salaudeen et al. (TMLR 2025, App. C.10): 16 identity x toxicity environments.

Source: the WILDS CivilComments release (448k online comments, toxicity label and 8 binarized identity mentions),
from the Hugging Face mirror ``pietrolesci/civilcomments-wilds``; train / validation / test are pooled, as the paper's
single CSV. Following their code (``DomainBed/domainbed/datasets.py:CivilComments``), only comments that mention
exactly one identity are kept, and each forms the group ``<identity>_<toxic|nontoxic>`` with toxic = toxicity >= 0.5.
The environment therefore fixes the label: every client holds one class, and the accuracy on a held-out group is the
recall of its class (the inverse lines of the paper are at the non-toxic groups, e.g. Env 1 ``male_nontoxic``).

Inputs are frozen DistilBERT [CLS] embeddings (``civil_comments_distilbert.npz``, written by
``scripts/data/extract_embeddings.py --dataset civil_comments``). Leave one group out; every other group is a client and
contributes a 20% holdout (:func:`fedig.data.domainbed.domainbed_holdout`) to the pooled validation split.
"""

import glob
import os
from typing import Any

import numpy as np

from fedig.data.base import DatasetSplit, VectorizedClientDataLoader
from fedig.data.domainbed import DOMAINBED_SPLIT_SEED, DOMAINBED_VAL_FRACTION, domainbed_holdout

CIVIL_COMMENTS_HF_REPO = "pietrolesci/civilcomments-wilds"
CIVIL_COMMENTS_IDENTITIES = ("male", "female", "LGBTQ", "christian", "muslim", "other_religions", "black", "white")
# Paper order: Env 2i = <identity i>_toxic, Env 2i + 1 = <identity i>_nontoxic.
CIVIL_COMMENTS_GROUPS = tuple(f"{i}_{t}" for i in CIVIL_COMMENTS_IDENTITIES for t in ("toxic", "nontoxic"))
CIVIL_COMMENTS_PROTOCOL = "salaudeen_single_identity_groups"
CIVIL_COMMENTS_EMBEDDINGS = "civil_comments_distilbert.npz"
CIVIL_COMMENTS_EMB_DIM = 768
_DEFAULT_PATHS = ("./data/civil_comments", "../data/civil_comments", "./civil_comments")
_ENV_VARS = ("DATA_DIR", "FEDIG_DATA_DIR")


def canonical_group(name: str) -> str:
    """Group name from ``male_nontoxic`` (any case), ``env1`` or ``1`` (the paper's environment index)."""
    key = name.strip().lower()
    by_lower = {g.lower(): g for g in CIVIL_COMMENTS_GROUPS}
    if key in by_lower:
        return by_lower[key]
    index = key.removeprefix("env")
    if index.isdigit() and int(index) < len(CIVIL_COMMENTS_GROUPS):
        return CIVIL_COMMENTS_GROUPS[int(index)]
    raise ValueError(f"test_domain '{name}' is not a CivilComments group. Choose from: {list(CIVIL_COMMENTS_GROUPS)}")


def resolve_civil_comments_dir(data_dir: str | None = None) -> str | None:
    """Directory holding the parquet files or the extracted embeddings."""
    candidates = []
    if data_dir:
        base = os.path.abspath(os.path.expanduser(data_dir))
        candidates += [base, os.path.join(base, "civil_comments")]
    for var in _ENV_VARS:
        if os.environ.get(var):
            candidates.append(os.path.join(os.path.abspath(os.path.expanduser(os.environ[var])), "civil_comments"))
    candidates += _DEFAULT_PATHS
    for path in candidates:
        if os.path.isfile(os.path.join(path, CIVIL_COMMENTS_EMBEDDINGS)) or parquet_files(path):
            return path
    return None


def parquet_files(root: str) -> list[str]:
    return sorted(glob.glob(os.path.join(root, "*.parquet")) + glob.glob(os.path.join(root, "data", "*.parquet")))


def read_civil_comments(root: str) -> dict[str, np.ndarray]:
    """Single-identity comments of every split: ``text`` (object), ``y``, ``group`` (paper index) and ``id``."""
    import pyarrow.parquet as pq

    files = parquet_files(root)
    if not files:
        raise FileNotFoundError(
            f"No CivilComments parquet files in {root} (run download_datasets.py --dataset civil_comments)"
        )
    cols = ["id", "comment_text", "toxicity", *CIVIL_COMMENTS_IDENTITIES]
    tables = [pq.read_table(f, columns=cols).to_pydict() for f in files]
    data = {c: np.concatenate([np.asarray(t[c]) for t in tables]) for c in cols}
    ident = np.stack([data[i].astype(float) >= 0.5 for i in CIVIL_COMMENTS_IDENTITIES], axis=1)
    keep = ident.sum(axis=1) == 1  # exactly one identity mentioned: groups do not overlap
    y = (data["toxicity"].astype(float) >= 0.5).astype(np.int32)
    group = 2 * ident.argmax(axis=1) + (1 - y)
    return {
        "text": data["comment_text"][keep].astype(object),
        "y": y[keep],
        "group": group[keep].astype(np.int32),
        "id": data["id"][keep].astype(np.int64),
    }


def create_civil_comments_federated(
    test_domain: str,
    batch_size: int = 32,
    num_clients: int | None = None,
    data_dir: str | None = None,
    max_samples_eval: int | None = None,
    seed: int = 42,
    val_fraction: float = DOMAINBED_VAL_FRACTION,
    split_seed: int = DOMAINBED_SPLIT_SEED,
    worker_count: int = 0,
    num_threads: int = 0,
    prefetch_buffer_size: int = 2,
) -> tuple[Any, DatasetSplit, DatasetSplit]:
    """Leave-one-group-out split of the DistilBERT embeddings: (train_loader, val_split, test_split)."""
    test_domain = canonical_group(test_domain)
    root = resolve_civil_comments_dir(data_dir)
    path = os.path.join(root or "", CIVIL_COMMENTS_EMBEDDINGS)
    if root is None or not os.path.isfile(path):
        raise FileNotFoundError(
            f"{CIVIL_COMMENTS_EMBEDDINGS} not found; run scripts/data/extract_embeddings.py --dataset civil_comments"
        )
    data = np.load(path)
    if data["protocol"].item() != CIVIL_COMMENTS_PROTOCOL:
        raise ValueError(f"{path} was built with protocol {data['protocol'].item()!r}; re-extract it")
    x, y, group = data["x"], data["y"], data["group"]

    train_groups = [g for g in CIVIL_COMMENTS_GROUPS if g != test_domain]
    if num_clients is not None and num_clients != len(train_groups):
        raise ValueError(f"civil_comments has one client per training group ({len(train_groups)}), not {num_clients}")
    clients, val_idx = [], []
    for g in train_groups:
        gi = CIVIL_COMMENTS_GROUPS.index(g)
        idx = np.flatnonzero(group == gi)
        tr, va = domainbed_holdout(len(idx), gi, val_fraction, split_seed)
        clients.append((x[idx[tr]], y[idx[tr]]))
        val_idx.append(idx[va])
    val = np.concatenate(val_idx)[:max_samples_eval]
    test = np.flatnonzero(group == CIVIL_COMMENTS_GROUPS.index(test_domain))[:max_samples_eval]
    loader = VectorizedClientDataLoader(
        clients,
        batch_size=batch_size,
        seed=seed,
        worker_count=worker_count,
        num_threads=num_threads,
        prefetch_buffer_size=prefetch_buffer_size,
    )
    return (
        loader,
        DatasetSplit(x=x[val], y=y[val], groups=group[val]),
        DatasetSplit(x=x[test], y=y[test], groups=group[test]),
    )


__all__ = [
    "CIVIL_COMMENTS_EMBEDDINGS",
    "CIVIL_COMMENTS_GROUPS",
    "CIVIL_COMMENTS_HF_REPO",
    "CIVIL_COMMENTS_IDENTITIES",
    "CIVIL_COMMENTS_PROTOCOL",
    "canonical_group",
    "create_civil_comments_federated",
    "read_civil_comments",
    "resolve_civil_comments_dir",
]
