"""CivilComments (Salaudeen et al.): single-identity groups and the leave-one-group-out federated split."""

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from fedig.config import ExperimentConfig
from fedig.data import get_federated_data
from fedig.data.civil_comments import (
    CIVIL_COMMENTS_EMBEDDINGS,
    CIVIL_COMMENTS_GROUPS,
    CIVIL_COMMENTS_IDENTITIES,
    CIVIL_COMMENTS_PROTOCOL,
    canonical_group,
    read_civil_comments,
)


def test_single_identity_groups(tmp_path):
    rows = [  # (toxicity, identities)
        (0.8, ["male"]),  # male_toxic = env 0
        (0.1, ["male"]),  # male_nontoxic = env 1
        (0.5, ["white"]),  # toxic at the threshold: white_toxic = env 14
        (0.0, ["muslim", "christian"]),  # two identities: dropped
        (0.9, []),  # no identity: dropped
    ]
    table = {"id": list(range(len(rows))), "comment_text": [f"c{i}" for i in range(len(rows))]}
    table["toxicity"] = [t for t, _ in rows]
    for ident in CIVIL_COMMENTS_IDENTITIES:
        table[ident] = [int(ident in ids) for _, ids in rows]
    (tmp_path / "data").mkdir()
    pq.write_table(pa.table(table), tmp_path / "data" / "train-00000-of-00001.parquet")
    d = read_civil_comments(str(tmp_path))
    assert d["group"].tolist() == [0, 1, 14] and d["y"].tolist() == [1, 0, 1] and d["id"].tolist() == [0, 1, 2]
    assert [canonical_group(n) for n in ("MALE_NONTOXIC", "env1", "15")] == [
        "male_nontoxic",
        "male_nontoxic",
        "white_nontoxic",
    ]
    with pytest.raises(ValueError):
        canonical_group("env16")


def test_leave_one_group_out(tmp_path):
    rng = np.random.default_rng(0)
    group = np.repeat(np.arange(16), 10).astype(np.int32)
    np.savez(
        tmp_path / CIVIL_COMMENTS_EMBEDDINGS,
        x=rng.normal(size=(160, 768)).astype(np.float32),
        y=(group % 2 == 0).astype(np.int32),  # even groups are the toxic ones
        group=group,
        id=np.arange(160),
        protocol=CIVIL_COMMENTS_PROTOCOL,
    )
    cfg = ExperimentConfig(dataset="civil_comments", data_dir=str(tmp_path), batch_size=4)
    assert (cfg.num_clients, cfg.test_domain, cfg.input_mode, cfg.model) == (15, "male_nontoxic", "embeddings", "mlp")
    loader, val, test = get_federated_data(cfg)
    assert loader.num_clients == 15 and next(iter(loader))["x"].shape == (15, 4, 768)
    assert set(test.groups) == {CIVIL_COMMENTS_GROUPS.index("male_nontoxic")} and len(test.y) == 10
    assert not np.any(test.y)  # a non-toxic group holds only the non-toxic class
    assert len(val.y) == 15 * 2 and set(val.groups) == set(range(16)) - {1}
    with pytest.raises(ValueError):
        ExperimentConfig(dataset="civil_comments", input_mode="images")
