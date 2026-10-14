"""Offline ArrayRecord reorganization utility for physically contiguous client shards.

Physically clustering records by client converts scattered random reads across the disk
into large sequential block reads (128KB+ NVMe blocks), eliminating OS read-ahead thrashing
and maximizing sequential NVMe read bandwidth.
"""

import argparse
import os
from collections.abc import Sequence

import grain.python as grain
import numpy as np
from array_record.python import array_record_module

from fedig.data.partitioners import ClientPartitioner, PrecomputedCSRPartitioner


def repack_array_record_by_client(
    source_paths: str | Sequence[str],
    output_path: str,
    partitioner: ClientPartitioner,
    save_csr_npz_path: str | None = None,
    writer_options: str = "group_size:1",
) -> tuple[int, np.ndarray]:
    """Repack an unsorted ArrayRecord file so records belonging to the same client are physically contiguous.

    Args:
        source_paths: Path or list of paths to existing source ArrayRecord file(s).
        output_path: Destination path for the physically sorted ArrayRecord file.
        partitioner: ClientPartitioner providing client -> source record index mapping.
        save_csr_npz_path: Optional path to save the resulting PrecomputedCSRPartitioner .npz file.
        writer_options: Options string for ArrayRecordWriter (default 'group_size:1').

    Returns:
        tuple (total_records_written, new_client_offsets)
    """
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    if save_csr_npz_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_csr_npz_path)), exist_ok=True)

    paths = [source_paths] if isinstance(source_paths, str) else list(source_paths)
    reader = grain.ArrayRecordDataSource(paths[0] if len(paths) == 1 else paths)
    writer = array_record_module.ArrayRecordWriter(output_path, writer_options)

    num_clients = partitioner.num_clients
    new_offsets = np.zeros(num_clients + 1, dtype=np.int64)
    total_written = 0

    try:
        for cid in range(num_clients):
            c_indices = partitioner.get_client_indices(cid)
            for src_idx in c_indices:
                record_bytes = reader[int(src_idx)]
                writer.write(record_bytes)
                total_written += 1
            new_offsets[cid + 1] = total_written
    finally:
        writer.close()

    if save_csr_npz_path is not None:
        contiguous_indices = np.arange(total_written, dtype=np.int64)
        PrecomputedCSRPartitioner.from_arrays(
            indices_flat=contiguous_indices,
            client_offsets=new_offsets,
            npz_path=save_csr_npz_path,
        )

    return total_written, new_offsets


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Repack ArrayRecord files by federated client ID for NVMe sequential read coalescing."
    )
    parser.add_argument("--source", type=str, required=True, help="Path to input ArrayRecord file.")
    parser.add_argument("--output", type=str, required=True, help="Path to output contiguous ArrayRecord file.")
    parser.add_argument("--partition-npz", type=str, required=True, help="Path to input CSR partition .npz.")
    parser.add_argument("--csr-npz", type=str, default=None, help="Optional output path for CSR metadata .npz.")
    parser.add_argument("--writer-options", type=str, default="group_size:1", help="ArrayRecord writer options.")
    args = parser.parse_args()

    print(f"Loading source ArrayRecord from: {args.source}")
    print(f"Target contiguous ArrayRecord: {args.output}")

    partitioner = PrecomputedCSRPartitioner(args.partition_npz)
    total, _ = repack_array_record_by_client(
        source_paths=args.source,
        output_path=args.output,
        partitioner=partitioner,
        save_csr_npz_path=args.csr_npz,
        writer_options=args.writer_options,
    )
    print(f"Successfully repacked {total} records across {partitioner.num_clients} clients.")


if __name__ == "__main__":
    main()
