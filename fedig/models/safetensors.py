"""Zero-dependency Safetensors reader for Flax NNX model weights."""

import json

import numpy as np


def read_safetensors(file_path: str) -> dict[str, np.ndarray]:
    """Parse a .safetensors file into numpy arrays with zero external dependencies."""
    safetensors_dt = {
        "F32": np.float32,
        "F16": np.float16,
        "BF16": np.uint16,
        "F64": np.float64,
        "I64": np.int64,
        "I32": np.int32,
        "I16": np.int16,
        "I8": np.int8,
        "U8": np.uint8,
        "BOOL": np.bool_,
    }
    with open(file_path, "rb") as f:
        header_len = int.from_bytes(f.read(8), byteorder="little")
        header_json = f.read(header_len).decode("utf-8")
        header = json.loads(header_json)
        base_offset = 8 + header_len
        tensors = {}
        for k, v in header.items():
            if k == "__metadata__":
                continue
            start, end = v["data_offsets"]
            f.seek(base_offset + start)
            raw = f.read(end - start)
            dtype_str = v.get("dtype", "F32")
            dt = safetensors_dt.get(dtype_str, np.float32)
            shape = tuple(v.get("shape", ()))
            arr = np.frombuffer(raw, dtype=dt).reshape(shape)
            tensors[k] = arr
        return tensors
