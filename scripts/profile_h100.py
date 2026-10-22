"""Profile a method's fused training step, the data pipeline and evaluation on the accelerator.

Reports steady-state round latency, host data-stall time (prefetch queue waits), peak HBM use,
evaluation latency and, optionally, a Perfetto / XLA trace. Accepts every ``fedig.cli`` option, e.g.:

    uv run python scripts/profile_h100.py --method fedig --dataset pacs --rounds 64 --rounds-per-step 16 --no-log
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import jax  # noqa: E402
import numpy as np  # noqa: E402

from fedig.cli import build_parser, config_from_args  # noqa: E402
from fedig.config import ExperimentConfig  # noqa: E402
from fedig.data import get_federated_data  # noqa: E402
from fedig.data.loader import (  # noqa: E402
    H100PrefetchIterator,
    get_default_accelerator_device,
    get_device_memory_stats,
)
from fedig.training.common import (  # noqa: E402
    augmentation_of,
    build_method,
    build_model,
    compute_dtype_of,
    make_train_step,
    normalization_stats,
)
from fedig.training.evaluation import evaluate, prepare_eval_set  # noqa: E402


def run_profiling(config: ExperimentConfig, trace_dir: str | None = None, trace_blocks: int = 2) -> dict[str, float]:
    device = get_default_accelerator_device()
    rps = config.rounds_per_step or 1
    num_blocks = config.total_steps // rps
    print(f"Accelerator: {device} | method={config.method} dataset={config.dataset} model={config.model}")

    t0 = time.perf_counter()
    train_loader, val_split, test_split = get_federated_data(config)
    print(f"[1/4] Data sources ready in {time.perf_counter() - t0:.2f}s")

    has_val = len(val_split.y) > 0
    sample_x = val_split.x if has_val else test_split.x
    image_input = sample_x.ndim == 4
    model_rng, rng = jax.random.split(jax.random.PRNGKey(config.seed))
    model = build_model(config, sample_x, model_rng)
    num_clients = getattr(train_loader, "num_clients", config.num_clients)
    method = build_method(config, model, num_clients, image_input)
    augmentation = augmentation_of(config, image_input)
    train_step = make_train_step(method, augmentation)
    state = method.init_state()
    samples_per_round = num_clients * config.batch_size

    prefetch = H100PrefetchIterator(train_loader, buffer_size=config.data_prefetch, device=device, rounds_per_step=rps)
    print(f"[2/4] Compiling fused step ({rps} rounds / call)...")
    t0 = time.perf_counter()
    batch = next(prefetch)
    rng, step_rng = jax.random.split(rng)
    state, _ = train_step(state, batch["x"], batch["y"], step_rng)
    jax.block_until_ready(state)
    compile_s = time.perf_counter() - t0

    print(f"[3/4] Profiling {num_blocks - 1} steady-state blocks...")
    block_ms, stall_ms = [], []
    tracing = False
    t_loop = time.perf_counter()
    try:
        for b in range(1, num_blocks):
            if trace_dir and b == 1:
                jax.profiler.start_trace(trace_dir)
                tracing = True
            t_wait = time.perf_counter()
            batch = next(prefetch)
            t_step = time.perf_counter()
            rng, step_rng = jax.random.split(rng)
            state, _ = train_step(state, batch["x"], batch["y"], step_rng)
            jax.block_until_ready(state)
            t_end = time.perf_counter()
            stall_ms.append((t_step - t_wait) * 1e3)
            block_ms.append((t_end - t_step) * 1e3)
            if tracing and b >= trace_blocks:
                jax.profiler.stop_trace()
                tracing = False
    finally:
        if tracing:
            jax.profiler.stop_trace()
        prefetch.close()
    loop_s = time.perf_counter() - t_loop

    print("[4/4] Profiling evaluation...")
    mean, std = normalization_stats(config, image_input)
    eval_times = {}
    for name, split in (("val", val_split), ("test", test_split)):
        t0 = time.perf_counter()
        es = prepare_eval_set(split.x, split.y, split.groups, config.eval_batch_size, device)
        upload_s = time.perf_counter() - t0
        args = (method.eval_graphdef, state.params, state.model_state, es, config.num_classes)
        kw = dict(
            loss_type=config.loss_type,
            compute_dtype=compute_dtype_of(config),
            normalize_mean=mean,
            normalize_std=std,
            eval_transform=None if augmentation is None else augmentation.eval,
        )
        evaluate(*args, **kw)  # compile
        t0 = time.perf_counter()
        evaluate(*args, **kw)
        eval_times[name] = (len(split.y), upload_s, time.perf_counter() - t0)

    round_ms = np.asarray(block_ms) / rps if block_ms else np.asarray([np.nan])
    stalls = np.asarray(stall_ms) if stall_ms else np.asarray([0.0])
    mem = get_device_memory_stats(device)
    steady_rps = 1e3 / float(np.median(round_ms))
    print("=" * 80)
    print(f"  Compile (first block)  : {compile_s:.2f} s")
    print(
        f"  Round latency          : median {np.median(round_ms):.3f} ms | mean {np.mean(round_ms):.3f} ms"
        f" | p95 {np.percentile(round_ms, 95):.3f} ms"
    )
    slowest = np.argsort(round_ms)[::-1][:5]
    print("  Slowest blocks         : " + ", ".join(f"#{i + 1} {round_ms[i]:.1f} ms/round" for i in slowest))
    print(f"  Data stall per block   : median {np.median(stalls):.2f} ms | mean {np.mean(stalls):.2f} ms")
    print(f"  Steady throughput      : {steady_rps:.1f} rounds/s ({steady_rps * samples_per_round:.0f} samples/s)")
    print(f"  Overall loop throughput: {(num_blocks - 1) * rps / max(loop_s, 1e-9):.1f} rounds/s")
    print(f"  Peak HBM in use        : {mem.get('peak_bytes_in_use_mb', 0.0):.1f} MB")
    for name, (n, up, ev) in eval_times.items():
        print(f"  Eval {name:<4} ({n:6d} items): upload {up:.2f} s | eval {ev:.3f} s")
    print("=" * 80)
    if trace_dir:
        print(f"Perfetto trace saved to {trace_dir} (open with https://ui.perfetto.dev)")
    return {
        "median_round_ms": float(np.median(round_ms)),
        "p95_round_ms": float(np.percentile(round_ms, 95)),
        "mean_stall_ms": float(np.mean(stalls)),
        "rounds_per_sec": steady_rps,
        "peak_hbm_mb": mem.get("peak_bytes_in_use_mb", 0.0),
    }


def main() -> None:
    parser = build_parser()
    parser.add_argument("--trace-dir", type=str, default=None, help="Directory for a Perfetto / XLA trace")
    parser.add_argument("--trace-blocks", type=int, default=2, help="Number of fused blocks to trace")
    args = parser.parse_args()
    args.no_log = True
    run_profiling(config_from_args(args), trace_dir=args.trace_dir, trace_blocks=args.trace_blocks)


if __name__ == "__main__":
    main()
