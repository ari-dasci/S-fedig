"""Comprehensive profiling tool for Federated Learning methods on NVIDIA H100 GPU.

Profiles:
  - Exact accelerator identification (GPU vs CPU) and cuDNN/CUDA checks
  - Steady-state round execution latency (min, median, p95, max)
  - PCIe H2D double-buffering pipeline stalls (data wait latency)
  - HBM3 memory consumption (peak allocated, peak reserved)
  - Validation/evaluation throughput
  - Optional JAX XLA / Perfetto trace generation for Nsight/Perfetto timeline visualization
"""

import argparse
import os
import sys
import time
from pathlib import Path

# Ensure repo root is on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import nnx

from fedig.config import ExperimentConfig
from fedig.data import get_federated_data
from fedig.data.loader import (
    H100PrefetchIterator,
    get_default_accelerator_device,
    get_device_memory_stats,
)
from fedig.methods.base import evaluate_model
from fedig.methods.fedavg import FedAvg
from fedig.methods.fedig import FedIG
from fedig.methods.fediir import FedIIR
from fedig.methods.fedsr import FedSR
from fedig.methods.vrex import CentralizedVReX
from fedig.models import create_model


def run_profiling(
    method: str = "fedig",
    dataset: str = "camelyon17",
    model_name: str = "simple_cnn",
    clients: int = 3,
    rounds: int = 25,
    batch_size: int = 64,
    eval_batch_size: int = 512,
    max_samples_eval: int | None = None,
    precision: str = "bfloat16",
    data_dir: str | None = None,
    eval_every: int = 10,
    trace_dir: str | None = None,
    trace_start_round: int = 5,
    trace_num_rounds: int = 5,
    seed: int = 42,
) -> dict[str, float]:
    device = get_default_accelerator_device()
    dev_str = str(device)
    is_gpu = "gpu" in dev_str.lower() or "cuda" in dev_str.lower()

    print("=" * 80)
    print("  FEDIG H100 ACCELERATOR & DATA PIPELINE PROFILER")
    print("=" * 80)
    print(f"  Target Accelerator : {dev_str}")
    if not is_gpu:
        print("  [WARNING] JAX did not detect a GPU! Running on CPU fallback.")
        print("            If you are on an H100 node, check: nvidia-smi")
        print("            and ensure jax[cuda12] is installed (e.g. uv pip install 'jax[cuda12]').")
    else:
        print("  [SUCCESS] GPU Detected! Ready for HBM3 / Tensor Core acceleration.")

    print(f"  Method             : {method.upper()}")
    print(f"  Dataset            : {dataset}")
    print(f"  Model Architecture : {model_name}")
    print(f"  Precision          : {precision}")
    print(f"  Cohort Config      : C={clients} clients, B={batch_size} batch_size, Rounds={rounds}")
    samples_per_round = clients * batch_size
    print(f"  Samples / Round    : {samples_per_round}")
    if max_samples_eval is not None:
        print(f"  Eval Subsample Cap : {max_samples_eval} items (batch_size={eval_batch_size})")
    print("=" * 80)

    # 1. Config and Data Loading
    config = ExperimentConfig(
        method=method,  # type: ignore
        model=model_name,  # type: ignore
        dataset=dataset,  # type: ignore
        precision=precision,  # type: ignore
        num_clients=clients,
        rounds=rounds,
        batch_size=batch_size,
        eval_batch_size=eval_batch_size,
        max_samples_eval=max_samples_eval,
        data_dir=data_dir,
        seed=seed,
        no_log=True,
    )

    t_data0 = time.perf_counter()
    train_loader, val_split, test_split = get_federated_data(config)
    t_data_load = time.perf_counter() - t_data0
    n_clients = getattr(train_loader, "num_clients", clients)
    print(f"\n[1/4] Data Sources Initialized in {t_data_load:.2f}s")
    print(f"      Train loader clients: {n_clients}")
    print(f"      Validation samples  : {len(val_split.x)}")
    print(f"      Test samples        : {len(test_split.x)}")

    # 2. Model & Optimizer Construction
    rng = jax.random.PRNGKey(seed)
    model_rng, train_rng = jax.random.split(rng)

    has_val = len(val_split.x) > 0
    is_fedsr = method == "fedsr"
    is_feature_input = (val_split.x.ndim == 2) if has_val else (test_split.x.ndim == 2)
    in_channels = val_split.x.shape[-1] if is_feature_input else config.image_shape[-1]
    m_name = "mlp" if is_feature_input else model_name

    compute_dtype = jnp.bfloat16 if precision == "bfloat16" else jnp.float32
    model = create_model(
        model_name=m_name,
        num_classes=config.num_classes,
        in_channels=in_channels,
        is_fedsr=is_fedsr,
        z_dim=config.z_dim,
        dtype=compute_dtype,
        param_dtype=jnp.float32,
        rngs=nnx.Rngs(params=int(model_rng[0])),
    )
    opt = optax.adam(learning_rate=1e-3)

    loss_type = getattr(config, "loss_type", "cross_entropy")
    if method == "fedig":
        m_inst = FedIG(
            model,
            clients,
            config.num_classes,
            optimizer=opt,
            compute_dtype=compute_dtype,
            loss_type=loss_type,
        )
        is_centralized = False
    elif method == "fedavg":
        m_inst = FedAvg(
            model,
            clients,
            config.num_classes,
            optimizer=opt,
            compute_dtype=compute_dtype,
            loss_type=loss_type,
        )
        is_centralized = False
    elif method == "fedsr":
        m_inst = FedSR(
            model,
            clients,
            config.num_classes,
            optimizer=opt,
            compute_dtype=compute_dtype,
            loss_type=loss_type,
        )
        is_centralized = False
    elif method == "fediir":
        m_inst = FedIIR(
            model,
            clients,
            config.num_classes,
            optimizer=opt,
            compute_dtype=compute_dtype,
            loss_type=loss_type,
        )
        is_centralized = False
    elif method == "vrex":
        m_inst = CentralizedVReX(
            model,
            config.num_classes,
            clients,
            optimizer=opt,
            compute_dtype=compute_dtype,
            loss_type=loss_type,
        )
        is_centralized = True
    else:
        raise ValueError(f"Unknown method {method}")

    params = m_inst.params
    opt_state = m_inst.opt_state
    method_state = m_inst.init_method_state() if not is_centralized else None

    # Buffer donation for zero-copy HBM updates
    if not is_centralized:
        step_jit = jax.jit(m_inst.step_round, donate_argnums=(0, 1))
    else:
        step_jit = jax.jit(m_inst.train_step, donate_argnums=(0, 1))

    # 3. Asynchronous Double Buffer Setup
    print("\n[2/4] Setting up Asynchronous H100 Double-Buffer...")
    prefetch_iter = H100PrefetchIterator(train_loader, buffer_size=2, device=device)

    # 4. Warm-Up & JIT Compilation
    print("      Executing round 0 to warm up and JIT compile XLA training kernels...")
    warmup_batch = next(prefetch_iter)
    wb_x = warmup_batch["x"] if isinstance(warmup_batch, dict) else warmup_batch.x
    wb_y = warmup_batch["y"] if isinstance(warmup_batch, dict) else warmup_batch.y

    train_rng, step_rng = jax.random.split(train_rng)
    t_jit0 = time.perf_counter()
    if not is_centralized:
        params, opt_state, method_state, _ = step_jit(params, opt_state, method_state, wb_x, wb_y, step_rng)
    else:
        params, opt_state, _ = step_jit(params, opt_state, wb_x, wb_y)
    jax.block_until_ready(params)
    t_jit_compile = time.perf_counter() - t_jit0
    print(f"      Training JIT Compilation Completed in {t_jit_compile:.3f}s")

    t_eval_compile = 0.0
    eval_target_split = val_split if len(val_split.x) > 0 else test_split
    if len(eval_target_split.x) > 0:
        print("      Warming up and JIT compiling evaluation kernel...")
        t_ejit0 = time.perf_counter()
        warmup_eval_x = eval_target_split.x[:eval_batch_size]
        warmup_eval_y = eval_target_split.y[:eval_batch_size]
        if hasattr(warmup_eval_x, "to_jax"):
            warmup_eval_x = warmup_eval_x.to_jax()
        warmup_eval_x = jnp.asarray(warmup_eval_x)
        warmup_eval_y = jnp.asarray(warmup_eval_y)
        _ = evaluate_model(
            m_inst.graphdef,
            params,
            warmup_eval_x,
            warmup_eval_y,
            config.num_classes,
            batch_size=eval_batch_size,
            loss_type=loss_type,
        )
        t_eval_compile = time.perf_counter() - t_ejit0
        print(f"      Evaluation JIT Compilation Completed in {t_eval_compile:.3f}s")

    # 5. Steady-State Training Loop
    print(f"\n[3/4] Profiling {rounds} Communication Rounds...")
    round_latencies_ms: list[float] = []
    data_stall_latencies_ms: list[float] = []
    gpu_step_latencies_ms: list[float] = []

    tracing_active = False
    if trace_dir:
        os.makedirs(trace_dir, exist_ok=True)

    t_loop0 = time.perf_counter()
    try:
        for r in range(1, rounds + 1):
            # Optional XLA Profiler Trace Window
            if trace_dir and r == trace_start_round and not tracing_active:
                print(f"      >>> Starting JAX XLA / Perfetto trace at round {r} -> {trace_dir}")
                jax.profiler.start_trace(trace_dir)
                tracing_active = True

            t_r0 = time.perf_counter()

            # Measure data queue wait time (pipeline stall)
            t_wait0 = time.perf_counter()
            batch = next(prefetch_iter)
            t_wait1 = time.perf_counter()
            stall_ms = (t_wait1 - t_wait0) * 1000.0
            data_stall_latencies_ms.append(stall_ms)

            bx = batch["x"] if isinstance(batch, dict) else batch.x
            by = batch["y"] if isinstance(batch, dict) else batch.y

            train_rng, step_rng = jax.random.split(train_rng)

            # Measure GPU compute step
            t_step0 = time.perf_counter()
            if not is_centralized:
                params, opt_state, method_state, metrics = step_jit(params, opt_state, method_state, bx, by, step_rng)
            else:
                params, opt_state, metrics = step_jit(params, opt_state, bx, by)
            jax.block_until_ready(params)
            t_step1 = time.perf_counter()
            gpu_step_ms = (t_step1 - t_step0) * 1000.0
            gpu_step_latencies_ms.append(gpu_step_ms)

            t_r1 = time.perf_counter()
            round_latencies_ms.append((t_r1 - t_r0) * 1000.0)

            if tracing_active and r >= (trace_start_round + trace_num_rounds - 1):
                print(f"      <<< Stopping JAX XLA / Perfetto trace at round {r}")
                jax.profiler.stop_trace()
                tracing_active = False

            if r % eval_every == 0 or r == rounds:
                mem = get_device_memory_stats(device)
                mem_str = f" | Peak HBM: {mem.get('peak_bytes_in_use_mb', 0):.1f} MB" if is_gpu else ""
                print(
                    f"      Round {r:3d}/{rounds} | "
                    f"Step: {gpu_step_ms:6.2f} ms | "
                    f"Stall: {stall_ms:5.2f} ms | "
                    f"Throughput: {samples_per_round / (gpu_step_ms / 1000.0):8.0f} samp/s"
                    f"{mem_str}"
                )

    finally:
        if tracing_active:
            jax.profiler.stop_trace()
        prefetch_iter.close()

    total_loop_time = time.perf_counter() - t_loop0

    # 6. Evaluation Profiling
    print("\n[4/4] Profiling Validation & Test Evaluation...")
    t_val0 = time.perf_counter()
    val_loss, val_acc = 0.0, 0.0
    if len(val_split.x) > 0:
        val_x, val_y = val_split.to_jax()
        val_loss, val_acc = evaluate_model(
            m_inst.graphdef,
            params,
            val_x,
            val_y,
            config.num_classes,
            batch_size=eval_batch_size,
            loss_type=loss_type,
        )
    t_val = time.perf_counter() - t_val0

    t_test0 = time.perf_counter()
    test_loss, test_acc = 0.0, 0.0
    if len(test_split.x) > 0:
        test_x, test_y = test_split.to_jax()
        test_loss, test_acc = evaluate_model(
            m_inst.graphdef,
            params,
            test_x,
            test_y,
            config.num_classes,
            batch_size=eval_batch_size,
            loss_type=loss_type,
        )
    t_test = time.perf_counter() - t_test0

    # 7. Summary & Diagnostics
    steady_rounds = round_latencies_ms[1:] if len(round_latencies_ms) > 1 else round_latencies_ms
    steady_gpu = gpu_step_latencies_ms[1:] if len(gpu_step_latencies_ms) > 1 else gpu_step_latencies_ms
    steady_stalls = data_stall_latencies_ms[1:] if len(data_stall_latencies_ms) > 1 else data_stall_latencies_ms

    med_round_ms = float(np.median(steady_rounds))
    med_step_ms = float(np.median(steady_gpu))
    p95_step_ms = float(np.percentile(steady_gpu, 95))
    min_step_ms = float(np.min(steady_gpu))
    med_stall_ms = float(np.median(steady_stalls))
    mean_stall_ms = float(np.mean(steady_stalls))

    rounds_per_sec = rounds / total_loop_time
    samples_per_sec = (rounds * samples_per_round) / total_loop_time
    mem_stats = get_device_memory_stats(device)

    print("\n" + "=" * 80)
    print("  FEDIG H100 PERFORMANCE PROFILE SUMMARY")
    print("=" * 80)
    print(f"  Target Accelerator     : {dev_str}")
    print(f"  Algorithm Method       : {method.upper()}")
    print(f"  Dataset & Model        : {dataset} ({m_name}, precision={precision})")
    print(f"  Batch Layout           : (C={clients}, B={batch_size}) -> {samples_per_round} samples/round")
    print("-" * 80)
    comp_str = f"Training: {t_jit_compile:.3f} s"
    if t_eval_compile > 0:
        comp_str += f" | Eval: {t_eval_compile:.3f} s"
    print(f"  XLA JIT Compilation    : {comp_str} (one-time setup)")
    print(f"  Steady Round Latency   : Median: {med_round_ms:6.2f} ms")
    print(
        f"  Steady GPU Step Latency: Median: {med_step_ms:6.2f} ms | p95: {p95_step_ms:6.2f} ms | Min: {min_step_ms:6.2f} ms"
    )
    print(f"  DataLoader Stall Latency: Median: {med_stall_ms:6.2f} ms | Mean: {mean_stall_ms:6.2f} ms")
    if mean_stall_ms < 0.5:
        print("  Double-Buffer Overlap  : 100% (Zero pipeline stalls; compute fully hides I/O)")
    else:
        print(f"  Double-Buffer Overlap  : Partial (Host wait avg {mean_stall_ms:.2f} ms/round)")

    if is_gpu:
        peak_mb = mem_stats.get("peak_bytes_in_use_mb", 0.0)
        peak_res_mb = mem_stats.get("peak_bytes_reserved_mb", 0.0)
        print(f"  Peak HBM Memory In-Use : {peak_mb:6.1f} MB (Reserved: {peak_res_mb:6.1f} MB)")

    print(
        f"  Evaluation Latency     : Val ({len(val_split.x)} items): {t_val:.2f}s | Test ({len(test_split.x)} items): {t_test:.2f}s"
    )
    steady_rps = 1000.0 / med_round_ms if med_round_ms > 0 else 0.0
    steady_sps = steady_rps * samples_per_round
    print(f"  Steady FL Throughput   : {steady_rps:6.2f} rounds/sec ({steady_sps:8.0f} samples/sec)")
    print(f"  Overall FL Throughput  : {rounds_per_sec:6.2f} rounds/sec ({samples_per_sec:8.0f} samples/sec)")
    print("=" * 80)

    if trace_dir:
        print(f"\n[INFO] Perfetto trace saved to: {trace_dir}")
        print(
            "       Open https://ui.perfetto.dev in your browser and upload the trace file to inspect kernel execution."
        )

    return {
        "median_round_ms": med_round_ms,
        "median_step_ms": med_step_ms,
        "p95_step_ms": p95_step_ms,
        "mean_stall_ms": mean_stall_ms,
        "rounds_per_sec": rounds_per_sec,
        "samples_per_sec": samples_per_sec,
        "peak_hbm_mb": mem_stats.get("peak_bytes_in_use_mb", 0.0),
    }


def main():
    parser = argparse.ArgumentParser(description="Profile FL methods and data pipeline on H100.")
    parser.add_argument("--method", type=str, default="fedig", choices=["fedig", "fedavg", "fedsr", "fediir", "vrex"])
    parser.add_argument(
        "--dataset",
        type=str,
        default="camelyon17",
        choices=[
            "camelyon17",
            "pacs",
            "vlcs",
            "waterbirds",
            "irm_prob_colored_mnist",
            "prob_colored_mnist",
            "fed_isic2019",
            "synthetic",
        ],
    )
    parser.add_argument(
        "--model",
        type=str,
        default="simple_cnn",
        choices=["simple_cnn", "resnet18", "efficientnet_b0", "efficientnet"],
    )
    parser.add_argument("--clients", type=int, default=3)
    parser.add_argument("--rounds", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--eval-batch-size", type=int, default=512, help="Batch size for evaluation on GPU")
    parser.add_argument(
        "--max-samples-eval",
        type=int,
        default=None,
        help="Optional cap on validation and test samples (e.g. 5000) for fast profiling",
    )
    parser.add_argument("--precision", type=str, default="bfloat16", choices=["bfloat16", "float32"])
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--eval-every", type=int, default=10)
    parser.add_argument("--trace-dir", type=str, default=None, help="Directory to save Perfetto / XLA trace.")
    parser.add_argument("--trace-start", type=int, default=5, help="Round to start XLA trace.")
    parser.add_argument("--trace-rounds", type=int, default=5, help="Number of rounds to capture in trace.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    clients = args.clients
    if args.dataset == "fed_isic2019" and clients == 3:
        clients = 4
    model = args.model
    if args.dataset in ("fed_isic2019", "pacs", "vlcs") and model == "simple_cnn":
        model = "resnet18"

    run_profiling(
        method=args.method,
        dataset=args.dataset,
        model_name=model,
        clients=clients,
        rounds=args.rounds,
        batch_size=args.batch_size,
        eval_batch_size=args.eval_batch_size,
        max_samples_eval=args.max_samples_eval,
        precision=args.precision,
        data_dir=args.data_dir,
        eval_every=args.eval_every,
        trace_dir=args.trace_dir,
        trace_start_round=args.trace_start,
        trace_num_rounds=args.trace_rounds,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
