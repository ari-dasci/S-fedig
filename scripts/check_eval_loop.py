"""Check that the batched ``lax.map`` evaluation matches evaluating each batch on its own.

On the CPU dev box (jax 0.11.2) the pretrained ResNet-18 inside a rolled ``lax.map`` returns wrong predictions
and a NaN loss once the split spans two or more batches, while every batch evaluated alone is correct.
Run this on the target accelerator to see whether it is affected:

    uv run python scripts/check_eval_loop.py --dataset vlcs --data-dir /path/to/VLCS
    uv run python scripts/check_eval_loop.py --dataset pacs --data-dir /path/to/PACS --precision float32
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import jax
import numpy as np

from fedig.config import ExperimentConfig
from fedig.data import get_federated_data
from fedig.data.loader import get_default_accelerator_device
from fedig.training.common import augmentation_of, build_method, build_model, compute_dtype_of, normalization_stats
from fedig.training.evaluation import _as_tuple, _eval_kernel, prepare_eval_set


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--dataset",
        default="vlcs",
        choices=["pacs", "vlcs", "covid_cxr", "civil_comments", "fed_isic2019", "camelyon17", "celeba", "spawrious"],
    )
    parser.add_argument("--input-mode", default="images", choices=["images", "embeddings"], help="CelebA/Spawrious")
    parser.add_argument("--test-domain", default=None)
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--batches", type=int, default=4, help="Eval batches to compare (>= 2 to hit the bug).")
    parser.add_argument("--precision", default="bfloat16", choices=["bfloat16", "float32"])
    args = parser.parse_args()

    probe = ExperimentConfig(dataset=args.dataset)
    cfg = ExperimentConfig(
        method="fedavg",
        dataset=args.dataset,
        test_domain=args.test_domain,
        input_mode=args.input_mode,
        data_dir=args.data_dir,
        pretrained=True,
        precision=args.precision,
        rounds=1,
        eval_every=1,
        max_samples_eval=args.batches * probe.eval_batch_size,
    )
    device = get_default_accelerator_device()
    print(
        f"device={device} jax={jax.__version__} dataset={cfg.dataset} test={cfg.test_domain} precision={cfg.precision}"
    )

    train_loader, val, _ = get_federated_data(cfg)
    model = build_model(cfg, val.x, jax.random.PRNGKey(0))
    image_input = val.x.ndim == 4
    method = build_method(cfg, model, train_loader.num_clients, image_input)
    state = method.init_state()
    mean, std = normalization_stats(cfg, image_input)
    aug = augmentation_of(cfg, image_input)
    kernel = _eval_kernel(
        method.eval_graphdef,
        cfg.num_classes,
        cfg.loss_type,
        compute_dtype_of(cfg),
        _as_tuple(mean),
        _as_tuple(std),
        None if aug is None else aug.eval,
    )
    es = prepare_eval_set(val.x, val.y, None, cfg.eval_batch_size, device)
    if es.full_x is None or es.full_x.shape[0] < 2:
        sys.exit(f"Need at least 2 full eval batches, got val split of {es.n} (batch {es.batch_size}).")
    n_batches = es.full_x.shape[0]

    loss_map, correct_map, preds_map = jax.device_get(
        kernel(state.params, state.model_state, es.full_x, es.full_y, None)
    )
    loss_one, correct_one, preds_one = 0.0, 0.0, []
    for b in range(n_batches):
        lo, co, pr = jax.device_get(
            kernel(state.params, state.model_state, es.full_x[b : b + 1], es.full_y[b : b + 1], None)
        )
        loss_one, correct_one = loss_one + float(lo), correct_one + float(co)
        preds_one.append(pr)
    preds_one = np.concatenate(preds_one)

    agree = float(np.mean(preds_map == preds_one))
    print(f"lax.map over {n_batches} batches: loss_sum={float(loss_map):.4f} correct={float(correct_map):.0f}")
    print(f"batch by batch:           loss_sum={loss_one:.4f} correct={correct_one:.0f}")
    print(f"prediction agreement: {agree:.2%}")
    ok = np.isfinite(loss_map) and agree == 1.0 and abs(float(loss_map) - loss_one) <= 1e-2 * max(1.0, abs(loss_one))
    print("OK: batched evaluation is correct on this device." if ok else "MISMATCH: batched evaluation is WRONG here.")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
