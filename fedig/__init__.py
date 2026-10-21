"""FedIG: Federated Domain Generalization via Invariance and Reweighting in JAX / Flax NNX."""

import os

# Silence noisy XLA C++ warnings (e.g. "PDL is not supported for CUDA < 12.3").
# Must be set before JAX/XLA is imported; respects a user-provided value.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

# If no NVIDIA GPU device exists on the host, default JAX_PLATFORMS to 'cpu'
# to prevent PJRT from hanging 6-8 seconds on cuInit(0) and logging CUDA errors.
if not os.path.exists("/dev/nvidiactl") and not os.path.exists("/dev/nvidia0"):
    os.environ.setdefault("JAX_PLATFORMS", "cpu")

__version__ = "0.1.0"
