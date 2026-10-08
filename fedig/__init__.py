"""FedIG: Federated Domain Generalization via Invariance and Reweighting in JAX / Flax NNX."""

import os

# Silence noisy XLA C++ warnings (e.g. "PDL is not supported for CUDA < 12.3").
# Must be set before JAX/XLA is imported; respects a user-provided value.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

__version__ = "0.1.0"
