"""Shared test setup."""

import os

# Tests must run on machines without the MNIST files; experiments must fail instead (see load_mnist_raw).
os.environ.setdefault("FEDIG_ALLOW_SYNTHETIC_MNIST", "1")
