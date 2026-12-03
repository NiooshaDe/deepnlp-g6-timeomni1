"""Reproducibility: one call seeds every RNG our own code uses (default 42).

Our code only uses ``random`` and ``numpy``. The upstream ``eval/inference.py`` builds its own
vLLM sampler (temperature 0.1, top_p 0.001) without a seed, and runs unmodified, so
``set_seed`` cannot reach it: reproduction answers can differ slightly between runs. This is
one of the reasons for gaps with the paper and is reported, not patched.
"""

from __future__ import annotations

import os
import random

import numpy as np

from timeomni_t3.common.config import DEFAULT_SEED


def set_seed(seed: int = DEFAULT_SEED) -> int:
    """Seed ``PYTHONHASHSEED``, ``random`` and ``numpy``; return the seed for logging.

    Code that draws random numbers (sampler, shuffles, bootstrap) should still create its own
    ``random.Random(seed)`` / ``np.random.default_rng(seed)`` from the config seed, so the
    result does not depend on what ran before it.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    return seed
