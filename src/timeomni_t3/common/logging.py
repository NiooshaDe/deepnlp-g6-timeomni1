"""Logging setup. Loads ``.env`` (e.g. ``HF_TOKEN``) into the environment.

There is no experiment tracker: every run is described by its config, its ``run.json`` and
its rows in ``results/results.csv``. Credentials only ever come from ``.env``.
"""

from __future__ import annotations

import logging

from dotenv import load_dotenv

_FMT = "%(asctime)s %(levelname)-7s %(name)s: %(message)s"


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)


def setup_logging(level: str = "INFO") -> None:
    """Configure the root logger once and load ``.env`` without overriding the shell."""
    load_dotenv(override=False)
    logging.basicConfig(level=level.upper(), format=_FMT, datefmt="%H:%M:%S", force=True)
