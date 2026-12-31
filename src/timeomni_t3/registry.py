"""Which code implements each condition and benchmark (imported lazily).

Adding a backup benchmark or a condition means one line here plus its module.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable
from typing import Any, cast

TRANSFORMS: dict[str, str] = {
    "no_numbers": "timeomni_t3.shared.remove_numbers:transform",  # Parsa
    "no_context": "timeomni_t3.erfaneh.remove_context:transform",  # Erfaneh
    "shuffle_order": "timeomni_t3.hamidreza.shuffle_order:transform",  # Hamidreza
}

CONVERTERS: dict[str, str] = {
    "tsaqa": "timeomni_t3.nioosha.tsaqa:convert",  # Nioosha
    "tsrbench": "timeomni_t3.parsa.tsrbench:convert",  # Parsa
    "chatts": "timeomni_t3.erfaneh.chatts:convert",  # Erfaneh
    "mmts_bench": "timeomni_t3.hamidreza.mmts_bench:convert",  # Hamidreza
    "uci_har": "timeomni_t3.hamidreza.uci_har:convert",  # Hamidreza
}


def resolve(target: str) -> Callable[..., Any]:
    """``"package.module:function"`` → the function."""
    module, _, name = target.partition(":")
    return cast(Callable[..., Any], getattr(importlib.import_module(module), name))
