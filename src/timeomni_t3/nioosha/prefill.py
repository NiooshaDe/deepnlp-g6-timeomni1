"""Extension A: remove the reasoning (prefill).  **Stub – owner: Nioosha (P1-04 / P1-05).**

An answer-only system prompt is not enough: the paper's Appendix E.3 shows the model keeps
reasoning even with no system prompt. Instead the start of the model's answer is prefilled
with an empty ``<think></think>`` and ``<answer>``, so it must answer directly.

Upstream code stays unmodified. To implement:

1. Copy upstream ``third_party/TimeOmni-1/eval/inference.py`` to
   ``src/timeomni_t3/nioosha/prefill_inference.py``. Its **first lines** must be a comment
   saying it is a modified copy of that file at the pinned commit, what changed and why.
   Keep the same command-line arguments and output format, so
   :func:`timeomni_t3.common.upstream.inference_commands` can run it unchanged.
2. The only change: send the chat with a partial assistant turn ``[system, user,
   {"role": "assistant", "content": PREFILL}]`` (vLLM ``llm.chat(...,
   add_generation_prompt=False, continue_final_message=True)``).
3. Save ``PREFILL + generated_text`` as ``pred_rat`` so ``get_score.py`` finds the
   ``<answer>`` tag.
4. Record output length (tokens) and runtime (``run.json`` already records runtime).
5. Make :func:`prefill_script` return the copy's path. ``t3-infer`` then uses it for
   ``condition.name: no_reasoning``.
6. 20-question test run with both models (``--set inference.limit=20``): valid answers,
   speed, output length. Run base Qwen with the same prefill as the control.

Level ``none`` = prefill above; ``short`` (only if time is left) needs a different prefill and
a new level in the schema (whole-team review).

Tests to add: ``tests/test_prefill.py``: the copy keeps upstream's arguments
(``--help`` lists them) and the header comment exists.
"""

from __future__ import annotations

from pathlib import Path

PREFILL = "<think></think>\n<answer>"


def prefill_script() -> Path:
    """Step 5: path of the patched copy of upstream ``eval/inference.py``."""
    raise NotImplementedError("prefill inference script not implemented yet (Nioosha)")
