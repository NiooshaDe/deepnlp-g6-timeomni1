"""Extension A: remove the reasoning (prefill). Owner: Nioosha (P1-04 / P1-05).

An answer-only system prompt is not enough: the paper's Appendix E.3 shows the model keeps
reasoning even with no system prompt. Instead the start of the model's answer is prefilled
with an empty think block and the opening answer tag without its ``>`` (:data:`PREFILL`), so
it must answer directly.

How it works:

* :mod:`timeomni_t3.nioosha.prefill_inference` is a modified copy of upstream
  ``eval/inference.py`` (the upstream file stays untouched; the copy's header lists every
  change). It sends ``[system, user, {"role": "assistant", "content": PREFILL}]`` with vLLM
  ``llm.chat(..., add_generation_prompt=False, continue_final_message=True)`` and saves
  ``PREFILL + generated_text`` as ``pred_rat``, so upstream ``get_score.py`` finds the
  ``<answer>`` tag. Arguments and output format are upstream's.
* :func:`prefill_script` returns the copy's path; ``t3-infer`` uses it for
  ``condition.name: no_reasoning`` and records ``"prefill": true`` in ``run.json``.
* The system prompt is not changed (one change at a time). Base Qwen2.5-7B-Instruct gets the
  same prefill (control).
* Output length is not stored by the script (an extra field would break the ``Prediction``
  contract). Count it afterwards from ``pred_rat``:
  :mod:`timeomni_t3.nioosha.output_length`. Runtime is ``runtime_min`` in ``run.json``.

Level ``none`` = :data:`PREFILL`. A ``short`` level would need a different prefill and a new
level in the schema (whole-team review).
"""

from __future__ import annotations

from pathlib import Path

PREFILL = "<think>\n\n</think>\n<answer"
"""The start of the assistant's answer in the ``no_reasoning`` condition.

It is close to what TimeOmni-1-7B writes itself: in the reproduction outputs every answer
opens with ``<think>`` + newline, and the block almost always closes with newline +
``</think>`` + newline(s) + ``<answer>``.

The closing ``>`` of the answer tag is left out on purpose. The Qwen2.5 tokenizer joins it
with the next character (``>B``, ``>[``, ``>\\n``), so a prefill that ends with ``<answer>``
would cut a token of every normal answer. The model writes the ``>`` itself, and the saved
text (prefill + new text) has the complete tag.
"""


def prefill_script() -> Path:
    """Path of the modified copy of upstream ``eval/inference.py`` (used by ``t3-infer``)."""
    return Path(__file__).with_name("prefill_inference.py")
