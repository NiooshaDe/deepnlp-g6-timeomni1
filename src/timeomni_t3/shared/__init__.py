"""Shared tools that everyone uses (one owner each, reviewed by the whole team).

* :mod:`.sampler` – the shared 600-question stratified sample (Erfaneh, P3-01).
* :mod:`.problem_parser` – find series, context, question and options in ``problem`` (Parsa,
  P2-01).
* :mod:`.remove_numbers` – the "remove the numbers" transform, used in Extension A and in
  every Extension B benchmark (Parsa, P2-02).
* :mod:`.stats` – paired bootstrap and McNemar's test (Parsa, P2-03).

Interface rules: tools read and write :class:`~timeomni_t3.common.schema.Question` files with
:mod:`timeomni_t3.common.records`; transforms follow :mod:`timeomni_t3.common.transforms`.
Nothing here imports vLLM or model code.
"""
