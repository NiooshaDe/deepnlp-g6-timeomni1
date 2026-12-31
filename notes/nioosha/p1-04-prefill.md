# P1-04 · Remove the reasoning (prefill): script, checks and GPU checklist

Written on 20 Dec, before any run of this condition. Changed on 31 Dec (Parsa), still before any run: the prefill ends without the `>` of the answer tag. The 20-question GPU test with both models passed on 31 Dec (see "Result of the 20-question test"). The full runs are still to do.

## Hypothesis (written before any run)

TimeOmni-1 answers Task 2 (Causality Discovery) with one simple rule, "the series with the smaller mean is the cause" (it gives the rule's answer in 89 % of its ID answers and 78 % of its OOD answers, and its accuracy is the rule's accuracy; Task 2 reproduction analysis, P1-03), so removing the reasoning should hurt Task 2 very little.

Added on 31 Dec (Parsa), after the 20-question test but before looking at any accuracy:

- **Task 1:** a small drop, because the stated length often points to the answer without reasoning.
- **Task 3:** the error (MAE) changes little, because even with reasoning TimeOmni-1 is worse than the rule "same hours as yesterday". No prediction for the share of valid forecasts: the test already showed some.
- **Task 4:** the largest drop for TimeOmni-1, because the task needs a calculation in several steps.
- **Base Qwen (control):** it changes less than TimeOmni-1 in Task 4, because it is already near or below chance there.

## What the condition does

An answer-only system prompt does not stop the model reasoning (paper, Appendix E.3). So the start of the model's answer is written for it: an empty think block and the opening answer tag without its `>`. The model can only continue after `<answer`.

- The system prompt is not changed. One thing changes at a time.
- Base Qwen2.5-7B-Instruct gets the same prefill. It is the control.
- Config: `configs/e1_no_reasoning.yaml` (condition `no_reasoning`, level `none`).

## The prefill string

```python
PREFILL = "<think>\n\n</think>\n<answer"  # src/timeomni_t3/nioosha/prefill.py
```

It is one constant. The script imports it. Two other candidates were `"<think></think>\n<answer>"` and `"<think>\n\n</think>\n<answer>"` (the version of 20 Dec). **To confirm in review:** this choice.

Why this one:

- It is closer to what TimeOmni-1-7B writes itself. In the reproduction outputs (1,606 ID + 2,448 OOD answers) every answer opens with `<think>` + newline. The block closes with newline + `</think>` + newline(s) + `<answer>` in all but 26 answers.
- **It does not cut a token.** The Qwen2.5 tokenizer joins the `>` of the tag with the next character: `<answer>B` is `<`, `answer`, `>B`. After a prefill that ends with `<answer>` the model would have to write `B` as its own token, which never happens in normal answers. That would be a second change besides "no reasoning". Checked on all 7,969 reproduction answers of both models that have a complete answer block: prefill + rest has the tokens of the normal text in 0 of them if the prefill ends with `<answer>`, and in all 7,969 if it ends with `<answer`.
- It leaves the start of a forecast to the model. TimeOmni-1-7B writes a new line after `<answer>` in 889 of its 890 forecasts with a complete answer block, Qwen writes `[` directly in 776 of 782.
- It is 8 tokens long. Both models tokenise it the same way (tested when the tokenizer files are present).

One thing to watch: the model could write something other than `>` first. In the test it never did.

**Rule for the 20-question test, fixed before the test.** We keep this prefill if all three points hold for both models. Accuracy is not looked at.

1. The rendered prompt ends with the prefill, with no `<|im_end|>` after it.
2. At least 19 of 20 answers have a complete `<answer>…</answer>`.
3. Answers to choice questions are one letter, with no reasoning inside or after the answer.

If a point fails, we run the same test with the version of 20 Dec.

## Result of the 20-question test (31 Dec)

Colab L4, commit `1e87d22`, vLLM 0.35.0, transformers 5.24.1, 20 ID questions (5 per task), batch size as in the reproduction runs. **All three points hold for both models, so this prefill stays.**

| | TimeOmni-1-7B | Qwen2.5-7B-Instruct |
|---|---:|---:|
| Batch size | 8 | 32 |
| 1. Rendered prompt ends with the prefill, turn left open | yes | yes |
| 2. Complete answers | 20 of 20 | 20 of 20 |
| 3. Choice answers that are one letter and nothing else | 15 of 15 | 15 of 15 |
| Forecasts with the right number of values | 5 of 5 | 2 of 5 |
| Minutes, with loading the model | 4.5 | 2.1 |

- Both models wrote the `>` first in all 20 answers, and no reasoning.
- The other 3 Qwen forecasts have 25 or 26 values instead of 24. Qwen often does this with reasoning too: only 53 % of its reproduction forecasts are valid.
- Accuracy was not looked at. This is a test, not a result.
- Model revisions on Hugging Face: TimeOmni-1-7B `22ae9bf80572bd309d5926b66d608754c53172a0`, Qwen2.5-7B-Instruct `a09a35458c702b33eeacc393d103063234e8bc28`.

## What the copy changes

`src/timeomni_t3/nioosha/prefill_inference.py` is a copy of upstream `eval/inference.py` at commit `b0f8aca`. The upstream file is not touched. Every change is marked `[prefill]`:

1. It imports `PREFILL`.
2. `get_message` adds a third message: `{"role": "assistant", "content": PREFILL}`.
3. `llm.chat(...)` gets `add_generation_prompt=False, continue_final_message=True`.
4. `pred_rat` is saved as `PREFILL + generated_text`. vLLM returns only the new text. Without the prefill, `get_score.py` finds no `<answer>` tag and every answer is invalid.
5. A debug print, once per process: the last 200 characters of the first rendered prompt. It writes no file. An error inside it is caught and printed, so it can not stop a run.
6. Trailing spaces at line ends are removed (the pre-commit hook does this).

Not changed: arguments, output file name and format (no new field), system prompt, decoding settings, shuffle seed, resume by line count. The token statistics that upstream prints during a run still count the new text only.

Lint: the copy keeps upstream's style, so that the diff stays small. Inside the file only, formatting is switched off (`fmt: off`), eight lint rules are switched off by name, and mypy is switched off. No shared config was changed.

`t3-infer` picks the copy by itself for `condition.name: no_reasoning` and writes `"prefill": true` to `run.json`. The Python that runs the copy must have this package installed (it imports `PREFILL`); this is the case when `t3-infer` runs in the project environment.

## Output length and runtime

- The script stores no output length: an extra field would break the `Prediction` contract. Count it afterwards from `pred_rat`:
  `python -m timeomni_t3.nioosha.output_length --run-dir outputs/E1_no_reasoning/<run>`
  It prints mean, median and max tokens per task, and the runtime. It works for every run, also the reproduction runs. It needs the tokenizer files only (`.hf/tokenizers/qwen2.5-7b-instruct`, as for the test-set analysis). The counts include the 8 prefill tokens.
- Runtime: `t3-infer` writes `runtime_min` to `run.json`. It is wall-clock time of the whole process, so it includes loading the model. For a 20-question run, loading is most of it: read the speed from the progress bar instead.

## What was checked without a GPU

Tests in `tests/test_prefill.py` and `tests/test_output_length.py`. They run the copy and the upstream script in-process with fake `vllm`, `torch`, `transformers` and `tqdm` modules.

| Check | Result |
|---|---|
| Diff of the copy against upstream, line by line | only the lines listed above: 1 line replaced, 19 non-empty lines added |
| `--help` of the copy and of upstream | same arguments, same help text |
| The copy run with the arguments `t3-infer` builds for E1 | runs; each chat is system, user, assistant = prefill; both flags are set |
| Saved lines | upstream's fields in upstream's order, `pred_rat` = prefill + new text, the scorer's pattern finds the answer; the strict reader accepts them |
| Upstream and copy on the same questions | same lines except `pred_rat` |
| Resume | a finished run asks the model nothing |
| Real chat templates of both models (from the tokenizer files), rendered as `transformers` does for `continue_final_message=True` | the prompt ends with `<\|im_start\|>assistant\n` + prefill; no `<\|im_end\|>` after it |
| `t3-infer --config configs/e1_no_reasoning.yaml --show-commands` | uses the copy; E0 does not |

Read in the source code, not run:

- vLLM `v0.35.0`, `vllm/entrypoints/llm.py`: `LLM.chat` has `add_generation_prompt: bool = True` and `continue_final_message: bool = False`. Its docstring says `continue_final_message` "cannot be `True` if `add_generation_prompt` is also `True`". This is why the copy sets the first one to `False`.
- vLLM passes both flags to the tokenizer's `apply_chat_template` (`vllm/entrypoints/common/offline.py`, `vllm/renderers/hf.py`). `transformers` (`v5.6.0`) raises an error if both are true. For `continue_final_message=True` it renders the chat and cuts the text right after the final message, so the end-of-turn token is dropped.
- `CompletionOutput.text` is "the generated output text": the new text only. `RequestOutput.prompt_token_ids` holds the prompt tokens (used by the debug print).

## What only a GPU run can show

The 20-question test answered these points for 20 ID questions per model. The full runs must confirm them.

- That vLLM 0.35.0 on Colab really behaves as its source code reads (the flags, the returned text, `prompt_token_ids` being filled).
- Whether both models answer directly and close the tag, or write reasoning after `<answer>`.
- Speed and real output length.

## To run on a GPU (20-question test, both models)

```bash
t3-sample --config configs/e1_no_reasoning.yaml --rebuild                 # the shared sample, if not built yet
t3-infer  --config configs/e1_no_reasoning.yaml --show-commands           # must name prefill_inference.py
t3-infer  --config configs/e1_no_reasoning.yaml --set inference.limit=20  # 20 questions x 2 splits x 2 models
t3-score  --config configs/e1_no_reasoning.yaml --set inference.limit=20  # a test run adds no CSV rows
python -m timeomni_t3.nioosha.output_length --run-dir outputs/E1_no_reasoning/<run>_first20
```

Look at:

- [ ] **Rendered prompt.** The log has one line `[prefill] rendered prompt ends with: …`. It must end with `<|im_start|>assistant\n<think>\n\n</think>\n<answer'`, with no `<|im_end|>` after it. If the line says `could not show the rendered prompt`, check the prompt by hand with the tokenizer's `apply_chat_template(..., continue_final_message=True)`.
- [ ] **No error from `llm.chat`.** An error about `continue_final_message` means the installed vLLM or transformers handles the flags differently.
- [ ] **Valid answers.** `scores.json`: success rate per task, for both models. Open a few `pred_rat` values: they should look like the prefill + `>B</answer>`. Look for reasoning after `<answer>`, a missing `</answer>`, or text after `</answer>`.
- [ ] **Output length.** About 12 tokens for the three choice tasks (8 prefill + `>B` + closing tag). Forecasts (Task 3) are longer. A mean in the hundreds means the model reasons inside the answer tag.
- [ ] **Speed.** Much faster than the reproduction run per question. `max_tokens` is still 16,384, so one looping answer can take long: check the max length.
- [ ] **Control.** Base Qwen2.5-7B-Instruct with the same prefill: the same checks.
- [ ] **The rule above.** Check its three points for both models. If one fails, run the same 20 questions with the version of 20 Dec (`…<answer>`), in another output folder.

Then the full run (P1-05): the same `t3-infer` and `t3-score` commands without `--set inference.limit=20`. Use the batch size of the reproduction run of the same model and split (TimeOmni-1-7B: ID 8, OOD 32; Qwen: 32 for both), so ID and OOD are separate commands. Decide the prefill string before the full run. `run.json` records only that a prefill was used (`"prefill": true`), not the string itself. So after a change of `PREFILL`, an old run folder would be resumed without a warning: delete the test-run folders first.
