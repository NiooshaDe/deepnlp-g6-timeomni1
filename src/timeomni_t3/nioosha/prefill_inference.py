# Modified copy of upstream TimeOmni-1 `eval/inference.py`
# (third_party/TimeOmni-1, https://github.com/AntonGuan/TimeOmni-1, Apache-2.0,
# pinned commit b0f8acae935cc0e2e1c3ee07be5b0e08e582f1dd). The upstream file is not touched.
#
# Why: Extension A, "remove the reasoning" (condition `no_reasoning`, level `none`). A system
# prompt that asks for the answer only does not stop the model reasoning (TimeOmni-1 paper,
# Appendix E.3). Here the start of the model's answer is already written (`PREFILL`: an empty
# think block and the opening answer tag without its `>`), so the model has to answer directly.
#
# What changed (every changed place is marked `[prefill]`; nothing else differs from upstream):
#   1. Import `PREFILL` from `timeomni_t3.nioosha.prefill` (the package must be installed in
#      the Python that runs this file, which is the case for `t3-infer`).
#   2. `get_message`: a third message, `{"role": "assistant", "content": PREFILL}`.
#   3. `llm.chat(...)`: `add_generation_prompt=False, continue_final_message=True`, so the chat
#      template leaves the prefilled assistant turn open and the model continues it.
#   4. `pred_rat` is saved as `PREFILL + generated_text`. vLLM returns only the new text;
#      without the prefill upstream `get_score.py` finds no `<answer>` tag and every answer is
#      invalid.
#   5. Debug print (new function `show_prompt_end`, called once per process): the last 200
#      characters of the first rendered prompt. It must end with the prefill, with no
#      `<|im_end|>` after it. It writes no file and can not stop a run.
#   6. Trailing spaces at line ends are removed (the repository's pre-commit hook does this).
#
# Not changed: command-line arguments, output file name and format (no new field), system
# prompt, decoding settings, shuffle seed, resume by line count. The token statistics that
# upstream prints still count the generated text only (without the prefill).
# `tests/test_prefill.py` compares this file with the upstream file line by line.
#
# The code below keeps upstream's style so that the diff stays small. For this file only:
# no reformatting (`fmt: off`), the lint rules that upstream's style breaks are switched off
# by name, and mypy is switched off (vLLM and torch are not installed where the checks run).
# ruff: noqa: E501, I001, F841, BLE001, C408, B905, UP015, RUF046
# mypy: ignore-errors
# fmt: off
import os
import math
import json
import argparse
import itertools
from tqdm import tqdm
import torch
from vllm import LLM, SamplingParams
from statistics import median
import random

# [prefill] added: the prefill string (one constant for the whole project)
from timeomni_t3.nioosha.prefill import PREFILL

def get_message(data_item):
    return {
        "question_id": data_item['question_id'],
        "messages": [
            {"role": "system", "content": data_item["system"]},
            {"role": "user", "content": data_item["problem"]},
            # [prefill] added: partial assistant turn that the model continues
            {"role": "assistant", "content": PREFILL},
        ],
    }


# [prefill] added: debug print only (no file is written, no argument is added)
def show_prompt_end(llm, response):
    """Print the end of the first rendered prompt: it must end with the prefill."""
    try:
        prompt = llm.get_tokenizer().decode(response.prompt_token_ids)
        print(f"[prefill] rendered prompt ends with: {prompt[-200:]!r}")
    except Exception as e:
        print(f"[prefill] could not show the rendered prompt: {e!r}")


def batched_iterable(iterable, batch_size):
    it = iter(iterable)
    while True:
        batch = list(itertools.islice(it, batch_size))
        if not batch:
            break
        yield batch


def is_multimodal_model(model_dir):
    """Detect VLM-backed checkpoints (e.g. Qwen3.5 used by TimeOmni-1-4B/9B).

    These ship a vision tower we do not need for text-only time-series
    reasoning. vLLM should load them with ``language_model_only=True`` so the
    vision weights are skipped. Qwen2.5-based TimeOmni-1-7B is text-only and
    returns False here.
    """
    from transformers import AutoConfig
    try:
        cfg = AutoConfig.from_pretrained(model_dir, trust_remote_code=True)
    except Exception:
        return False
    if getattr(cfg, "vision_config", None) is not None:
        return True
    archs = getattr(cfg, "architectures", None) or []
    return any(("ConditionalGeneration" in a) or ("ImageTextToText" in a) for a in archs)


def main(args):
    torch.cuda.empty_cache()
    with open(args.test_file, "r", encoding='utf-8') as F:
        test_data = json.load(F)
    random.seed(42)
    random.shuffle(test_data)
    # Filter test data based on task_type if specified
    if args.task_type:
        selected_tasks = [t.strip() for t in args.task_type.split(',')]
        test_data = [item for item in test_data if item['task_type'] in selected_tasks]
        print(f"Filtered {len(test_data)} samples for tasks: {', '.join(selected_tasks)}")

    unit = int(math.ceil(len(test_data)/args.proc_total))
    print(args.proc_id, len(test_data), unit*args.proc_id, min(unit*(args.proc_id+1), len(test_data)))
    test_data = test_data[unit*args.proc_id: min(unit*(args.proc_id+1), len(test_data))]

    if os.path.isfile(f"{args.output_path[:-5]}{args.proc_id}.json"):
        with open(f"{args.output_path[:-5]}{args.proc_id}.json", "r", encoding='utf-8') as F:
            cur_test_length = sum(1 for _ in F)
        print(cur_test_length)
        test_data = test_data[cur_test_length:]
    else:
        os.makedirs(os.path.dirname(args.output_path), exist_ok=True)

    id_info_mapping = {}
    for item in test_data:
        domain = item.get("domain", "")
        id_info_mapping[item['question_id']] = {
            "question_id": item['question_id'],
            "problem": item['problem'],
            "response": item['response'],
            "task_type": item['task_type'],
            "domain": domain,
            "system": item['system'],
        }

    # Qwen3.5-based checkpoints (TimeOmni-1-4B/9B) are VLM-backed; load only the
    # language model so vLLM skips the unused vision tower. Auto-enabled unless
    # the user already forced it on via --language_model_only.
    language_model_only = args.language_model_only or is_multimodal_model(args.model_dir)
    if language_model_only and not args.language_model_only:
        print(f"[inference] detected multimodal checkpoint; enabling language_model_only for {args.model_dir}")

    llm_kwargs = dict(
        model=args.model_dir,
        max_model_len=args.max_model_len,
        max_num_seqs=args.batch_size,
        tensor_parallel_size=args.parallel_size,
        gpu_memory_utilization=args.gpu_memory_utilization,
        enforce_eager=args.enforce_eager,
        trust_remote_code=True,
        dtype=args.dtype,
    )
    # Only pass language_model_only for VLM-backed models; text-only models
    # (e.g. Qwen2.5-based TimeOmni-1-7B) do not accept this override.
    if language_model_only:
        llm_kwargs["language_model_only"] = True
    llm = LLM(**llm_kwargs)
    sampling_params = SamplingParams(
        temperature=0.1,
        top_p=0.001,
        repetition_penalty=1.05,
        max_tokens=args.max_model_len,
        stop_token_ids=[],
    )


    res_data = {}
    token_lens = []


    for batch in tqdm(batched_iterable(test_data, args.batch_size), total=int(math.ceil(len(test_data)/args.batch_size)), desc=f"{args.proc_id}_batch_infer"):
        request_batch = []
        token_lens_in_batch = []
        for item in batch:
            request_batch.append(get_message(item))

        responses = llm.chat(
            [request["messages"] for request in request_batch],
            sampling_params=sampling_params,
            use_tqdm=False,
            # [prefill] added: no new assistant header, continue the prefilled turn
            add_generation_prompt=False,
            continue_final_message=True,
        )
        # [prefill] added: once per process, before the first answer is saved
        if not token_lens:
            show_prompt_end(llm, responses[0])

        for request, res in zip(request_batch, responses):
            generated_text = res.outputs[0].text

            # token number
            tok_len = len(llm.get_tokenizer().encode(generated_text, add_special_tokens=False))
            token_lens.append(tok_len)
            token_lens_in_batch.append(tok_len)

            cur_item = {
                "question_id": request['question_id'],
                "problem": id_info_mapping[request['question_id']]['problem'],
                # [prefill] changed: vLLM returns only the new text; put the prefill back
                "pred_rat": PREFILL + generated_text,
                "response": id_info_mapping[request['question_id']]['response'],
                "task_type": id_info_mapping[request['question_id']]['task_type'],
                "domain": id_info_mapping[request['question_id']]['domain'],
                "system": id_info_mapping[request['question_id']]['system'],
            }
            with open(f"{args.output_path[:-5]}{args.proc_id}.json", "a", encoding='utf-8') as F:
                F.write(f"{json.dumps(cur_item, ensure_ascii=False)}\n")

            # token related statistics after one batch is generated
            if token_lens_in_batch:                      # avoid division by 0
                avg_len = sum(token_lens_in_batch) / len(token_lens_in_batch)
                min_len = min(token_lens_in_batch)
                max_len = max(token_lens_in_batch)
                med_len = median(token_lens_in_batch)

                print(f"\nToken length stats in one batch (proc {args.proc_id}): "
                    f"avg={avg_len:.1f}, min={min_len}, max={max_len}, median={med_len}")
            else:
                print("No generations to report token statistics.")

    # token related statistics after all samples are generated
    if token_lens: # avoid division by 0
        avg_len = sum(token_lens) / len(token_lens)
        min_len = min(token_lens)
        max_len = max(token_lens)
        med_len = median(token_lens)

        print(f"\nToken length stats (proc {args.proc_id}): "
            f"avg={avg_len:.1f}, min={min_len}, max={max_len}, median={med_len}")
    else:
        print("No generations to report token statistics.")


if __name__ == "__main__":
    # Setup argument parser
    parser = argparse.ArgumentParser(description="Inference using customized model.")
    parser.add_argument('--model_dir', type=str, required=True, help="Path to the pretrained model directory.")
    parser.add_argument('--test_file', type=str, required=True, help="Path to the test data file in JSON format.")
    parser.add_argument('--output_path', type=str, required=True, help="Directory to save the output answers.")
    parser.add_argument('--proc_total', type=int, required=True, help="Process total numbers.")
    parser.add_argument('--proc_id', type=int, required=True, help="Process id.")
    parser.add_argument('--batch_size', type=int, default=5, help="Batch size for processing.")
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--parallel_size', type=int, default=1)
    parser.add_argument('--max_model_len', type=int, default=4096, help="Max model length.")
    parser.add_argument('--gpu_memory_utilization', type=float, default=0.9)
    parser.add_argument('--dtype', type=str, default="auto")
    parser.add_argument('--language_model_only', action="store_true")
    parser.add_argument('--enforce_eager', action="store_true")
    parser.add_argument('--task_type', type=str, default=None,
                       help="Task types to evaluate. --task_type causality_discovery, event_aware_forecasting")
    args = parser.parse_args()

    # Run main function with provided arguments
    main(args)
