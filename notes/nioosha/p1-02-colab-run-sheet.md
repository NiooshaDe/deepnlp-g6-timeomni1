# Reproduction batch run on Colab: run sheet (P1-02, 14 Dec; measured values added 18 Dec)

**State on 18 Dec:** both TimeOmni-1-7B runs are finished and scored. Qwen2.5-7B-Instruct OOD stopped at 672 of 2,448 answers when the compute units ran out, and Qwen2.5-7B-Instruct ID has not started. The measured times and what they mean for the remaining runs are in [Measured](#measured-17-dec) at the end.

Cells to paste into a Colab notebook with an **L4** GPU, in order. Everything that needs no GPU (download check, dry run, scoring, analysis) is done on a laptop, so the GPU session is only the model runs. The 7B models cannot run on a laptop: upstream uses vLLM (NVIDIA GPU on Linux) and the bf16 weights alone are about 15 GB.

**Before the first run:** the whole team must agree on `inference.max_model_len` (16,384 in the configs). A run folder is never resumed with different settings, so changing it later means running everything again.

## Prompt lengths (why 16,384, and what the timing test does not cover)

Counted on the whole official test set with the Qwen2.5 tokenizer (system + user message in the chat template, as upstream sends them; same method as `notes/parsa/p2-01-testset-analysis.md`).

| split | questions | prompt tokens (one model) | mean | prompts ≥ 4,096 | longest prompt | room left at 16,384 |
|---|---|---|---|---|---|---|
| ID | 1,606 | 1,506,902 | 938 | 24 | 6,837 | 9,547 |
| OOD | 2,448 | 2,999,424 | 1,225 | 85 | 5,828 | 10,556 |
| **both** | **4,054** | **4,506,326** | 1,112 | 109 | 6,837 | 9,547 |

- All 109 long prompts are Task 1 (Scenario Understanding). Tasks 2–4 never go above 990 tokens.
- Task 1 is 27 % of the questions but 48 % of the prompt tokens (2,141,072 of 4,506,326): the OOD runs take longer than their question count suggests.
- The 20-question test (`inference.limit=20`) takes the first 5 questions of each task. Its prompts are short (mean 891 ID / 864 OOD, longest 3,242, none above 4,096), so it tests **neither** a long prompt **nor** a typical Task 1 load. That is why step 4 below runs the longest question on its own.
- Longest questions: ID `175_scenario_understanding_test` (6,837 tokens), `40_scenario_understanding_test` (5,637); OOD `631_scenario_understanding_test` (5,828), `572_scenario_understanding_test` (5,553).

Upstream sets `max_tokens = max_model_len`, so at 16,384 a model that loops can write up to about 15,000 tokens for one answer. Watch the "Token length stats" lines that upstream prints after each batch. This happened in the real runs: see [Measured](#measured-17-dec).

## 1. Setup (about 5 minutes, no models yet)

Choose the **L4** yourself (Runtime → Change runtime type) before running anything. Colab may give a T4 (15 GB), which is too small for a 7B model at 16,384 tokens. Changing the runtime type gives a new machine, so run this setup again after it.

```python
from google.colab import drive

drive.mount("/content/drive")
```

```bash
%cd /content
!git clone --recurse-submodules https://github.com/NiooshaDe/deepnlp-g6-timeomni1.git
%cd /content/deepnlp-g6-timeomni1
!pip install -q -e ".[infer]"
!nvidia-smi --query-gpu=name,memory.total --format=csv
!bash data/download_timeomni.sh
```

`download_timeomni.sh` checks the SHA-256 of both files and stops if one differs.

Folders used in every command below:

- `output.dir=/content/drive/MyDrive/timeomni_t3/outputs`: answers go straight to Drive, so a disconnect loses nothing.
- `model.cache_dir=/content/hf`: the Colab disk. The two models are about 30 GB together, more than a free Drive (15 GB). Downloading them again in a new session takes a few minutes. Use a Drive folder only if it has more than 31 GB free.

## 2. Check the commands (no GPU time)

```bash
!t3-infer --config configs/e0_reproduction.yaml \
  --set output.dir=/content/drive/MyDrive/timeomni_t3/outputs --set model.cache_dir=/content/hf \
  --show-commands
```

Four commands (2 models × 2 splits), each with `--max_model_len 16384` and its own run folder.

## 3. 20-question timing test (both models, ID only)

```bash
!t3-infer --config configs/e0_reproduction.yaml --set inference.limit=20 --set "data.splits=[id]" \
  --set output.dir=/content/drive/MyDrive/timeomni_t3/outputs --set model.cache_dir=/content/hf
!t3-score --config configs/e0_reproduction.yaml --set inference.limit=20 --set "data.splits=[id]" \
  --set output.dir=/content/drive/MyDrive/timeomni_t3/outputs
!cat /content/drive/MyDrive/timeomni_t3/outputs/E0_reproduction/*_first20/run.json | grep -E '"model"|runtime_min'
```

- The test runs write to `…_first20` folders and add nothing to the results CSV.
- `runtime_min` includes the model download and load. Take the time per batch from the progress bar instead, and note the mean answer length from the "Token length stats" lines.
- Check that every answer has `<answer>` in it and that the scores look sane (TimeOmni-1 well above Qwen on Task 1 and Task 2).

## 4. The longest question on its own (TimeOmni-1-7B)

Not possible through `t3-infer` (no option for one id), so this calls the unmodified upstream script with the same arguments on a one-question file outside the repo.

```python
import json, pathlib

qs = json.load(open("data/raw/timeomni/timeomni1_id_test.json"))
one = [q for q in qs if q["question_id"] == "175_scenario_understanding_test"]
assert len(one) == 1
pathlib.Path("/content/long_test").mkdir(exist_ok=True)
json.dump(one, open("/content/long_test/q.json", "w"))
```

```bash
!CUDA_VISIBLE_DEVICES=0 HF_HUB_CACHE=/content/hf python third_party/TimeOmni-1/eval/inference.py \
  --model_dir anton-hugging/TimeOmni-1-7B --test_file /content/long_test/q.json \
  --output_path /content/long_test/outputs.json --proc_total 1 --proc_id 0 --batch_size 8 \
  --parallel_size 1 --max_model_len 16384 --gpu_memory_utilization 0.9 --dtype auto
!python -c "import json; r=json.loads(open('/content/long_test/outputs0.json').readline()); print(len(r['pred_rat']), 'characters'); print(r['pred_rat'][-300:]); print('gold:', r['response'])"
```

Pass: it runs without an out-of-memory error, the answer ends with `<answer>…</answer>`, and the answer length is normal (hundreds of tokens, not thousands). Measured: no error, a 546-token answer in 33 seconds, ending with `<answer>…</answer>`. If vLLM runs out of memory, lower `inference.batch_size` for **all** runs before starting the batch (the batch size is part of the run settings).

## 5. Batch run (the long part)

One model × split per cell, shortest first, so each cell is a natural place to stop:

```bash
!t3-infer --config configs/e0_reproduction.yaml --set "model.names=[timeomni-1-7b]" --set "data.splits=[id]" \
  --set output.dir=/content/drive/MyDrive/timeomni_t3/outputs --set model.cache_dir=/content/hf
```

Then the same cell with `[qwen2.5-7b-instruct]` + `[id]`, `[timeomni-1-7b]` + `[ood]`, `[qwen2.5-7b-instruct]` + `[ood]`. Or all four in one go (no `model.names` / `data.splits` overrides).

- **After a disconnect:** run steps 1 and the same cell again, from the repo folder. Upstream counts the lines already written and continues; `t3-infer` skips runs that are complete and refuses a folder whose settings differ.
- Do not change `inference.batch_size`, `max_model_len` or the dtype between attempts of the same run.
- A run folder left on Drive by an earlier attempt with other settings (a test on a T4, another batch size) makes `t3-infer` stop with "was started with different settings". Look at the folder, then delete it and start that run again.
- To leave a run unattended, keep the browser tab open. The run is on Google's machine: a sleeping laptop or a few minutes without internet does not stop it.
- Disconnect the runtime (Runtime → Disconnect and delete runtime) as soon as the last cell ends.

Done when each of these has the right number of lines:

```bash
!wc -l /content/drive/MyDrive/timeomni_t3/outputs/E0_reproduction/*_s42/outputs0.json
```

1,606 for the two ID runs, 2,448 for the two OOD runs.

## 6. Scoring (laptop, no GPU)

Copy the `E0_reproduction` folder from Drive into `outputs/` and run:

```bash
t3-score --config configs/e0_reproduction.yaml
```

This runs upstream `get_score.py` on the four runs and adds 16 rows (2 models × 4 tasks × 2 splits) to `results/results.csv`. Then update the Compute table in the README with the measured hours (`runtime_min` in each `run.json`).

## Measured (17 Dec)

L4, vLLM 0.35.0, `max_model_len` 16,384. The L4 has room for 78,848 to 79,872 cached tokens after the model is loaded (14.28 GiB), which is 4.8 requests of full length at once.

| run | questions | batch size | minutes | mean answer tokens | answers ≥ 4,096 tokens |
|---|---|---|---|---|---|
| 20-question test, TimeOmni-1-7B (ID) | 20 | 8 | 3.9 | 817 | 0 |
| 20-question test, Qwen2.5-7B-Instruct (ID) | 20 | 8 | 1.6 | 392 | 0 |
| 64-question test, Qwen2.5-7B-Instruct (ID) | 64 | 32 | 2.0 | 428 | 0 |
| longest question, TimeOmni-1-7B | 1 | 8 | 0.6 | 546 | 0 |
| TimeOmni-1-7B, ID | 1,606 | 8 | 339 | 812 | 4 |
| TimeOmni-1-7B, OOD | 2,448 | 32 | 432 | 937 | 22 |
| Qwen2.5-7B-Instruct, OOD (not finished) | 672 of 2,448 | 32 | 238 | 949 | 24 |
| Qwen2.5-7B-Instruct, ID | not started | | | | |

- Minutes of the tests are the progress bar only (no model load). Minutes of the batch runs are `runtime_min` in `run.json`; for the unfinished run they are the time between the first and the last file write.
- Answer tokens are counted afterwards from `pred_rat` with the Qwen2.5 tokenizer.
- **Cost:** Colab showed a usage rate of 2.73 units per hour for the L4, not the 1.7 we planned with. At that rate the two TimeOmni-1-7B runs are about 15 and 20 units. This is an estimate from the rate, not a reading of the balance.
- **Batch sizes are mixed:** TimeOmni-1-7B ID ran at 8, everything after it at 32. The batch size is recorded in each `run.json`.

### Runaway answers decide the runtime

A few answers repeat the same numbers until the token limit (about 15,500 answer tokens). One such answer takes 12 to 16 minutes, and the whole batch waits for it.

- TimeOmni-1-7B: 4 of 1,606 (ID) and 22 of 2,448 (OOD), mostly Task 1. They are 5 % and 13 % of all answer tokens.
- Qwen2.5-7B-Instruct OOD: 24 of the first 672, all Task 3 (24 of 117 forecasting answers). They are 59 % of all answer tokens, and nearly every batch of 32 has one.
- This is why batch size 32 gave little: 12.7 seconds per question at 8 (TimeOmni-1-7B ID), 10.6 at 32 (TimeOmni-1-7B OOD), 21 at 32 (Qwen2.5-7B-Instruct OOD).
- The timing tests did not show it: none of their 104 answers ran away.
- With upstream's default limit (4,096) the same answers would stop four times earlier and still be invalid. The limit is part of the run settings, so it is not changed for the remaining runs.

### What is left

| run | questions left | estimate |
|---|---|---|
| Qwen2.5-7B-Instruct, OOD | 1,776 | about 10 hours at the measured 21 seconds per question |
| Qwen2.5-7B-Instruct, ID | 1,606 | 1 to 9 hours: 1 if no answer runs away (as in the 84 test answers), 9 at the OOD rate |

At 2.73 units per hour that is 30 to 55 units. The Qwen2.5-7B-Instruct OOD run continues from answer 673 only on the Drive that holds its partial folder.
