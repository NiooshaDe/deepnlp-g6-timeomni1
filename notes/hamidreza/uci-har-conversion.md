# P4-05 · UCI HAR conversion: decisions and counts (31 Dec)

Proposed E8 benchmark after the MMTS-Bench no-go (`mmts-bench-feasibility.md`). Parsa and Erfaneh agreed to it on #40; Nioosha's answer is open. Code: `src/timeomni_t3/hamidreza/uci_har.py` and `e8_items.py`, config `configs/e8_uci_har.yaml`.

**Source:** Human Activity Recognition Using Smartphones (Anguita et al., ESANN 2013), UCI id 240, DOI 10.24432/C54S4K. **Licence:** the UCI page says CC BY 4.0; the README in the archive also prohibits commercial use. The data are not committed.

## Get the data and convert

```bash
mkdir -p data/raw/uci_har && cd data/raw/uci_har
curl -fL -o uci_har_240.zip "https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip"
unzip -q uci_har_240.zip "UCI HAR Dataset.zip" && unzip -q "UCI HAR Dataset.zip" "UCI HAR Dataset/*" && cd -
t3-convert   --config configs/e8_uci_har.yaml
t3-transform --config configs/e8_uci_har.yaml --set condition.name=no_numbers --set condition.level=none
```

The archive has SHA-256 `c00b803081a5c797cd5e4b83700a9810b38d53d9d84e01917e090e1fdbc81031` (downloaded 22 Dec). The converter pins the 11 files it reads and refuses a missing or changed one. It needs the Qwen2.5 tokenizer in `.hf/tokenizers/`, as `t3-convert` for E6 does.

## Decisions

1. **Question:** one window of 2.56 s (128 values at 50 Hz) of `total_acc_x/y/z`, in g, with four decimals. "Which activity was the person doing?" with six options in the order of the official label file. This is our own format, so published HAR scores are not comparable.
2. **No overlap:** neighbouring windows share 64 values. A window is kept only if it shares nothing with the last one kept.
3. **Sample:** 360 windows from the UCI test split, 60 per activity, seed 42. Ids: `data/splits/uci_har_test_seed42.txt`.
4. **Few-shot pool:** 60 windows from the UCI train split, 10 per activity. The two splits share no person.
5. **Examples without the answer:** `source_category` is the activity here, so choosing examples by category (as in E6) would show the answer. The examples depend only on the question id, the pool and the seed. Each question gets three different activities, and over all 360 questions every ordered choice of three is used three times. Within one activity the balance is only approximate: the correct activity is among the examples for 172 questions (180 expected on average).
6. **Batch size 32** for both models and all three conditions (31 Dec, #39).

## Counts

| | train | test |
|---|---:|---:|
| windows | 7,352 | 2,947 |
| people | 21 | 9 |
| without overlap | 3,819 | 1,532 |

Test windows without overlap: laying 277, standing 275, walking 257, sitting 254, walking upstairs 243, walking downstairs 226. Chance and the most-common-letter baseline are both 16.7 %.

| Condition | Prompt tokens (every question) | Left at 16,384 |
|---|---:|---:|
| zero-shot | 3,204 | 13,180 |
| few-shot, 3 examples | 12,709 | 3,675 |
| few-shot, 1 example | 6,383 | 10,001 |
| no numbers | 144 | 16,240 |

SHA-256 of the question files, to compare after a rebuild:

| File | SHA-256 |
|---|---|
| `uci_har_test.json` | `041a512ae50924c11d647e8010a4987f508886d069a1280365d657f3949a2b87` |
| `uci_har_test_fewshot3.json` | `117b7f2e64ae43dca6c6e34e78d8bf6381a605eb9cb1b23d9890df13b07fe0f9` |
| `uci_har_test_fewshot1.json` (`--set condition.few_shot_k=1`) | `b60254eba687924b0043bd2f1fcabbef50155f0cfa282e0b307c262b6084786c` |
| `uci_har_test__no_numbers_none_s42.json` | `fe9d586ab96f5201e298d9133941a995b4f7ee534c5db17eb27f7577733aeff5` |

## Still open

- 20-question test on an L4: 3 examples, both models, batch size 32. If memory runs out or answers are cut, 1 example for both models; the batch size stays the same.
- Answers can only be cut in few-shot: 3 examples leave 3,675 tokens.
