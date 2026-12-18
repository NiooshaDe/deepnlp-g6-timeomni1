"""Recompute the counts and answer checks of ``notes/hamidreza/mmts-bench-feasibility.md``.

Standard library only (``tokenizers`` for the optional token counts). Run from the repository
root:

    python -m timeomni_t3.hamidreza.mmts_check data/raw/mmts_bench \\
        data/raw/time_mqa/open_ended_QA.csv [tokenizer.json]

It prints every count in the note as JSON. Moved here from the note (PR #54 review, 9 Dec).
"""

from __future__ import annotations

import csv
import json
import os
import re
import sys
from collections import Counter, defaultdict
from collections.abc import Iterator, Sequence
from decimal import Decimal
from typing import Any

csv.field_size_limit(10**9)

Option = tuple[str, str]
McItem = tuple[int, dict[str, str], str, list[Option], str, str]


def read(path: str) -> Iterator[dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as f:
        yield from csv.DictReader(f, strict=True)


# MMTS-Bench: options are labelled at line starts, or as "A) Time Series N" in Match and caption2ts.
LINE = re.compile(r"^[ \t]*(?:<option>[ \t]*)?(?:\(([A-Z])\)|([A-Z])[.)])\s*(?=\S)", re.M)
REF = re.compile(r"(?:^|\s)([A-Z])\)\s+(?=Time Series \d+\b)")
MMTS = ["synthtic_qa_700", "tsqa_1084", "qats_400", "caption2ts_qa_120", "ts2caption_qa_120"]


def mmts(folder: str) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for name in MMTS:
        counts: Counter[str] = Counter()
        invalid: list[str] = []
        for r in read(f"{folder}/{name}.csv"):
            if r["qa_type"] == "numerical":
                counts["numerical"] += 1
                continue
            if name.startswith(("qats", "caption2ts")):
                labels = REF.findall(r["option"])
            else:
                labels = [a or b for a, b in LINE.findall(r["option"])]
            counts[f"{len(labels)} options"] += 1
            if set(labels) != set("ABCDEFGH"[: len(labels)]) or r["answer"].strip() not in labels:
                invalid.append(r["num"])
        out[name] = {**dict(sorted(counts.items())), "invalid_labels": invalid}
    return out


# Time-MQA: options are the longest in-order run A, B, C... of "A)", "(A)", "A." or "A:" labels.
LABEL = re.compile(r"(?:(?<=\s)|(?<=^)|(?<=[;:,.?]))\(?([A-Ha-h])(?:\)|\.(?=\s)|:)\s*(?=\S)")
GOLD = re.compile(
    r"^\s*(?:\**\s*)?(?:(?:the\s+)?correct\s+answer\s*(?:is)?\s*[:\-]?\s*|answer\s*[:\-]\s*|option\s+)?"
    r"\(?([A-Ha-h])(?:\)|\.|:|\s|,|$)",
    re.I,
)
SERIES = re.compile(r"\[(-?\d[\d.eE+\-]*(?:\s*,\s*-?\d[\d.eE+\-]*)+)\]")


def options(question: str) -> tuple[int, list[Option]]:
    hits = [(m.start(), m.end(), m.group(1).upper()) for m in LABEL.finditer(question)]
    best: list[tuple[int, int, str]] = []
    for i, hit in enumerate(hits):
        if hit[2] != "A":
            continue
        run = [hit]
        for h in hits[i + 1 :]:
            if h[2] == chr(ord(run[-1][2]) + 1):
                run.append(h)
        best = max(best, run, key=len)
    if len(best) < 2:
        return 0, []
    ends = [s for s, _, _ in best[1:]] + [len(question)]
    return best[0][0], [
        (L, question[e:end].strip(" ;,\n\t")) for (_, e, L), end in zip(best, ends, strict=True)
    ]


def gold_letter(answer: str, opts: Sequence[Option]) -> str | None:
    m = GOLD.match(answer)
    if m:
        return m.group(1).upper()
    hit = [L for L, t in opts if t and answer.lower().startswith(t.lower())]
    return hit[0] if len(hit) == 1 else None  # fallback: answer starts with one option's text


def time_mqa(path: str) -> dict[str, Counter[Any]]:
    out: defaultdict[str, Counter[Any]] = defaultdict(Counter)
    mc: list[McItem] = []
    tf: list[tuple[int, dict[str, str], str, str]] = []
    for i, r in enumerate(read(path)):
        fmt = r["question_format"].lower()
        out["rows"][fmt] += 1
        try:
            d = json.loads("{" + r["QA_list"] + "}", strict=False)
        except json.JSONDecodeError:
            out["invalid_json"][fmt] += 1
            continue
        q, a = d.get("question") or "", str(d.get("answer") or "")
        if not q or not a.strip():
            out["empty"][fmt] += 1
        elif fmt == "multiple_choice":
            start, opts = options(q)
            g = gold_letter(a, opts) if opts else None
            texts = [re.sub(r"\W+", " ", t).strip().lower() for _, t in opts]
            if not opts:
                out["mc_excluded"]["no option labels"] += 1
            elif g is None or g not in [L for L, _ in opts]:
                out["mc_excluded"]["no gold letter"] += 1
            elif len(set(texts)) < len(texts):
                out["mc_excluded"]["repeated option text"] += 1
            else:
                mc.append((i, r, q, opts, g, q[:start]))
        elif fmt == "true/false":
            m = re.match(r"^\W*(true|false)\b", a, re.I)
            if m:
                tf.append((i, r, q, m.group(1).lower()))
            else:
                out["tf_excluded"]["no leading True/False"] += 1
    out["convertible"] = Counter(
        multiple_choice=len(mc), true_false=len(tf), total=len(mc) + len(tf)
    )
    out["mc_option_count"] = Counter(len(p[3]) for p in mc)
    out["mc_gold"] = Counter(p[4] for p in mc)
    out["mc_chance_percent"] = Counter(  # type: ignore[call-overload]
        value=round(100 * sum(1 / len(p[3]) for p in mc) / len(mc), 1)
    )
    out["tf_gold"] = Counter(p[3] for p in tf)
    out["distinct_task_type"] = Counter(
        multiple_choice=len({p[1]["task_type"] for p in mc}),
        true_false=len({p[1]["task_type"] for p in tf}),
    )
    out["domain"] = Counter(
        [p[1]["application_domain"] for p in mc] + [p[1]["application_domain"] for p in tf]
    )
    owners: defaultdict[str, set[int]] = defaultdict(set)
    texts_by_id = [(p[0], p[2]) for p in mc] + [(p[0], p[2]) for p in tf]
    for i, q in texts_by_id:
        for s in SERIES.findall(q):
            owners[s.replace(" ", "")].add(i)
    shared = [v for v in owners.values() if len(v) > 1]
    shared_ids: set[int] = set().union(*shared)
    out["shared_series"] = Counter(series=len(shared), questions=len(shared_ids))
    out.update(label_checks(mc))
    return dict(out)


# Answer checks: whole-series mean, maximum or minimum of one bracketed series, numeric options.
PART = re.compile(  # part of the series, a derived quantity, or not the value itself
    r"\b(first|last|between|after|before|subset|period|week|month|day|hour|half|segment|window|"
    r"moving|rolling|from|range|differ\w*|spread|change|growth|rate|increase|decrease|drop|"
    r"deviation|variance|median|mode|ratio|sum|total|minus|percent\w*|index|position|time|when|"
    r"occur\w*|where|which (?:data )?point|excluding|without|outlier|anomal\w*|second|third|"
    r"variab\w*|volatil\w*|fluctuat\w*)\b"
)
LOCAL = re.compile(r"\b(local|a peak|seasonal|cycl\w*|peaks|troughs)\b")
MAX = re.compile(r"\b(highest|maximum|max|largest)\b")
MIN = re.compile(r"\b(lowest|minimum|min|smallest)\b")
APPROX = re.compile(
    r"\b(closest|nearest|approximate\w*|approx\.?|about|roughly|estimate\w*|near)\b"
)
NUMBER = re.compile(r"\s*(-?\d+(?:\.\d+)?)\s*\.?\s*")


def label_checks(mc: Sequence[McItem]) -> dict[str, Counter[str]]:
    out: defaultdict[str, Counter[str]] = defaultdict(Counter)
    for *_, opts, g, raw_stem in mc:
        stem = raw_stem.lower()
        if re.search(r"\b(mean|average)\b", stem):
            kind = "mean"
        elif LOCAL.search(stem) or bool(MAX.search(stem)) == bool(MIN.search(stem)):
            continue
        else:
            kind = "max" if MAX.search(stem) else "min"
        c = out[f"check_{kind}"]
        series = SERIES.findall(stem)
        nums = [NUMBER.fullmatch(t) for _, t in opts]
        if PART.search(stem):
            c["excluded: part, derived or not the value"] += 1
        elif len(series) != 1:
            c["excluded: not one series"] += 1
        elif not all(nums):
            c["excluded: non-numeric options"] += 1
        else:
            values = [Decimal(x) for x in series[0].split(",")]
            if kind == "mean":
                target = sum(values, Decimal(0)) / len(values)
            else:
                target = max(values) if kind == "max" else min(values)
            texts = [m.group(1) for m in nums if m]
            gap = {L: abs(Decimal(t) - target) for (L, _), t in zip(opts, texts, strict=True)}
            places = {L: len(t.partition(".")[2]) for (L, _), t in zip(opts, texts, strict=True)}
            correct = {L for L in gap if gap[L] <= Decimal(5) / 10 ** (places[L] + 1)}
            nearest = {L for L in gap if gap[L] == min(gap.values())}
            if APPROX.search(stem):
                c[f"approximate: gold {'' if g in nearest else 'not '}nearest"] += 1
            elif g in correct:
                c["exact: gold correct"] += 1
            elif correct:
                c["exact: another option correct"] += 1
            else:
                c[f"exact: no option correct, gold {'' if g in nearest else 'not '}nearest"] += 1
    return dict(out)


def tokens(tokenizer: str, mmts_folder: str, time_mqa_csv: str) -> dict[str, int]:
    """Raw question content only: no chat template, system prompt or output budget."""
    from tokenizers import Tokenizer  # type: ignore[import-not-found,unused-ignore]

    encode = Tokenizer.from_file(tokenizer).encode
    mmts_n = sorted(
        len(encode("\n".join([r["value"], r["question"], r["option"]])).ids)
        for name in MMTS
        for r in read(f"{mmts_folder}/{name}.csv")
        if r["qa_type"] != "numerical"
    )
    tmqa_max = 0
    for r in read(time_mqa_csv):
        if r["question_format"].lower() in ("multiple_choice", "true/false"):
            try:
                q = json.loads("{" + r["QA_list"] + "}", strict=False).get("question") or ""
            except json.JSONDecodeError:
                continue
            tmqa_max = max(tmqa_max, len(encode(q).ids))
    return {
        "mmts_lettered": len(mmts_n),
        "mmts_max": mmts_n[-1],
        "mmts_at_least_4096": sum(n >= 4096 for n in mmts_n),
        "mmts_at_least_16384": sum(n >= 16384 for n in mmts_n),
        "time_mqa_question_max": tmqa_max,
    }


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) not in (2, 3):
        print("usage: mmts_check MMTS_FOLDER TIME_MQA_CSV [TOKENIZER_JSON]", file=sys.stderr)
        return 2
    paths = [f"{args[0]}/{name}.csv" for name in MMTS] + args[1:]
    missing = [p for p in paths if not os.path.isfile(p)]
    if missing:
        print(f"error: not found: {', '.join(missing)}", file=sys.stderr)
        return 2
    report: dict[str, Any] = {"mmts_bench": mmts(args[0]), "time_mqa": time_mqa(args[1])}
    if len(args) == 3:
        report["tokens"] = tokens(args[2], args[0], args[1])
    print(json.dumps(report, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
