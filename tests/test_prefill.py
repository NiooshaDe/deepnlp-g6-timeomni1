"""The prefill copy of upstream ``eval/inference.py`` (P1-04), tested without vLLM or a GPU.

The copy and the upstream script are run in-process with small fake ``vllm`` / ``torch`` /
``transformers`` / ``tqdm`` modules. The fake ``LLM.chat`` renders the chat as ChatML the way
the Qwen2.5 chat template does (checked against the real template when the tokenizer files
are present). No real data and no model output is used.
"""

from __future__ import annotations

import difflib
import importlib
import json
import re
import runpy
import sys
import types
from pathlib import Path
from typing import Any

import pytest
from conftest import REPO_ROOT, make_questions

from timeomni_t3 import cli
from timeomni_t3.common.config import load_config
from timeomni_t3.common.records import read_predictions
from timeomni_t3.common.upstream import inference_commands, upstream_commit
from timeomni_t3.nioosha.prefill import PREFILL, prefill_script

E1 = "configs/e1_no_reasoning.yaml"
UPSTREAM = REPO_ROOT / "third_party" / "TimeOmni-1" / "eval" / "inference.py"
TOKENIZER_DIRS = [
    REPO_ROOT / ".hf" / "tokenizers" / name for name in ("qwen2.5-7b-instruct", "timeomni-1-7b")
]
COPY_MODULE = "timeomni_t3.nioosha.prefill_inference"
ANSWER_RE = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.DOTALL)  # upstream eval/utils.py

needs_upstream = pytest.mark.skipif(
    not UPSTREAM.is_file(), reason="upstream submodule not checked out"
)

# Every non-empty line of the copy's code that is not in the upstream file, in order.
ADDED_LINES = [
    "# [prefill] added: the prefill string (one constant for the whole project)",
    "from timeomni_t3.nioosha.prefill import PREFILL",
    "            # [prefill] added: partial assistant turn that the model continues",
    '            {"role": "assistant", "content": PREFILL},',
    "# [prefill] added: debug print only (no file is written, no argument is added)",
    "def show_prompt_end(llm, response):",
    '    """Print the end of the first rendered prompt: it must end with the prefill."""',
    "    try:",
    "        prompt = llm.get_tokenizer().decode(response.prompt_token_ids)",
    '        print(f"[prefill] rendered prompt ends with: {prompt[-200:]!r}")',
    "    except Exception as e:",
    '        print(f"[prefill] could not show the rendered prompt: {e!r}")',
    "            # [prefill] added: no new assistant header, continue the prefilled turn",
    "            add_generation_prompt=False,",
    "            continue_final_message=True,",
    "        # [prefill] added: once per process, before the first answer is saved",
    "        if not token_lens:",
    "            show_prompt_end(llm, responses[0])",
    "                # [prefill] changed: vLLM returns only the new text; put the prefill back",
    '                "pred_rat": PREFILL + generated_text,',
]
REMOVED_LINES = ['                "pred_rat": generated_text,']


# ---------------------------------------------------------------- fakes


def chatml(
    messages: list[dict[str, str]], *, add_generation_prompt: bool, continue_final_message: bool
) -> str:
    """The Qwen2.5 chat template for system / user / assistant text messages, in plain Python,
    with the two flags handled as ``transformers`` ``apply_chat_template`` handles them."""
    if add_generation_prompt and continue_final_message:
        raise ValueError("continue_final_message and add_generation_prompt are not compatible.")
    text = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)
    if continue_final_message:
        text = text[: text.rindex("<|im_end|>\n")]
    if add_generation_prompt:
        text += "<|im_start|>assistant\n"
    return text


class FakeTokenizer:
    def encode(self, text: str, add_special_tokens: bool = True) -> list[str]:
        return text.split()

    def decode(self, ids: list[int]) -> str:
        return "".join(chr(i) for i in ids)


class FakeLLM:
    """Stands in for ``vllm.LLM``: records each ``chat`` call and returns only *new* text."""

    calls: list[dict[str, Any]]

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs

    def get_tokenizer(self) -> FakeTokenizer:
        return FakeTokenizer()

    def chat(
        self,
        messages: list[list[dict[str, str]]],
        sampling_params: Any = None,
        use_tqdm: bool = True,
        add_generation_prompt: bool = True,
        continue_final_message: bool = False,
    ) -> list[Any]:
        flags = {
            "add_generation_prompt": add_generation_prompt,
            "continue_final_message": continue_final_message,
        }
        FakeLLM.calls.append({"messages": messages, **flags})
        out = []
        for conversation in messages:
            prompt = chatml(conversation, **flags)
            # a model that continues its turn: full answer after a new header, else the rest
            full = "<think>x</think><answer>B</answer>"
            text = ">B</answer>" if prompt.endswith("<answer") else full
            out.append(
                types.SimpleNamespace(
                    outputs=[types.SimpleNamespace(text=text)],
                    prompt_token_ids=[ord(c) for c in prompt],
                )
            )
        return out


def _no_config(*args: Any, **kwargs: Any) -> None:
    raise OSError("no model files in tests")


@pytest.fixture
def fake_stack(monkeypatch: pytest.MonkeyPatch) -> type[FakeLLM]:
    """Fake GPU stack, so the scripts import and run on any machine."""
    FakeLLM.calls = []
    fakes = {
        "vllm": {"LLM": FakeLLM, "SamplingParams": lambda **kw: kw},
        "torch": {"cuda": types.SimpleNamespace(empty_cache=lambda: None)},
        "transformers": {"AutoConfig": types.SimpleNamespace(from_pretrained=_no_config)},
        "tqdm": {"tqdm": lambda iterable, **kw: iterable},
    }
    for name, attrs in fakes.items():
        module = types.ModuleType(name)
        module.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, module)
    return FakeLLM


def run_script(script: Path, argv: list[str], monkeypatch: pytest.MonkeyPatch) -> None:
    """Run a script as ``python <script> <argv>`` does, in this process.

    The copy is started by module name (same code, same ``__main__`` block): the coverage
    tool only measures a ``__main__`` script that it can match to the package.
    """
    monkeypatch.setattr(sys, "argv", [str(script), *argv])
    if script == prefill_script():
        runpy.run_module(COPY_MODULE, run_name="__main__", alter_sys=True)
    else:
        runpy.run_path(str(script), run_name="__main__")


@pytest.fixture
def questions(tmp_path: Path, question_dict: dict, forecast_dict: dict) -> Path:
    path = tmp_path / "questions.json"
    path.write_text(json.dumps(make_questions(question_dict, forecast_dict)), encoding="utf-8")
    return path


def e1_argv(questions: Path, run_dir: Path, script: Path | None) -> list[str]:
    """The arguments ``t3-infer`` passes for the no-reasoning config (without python + script)."""
    cmd = inference_commands(
        load_config(E1), model="timeomni-1-7b", question_file=questions, run_dir=run_dir,
        script=script,
    )[0]  # fmt: skip
    if script is not None:
        assert cmd.argv[1] == str(script)
    return cmd.argv[2:]


def code_lines(path: Path) -> list[str]:
    """Lines from the first import on (the copy's header comment is dropped), no trailing spaces."""
    lines = [line.rstrip() for line in path.read_text(encoding="utf-8").splitlines()]
    return lines[lines.index("import os") :]


# ---------------------------------------------------------------- the prefill string


def test_prefill_is_an_empty_think_block_and_an_open_answer_tag():
    assert re.fullmatch(r"<think>\s*</think>\s*<answer", PREFILL)
    assert PREFILL.strip() == PREFILL  # trailing space would be cut by the chat template
    for rest, answer in [(">B</answer>", "B"), (">[1.5, 2]</answer>", "[1.5, 2]")]:
        match = ANSWER_RE.search(PREFILL + rest)
        assert match and match.group(1) == answer
    assert ANSWER_RE.search(">B</answer>") is None  # why the prefill must be saved too


@pytest.mark.parametrize("tokenizer_dir", TOKENIZER_DIRS, ids=lambda p: p.name)
def test_prefill_does_not_cut_a_token_of_a_normal_answer(tokenizer_dir: Path):
    """Prefill + new text has the tokens of the same text written in one go."""
    tokenizers = pytest.importorskip("tokenizers")
    if not (tokenizer_dir / "tokenizer.json").is_file():
        pytest.skip("tokenizer files not downloaded")
    tok = tokenizers.Tokenizer.from_file(str(tokenizer_dir / "tokenizer.json"))

    def ids(text: str) -> list[int]:
        return list(tok.encode(text, add_special_tokens=False).ids)

    normal = ids("<think>\nSome reasoning.\n</think>\n<answer")
    assert ids(PREFILL)[-5:] == normal[-5:]
    for rest in (">B</answer>", ">[1.5, 2]</answer>", ">\n[1.5, 2]\n</answer>"):
        assert ids(PREFILL) + ids(rest) == ids(PREFILL + rest)
        # with the closing ">" in the prefill, the first new token would be cut
        assert ids(PREFILL + ">") + ids(rest[1:]) != ids(PREFILL + rest)


# ---------------------------------------------------------------- the copy as a file


def test_script_exists_and_starts_with_the_header_comment():
    script = prefill_script()
    assert script.is_file() and script.name == "prefill_inference.py"
    assert script.parent.name == "nioosha"
    lines = script.read_text(encoding="utf-8").splitlines()
    header = "\n".join(lines[: lines.index("import os")])
    assert lines[0].startswith("# Modified copy of upstream TimeOmni-1 `eval/inference.py`")
    assert all(line.startswith("#") for line in header.splitlines())
    for text in ("b0f8acae935cc0e2e1c3ee07be5b0e08e582f1dd", "Why:", "What changed", "[prefill]"):
        assert text in header


@needs_upstream
def test_header_names_the_checked_out_upstream_commit():
    commit = upstream_commit(load_config(E1))
    if commit is None:
        pytest.skip("upstream commit not readable")
    assert commit in prefill_script().read_text(encoding="utf-8")


@needs_upstream
def test_copy_differs_from_upstream_only_in_the_listed_lines():
    """One change only: apart from the header, the diff is exactly ADDED / REMOVED_LINES."""
    diff = list(difflib.ndiff(code_lines(UPSTREAM), code_lines(prefill_script())))
    assert [d[2:] for d in diff if d.startswith("- ")] == REMOVED_LINES
    assert [d[2:] for d in diff if d.startswith("+ ") and d[2:]] == ADDED_LINES
    comments = [line.strip() for line in ADDED_LINES if line.strip().startswith("#")]
    assert len(comments) == 6 and all(c.startswith("# [prefill] ") for c in comments)


@needs_upstream
def test_same_command_line_arguments_as_upstream(fake_stack, monkeypatch, capsys):
    helps = []
    for script in (UPSTREAM, prefill_script()):
        with pytest.raises(SystemExit) as stop:
            run_script(script, ["--help"], monkeypatch)
        assert stop.value.code == 0
        # the program name is the file name; line breaks in the usage text depend on it
        text = " ".join(capsys.readouterr().out.split())
        helps.append(text.replace(f"usage: {script.name} ", "usage: "))
    assert helps[0] == helps[1] and "--max_model_len" in helps[0]
    assert helps[0].startswith("usage: [-h] --model_dir MODEL_DIR")


# ---------------------------------------------------------------- the copy, running


def test_copy_runs_with_the_t3_infer_arguments(
    fake_stack, monkeypatch, questions, tmp_path, capsys
):
    run_dir = tmp_path / "run"
    argv = e1_argv(questions, run_dir, prefill_script())
    run_script(prefill_script(), argv, monkeypatch)

    # what the model is sent: system, user and the open assistant turn, with both flags
    n = len(json.loads(questions.read_text(encoding="utf-8")))
    sent = [conv for call in fake_stack.calls for conv in call["messages"]]
    assert len(sent) == n
    for conv in sent:
        assert [m["role"] for m in conv] == ["system", "user", "assistant"]
        assert conv[2] == {"role": "assistant", "content": PREFILL}
    for call in fake_stack.calls:
        assert call["add_generation_prompt"] is False and call["continue_final_message"] is True

    # the debug print: the rendered prompt ends with the prefill, the turn is left open
    shown = [line for line in capsys.readouterr().out.splitlines() if "[prefill]" in line]
    assert len(shown) == 1
    assert shown[0][:-1].endswith(repr("<|im_end|>\n<|im_start|>assistant\n" + PREFILL)[1:-1])

    # what is saved: upstream's format (strict schema: no extra field), prefill + new text
    preds = read_predictions([run_dir / "outputs0.json"])
    assert len(preds) == n
    asked = {q["question_id"]: q for q in json.loads(questions.read_text(encoding="utf-8"))}
    for p in preds:
        assert p.pred_rat == PREFILL + ">B</answer>"
        match = ANSWER_RE.search(p.pred_rat)
        assert match and match.group(1) == "B"
        question = asked[p.question_id]
        assert (p.problem, p.system) == (question["problem"], question["system"])

    # resume by line count, as upstream: a finished run asks the model nothing
    fake_stack.calls.clear()
    run_script(prefill_script(), argv, monkeypatch)
    assert fake_stack.calls == []
    assert len(read_predictions([run_dir / "outputs0.json"])) == n


@needs_upstream
def test_output_equals_upstream_except_for_the_prefill(
    fake_stack, monkeypatch, questions, tmp_path
):
    """Same questions, same order, same fields: only ``pred_rat`` and the chat differ."""
    rows = {}
    for name, script in (("upstream", UPSTREAM), ("copy", prefill_script())):
        run_dir = tmp_path / name
        run_script(script, e1_argv(questions, run_dir, None), monkeypatch)
        lines = (run_dir / "outputs0.json").read_text(encoding="utf-8").splitlines()
        rows[name] = [json.loads(line) for line in lines]
    assert [list(r) for r in rows["copy"]] == [list(r) for r in rows["upstream"]]  # key order
    for up, new in zip(rows["upstream"], rows["copy"], strict=True):
        assert new["pred_rat"].startswith(PREFILL) and not up["pred_rat"].startswith(PREFILL)
        assert {**new, "pred_rat": ""} == {**up, "pred_rat": ""}
    upstream_calls = [c for c in fake_stack.calls if c["add_generation_prompt"]]
    assert upstream_calls
    assert all(len(conv) == 2 for c in upstream_calls for conv in c["messages"])


def test_debug_print_can_not_stop_a_run(fake_stack, monkeypatch, capsys):
    monkeypatch.delitem(sys.modules, COPY_MODULE, raising=False)
    copy = importlib.import_module(COPY_MODULE)
    monkeypatch.delitem(sys.modules, COPY_MODULE)  # it holds the fake stack: do not keep it
    copy.show_prompt_end(object(), object())  # no tokenizer, no prompt
    assert "[prefill] could not show the rendered prompt" in capsys.readouterr().out


def test_no_file_next_to_the_script_hides_a_library():
    """``python <script>`` puts the script's folder first on the import path."""
    taken = set(sys.stdlib_module_names) | {"vllm", "torch", "transformers", "tqdm"}
    names = {p.stem for p in prefill_script().parent.iterdir()}
    assert not names & taken


# ---------------------------------------------------------------- the real chat template


def render_like_transformers(template: str, messages: list[dict[str, str]]) -> str:
    """``continue_final_message=True`` as ``transformers`` 5.6 ``render_jinja_template`` does
    it: add a marker to the final message, render the template, cut the text at the marker."""
    sandbox = pytest.importorskip("jinja2.sandbox")
    env = sandbox.ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    tag = "CONTINUE_FINAL_MESSAGE_TAG "
    chat = [dict(m) for m in messages]
    chat[-1]["content"] += tag
    rendered = env.from_string(template).render(messages=chat, add_generation_prompt=False)
    loc = rendered.rindex(tag.strip())
    return str(rendered[:loc] if rendered[loc : loc + len(tag)] == tag else rendered[:loc].rstrip())


@pytest.mark.parametrize("tokenizer_dir", TOKENIZER_DIRS, ids=lambda p: p.name)
def test_real_chat_template_ends_with_the_prefill(tokenizer_dir: Path, question_dict: dict):
    config = tokenizer_dir / "tokenizer_config.json"
    if not config.is_file():
        pytest.skip("tokenizer files not downloaded")
    template = json.loads(config.read_text(encoding="utf-8"))["chat_template"]
    messages = [
        {"role": "system", "content": question_dict["system"]},
        {"role": "user", "content": question_dict["problem"]},
        {"role": "assistant", "content": PREFILL},
    ]
    prompt = render_like_transformers(template, messages)
    assert prompt.endswith("<|im_end|>\n<|im_start|>assistant\n" + PREFILL)
    assert prompt.count("<|im_start|>") == 3 and prompt.count("<|im_end|>") == 2
    # the fake used above renders the same text as the real template
    assert prompt == chatml(messages, add_generation_prompt=False, continue_final_message=True)


def test_both_flags_together_are_refused():
    with pytest.raises(ValueError, match="not compatible"):
        chatml([], add_generation_prompt=True, continue_final_message=True)


# ---------------------------------------------------------------- t3-infer


def test_t3_infer_uses_the_copy_for_no_reasoning(capsys):
    assert cli.infer_main(["--config", E1, "--show-commands"]) == 0
    commands = capsys.readouterr().out.splitlines()
    assert commands and all(str(prefill_script()) in line for line in commands)
    assert cli.infer_main(["--config", "configs/e0_reproduction.yaml", "--show-commands"]) == 0
    assert "prefill_inference.py" not in capsys.readouterr().out
