"""A commit's hooks lint the way the lanes lint.

`.pre-commit-config.yaml` runs clippy on every commit that touches Rust, so a
lint the lane would refuse is caught before a push. That holds only while the
hook and the lane run one command. A clippy hook without `--locked`, which the
lane passes, lets cargo rewrite a lock that does not match the manifests where
the lane refuses it, so the hook and the lane read two locks.

So every clippy hook's command is one a lint step runs, flag for flag. And a
hook that runs Python runs a lane's command, on the project's interpreter: a
bare `python3` is whatever CPython the shell finds first, and with the gate's
`LD_LIBRARY_PATH` exported, one of another patch release loads the project's
`libpython` and fails at its first extension module.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from _tree import ROOT, read_yaml, runs

# A repository check: it reads the hook configuration and the workflow, neither
# of which ships in a wheel.
pytestmark = pytest.mark.repository

HOOKS = ROOT / ".pre-commit-config.yaml"


def _words(command: str) -> str:
    """Read a command as its words, with the shell's line continuations joined."""
    return " ".join(command.replace("\\\n", " ").split())


def _clippy_hooks() -> list[str]:
    """Give the command of every hook that runs clippy."""
    return [
        _words(str(hook["entry"]))
        for repo in read_yaml(HOOKS)["repos"]
        for hook in repo.get("hooks", [])
        if str(hook.get("entry", "")).startswith("cargo clippy")
    ]


def _python_hooks() -> list[str]:
    """Give the command of every hook that runs Python, through `uv` or bare."""
    return [
        _words(str(hook["entry"]))
        for repo in read_yaml(HOOKS)["repos"]
        for hook in repo.get("hooks", [])
        if _runs_python(_words(str(hook.get("entry", ""))))
    ]


def _runs_python(command: str) -> bool:
    """Whether `command` starts with `uv` or with a Python interpreter."""
    first = Path(command.partition(" ")[0]).name
    return first == "uv" or re.fullmatch(r"python[0-9.]*", first) is not None


def _unmatched(hooks: list[str], steps: list[str]) -> list[str]:
    """Name the hooks no step runs, flag for flag."""
    read = [_words(step) for step in steps]
    return [hook for hook in hooks if not any(hook in step for step in read)]


def test_every_clippy_hook_is_a_lint_step() -> None:
    hooks = _clippy_hooks()
    # The scan is the detector: no hook at all would pass having read nothing.
    assert len(hooks) >= 2, f"the hook scan found {hooks}"
    unmatched = _unmatched(hooks, runs())
    assert not unmatched, (
        f"clippy hooks no lane runs as written: {unmatched}. Run the lint "
        "step's command, `--locked` and all."
    )


def test_every_python_hook_is_a_lane_step_on_the_projects_interpreter() -> None:
    hooks = _python_hooks()
    # `ty` and the docs lint: no hook at all would pass having read nothing.
    assert len(hooks) >= 2, f"the hook scan found {hooks}"
    bare = [hook for hook in hooks if not hook.startswith("uv run --no-sync ")]
    assert not bare, (
        f"hooks that run Python outside the project's interpreter: {bare}. "
        "Run the lane's command, `uv run --no-sync` and all."
    )
    unmatched = _unmatched(hooks, runs())
    assert not unmatched, f"hooks running Python no lane runs as written: {unmatched}"


def test_a_python_hook_is_found_however_it_names_the_interpreter() -> None:
    for command in (
        "python3 scripts/docs_lint.py",
        "python scripts/docs_lint.py",
        ".venv/bin/python3.15 scripts/docs_lint.py",
        "uv run --no-sync ty check",
    ):
        assert _runs_python(command), command
    assert not _runs_python("cargo fmt --")
    assert not _runs_python("pythonic --check")


def test_a_hook_is_matched_flag_for_flag() -> None:
    # The readings the check turns on: a continued line is one command, and a
    # hook dropping a flag the step passes is not the step's command.
    step = "cargo clippy --locked --lib -- \\\n  -D clippy::unwrap_used\n"
    assert (
        _unmatched(["cargo clippy --locked --lib -- -D clippy::unwrap_used"], [step])
        == []
    )
    assert _unmatched(["cargo clippy --lib -- -D clippy::unwrap_used"], [step])
