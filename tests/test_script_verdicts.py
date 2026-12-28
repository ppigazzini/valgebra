"""Five scripts whose ledgers hold the tree must also be seen to fail.

`run_doc_examples.py`, `check_doc_examples.py`, `floor_names.py`,
`use_case_ledger.py` and `notices.py` each back a lane, and a ledger in `tests/`
holds the tree to the same claim; neither says the script's own exit code can go
red. Each is driven here with the expensive half stood in -- the examples, the four
checkers, the six interpreters, the suite's sources, the crates -- so the verdict is
the script's own and the input is one that must fail it.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from _tree import load_script

# The repository checks are not the product suite: this file drives the gate
# scripts, none of which ship in a wheel.
pytestmark = pytest.mark.repository

if TYPE_CHECKING:
    from collections.abc import Iterator
    from types import ModuleType


def _load(name: str) -> ModuleType:
    """Import a script by path; ``scripts/`` is not an importable package."""
    return load_script(name, f"verdict_{name}")


@pytest.mark.parametrize(
    ("blocks", "verdict"),
    # No example at all is not every example passing: a page moved or a fence
    # renamed leaves nothing to run, which is the runner's "could not run".
    [(["assert True\n"], 0), (["assert True\n", "assert False\n"], 1), ([], 2)],
)
def test_a_failing_example_fails_the_runner(
    monkeypatch: pytest.MonkeyPatch, blocks: list[str], verdict: int
) -> None:
    runner = _load("run_doc_examples")

    def examples() -> Iterator[tuple[Path, int, str]]:
        for index, block in enumerate(blocks):
            yield Path("page.md"), index, block

    monkeypatch.setattr(runner, "examples", examples)
    assert runner.main([]) == verdict


def test_a_diagnostic_no_row_expects_fails_the_checkers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    checkers = _load("check_doc_examples")
    names = ("ty", "mypy", "pyright", "ruff")
    expected: Counter[tuple[str, str, str]] = Counter()
    for row in checkers.EXPECTED:
        expected[(row.checker, row.page, row.rule)] += row.count

    def reading(found: Counter[tuple[str, str, str]]) -> object:
        return checkers.Reading(count=1, found=found, checkers=names, unparsed=())

    monkeypatch.setattr(checkers, "read", lambda: reading(expected))
    assert checkers.main([]) == 0
    extra = expected + Counter({("ty", "docs/planted.md", "planted-rule"): 1})
    monkeypatch.setattr(checkers, "read", lambda: reading(extra))
    assert checkers.main([]) == 1
    # A row nothing reports is the other half: an expectation outliving its cause.
    short = expected - Counter({next(iter(expected)): 1})
    monkeypatch.setattr(checkers, "read", lambda: reading(short))
    assert checkers.main([]) == 1


def test_a_table_the_interpreters_disagree_with_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    floor = _load("floor_names")
    table = json.loads(floor.TABLE.read_text(encoding="utf-8"))
    monkeypatch.setattr(floor, "_survey", lambda *_: {})
    monkeypatch.setattr(floor, "_imported", lambda *_: set())
    monkeypatch.setattr(floor, "_stdlib", lambda *_: table["stdlib"])
    monkeypatch.setattr(floor, "_spans", lambda *_: table["modules"])
    assert floor.main(["--check"]) == 0
    moved = {module: dict(rows) for module, rows in table["modules"].items()}
    name = next(iter(moved["typing"]))
    moved["typing"][name] = {"since": "3.99"}
    monkeypatch.setattr(floor, "_spans", lambda *_: moved)
    assert floor.main(["--check"]) == 1


def test_an_interpreter_that_does_not_answer_cannot_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    floor = _load("floor_names")
    monkeypatch.setattr(floor, "_survey", lambda *_: None)
    assert floor.main(["--check"]) == 2


@pytest.mark.parametrize(("recorded", "verdict"), [({"b": "a reason"}, 0), ({}, 1)])
def test_an_empty_cell_the_record_does_not_carry_fails_the_ledger(
    monkeypatch: pytest.MonkeyPatch, recorded: dict[str, str], verdict: int
) -> None:
    ledger = _load("use_case_ledger")
    for reader, value in (
        ("universe", {"a", "b"}),
        ("markers", set()),
        ("public_surface", set()),
        ("error_codes", set()),
    ):
        monkeypatch.setattr(ledger, reader, lambda value=value: value)
    monkeypatch.setattr(ledger, "product_sources", lambda **_: "")
    monkeypatch.setattr(ledger, "asserted_sources", lambda: "")
    monkeypatch.setattr(ledger, "names_reached", lambda *_: {"a"})
    monkeypatch.setattr(ledger, "accepted", lambda: recorded)
    monkeypatch.setattr(ledger, "report", lambda *_: None)
    assert ledger.main([]) == verdict


def test_a_record_that_is_not_there_cannot_run_the_ledger(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """No record is nothing to compare against, not a cell gone missing."""
    ledger = _load("use_case_ledger")
    for reader, value in (
        ("universe", {"a"}),
        ("markers", set()),
        ("public_surface", set()),
        ("error_codes", set()),
    ):
        monkeypatch.setattr(ledger, reader, lambda value=value: value)
    monkeypatch.setattr(ledger, "product_sources", lambda **_: "")
    monkeypatch.setattr(ledger, "asserted_sources", lambda: "")
    monkeypatch.setattr(ledger, "names_reached", lambda *_: {"a"})
    monkeypatch.setattr(ledger, "accepted", dict)
    monkeypatch.setattr(ledger, "report", lambda *_: None)
    monkeypatch.setattr(ledger, "RECORD", tmp_path / "absent.json")
    assert ledger.main([]) == 2


def _crate(root: Path, name: str, files: dict[str, str]) -> dict[str, str]:
    """Write a crate's package, and give Cargo's entry for it."""
    for path, text in files.items():
        (root / name / path).parent.mkdir(parents=True, exist_ok=True)
        (root / name / path).write_text(text, encoding="utf-8")
    return {
        "name": name,
        "version": "1.0.0",
        "source": "registry",
        "license": "MIT",
        "repository": f"https://example.org/{name}",
        "manifest_path": str(root / name / "Cargo.toml"),
    }


def test_the_notices_are_the_texts_the_linked_crates_ship(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Each linked crate is named with its text, and no other crate is.

    A crate under a choice of licenses is taken under MIT, a part's own text is kept
    beside it, a text two crates share is printed once under both, and a crate that
    ships none stops the script rather than leaving a gap in the file.
    """
    script = _load("notices")
    choice = {"LICENSE-MIT": "holder one  \r\n", "LICENSE-APACHE": "apache"}
    packages = [
        _crate(tmp_path, "one", {**choice, "src/LICENSE-UNICODE": "tables"}),
        _crate(tmp_path, "two", {"LICENSE": "holder two", "LICENSE.md": "parts"}),
        _crate(tmp_path, "three", {"LICENSE.txt": "holder two"}),
        _crate(tmp_path, "unlinked", {"LICENSE": "holder four"}),
    ]
    linked = {(name, "1.0.0") for name in ("one", "two", "three")}
    metadata = script.json.dumps({"packages": packages})
    monkeypatch.setattr(script, "linked", lambda: linked)
    monkeypatch.setattr(script, "_cargo", lambda *_: metadata)
    monkeypatch.setattr(script, "NOTICES", tmp_path / "NOTICES")

    def run(mode: str) -> int:
        monkeypatch.setattr(sys, "argv", ["notices.py", mode])
        return script.main()

    assert run("--check") == 1
    assert run("--update") == 0
    assert run("--check") == 0
    written = script.NOTICES.read_text(encoding="utf-8")
    assert "\nholder one\n\ntables\n" in written
    assert written.count("holder two") == 1
    under = written.split("holder two")[0].rsplit("-" * 80, 1)[1].split("\n")
    assert [line.split(" ")[0] for line in under if line] == ["three", "two"]
    assert not {"apache", "parts", "unlinked", "holder four"} & set(written.split("\n"))
    assert "unlinked" not in written

    # A holder's line that changes is a file that is not the lock's.
    (tmp_path / "two" / "LICENSE").write_text("holder five", encoding="utf-8")
    assert run("--check") == 1
    (tmp_path / "two" / "LICENSE").unlink()
    assert run("--check") == 2


def test_cargo_not_answering_is_no_verdict(monkeypatch: pytest.MonkeyPatch) -> None:
    script = _load("notices")
    monkeypatch.setattr(sys, "argv", ["notices.py", "--check"])
    monkeypatch.setattr(script, "TARGETS", ("no-such-target",))
    assert script.main() == 2
