"""The files excluded from the sweep "because pytest covers them" are swept too.

Seven files of the binding are reached only through the shipped extension.
`cargo mutants` runs `cargo test`, which never loads it, so every mutant of
those files survives while saying nothing about the tests. Excluded by name
with the reason "pytest covers this", a file could lose its Python coverage
entirely and the exclusion would read the same: the reason is a sentence, and
nothing measures it.

A second configuration measures it. `.cargo/mutants-pytest.toml` examines
exactly those files with a test command that builds the extension from the
mutated copy and runs the Python suite against it, so a mutant one of them
carries is caught by that suite or by nothing.

The two configurations partition the binding, and this holds the partition to
the tree in both directions: a file the ordinary sweep excuses for pytest's sake
and the pytest sweep does not examine is a file nothing measures, and a file
both cover is an hour of runner time re-proving what a second already proved.

LEDGER: every file the sweep excuses to pytest is examined under pytest
"""

from __future__ import annotations

import re
import subprocess
import sys
from typing import TYPE_CHECKING, Any

import pytest

from _toml import load
from _tree import ROOT, read_workflow

if TYPE_CHECKING:
    from pathlib import Path

# Reads the tree, the two configurations and the workflow; none ships in a wheel.
pytestmark = pytest.mark.repository

ORDINARY = ROOT / ".cargo" / "mutants.toml"
UNDER_PYTEST = ROOT / ".cargo" / "mutants-pytest.toml"
WRAPPER = ROOT / "crates" / "valgebra-py" / "tests" / "pytest_sweep.rs"
MANIFEST = ROOT / "crates" / "valgebra-py" / "Cargo.toml"

#: The feature the wrapper hides behind, and the variable it measures through.
FEATURE = "pytest-sweep"
VENV = "VALGEBRA_SWEEP_VENV"


def _array(config: Path, name: str) -> list[str]:
    """Read a TOML array of strings from a configuration."""
    entries = load(config).get(name)
    assert entries, f"{name} is absent from {config.name}, or empty"
    return entries


def _excused_to_pytest() -> set[str]:
    """Give the files the ordinary sweep excludes and the pytest sweep does not.

    Derived rather than listed. The pytest configuration excludes what no test
    of any kind can observe -- the examples, the build script, the instruction
    gate's own instrument -- and what remains of the ordinary sweep's exclusion
    list is precisely the set excused on the grounds that the Python suite
    covers it. A hand-written list here would be a third copy to keep true, and
    the one that went stale would be the one claiming the coverage.
    """
    return set(_array(ORDINARY, "exclude_globs")) - set(
        _array(UNDER_PYTEST, "exclude_globs")
    )


def _examined() -> set[str]:
    return set(_array(UNDER_PYTEST, "examine_globs"))


def _swept_ordinarily() -> set[str]:
    """Give the binding files the walk sweep names, from the list its lanes read."""
    workflow = read_workflow()
    swept = set(str((workflow.get("env") or {}).get("BINDING_SWEPT", "")).split())
    assert swept, "the workflow names no binding files for the sweep"
    return swept


def _shell(job: dict[str, Any]) -> str:
    """Give the shell of a job's steps: the flags a sweep is run with."""
    return "\n".join(
        str(step["run"]) for step in job.get("steps") or [] if "run" in step
    )


def _lane(naming: str) -> dict[str, Any]:
    """Give the one job whose steps' shell names this.

    Read from the parse, so a comment above a job that mentions the sweep is
    not the job running it.
    """
    jobs = (read_workflow().get("jobs") or {}).values()
    holding = [job for job in jobs if naming in _shell(job)]
    assert len(holding) == 1, f"{len(holding)} job(s) name {naming!r}; one does"
    return holding[0]


def test_every_file_excused_to_pytest_is_examined_there() -> None:
    """The sentence and the measurement name the same files."""
    excused, examined = _excused_to_pytest(), _examined()
    unmeasured = sorted(excused - examined)
    assert not unmeasured, (
        f"excluded from the sweep because pytest covers them, and not examined "
        f"under pytest: {unmeasured}. Either add each to examine_globs in "
        f"{UNDER_PYTEST.name}, or exclude it there with a reason of its own."
    )


def test_nothing_is_examined_under_pytest_that_a_second_already_proves() -> None:
    """A file swept both ways costs a suite run per mutant to re-prove a kill."""
    doubled = sorted(_examined() & _swept_ordinarily())
    assert not doubled, (
        f"swept by the walk lane and examined under pytest: {doubled}. The "
        "pytest sweep runs the whole Python suite per mutant; a file with a "
        "Rust corpus is judged in a second by the other lane."
    )
    overreaching = sorted(_examined() - _excused_to_pytest())
    assert not overreaching, (
        f"examined under pytest and not excused to it: {overreaching}"
    )


def test_every_examined_file_is_in_the_tree() -> None:
    """An examine glob naming nothing measures nothing while reading as scope."""
    absent = sorted(name for name in _examined() if not (ROOT / name).is_file())
    assert not absent, f"examine_globs names files that are not here: {absent}"


def test_the_exclusion_points_at_what_measures_it() -> None:
    """A reader of the excuse can reach the thing that checks it."""
    text = ORDINARY.read_text(encoding="utf-8")
    assert "mutants-pytest.toml" in text, (
        "the ordinary configuration excuses files to the Python suite without "
        "naming the configuration that sweeps them under it"
    )


def test_the_wrapper_refuses_rather_than_measuring_nothing() -> None:
    """Without the environment the suite needs, the wrapper fails the sweep.

    The failure this whole slice exists to end is a green number about a suite
    that never ran. A wrapper that skipped where the variable is unset would
    report every mutant caught, which is exactly that number.
    """
    source = WRAPPER.read_text(encoding="utf-8")
    assert f'#![cfg(feature = "{FEATURE}")]' in source, (
        "the wrapper must be behind its feature; a rebuild and a suite run per "
        "`cargo test` is a cost no ordinary lane should pay"
    )
    assert VENV in source, "the wrapper must read the environment it runs in"
    guard = re.search(rf"var\(\"{VENV}\"\)(.*?)\}};", source, re.DOTALL)
    assert guard is not None, f"the wrapper does not branch on {VENV}"
    assert "panic!" in guard.group(1), (
        f"a wrapper that does not fail on an unset {VENV} reports every mutant "
        "caught while running no suite"
    )


def test_the_workers_of_a_sweep_do_not_share_one_environment() -> None:
    """Two workers building into one environment take the whole run down.

    `cargo mutants -j N` runs N workers in N copies of the tree. They share
    every path outside those copies, so an environment named by the variable and
    used as named is one both workers rebuild the extension into -- at the same
    moment, which fails with `File exists` and ends the sweep with no verdict a
    third of the way through.

    So the wrapper derives an environment from the checkout it is running in,
    whose directory name a sweep makes unique per worker. Checked by shape
    rather than by running two workers: the sweep itself is the experiment, and
    what this refuses is the variable being handed to the build unchanged.
    """
    source = WRAPPER.read_text(encoding="utf-8")
    assert "fn worker_venv(" in source, (
        "the wrapper names no per-worker environment; a shared one races"
    )
    assert "file_name()" in source, (
        "the per-worker environment is not keyed by the checkout it runs in"
    )
    build = re.search(r"let venv = (\w+)\(", source)
    assert build is not None, "the wrapper binds no environment for the build"
    assert build.group(1) == "worker_venv", (
        f"the build uses {build.group(1)}, not the derived environment"
    )


def test_a_test_that_never_returns_fails_the_suite(tmp_path: Path) -> None:
    """The wrapper's own options end a suite one of its tests hangs, and end it red.

    A mutant can leave a loop that never returns. The sweep's timeout is a
    multiple of the whole suite's time, longer than its lane's job, so the lane
    would cancel the shard with no mutant of it judged. The options are read off
    the wrapper and run with the bound cut to a second, on a match that
    backtracks without end and holds the interpreter's lock as a loop of the
    extension's does.
    """
    source = WRAPPER.read_text(encoding="utf-8")
    assert re.search(r"limited\(\s*&python,", source), (
        "the wrapper runs the suite under no limit on its memory"
    )
    options = re.findall(r'"(faulthandler_\w+=[^"]+)"', source)
    assert options, "the wrapper bounds no test of the suite"
    given = [
        word
        for option in options
        for word in ("-o", option.replace("{TEST_SECONDS}", "1"))
    ]
    (tmp_path / "test_hangs.py").write_text(
        "import re\n\n\ndef test_hangs():\n    re.match('(a+)+b', 'a' * 64)\n",
        encoding="utf-8",
    )
    command = [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", *given]
    run = subprocess.run(  # noqa: S603 - fixed argv, no shell, test-only
        [*command, "test_hangs.py"],
        cwd=tmp_path,
        capture_output=True,
        encoding="locale",
        timeout=60,
        check=False,
    )
    assert run.returncode == 1, run.stdout + run.stderr
    assert "Timeout (" in run.stderr, run.stderr


def test_the_feature_is_declared_and_off_by_default() -> None:
    features = load(MANIFEST).get("features", {})
    assert FEATURE in features, f"{FEATURE} is not declared in {MANIFEST.name}"
    default = features.get("default")
    if default is not None:
        assert FEATURE not in default, (
            f"{FEATURE} is on by default, so every `cargo test` runs the suite twice"
        )


def test_a_lane_runs_the_sweep_off_the_merge_path() -> None:
    """The measurement runs somewhere: a configuration no lane invokes is a file.

    Off the merge path by its own condition, because the cost is a rebuild and a
    suite run per mutant -- a minute each against the seconds an ordinary mutant
    takes.
    """
    lane = _lane("mutants-pytest.toml")
    shell = _shell(lane)
    assert f"--features {FEATURE}" in shell, "the lane does not enable the wrapper"
    assert VENV in shell, f"the lane does not give the sweep a {VENV}"
    assert re.search(r"schedule|workflow_dispatch", str(lane.get("if", ""))), (
        "the sweep costs a suite run per mutant and must not sit on the merge path"
    )


def test_a_lane_ratchets_what_the_sweep_finds() -> None:
    """Survivors reported nowhere are survivors nobody sees."""
    lane = _lane("--baseline pytest")
    assert "scripts/mutation_gate.py --baseline pytest" in _shell(lane), (
        "the ratchet does not run the gate against the pytest baseline"
    )
    assert re.search(r"schedule|workflow_dispatch", str(lane.get("if", ""))), (
        "the ratchet runs where its sweep does"
    )


def test_the_pytest_baseline_is_registered_and_recorded() -> None:
    """The gate knows the sweep by name, and the accepted set is committed."""
    gate = (ROOT / "scripts" / "mutation_gate.py").read_text(encoding="utf-8")
    baselines = re.search(r"^BASELINES = \{(.*?)^\}", gate, re.DOTALL | re.MULTILINE)
    assert baselines is not None, "mutation_gate.py declares no BASELINES"
    assert '"pytest"' in baselines.group(1), (
        "the gate has no pytest baseline, so `--baseline pytest` cannot run"
    )
    recorded = ROOT / "scripts" / "mutation_baseline_pytest.json"
    assert recorded.is_file(), f"{recorded.name} is not committed"
