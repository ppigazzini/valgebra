"""A mutation sweep runs on GitHub, and nowhere else unless it is asked for.

A sweep holds every core of a machine for hours, and a page asking a reader not to
start one stops nobody. So ``scripts/sweep.py`` refuses, and a bare `cargo mutants`
stops at a build profile no manifest defines. Both are held here, and every sweep
the workflow starts is held to the script: one started bare would stop on the runner.

LEDGER: every sweep of ci.yml is started by scripts/sweep.py
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from typing import TYPE_CHECKING

import pytest

from _toml import load
from _tree import ROOT, SCRIPTS, runs

if TYPE_CHECKING:
    from pathlib import Path

# The repository checks are not the product suite: this file runs a script and reads
# the workflow, none of which ship in a wheel.
pytestmark = [
    pytest.mark.repository,
    pytest.mark.skipif(
        sys.platform == "win32", reason="the stand-in is a shell script"
    ),
]

#: The configurations a sweep reads.
CONFIGS = [ROOT / ".cargo" / f"mutants{part}.toml" for part in ("", "-pytest")]

#: A sweep the workflow starts, with what comes before it on its line.
_STARTED = re.compile(r"^\s*(.*?)cargo mutants (.*)$", re.MULTILINE)


@pytest.fixture
def cargo(tmp_path: Path) -> Path:
    """Lay a stand-in for cargo that says how it was called, and exits 3."""
    path = tmp_path / "cargo"
    path.write_text(
        '#!/bin/sh\necho "$@"\necho "$TMPDIR"\nulimit -v\nexit 3\n',
        encoding="utf-8",
        newline="\n",
    )
    path.chmod(0o755)
    return tmp_path


def _sweep(
    cargo: Path, *argv: str, hosted: bool = False
) -> subprocess.CompletedProcess[str]:
    """Run the script with the stand-in first on the path."""
    environment = {k: v for k, v in os.environ.items() if k != "GITHUB_ACTIONS"}
    environment["PATH"] = f"{cargo}{os.pathsep}{environment['PATH']}"
    if hosted:
        environment["GITHUB_ACTIONS"] = "true"
    return subprocess.run(  # noqa: S603  # fixed argv, no shell, test-only
        [sys.executable, str(SCRIPTS / "sweep.py"), *argv],
        env=environment,
        capture_output=True,
        text=True,
        encoding="locale",
        check=False,
    )


def test_a_sweep_off_github_is_refused(cargo: Path) -> None:
    done = _sweep(cargo, "cargo", "mutants", "--package", "valgebra-core")
    assert (done.returncode, done.stdout) == (2, "")
    assert "it runs on GitHub alone" in done.stderr


@pytest.mark.parametrize("hosted", [True, False], ids=["github", "local"])
def test_a_sweep_runs_on_github_and_where_it_is_asked_for(
    cargo: Path, *, hosted: bool
) -> None:
    """The sweep gets its own arguments, and its exit code is the script's."""
    flags = [] if hosted else ["--local"]
    done = _sweep(
        cargo, *flags, "cargo", "mutants", "-p", "x", "--", "-q", hosted=hosted
    )
    said = done.stdout.splitlines()[0]
    assert (done.returncode, said) == (3, "mutants --profile test -p x -- -q"), (
        done.stderr
    )


@pytest.mark.skipif(sys.platform != "linux", reason="the bound is Linux's")
def test_a_local_sweep_leaves_the_machine_its_memory(cargo: Path) -> None:
    """A mutated loop stops at the bound, and the copies of the tree are on the disk."""
    done = _sweep(cargo, "--local", "cargo", "mutants")
    _, copies, bound = done.stdout.splitlines()
    assert int(bound) == 8 << 20, "KiB of address space, as `ulimit -v` counts it"
    assert copies == str(ROOT / "target" / "mutants-tmp")


@pytest.mark.parametrize("command", [[], ["cargo", "test"], ["cargo"]])
def test_it_starts_a_sweep_and_nothing_else(cargo: Path, command: list[str]) -> None:
    done = _sweep(cargo, "--local", *command)
    assert (done.returncode, done.stdout) == (2, "")
    assert "name the sweep to run" in done.stderr


def test_a_sweep_whose_cargo_is_absent_could_not_run(tmp_path: Path) -> None:
    done = subprocess.run(  # noqa: S603  # fixed argv, no shell, test-only
        [sys.executable, str(SCRIPTS / "sweep.py"), "--local", "cargo", "mutants"],
        env={"PATH": str(tmp_path)},
        capture_output=True,
        text=True,
        encoding="locale",
        check=False,
    )
    assert done.returncode == 2
    assert "cargo does not start" in done.stderr


def test_every_sweep_of_the_workflow_is_started_by_the_script() -> None:
    """A listing builds nothing, so it alone may run bare."""
    started = [
        (before, arguments)
        for run in runs()
        for before, arguments in _STARTED.findall(run.replace("\\\n", " "))
        if "--list" not in arguments
    ]
    assert len(started) >= 5, started
    bare = [each for each in started if each[0] != "python3 scripts/sweep.py "]
    assert not bare, f"sweeps the configurations stop: {bare}"


@pytest.mark.parametrize("config", CONFIGS, ids=lambda path: path.name)
def test_a_bare_sweep_builds_with_a_profile_no_manifest_defines(config: Path) -> None:
    """The refusal is cargo's, whose message names the profile and so the script."""
    profile = load(config)["profile"]
    assert "scripts-sweep-py" in profile
    found = shutil.which("cargo")
    if found is None:
        pytest.skip("cargo is not installed")
    done = subprocess.run(  # noqa: S603  # fixed argv, no shell, test-only
        [found, "test", "--no-run", f"--profile={profile}", "-p", "valgebra-core"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert done.returncode != 0
    assert f"profile `{profile}` is not defined" in done.stderr
