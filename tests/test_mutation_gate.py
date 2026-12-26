"""The mutation ratchet must fail on a new survivor and pass on a known one.

A gate that cannot be shown to fail is not evidence. These drive
``scripts/mutation_gate.py`` against synthetic ``mutants.out`` fixtures so the
ratchet's pass/fail behavior is itself tested, without running a real sweep.
"""

from __future__ import annotations

import json
import subprocess
import sys
from typing import TYPE_CHECKING

import pytest

from _tree import lay_script

if TYPE_CHECKING:
    from pathlib import Path

# The repository checks are not the product suite: this file reads the tree,
# the configuration and the gate scripts, none of which ship in a wheel.
pytestmark = pytest.mark.repository


def _run(  # noqa: PLR0913 - a fixture per file the gate reads, named at each call
    work: Path,
    missed: list[str],
    baseline: list[str],
    *,
    extra: list[str] | None = None,
    accepted: dict[str, str] | None = None,
    timed_out: list[str] | None = None,
    caught: list[str] | None = None,
) -> subprocess.CompletedProcess[str]:
    out = work / "mutants.out"
    out.mkdir(parents=True, exist_ok=True)
    (out / "caught.txt").write_text(
        "".join(line + "\n" for line in caught or ["some/file.rs:1:1: caught mutant"]),
        encoding="utf-8",
    )
    (out / "missed.txt").write_text(
        "".join(line + "\n" for line in missed), encoding="utf-8"
    )
    if timed_out is not None:
        (out / "timeout.txt").write_text(
            "".join(line + "\n" for line in timed_out), encoding="utf-8"
        )
    lay_script("mutation_gate", work)
    # Every accepted survivor carries its argument unless a row says otherwise:
    # the gate refuses one with none, which is not what most rows are about.
    if accepted is None:
        accepted = dict.fromkeys(baseline, "equivalent: it cannot change an answer")
    recorded: dict[str, object] = {"survivors": baseline, "_accepted": accepted}
    (work / "scripts" / "mutation_baseline.json").write_text(
        json.dumps(recorded) + "\n", encoding="utf-8"
    )
    return subprocess.run(  # noqa: S603  # fixed argv, no shell, test-only
        [sys.executable, str(work / "scripts" / "mutation_gate.py"), *(extra or [])],
        cwd=work,
        capture_output=True,
        text=True,
        encoding="locale",
        check=False,
    )


def test_an_accepted_note_naming_no_survivor_fails(tmp_path: Path) -> None:
    """An excuse must not outlive the thing it excuses.

    The accepted set carries a hand-written argument per survivor, and unless
    something reads those arguments, a note whose mutant a test starts killing,
    or one spelled the way no survivor line spells it, sits in the file and the
    gate passes.
    """
    survivor = "crates/x/src/a.rs: replace + with - in f"
    result = _run(
        tmp_path,
        missed=["crates/x/src/a.rs:10:5: replace + with - in f"],
        baseline=[survivor],
        accepted={"a.rs: replace + with - in f": "spelled as no survivor is"},
    )
    assert result.returncode == 1
    assert "ACCEPTED WITHOUT A SURVIVOR" in result.stdout


def test_an_accepted_note_matching_a_survivor_passes(tmp_path: Path) -> None:
    survivor = "crates/x/src/a.rs: replace + with - in f"
    result = _run(
        tmp_path,
        missed=["crates/x/src/a.rs:10:5: replace + with - in f"],
        baseline=[survivor],
        accepted={survivor: "equivalent: it cannot change an answer"},
    )
    assert result.returncode == 0
    assert "no new survivors" in result.stdout


def test_an_accepted_survivor_without_a_note_fails(tmp_path: Path) -> None:
    """A survivor in the set is accepted on an argument, and one with none is not.

    `--update` writes the set a sweep measured, so a new survivor arrives in
    it with no note, and the set would pass carrying it on nothing.
    """
    survivor = "crates/x/src/a.rs: replace + with - in f"
    result = _run(
        tmp_path,
        missed=["crates/x/src/a.rs:10:5: replace + with - in f"],
        baseline=[survivor],
        accepted={},
    )
    assert result.returncode == 1
    assert f"SURVIVOR WITHOUT A NOTE: {survivor}" in result.stdout


def test_a_partial_sweep_cannot_re_record_the_baseline(tmp_path: Path) -> None:
    """A shard's survivors are not the set, so the two modes refuse together.

    Re-recorded from a partial sweep, the baseline would be that shard's
    survivors alone, and every survivor the sweep never reached would leave it
    with its note.
    """
    survivor = "crates/x/src/a.rs: replace + with - in f"
    result = _run(
        tmp_path, missed=[], baseline=[survivor], extra=["--update", "--new-only"]
    )
    assert result.returncode == 2
    recorded = json.loads(
        (tmp_path / "scripts" / "mutation_baseline.json").read_text(encoding="utf-8")
    )
    assert recorded["survivors"] == [survivor], "the baseline is left as it was"


def test_a_new_survivor_fails_the_gate(tmp_path: Path) -> None:
    result = _run(
        tmp_path,
        missed=["crates/x/src/a.rs:10:5: replace + with - in f"],
        baseline=[],
    )
    assert result.returncode == 1
    assert "NEW SURVIVOR" in result.stdout


def test_a_baselined_survivor_passes(tmp_path: Path) -> None:
    result = _run(
        tmp_path,
        missed=["crates/x/src/a.rs:10:5: replace + with - in f"],
        # Same identity, different line: the ratchet keys on file + mutation,
        # not on the drifting line:col.
        baseline=["crates/x/src/a.rs: replace + with - in f"],
    )
    assert result.returncode == 0
    assert "no new survivors" in result.stdout


def test_a_killed_baseline_survivor_fails_until_the_baseline_shrinks(
    tmp_path: Path,
) -> None:
    # An improvement, and still a failure: the baseline is an accepted hole, and
    # an accepted hole the tree no longer has must not stay standing. Left there
    # it silently re-accepts a future survivor with the same identity.
    result = _run(
        tmp_path,
        missed=[],
        baseline=["crates/x/src/a.rs: replace + with - in f"],
    )
    assert result.returncode == 1
    assert "STALE BASELINE ENTRY" in result.stdout


def test_an_empty_output_dir_refuses_to_pass(tmp_path: Path) -> None:
    (tmp_path / "mutants.out").mkdir()
    lay_script("mutation_gate", tmp_path)
    (tmp_path / "scripts" / "mutation_baseline.json").write_text(
        '{"survivors": []}\n', encoding="utf-8"
    )
    result = subprocess.run(  # noqa: S603  # fixed argv, no shell, test-only
        [sys.executable, str(tmp_path / "scripts" / "mutation_gate.py")],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        encoding="locale",
        check=False,
    )
    # A broken detector must not read as a clean tree, and must be
    # distinguishable from one: exit 2 is "could not run", never "failed".
    assert result.returncode == 2
    assert "did not run" in result.stderr


def test_a_baseline_matching_the_sweep_exactly_passes(tmp_path: Path) -> None:
    # The only shape that passes: every survivor accepted, and every accepted
    # entry still a survivor.
    result = _run(
        tmp_path,
        missed=["crates/x/src/a.rs:9:3: replace f -> bool with true"],
        baseline=["crates/x/src/a.rs: replace f -> bool with true"],
    )
    assert result.returncode == 0
    assert "no new survivors" in result.stdout


def test_a_missing_output_directory_is_could_not_run(tmp_path: Path) -> None:
    lay_script("mutation_gate", tmp_path)
    (tmp_path / "scripts" / "mutation_baseline.json").write_text(
        '{"survivors": []}\n', encoding="utf-8"
    )
    result = subprocess.run(  # noqa: S603  # fixed argv, no shell, test-only
        [sys.executable, str(tmp_path / "scripts" / "mutation_gate.py")],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        encoding="locale",
        check=False,
    )
    assert result.returncode == 2
    assert "is absent" in result.stderr


def test_a_missing_baseline_is_could_not_run(tmp_path: Path) -> None:
    # No baseline is not "the baseline holds" and not "a survivor appeared": the
    # ratchet has nothing to compare against and says so with its own code.
    out = tmp_path / "mutants.out"
    out.mkdir()
    (out / "caught.txt").write_text(
        "some/file.rs:1:1: caught mutant\n", encoding="utf-8"
    )
    (out / "missed.txt").write_text("", encoding="utf-8")
    lay_script("mutation_gate", tmp_path)
    result = subprocess.run(  # noqa: S603  # fixed argv, no shell, test-only
        [sys.executable, str(tmp_path / "scripts" / "mutation_gate.py")],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        encoding="locale",
        check=False,
    )
    assert result.returncode == 2
    assert "no core baseline" in result.stderr


def test_a_partial_sweep_opts_out_of_the_expiry_direction(tmp_path: Path) -> None:
    # An `--in-diff` sweep never generates most of the baseline, so every
    # untouched accepted survivor is absent by construction. Without --new-only
    # that reads as a whole baseline gone stale; with it, only a NEW survivor
    # fails.
    baseline = [
        "crates/x/src/a.rs: replace + with - in f",
        "crates/x/src/b.rs: replace + with - in g",
    ]
    partial = _run(tmp_path, missed=[], baseline=baseline, extra=["--new-only"])
    assert partial.returncode == 0
    assert "in this diff" in partial.stdout

    full = _run(tmp_path, missed=[], baseline=baseline)
    assert full.returncode == 1
    assert "STALE BASELINE ENTRY" in full.stdout

    # A new survivor still fails, which is the whole point of the lane.
    fresh = _run(
        tmp_path,
        missed=["crates/x/src/c.rs:1:1: replace + with - in h"],
        baseline=baseline,
        extra=["--new-only"],
    )
    assert fresh.returncode == 1
    assert "NEW SURVIVOR" in fresh.stdout


def test_re_recording_keeps_the_reasons_beside_the_set(tmp_path: Path) -> None:
    # The argument for why a survivor is accepted lives in a note beside the set.
    # A re-record that dropped it would leave the accepted set with no reason
    # behind it, which is the failure the whole "written reason" rule exists to
    # prevent.
    out = tmp_path / "mutants.out"
    out.mkdir()
    (out / "caught.txt").write_text("x.rs:1:1: caught\n", encoding="utf-8")
    (out / "missed.txt").write_text(
        "a.rs:1:1: replace f -> bool with true\n", encoding="utf-8"
    )
    lay_script("mutation_gate", tmp_path)
    baseline = tmp_path / "scripts" / "mutation_baseline.json"
    baseline.write_text(
        json.dumps({"_why": "the argument", "survivors": []}) + "\n",
        encoding="utf-8",
    )
    result = subprocess.run(  # noqa: S603  # fixed argv, no shell, test-only
        [sys.executable, str(tmp_path / "scripts" / "mutation_gate.py"), "--update"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        encoding="locale",
        check=False,
    )
    assert result.returncode == 0
    recorded = json.loads(baseline.read_text(encoding="utf-8"))
    assert recorded["_why"] == "the argument"
    assert recorded["survivors"] == ["a.rs: replace f -> bool with true"]


def _tracked_tree(work: Path, files: list[str]) -> None:
    """Make `work` a checkout whose index lists exactly `files`.

    Staged rather than committed: `git ls-files` reads the index, and staging
    needs no committer -- which is the point, since a runner has none.
    """
    subprocess.run(  # noqa: S603  # fixed argv, no shell, test-only
        ["git", "-C", str(work), "init", "--quiet"],  # noqa: S607
        check=True,
    )
    for name in files:
        path = work / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("// a file the baseline names\n", encoding="utf-8")
    subprocess.run(  # noqa: S603  # fixed argv, no shell, test-only
        ["git", "-C", str(work), "add", *files],  # noqa: S607
        check=True,
    )


def test_an_accepted_survivor_for_a_moved_file_fails(tmp_path: Path) -> None:
    """A baseline keyed by path goes stale when the path moves, and says so here.

    Entries that move with their file say nothing until the sweep reads every
    one of that file's survivors as new -- minutes into a shard, with the
    mutants listed and no hint that what changed is the path. A path is
    cheaper to check than a sweep and is checked before one.
    """
    _tracked_tree(tmp_path, ["crates/x/src/b.rs"])
    result = _run(
        tmp_path,
        missed=[],
        baseline=["crates/x/src/a.rs: replace + with - in f"],
    )
    assert result.returncode == 1
    assert "ACCEPTED FOR A FILE THAT IS NOT HERE" in result.stdout
    assert "crates/x/src/a.rs" in result.stdout


def test_an_accepted_survivor_for_a_tracked_file_passes(tmp_path: Path) -> None:
    """The other direction: the same entry, re-keyed to where the code went."""
    _tracked_tree(tmp_path, ["crates/x/src/b.rs"])
    result = _run(
        tmp_path,
        missed=["crates/x/src/b.rs:10:5: replace + with - in f"],
        baseline=["crates/x/src/b.rs: replace + with - in f"],
    )
    assert result.returncode == 0, result.stdout


def test_a_timeout_is_a_rig_fault_rather_than_a_survivor(tmp_path: Path) -> None:
    """A mutant whose experiment never finished is a claim about the runner.

    `docs/dev/glossary.md` says a rig fault is "a run that produced no
    verdict -- a timeout ... Neither a pass nor a failure, and reported as
    itself", and `tooling-ci.md` says the same of a mutant whose experiment
    cannot finish. The gate folded `timeout.txt` into the survivors, so an
    overloaded runner read as a hole in the tests -- and the two are repaired in
    opposite directions.
    """
    result = _run(tmp_path, [], [], timed_out=["some/file.rs:1:1: a slow mutant"])
    assert result.returncode == 2, result.stdout + result.stderr
    said = result.stdout + result.stderr
    assert "rig fault" in said, said
    assert "1 mutant" in said or "1 mutation" in said, said


def test_a_rig_fault_names_the_new_survivors_beside_it(tmp_path: Path) -> None:
    """A survivor is one whatever an unjudged mutant would answer.

    Named with the fault, both are repaired at once; left unnamed, the survivor
    waits for the sweep that runs after the fault is repaired. One the baseline
    accepts is not new, and the run still could not measure.
    """
    result = _run(
        tmp_path,
        ["some/file.rs:1:1: a new survivor", "some/file.rs:3:3: an accepted one"],
        ["some/file.rs: an accepted one"],
        timed_out=["some/file.rs:2:2: a slow mutant"],
    )
    assert result.returncode == 2, result.stdout + result.stderr
    assert "NEW SURVIVOR: some/file.rs: a new survivor" in result.stdout, result.stdout
    assert "an accepted one" not in result.stdout, result.stdout
    assert "RIG FAULT: some/file.rs:2:2: a slow mutant" in result.stderr, result.stderr


def test_a_timeout_is_not_recorded_as_an_accepted_survivor(tmp_path: Path) -> None:
    """And `--update` must not bake one into the baseline.

    That is the reading that outlives the run: a timeout accepted once is a
    permanent excuse for a mutant nobody ever judged, and the ratchet then fails
    the day the runner is fast enough to judge it.
    """
    result = _run(
        tmp_path,
        ["some/file.rs:1:1: a real survivor"],
        [],
        extra=["--update"],
        timed_out=["some/file.rs:2:2: a slow mutant"],
    )
    assert result.returncode == 2, result.stdout + result.stderr
    recorded = json.loads(
        (tmp_path / "scripts" / "mutation_baseline.json").read_text(encoding="utf-8")
    )
    assert recorded["survivors"] == [], recorded


def test_a_survivor_still_fails_the_ratchet_beside_a_clean_timeout_file(
    tmp_path: Path,
) -> None:
    """An empty `timeout.txt` is not a fault, and the survivor direction holds."""
    result = _run(tmp_path, ["some/file.rs:1:1: a real survivor"], [], timed_out=[])
    assert result.returncode == 1, result.stdout + result.stderr
    assert "NEW SURVIVOR" in result.stdout, result.stdout


# --- One description, several mutants ----------------------------------------

#: Two mutants one function holds under one description: the `==` of two
#: comparisons, the shape of the JSON walk's field lookup the baseline's
#: description-only entry once accepted with its sibling.
_FIRST = "a.rs:10:5: replace == with != in f"
_SECOND = "a.rs:20:9: replace == with != in f"


def test_a_sibling_of_an_accepted_survivor_is_a_new_survivor(tmp_path: Path) -> None:
    """An entry names one of a function's same-described mutants, not each."""
    r = _run(tmp_path, [_FIRST, _SECOND], ["a.rs: replace == with != in f #1"])
    assert r.returncode == 1, r.stdout
    assert "NEW SURVIVOR: a.rs: replace == with != in f #2" in r.stdout


def test_a_sibling_takes_its_place_among_the_ones_the_tests_caught(
    tmp_path: Path,
) -> None:
    """The place is among every mutant generated, whatever its verdict."""
    r = _run(
        tmp_path,
        [_SECOND],
        ["a.rs: replace == with != in f #2"],
        caught=[_FIRST],
    )
    assert r.returncode == 0, r.stdout


def test_a_shard_places_its_survivors_by_the_whole_listing(tmp_path: Path) -> None:
    """A shard holding one sibling names it by the listing it was cut from.

    Read from the shard's own outcome files the survivor is alone, takes no
    place, and matches no entry -- or the wrong one, where the shard holds a
    different pair of a larger set.
    """
    listing = tmp_path / "listed.txt"
    listing.write_text(f"{_FIRST}\n{_SECOND}\n", encoding="utf-8")
    baseline = ["a.rs: replace == with != in f #2"]
    whole = _run(
        tmp_path, [_SECOND], baseline, extra=["--new-only", "--all", str(listing)]
    )
    assert whole.returncode == 0, whole.stdout
    alone = _run(tmp_path, [_SECOND], baseline, extra=["--new-only"])
    assert alone.returncode == 1, alone.stdout


def test_a_survivor_the_listing_lacks_is_could_not_run(tmp_path: Path) -> None:
    """A listing of another tree would place the survivor among other mutants."""
    listing = tmp_path / "listed.txt"
    listing.write_text(f"{_FIRST}\n", encoding="utf-8")
    r = _run(tmp_path, [_SECOND], [], extra=["--new-only", "--all", str(listing)])
    assert r.returncode == 2, r.stdout + r.stderr
    assert "NOT IN THE LISTING" in r.stderr
