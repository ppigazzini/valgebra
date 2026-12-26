"""The mutation sweep's scope must be a decision, not an accident.

`cargo mutants --list` is authoritative for what the sweep covers, and the scope
is set by an exclusion list in ``.cargo/mutants.toml``. A crate-wide glob makes
every future file inherit the exclusion silently, so the binding's pytest-only
files are excluded **by name** and this holds that list to the tree in both
directions:

* a binding source file that is neither swept nor excluded fails, so a new file
  joins the sweep by default rather than disappearing from it;
* an exclusion naming a file that no longer exists fails, so the list cannot
  accumulate entries with no subject.

The same holds of ``exclude_re``, which excuses individual mutants rather than
files: each entry must match a mutant `cargo mutants --list` really offers. A
regex matching nothing has outlived the code it argued about, and reads as
coverage the sweep does not have.

The list is a hole in the coverage claim, so each entry carries the reason it is
there -- stated once in the config's own comment, which this checks is present.

The scope is not the whole of the configuration. A sweep's *environment* decides
whether its verdict is about the tests or about the rig: proptest shrinks a
failure for as long as it takes, and a mutant's budget is the baseline's test
time -- measured with no failure to shrink -- times a multiplier, so an
unbounded shrink turns a caught mutant into a timeout and a timeout returns no
verdict at all. The lanes bound it. A reader running a sweep by hand from the
tooling page gets whatever that page's recipe sets, so the two are held equal
here: a variable a lane needs and the page omits is a recipe that hands its
reader a rig fault.

LEDGER: every binding file is swept or excluded by name
"""

from __future__ import annotations

import functools
import json
import os
import re
import shutil
import subprocess
from typing import TYPE_CHECKING

import pytest

from _toml import load
from _tree import ROOT, load_script, read_workflow, runs

if TYPE_CHECKING:
    from pathlib import Path
    from types import ModuleType

# The repository checks are not the product suite: this file reads the tree,
# the configuration and the gate scripts, none of which ship in a wheel.
pytestmark = pytest.mark.repository

CONFIG = ROOT / ".cargo" / "mutants.toml"

#: The three sweeps' accepted survivors, one file per sweep. A sweep judges a
#: fragment of the tree and the three fragments are disjoint, so neither
#: baseline can absorb another's survivors.
BASELINES = (
    ROOT / "scripts" / "mutation_baseline.json",
    ROOT / "scripts" / "mutation_baseline_walk.json",
    ROOT / "scripts" / "mutation_baseline_pytest.json",
)
BINDING = ROOT / "crates" / "valgebra-py"

#: The scripts' one reading of which Rust file is test code.
lib = load_script("_lib")


# The binding files inside the sweep: the membership walk, where soundness is
# decided, the context it carries, and the frontend with the three surfaces
# beside it, where an annotation becomes the set it denotes. All are reachable
# from `cargo test` because the
# `interpreter-tests` feature links an embedded Python and each carries its own
# corpus -- the walk drives real values through `member`, the frontend drives
# real annotations through `build_schema` -- and the context's two predicates are
# asserted over every mode by its own tests.
def _swept() -> set[str]:
    """Read the binding files the walk sweep covers, from the list the lanes read.

    A copy of the list written out here would be one nothing holds to the
    lanes': a file brought into the sweep would need the same edit here as
    well, and forgetting it would leave the check below claiming the file
    excluded while the lane sweeps it. Read from the workflow's
    `BINDING_SWEPT`, which both binding sweeps build their arguments from
    (`tests/test_required_jobs.py` holds them to it), the claim is about what
    runs.
    """
    workflow = read_workflow()
    swept = set(str((workflow.get("env") or {}).get("BINDING_SWEPT", "")).split())
    assert swept, "the workflow names no binding files for the sweep"
    return swept


def _excluded_globs() -> list[str]:
    """Read `exclude_globs` from the config."""
    globs = load(CONFIG).get("exclude_globs")
    assert globs is not None, "exclude_globs is absent from the mutants config"
    return globs


def _excluded_regexes() -> list[str]:
    """Read `exclude_re` from the config: the patterns cargo-mutants reads."""
    patterns = load(CONFIG).get("exclude_re")
    assert patterns is not None, "exclude_re is absent from the mutants config"
    return patterns


@functools.cache
def _every_mutant() -> list[str]:
    """List every mutant in the workspace, with the exclusions turned off."""
    cargo = shutil.which("cargo")
    assert cargo is not None, "cargo is on the path wherever cargo-mutants is"
    # Plain names: a workflow forcing color through `CARGO_TERM_COLOR` wraps
    # each part of a name in escape codes, and no baseline key matches those.
    listing = subprocess.run(  # noqa: S603  # fixed argv, no shell, test-only
        [cargo, "mutants", "--list", "--no-config", "--colors=never"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="locale",
        check=False,
    )
    assert listing.returncode == 0, listing.stderr
    return listing.stdout.splitlines()


def _binding_sources() -> set[str]:
    """Read the binding's source files: what a sweep could mutate, tests aside.

    A test module is not a subject. The long ones live in sibling files --
    declared `#[cfg(test)] mod tests;` in the file they test -- and mutating one
    says nothing about the product: it makes the harness wrong, not the code
    untested.

    Cargo's own `tests/` directory is the same argument in the shape Cargo
    gives it: every file there is an integration target, compiled beside the
    library and never into it. The sweep wrapper that runs the Python suite
    lives there, and a mutation of it would be a mutation of the instrument.
    """
    integration = _integration_targets()
    return {
        path
        for path in (
            str(source.relative_to(ROOT)).replace("\\", "/")
            for source in BINDING.rglob("*.rs")
            if not lib.is_test_module(source)
        )
        if path not in integration
    }


def _integration_targets() -> set[str]:
    """Every `.rs` file Cargo compiles as an integration test of the binding.

    Read from the directory Cargo reserves for them rather than from a naming
    convention: `tests/` is where an integration target goes, and that is a fact
    about the build rather than about what a file is called.
    """
    tests = BINDING / "tests"
    if not tests.is_dir():
        return set()
    return {
        str(path.relative_to(ROOT)).replace("\\", "/") for path in tests.rglob("*.rs")
    }


def _matches(glob: str, path: str) -> bool:
    pattern = "^" + re.escape(glob).replace(r"\*\*", ".*").replace(r"\*", "[^/]*") + "$"
    return re.match(pattern, path) is not None


def test_every_binding_file_is_swept_or_excluded_by_name() -> None:
    sources = _binding_sources()
    # The glob is the detector: an empty universe would pass having checked
    # nothing.
    assert len(sources) >= 8, f"the binding source glob found only {sorted(sources)}"

    globs = _excluded_globs()
    unaccounted = sorted(
        path
        for path in sources
        if path not in _swept() and not any(_matches(g, path) for g in globs)
    )
    assert not unaccounted, (
        f"binding files neither swept nor excluded: {unaccounted}. "
        "Add each to exclude_globs with its reason, or bring it into the sweep."
    )


@pytest.mark.skipif(
    shutil.which("cargo-mutants") is None, reason="cargo-mutants is not installed"
)
def test_an_integration_target_is_not_a_subject() -> None:
    """The sweep mutates the code that ships, and `tests/` is not it.

    Asked of `cargo mutants --list` itself rather than of the universe above,
    which leaves `tests/` out by construction and so could not say otherwise:
    a library module that names a file there through `#[path]` puts that file's
    mutants in the listing, under a path through `src/..`. Asserted rather than
    left to the glob, because the exclusion list is the other way to keep a
    harness out of the sweep -- and an exclusion carries a reason a reader must
    maintain, for a file that was never a subject.
    """
    targets = _integration_targets()
    assert targets, "the binding has no integration target; the wrapper has moved"
    offered = {
        os.path.normpath(line.split(":", 1)[0]).replace("\\", "/")
        for line in _every_mutant()
    }
    assert not (targets & offered), (
        f"integration targets the sweep mutates: {sorted(targets & offered)}"
    )
    sources = _binding_sources()
    # The other direction: dropping `tests/` must not have taken the crate's own
    # sources with it, which would leave every claim below passing over nothing.
    assert {path for path in sources if path.startswith("crates/valgebra-py/src/")}, (
        "the universe holds none of the crate's sources"
    )


def test_no_exclusion_names_a_file_that_is_gone() -> None:
    sources = _binding_sources()
    stale = sorted(
        glob for glob in _excluded_globs() if "*" not in glob and glob not in sources
    )
    assert not stale, f"exclusions naming no file: {stale}"


def test_the_walk_is_not_excluded() -> None:
    # The claim the whole slice rests on: the file where membership is decided is
    # inside the sweep. An exclusion that swallowed it would leave the coverage
    # number intact and the mutation number gone.
    globs = _excluded_globs()
    for path in _swept():
        assert not any(_matches(g, path) for g in globs), f"{path} is excluded"
        assert (ROOT / path).exists(), f"{path} does not exist"


def _configured_timeout(config: Path) -> float:
    """Read `timeout_multiplier` from a sweep configuration."""
    match = re.search(
        r"^timeout_multiplier\s*=\s*([0-9.]+)",
        config.read_text(encoding="utf-8"),
        re.MULTILINE,
    )
    assert match is not None, f"{config.name} sets no timeout_multiplier"
    return float(match.group(1))


def _lane_timeouts() -> set[float]:
    """Every `--timeout-multiplier` the workflow's sweeps pass."""
    passed = re.findall(r"--timeout-multiplier (\S+)", "\n".join(runs()))
    found = {float(value) for value in passed}
    assert found, "no lane passes a timeout multiplier"
    return found


def test_the_configured_timeout_is_the_one_the_lanes_run_under() -> None:
    """A local sweep judges a slow mutant the way the lane judges it.

    Every lane passes `--timeout-multiplier` on the command line, which wins
    over the configuration. A configuration holding a different number is one
    that applies to local runs alone: a mutant the lane judges is reported
    timed out here, and a timeout counts as a survivor, so the ratchet fails
    over a machine rather than over the tests. One number, in one place, and
    the lanes spell the same one.
    """
    lanes = _lane_timeouts()
    assert len(lanes) == 1, f"the lanes pass different multipliers: {sorted(lanes)}"
    lane = lanes.pop()
    for config in (CONFIG, ROOT / ".cargo" / "mutants-pytest.toml"):
        assert _configured_timeout(config) == lane, (
            f"{config.name} sets {_configured_timeout(config)} and the lanes run "
            f"at {lane}"
        )


def test_the_scope_carries_its_reason() -> None:
    # An exclusion list with no argument beside it is a list nobody can review.
    text = CONFIG.read_text(encoding="utf-8")
    assert "pytest" in text, "the config must say why the excluded files are excluded"
    assert "interpreter-tests" in text, (
        "the config must say how the walk is reachable from `cargo test`"
    )


def test_the_glob_matcher_distinguishes_the_shapes_it_is_used_with() -> None:
    # `**` crosses directories and `*` does not, which is what makes an
    # `examples/**` exclusion different from a per-file one.
    assert _matches(
        "crates/valgebra-py/examples/**", "crates/valgebra-py/examples/w.rs"
    )
    assert not _matches("crates/valgebra-py/src/*.rs", "crates/valgebra-py/src/a/b.rs")
    assert _matches("crates/valgebra-py/src/lib.rs", "crates/valgebra-py/src/lib.rs")
    assert not _matches(
        "crates/valgebra-py/src/lib.rs", "crates/valgebra-py/src/check/lib.rs"
    )


@pytest.mark.skipif(
    shutil.which("cargo-mutants") is None, reason="cargo-mutants is not installed"
)
def test_no_excused_mutant_has_outlived_its_subject() -> None:
    # `--list` applies the exclusions, so the unfiltered listing is the universe
    # to match against; matching the filtered one would excuse every entry that
    # works and every entry that is dead alike.
    mutants = _every_mutant()
    assert len(mutants) >= 100, f"the mutant listing returned {len(mutants)} lines"

    patterns = _excluded_regexes()
    assert patterns, "the exclusion list parsed empty"
    stale = sorted(
        pattern
        for pattern in patterns
        if not any(re.search(pattern, mutant) for mutant in mutants)
    )
    assert not stale, (
        f"exclusions matching no mutant: {stale}. "
        "Delete each with the argument beside it, or fix the pattern."
    )


def _baseline_names() -> ModuleType:
    """Import the gate that writes a baseline's keys; ``scripts/`` is no package.

    `cargo mutants --list` prints `path:line:col: description` and a baseline
    records `path: description`, with a place among one function's mutants of
    one description where it holds several. The gate's own naming reads the
    listing here, so the two cannot drift apart.
    """
    return load_script("mutation_gate")


@pytest.mark.skipif(
    shutil.which("cargo-mutants") is None, reason="cargo-mutants is not installed"
)
def test_no_accepted_survivor_has_outlived_its_subject() -> None:
    """An accepted survivor names a mutant the sweep still offers.

    The other half of the exclusion check above, over the other table. An
    `exclude_re` entry excuses a mutant from being *run*; an `_accepted` entry
    excuses one from being *counted*, and both are holes in the coverage claim
    that a reader has to take on the argument written beside them. An argument
    for a mutant that no longer exists is one nobody can check, and it hides
    the case this catches: code that moves from one sweep's fragment to
    another's arrives in the new one with no tests and leaves behind an excuse
    that reads as coverage.

    `scripts/mutation_gate.py` already refuses an entry whose *file* is gone.
    A file that stays while the function moves out of it is the gap, and it is
    the one that happened.
    """
    offered = set(_baseline_names().identities(_every_mutant()).values())
    # The listing is the detector: an empty universe would excuse every entry.
    assert len(offered) >= 100, f"the mutant listing returned {len(offered)} names"

    stale = {
        baseline.name: gone
        for baseline in BASELINES
        for gone in [
            sorted(
                key
                for key in json.loads(baseline.read_text(encoding="utf-8"))["_accepted"]
                if key not in offered
            )
        ]
        if gone
    }
    assert not stale, (
        f"accepted survivors naming no mutant the sweep offers: {stale}. "
        "Delete each with the argument beside it, or move it to the baseline "
        "of the sweep that reaches the code now -- and only after that sweep "
        "has reported it, with a reason written for the cause it survives for "
        "there."
    )


# --- The sweep's environment, held between the lane and the recipe -----------

TOOLING = ROOT / "docs" / "dev" / "tooling-ci.md"

#: A fenced block of the tooling page, with the language it is tagged.
_FENCED = re.compile(r"^```(\w*)\n(.*?)^```", re.MULTILINE | re.DOTALL)


def _sweep_jobs() -> dict[str, dict[str, str]]:
    """Give each workflow job that runs a sweep, with the environment it sets."""
    workflow = read_workflow()
    found: dict[str, dict[str, str]] = {}
    for name, job in workflow["jobs"].items():
        steps = job.get("steps") or []
        if not any("cargo mutants" in (step.get("run") or "") for step in steps):
            continue
        found[name] = {key: str(value) for key, value in (job.get("env") or {}).items()}
    return found


def _recipes() -> list[str]:
    """Give the tooling page's by-hand sweep recipes."""
    blocks = [
        body
        for language, body in _FENCED.findall(TOOLING.read_text(encoding="utf-8"))
        if language == "bash" and "cargo mutants" in body
    ]
    assert blocks, "the tooling page carries no sweep recipe"
    return blocks


def test_every_variable_a_sweep_lane_sets_is_one_the_recipe_sets() -> None:
    """A recipe missing the lane's environment hands its reader a rig fault.

    The variable that matters is the shrink bound, and what it buys is the
    difference between a verdict and no verdict: unbounded, a mutant the tests
    *caught* spends the whole budget shrinking a counterexample nobody reads,
    reports as a timeout, and stops the gate as a run that could not measure.
    The lane sets it and says why. A reader following the page by hand gets the
    page's recipe, so the page's recipe carries what the lane carries.

    Held by name rather than by value: a seed is the runner's to choose and a
    local sweep chooses its own, but a sweep run without one at all explores the
    same draw every time and reports a stable score that is about the draw.
    """
    lanes = _sweep_jobs()
    assert len(lanes) >= 2, sorted(lanes)
    recipes = _recipes()
    wanted = {variable for environment in lanes.values() for variable in environment}
    assert wanted, sorted(lanes)
    unset = sorted(
        variable
        for variable in wanted
        if not any(re.search(rf"\b{variable}\b", recipe) for recipe in recipes)
    )
    assert not unset, (
        f"variables the sweep lanes set that no by-hand recipe does: {unset}. "
        "A reader runs the page's recipe, so it carries what the lane carries "
        "-- or the verdict it returns is about the rig."
    )


#: The two core sweeps, each stopped at its first failing test.
CORE_SWEEPS = ("mutants-diff-core", "nightly-mutants")

#: A fenced block in a Rust doc comment, with what its opening line says.
_DOC_FENCE = re.compile(r"^\s*//[/!] ```(.*)$", re.MULTILINE)

#: The fence words rustdoc does not run: each block they open is no doctest.
_NOT_RUN = {"text", "ignore", "bash", "toml", "python", "console", "json"}


@pytest.mark.parametrize("job", CORE_SWEEPS)
def test_a_core_sweep_stops_a_mutant_at_the_first_test_that_catches_it(
    job: str,
) -> None:
    """A caught mutant under `cargo test` pays the whole suite, whatever failed."""
    for run in _core_sweeps(job):
        assert "--test-tool nextest" in run, f"{job} sweeps under `cargo test`"
        assert "--max-fail 1:immediate" in run, f"{job} lets the other tests finish"


def _core_sweeps(job: str) -> list[str]:
    """Give the steps of a lane that sweep the core."""
    sweeps = [
        str(step["run"])
        for step in read_workflow()["jobs"][job]["steps"]
        if "cargo mutants --package valgebra-core" in str(step.get("run", ""))
        and "--shard" in str(step["run"])
    ]
    assert sweeps, f"{job} runs no sweep of the core"
    return sweeps


@pytest.mark.parametrize("job", CORE_SWEEPS)
def test_a_core_sweep_kills_a_test_a_mutant_hangs(job: str) -> None:
    """A hang fails its test, long before the sweep's timeout or the job's.

    The sweep's timeout is a multiple of the whole suite's time and returns no
    verdict, so a mutant that never ends reads as a rig fault under it.
    """
    config = load(ROOT / ".config" / "nextest.toml")
    bound = config["profile"]["sweep"]["slow-timeout"]
    seconds = int(bound["period"].removesuffix("s")) * bound["terminate-after"]
    for run in _core_sweeps(job):
        assert "-- --profile sweep " in run, f"{job} runs under no bound a test"
    minutes = read_workflow()["jobs"][job]["timeout-minutes"]
    assert 0 < seconds * 4 <= minutes * 60, (
        f"a hanging test holds {job} for {seconds} s of its {minutes} minutes"
    )


def test_the_core_holds_no_doctest_a_nextest_sweep_cannot_run() -> None:
    """A doctest runs under no nextest sweep: what only one catches reads as missed."""
    sources = sorted((ROOT / "crates" / "valgebra-core" / "src").rglob("*.rs"))
    assert sources, "the scan read no source"
    run = []
    for path in sources:
        found = _DOC_FENCE.findall(path.read_text(encoding="utf-8"))
        # Fences alternate: an opening line, then the closing one, which is bare.
        run += [
            f"{path.name}: {word!r}"
            for word in found[::2]
            if word.strip() not in _NOT_RUN
        ]
    assert not run, (
        f"doc blocks rustdoc would run: {run}. Mark each `text` or `ignore`, or run "
        "the sweep's doctests beside nextest."
    )
