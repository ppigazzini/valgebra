"""Run the merge gate's own commands, in the clone the merge gate gets.

`AGENTS.md` lists a build-health gate: a handful of commands a developer runs in
a full clone with a warm virtual environment. CI is every job of `ci.yml`, each
leg of a matrix a job of its own, in *shallow* clones with pinned tool versions
on three operating systems. A local clone
carries tags and a checkout does not, so a check that reads `git describe`
answers one way in each -- and a difference of that shape stays invisible until
a push finds it.

So this runs the lane's steps rather than a list that resembles them. The
commands come out of ``.github/workflows/ci.yml``; the working tree is a fresh
shallow clone of `HEAD` with no tags, which is what `actions/checkout` produces;
and every step of every merge-gate job is either executed here or named in
`NEEDS_A_RUNNER` with the reason it cannot be. `tests/test_local_gate.py` holds
that list to the workflow in both directions, so a step added to CI is a step
this either runs or refuses by name.

An excused step may still carry a `STANDINS` row: the part of it a developer's
machine can run, with what the substitute gives up written beside it. A
stand-in for a step some lane runs outright is that command twice, which
`tests/test_local_gate.py` refuses.

What it is not is a CI replacement: the steps that need a PGO wheel, valgrind, a
mutation sweep or a second operating system are named and skipped. Those are the
lanes a push is for.

Usage:
    python scripts/gate.py                  # the runnable steps, in a shallow clone
    python scripts/gate.py --list           # what would run, and what would not
    python scripts/gate.py --job docs       # one job's steps
    python scripts/gate.py --here           # this working tree, no clone

Three outcomes, three exit codes: **0** every step passed, **1** a step failed,
**2** the gate could not run -- an unreadable workflow, a clone that failed. A
gate that could not run has proven nothing.
"""

from __future__ import annotations

import os
import re
import shlex
import shutil
import subprocess
import sys
import sysconfig
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING

import yaml
from _lib import EXIT_CANNOT_RUN, EXIT_FAIL, EXIT_OK, ROOT, arguments, git_output

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

#: A step to run: its job, its name, its command, and the environment a runner
#: hands it -- the workflow's `env`, the job's, and its own.
Step = tuple[str, str, str, dict[str, str]]


WORKFLOW = ROOT / ".github" / "workflows" / "ci.yml"

#: Steps a developer's machine cannot reproduce, and why. Each key is a step's
#: `name:` in the workflow; a step with no name is matched by its command's
#: first line. The reason is the point: a skip nobody can read is a hole.
NEEDS_A_RUNNER = {
    "Install valgrind": "installs a system package with sudo",
    "Build and install the optimized wheel": "a PGO build, minutes per run",
    "Name the merge base": "reads the event payload the runner provides",
    "Instruction-count regression gate": "cachegrind, and a second build of the base",
    "Decision-path instruction-count regression gate": "cachegrind, as above",
    "Binding-path instruction-count regression gate": "cachegrind, as above",
    "Profiled-wheel instruction-count regression gate": (
        "cachegrind over two PGO builds, minutes per run"
    ),
    "Smoke-run the benchmarks": "needs the optimized wheel above",
    "Record the last release's answers and times": (
        "installs the published wheel into an environment of its own"
    ),
    "Hold answers, time and memory to the last release": (
        "needs the optimized wheel above and the release's recording"
    ),
    "Competitive comparison gate": "needs the optimized wheel above",
    "Record the competitive ratios": (
        "needs the optimized wheel above, and records a ratio that belongs to "
        "the lane it is measured in"
    ),
    "List the Rust files the diff touches": "reads the event payload",
    "Sweep the core files the change touches": "a mutation sweep, tens of minutes",
    "Sweep the listed binding files the change touches": (
        "a mutation sweep, tens of minutes"
    ),
    "Measure binding coverage via the Python suite and Rust unit tests": (
        "instrumented rebuild of the whole workspace"
    ),
    "Install the differential oracles": (
        "resolves the bench group; the suite below needs it"
    ),
    "Coverage floors, per crate and per file": "an instrumented rebuild under nextest",
    "Cross-check membership against pydantic-core and jsonschema": (
        "needs the bench group installed above"
    ),
    # Not here: the lane's own sync and build. Every step after them runs under
    # `uv run --no-sync`, so a clone that skipped them has no environment of its
    # own, and a step reaching for a tool finds the caller's instead -- a pytest
    # that imports the caller's package and reports on the caller's tree, green,
    # from inside the clone. They run in the clone and write the clone's `.venv`,
    # which is the one environment a gate may write: lent the caller's, `uv`
    # would uninstall what the developer built.
    "Build the fuzz targets": "needs the pinned nightly toolchain and cargo-fuzz",
    "Test the fuzz harness": "needs the pinned nightly toolchain",
    "Install the lockfile checker": "installs an extension into the caller's gh",
    "Verify the workflow lockfile": (
        "needs that extension and a token for the GitHub API; after a change to "
        "a `uses:`, `gh actions-lock` writes the entry and `--verify` reads it"
    ),
}

#: A step only a runner can run, and the part of it a developer can.
#:
#: An excuse is honest and is still a hole: a runner's step that also carries
#: tests no other step runs leaves those tests in no local step at all. The
#: step is the runner's; the tests are not. Each row is a `NEEDS_A_RUNNER`
#: step, the command that reaches the same failures here, and what the
#: substitute gives up -- because a stand-in nobody can tell from the step is
#: the next excuse.
#:
#: Held to `NEEDS_A_RUNNER` in both directions by `tests/test_local_gate.py`: a
#: stand-in for a step that is not excused is a step the gate should just run.
#: Empty while every excused step's tests have a step of their own, which this
#: gate runs as itself rather than as a substitute; a row here would be that
#: command a second time.
STANDINS: dict[str, tuple[str, str]] = {}

#: A step that reaches the network, and the offline form this gate runs instead.
#:
#: The gate's three exit codes say what happened, and the middle one -- "could
#: not run" -- exists because a gate that could not run has proven nothing. A
#: step that fetches an advisory database proves nothing about this tree when
#: the fetch fails, and mapping that to the same red as a failing test is the
#: one confusion the exit codes are split to prevent.
#:
#: Each row is the workflow's step name, the fetch that has to succeed first,
#: and the command to run once it has. The fetch is retried, and a fetch that
#: will not land ends the gate at `EXIT_CANNOT_RUN` rather than failing the
#: step. The runner keeps the online form: catching a newly published advisory
#: is exactly its job, and a runner that cannot reach the database should go
#: red.
#:
#: Held to the plan by `tests/test_local_gate.py`: a row for a step the gate
#: does not run is a row that stands for nothing.
NETWORK = {
    "Audit the workspace dependency tree": (
        "cargo deny fetch all",
        "cargo deny --locked --offline check",
    ),
    "Audit the fuzz workspace dependency tree": (
        "cargo deny --manifest-path fuzz/Cargo.toml fetch all",
        "cargo deny --locked --manifest-path fuzz/Cargo.toml --offline check",
    ),
}

#: How many times a fetch is tried before the gate gives up on it.
FETCH_TRIES = 3

#: How a job says it runs on a schedule and not on a push, read from the job's
#: own condition. The merge gate waits on the nightly jobs so that one reaching
#: its timeout takes the scheduled run red -- a job nothing waits on is
#: canceled in silence -- and a push skips them. This gate stands in for what a
#: push runs, so it stands in for none of those.
SCHEDULED_ONLY = re.compile(r"github\.event_name == 'schedule'")

#: Merge-gate jobs whose every step is a runner's, left out of the plan whole.
#: Each is a job `ci.yml` has and is named in `UNREACHED` with the reason, which
#: `tests/test_local_gate.py` holds: a name no job carries leaves out nothing
#: and still reads as a lane accounted for.
RUNNER_ONLY_JOBS = {"wheel"}


def workflow() -> dict:
    try:
        return yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as err:
        print(f"gate: cannot read {WORKFLOW}: {err}")
        raise SystemExit(EXIT_CANNOT_RUN) from err


def required_jobs(spec: dict) -> list[str]:
    """Read the jobs the `ci` aggregator waits for: the merge gate itself."""
    jobs = spec.get("jobs", {})
    needs = jobs.get("ci", {}).get("needs", [])
    if not needs:
        print("gate: the ci job lists no needs; there is no merge gate to run")
        raise SystemExit(EXIT_CANNOT_RUN)
    return [
        name
        for name in needs
        if name in jobs
        and name not in RUNNER_ONLY_JOBS
        and not SCHEDULED_ONLY.search(str(jobs[name].get("if", "")))
    ]


def steps(spec: dict, job: str) -> Iterator[tuple[str, str, dict[str, str]]]:
    """Yield the `(name, command, env)` of every `run:` step of `job`, in order.

    The step's own environment comes with it, and dropping it is not a detail.
    A step that denies warnings does so through `RUSTDOCFLAGS`, so a gate that
    ran the command without it ran a command that *cannot fail*: `cargo doc`
    reports a broken intra-doc link as a warning and exits zero. That is a step
    modeled here and green here while red on the runner, which is the one
    outcome this script exists to prevent.

    A value only a runner can answer is dropped, as the job's own environment
    already drops one. Those are the tokens and event fields a step reads when
    it has them -- the workflow audit takes a `GH_TOKEN` for its online checks
    and runs without one -- rather than the flags that decide whether a command
    can fail at all, which are written in the workflow as literals.
    """
    uv_python: dict[str, str] = {}
    matrix = (spec["jobs"][job].get("strategy") or {}).get("matrix") or {}
    for step in spec["jobs"][job].get("steps", []):
        command = step.get("run")
        if command is None:
            # A `uses:` step: an action, not a command, though the uv setup
            # action leaves the job an interpreter.
            uv_python = setup_uv_python(step, matrix) or uv_python
            continue
        env = {
            key: str(value)
            for key, value in (step.get("env") or {}).items()
            if "${{" not in str(value)
        }
        yield (
            step.get("name", command.strip().splitlines()[0]),
            command,
            {**uv_python, **env},
        )


def caller_release() -> str:
    """Name the release this gate runs on as uv names one: `3.14`, or `3.14t`."""
    gil = "t" if sysconfig.get_config_var("Py_GIL_DISABLED") else ""
    return f"{sys.version_info[0]}.{sys.version_info[1]}{gil}"


def setup_uv_python(step: dict, matrix: dict | None = None) -> dict[str, str]:
    """Read the `UV_PYTHON` a uv setup step leaves every step after it.

    The setup action exports the `python-version` it is given as `UV_PYTHON`,
    so each later `uv` command in the job builds on that interpreter, and a
    clone that left it out would build on uv's default, which moves with uv.
    A CPython release is the caller's here, as `PYO3_PYTHON` is: the jobs share
    one clone, its venv and the extension each build leaves in `python/`, so a
    second release would rebuild the venv under the next job and leave a
    second extension beside the first. Another implementation keeps a venv and
    a build directory of its own, and takes the interpreter its setup names; a
    matrix of them is read at its first leg, since a developer runs one.
    """
    uses = str(step.get("uses", ""))
    if not uses.endswith("/.github/actions/setup-uv") and not uses.startswith(
        "astral-sh/setup-uv"
    ):
        return {}
    version = str((step.get("with") or {}).get("python-version", "")).strip()
    if not version:
        return {}
    if "${{" in version:
        version = str(((matrix or {}).get("python-version") or [""])[0])
    if not version or version[0].isdigit():
        return {"UV_PYTHON": caller_release()}
    return {"UV_PYTHON": version}


def runnable(name: str) -> bool:
    return name not in NEEDS_A_RUNNER


def shallow_clone(into: Path, source: Path = ROOT) -> Path:
    """Clone `source`'s `HEAD` with one commit and no tags, as a checkout does.

    The difference this exists for. A local clone carries every tag and the
    whole history, so a check that reads either passes here and fails there.
    """
    tree = into / "tree"
    clone(
        [
            "git",
            "clone",
            "--depth",
            "1",
            "--no-tags",
            "--quiet",
            f"file://{source}",
            str(tree),
        ],
        "the shallow clone",
    )
    subprocess.run(["git", "-C", str(tree), "checkout", "--quiet", "HEAD"], check=False)
    return tree


def clone(command: list[str], what: str) -> None:
    """Run a `git clone`, or end the gate as one that could not run.

    A clone that does not land is no step's failure: nothing the change does
    was read, so the verdict is the rig's, which is exit code 2 and a sentence
    saying why rather than a traceback and 1.
    """
    result = subprocess.run(
        command, check=False, capture_output=True, text=True, encoding="locale"
    )
    if result.returncode != 0:
        print(f"gate: {what} did not land, so the gate could not run:")
        print(result.stderr.rstrip())
        raise SystemExit(EXIT_CANNOT_RUN)


#: The one job in the python matrix that checks out the whole history, and the
#: steps of it a shallow clone cannot run.
#:
#: `ci.yml` gives `fetch-depth: 0` to exactly one matrix entry -- ubuntu on the
#: floor interpreter -- so every other entry runs against a checkout with no
#: tags and that one against a checkout with all of them. The clone below models
#: the others. The tests that read the history *skip* where there is no tag to
#: measure from, which is the right behavior and also means the clone cannot
#: see them fail: a commit message naming the internal working area passes in it
#: and fails on the full-history entry.
#:
#: So these run in the caller's own tree, which has the tags a full checkout has.
#: They read git and touch nothing, which is what makes that safe.
DEEP_HISTORY_STEPS = (
    (
        "python (fetch-depth: 0)",
        "Checks that read the history, in a clone that has one and no identity",
        (
            f"{shlex.quote(sys.executable)} -m pytest -q -p no:cacheprovider "
            "tests/test_commit_messages.py tests/test_changelog_ledger.py "
            "tests/test_cited_commits.py"
        ),
    ),
)


#: The ledgers that read the maintainer's working notes, which the distribution
#: does not carry.
#:
#: Two directions of the theory ledger stand down where the notes are absent --
#: whether every result the argument tags is restated on the tracked page, and
#: whether every numbered citation names a work on the shelf -- and the notes
#: are absent on every runner. So those two checks run where they can run, which
#: is here, and a green matrix says nothing about them either way.
#:
#: Run in the caller's tree rather than in a clone: the notes are untracked, so
#: a checkout of `HEAD` does not have them and the checks would stand down there
#: exactly as they do on a runner.
NOTES_STEPS = (
    (
        "local only (the working notes)",
        "The ledgers that read the notes the distribution does not carry",
        (
            f"{shlex.quote(sys.executable)} -m pytest -q -p no:cacheprovider "
            "tests/test_theory_ledger.py tests/test_citation_ledger.py"
        ),
    ),
)


#: The instruction gate, which the bench lane owns and this gate excused.
#:
#: **The hole this fills.** Every instruction count lives in the `bench` lane,
#: and that lane is excused by name for wanting cachegrind and a base built
#: beside the head, so without this step a change to the decision procedure
#: that reads sound and costs seventy-one times the instructions on the
#: relation matrix passes this script with every step green. The lane is
#: right to be excused: it also wants a profiled wheel, a second interpreter
#: and a system package installed with `sudo`. The *comparison* wants none of
#: those: two builds of one workload, in the clone that keeps the history.
#:
#: One mode: `--decision-matrix`, the relation matrix whose shapes reach the
#: set representation. `--decision-sets`, `--decision-lengths`, `--decision-steps`,
#: `--decision-keys`, `--decision-unions`, `--decision-splits`,
#: `--decision-emptiness` and `--decision-below` reach it too, and are read in
#: the lane alone. A
#: binding-path regression is held by the `--binding-*` modes, which want
#: the extension built into an interpreter and are left to the lane.
PERF_STEPS = (
    (
        "local only (the instruction gate)",
        "Decision-path instruction count, against the base the lane would use",
        "--decision-matrix",
    ),
)


def perf_base(tree: Path = ROOT) -> str | None:
    """Give the revision the instruction gate measures against, by the lane's rule.

    `ci.yml` reads the event's base, falls back to the default branch, and --
    where that resolves to `HEAD` itself, which is what a push to the default
    branch produces -- takes its parent instead, because measuring a commit
    against itself passes whatever it did. There is no event here, so the
    remote-tracking branch stands in for the event and the rest is that rule.

    **The base is the merge base, not the branch tip.** What the event names
    for a pull request is `base.sha`, the commit the two histories share, and
    a tip is that only where the branch is ahead of it. On a branch *behind*
    the default one the tip is not in this history at all, so a comparison
    against it is a comparison of two unrelated trees -- and it reads as a
    regression or an improvement according to what else landed meanwhile.
    Taking the merge base gives the tip where the branch is ahead, the fork
    point where it has diverged, and `HEAD` itself where it is behind, which
    the rule below then turns into the parent.

    `None` where no base exists: a repository of one commit has nothing to
    compare against, and saying so is not a failure.

    The tree is a parameter so the rule can be asked of a repository shaped
    like the failure above, which the one it runs in is not.
    """
    head = git_output("rev-parse", "HEAD", cwd=tree)
    base = next(
        (
            resolved
            for ref in ("origin/HEAD", "origin/main")
            if (resolved := git_output("merge-base", ref, "HEAD", cwd=tree)) is not None
        ),
        None,
    )
    if base is None or base == head:
        base = git_output("rev-parse", "HEAD~1", cwd=tree)
    return base


def perf_plan() -> tuple[list[tuple[str, str, str]], list[str]]:
    """Give the instruction-gate steps to run, and the ones excused with a reason."""

    def excused(reason: str) -> tuple[list[tuple[str, str, str]], list[str]]:
        return [], [f"{job}: {name} -- {reason}" for job, name, _ in PERF_STEPS]

    if shutil.which("valgrind") is None:
        return excused("valgrind is not on PATH")
    base = perf_base()
    if base is None:
        return excused("no commit to measure against")
    command = f"{shlex.quote(sys.executable)} scripts/perf_gate.py"
    runs = [
        (job, f"{name} ({base[:12]})", f"{command} {mode} --against {base}")
        for job, name, mode in PERF_STEPS
    ]
    return runs, []


def perf_failures(tree: Path) -> list[str]:
    """Run the instruction gate in `tree`, and give back what failed.

    The gate measures the checkout it runs in as the change, so `tree` is the
    clone that keeps the history: it holds `HEAD` as committed, as every other
    step reads it, and the base beside it. The caller's tree would add whatever
    is not committed. The base is named in the caller's tree, where `origin`
    is the remote the lane's rule reads; it is an ancestor of `HEAD`, so the
    clone has it.
    """
    runs, _ = perf_plan()
    return [
        f"{job}: {name}"
        for job, name, command in runs
        if not run_step(f"{job}: {name}", command, tree, runner_environment())
    ]


def floor_interpreter() -> str:
    """Read the oldest interpreter the python matrix runs: `ci.yml`'s `FLOOR`.

    The floor is `ci.yml`'s to name, and it is read here rather than written
    down: a second copy of the number stops moving when the floor moves, and it
    stops in the direction that keeps passing -- the gate would go on building
    an interpreter nothing supports and reporting the suite green on it.
    `tests/test_local_gate.py` refuses the literal anywhere in this file.
    """
    floor = str((workflow().get("env") or {}).get("FLOOR", ""))
    if not floor:
        message = "the workflow names no FLOOR"
        raise RuntimeError(message)
    return floor


def floor_environment() -> dict[str, str]:
    """Compose the environment the floor steps run in: a second one, throughout.

    Every name here points somewhere the caller's own interpreter does not.
    That is the whole content of this function: a `uv` command handed the
    caller's `.venv` *writes* it, uninstalling what the developer built. A
    second release needs a second environment by definition, so the way to get
    that failure back is to leave one of these names off.

    The build directory is separate for the same reason one step down: the two
    interpreters link different libraries, so one `target/` shared between them
    rebuilds `pyo3` and everything under it on every alternation.
    """
    floor = floor_interpreter()
    venv = ROOT / "target" / f"gate-floor-{floor}"
    interpreter = venv / ("Scripts" if os.name == "nt" else "bin") / "python"
    return {
        **runner_environment(),
        "CI": "1",
        "UV_PROJECT_ENVIRONMENT": str(venv),
        "VIRTUAL_ENV": str(venv),
        # The extension is compiled against the floor's headers, not the
        # caller's. Left to `interpreter_env`, this would be the caller's
        # interpreter and the build would link the wrong ABI.
        "PYO3_PYTHON": str(interpreter),
        "CARGO_TARGET_DIR": str(ROOT / "target" / f"gate-cargo-{floor}"),
        # What the floor's leg hands its own pytest step, so the suite draws the
        # same number of cases here as it does there.
        "HYPOTHESIS_PROFILE": "matrix",
    }


def floor_steps() -> tuple[tuple[str, str, str], ...]:
    """Build the floor interpreter beside the caller's, and run the suite on it.

    The matrix runs a leg per release; a developer runs one. Every difference
    between two of them is one this gate cannot see, and the floor is the end
    of the range where those land: the suite is written on the newest release
    the tree supports and read on the oldest, so a member that release does not
    have fails at *collection* and takes every job on that interpreter with it.
    Three did, in one push, from a green local run.

    The **product** suite, and the repository checks marked `interpreter`,
    which is what a CI leg other than the floor reads. The rest of the audit
    reads the tree, the workflow and the scripts; none of that answers
    differently by release, and running it twice would double the slowest half
    of the gate to re-derive the same verdict.

    Repeatable. The environment is cached under a path carrying the release, so
    a second run reuses it rather than refusing to touch it -- which is what
    `uv venv` does by default, and what made every run after the first red.
    """
    floor = floor_interpreter()
    venv = floor_environment()["UV_PROJECT_ENVIRONMENT"]
    return (
        (
            f"python {floor}",
            "The floor interpreter, and the extension built into it",
            (
                # `--allow-existing` because the environment is *cached*: the
                # path carries the release, so a floor that moves gets a
                # directory of its own, and one that has not moved is the one
                # built last time. Without it every run after the first failed
                # here, with an exit code and a hint that read as a broken
                # toolchain rather than as a directory already in place.
                f"uv venv --allow-existing --python {shlex.quote(floor)} "
                f"{shlex.quote(venv)} "
                "&& uv sync --locked --no-install-project "
                "&& uv run --no-sync maturin develop --uv"
            ),
        ),
        (
            f"python {floor}",
            "The product suite, on the floor interpreter",
            (
                "uv run --no-sync pytest -q -p no:cacheprovider "
                "-m 'not repository or interpreter'"
            ),
        ),
    )


def deep_clone(into: Path) -> Path:
    """Clone `HEAD` with its whole history and its tags, and with no committer.

    The other half of what `shallow_clone` models. One matrix leg takes
    `fetch-depth: 0` and the checks that read the history run there; the clone
    below is that leg, and what it adds beyond the history is an **absence**:
    a checkout configures no `user.name`, and a clone inherits none.

    That absence is the whole point. A ledger that *writes* a commit -- the
    planted orphan of `tests/test_cited_commits.py` -- refuses without a
    committer, and this repository has one in its own `.git/config`, so the
    check passed here and failed on the runner. Running it in the caller's tree
    could not have caught that at any price: the identity is in the tree. The
    global and system files are dropped with it, since a runner has neither.
    """
    tree = into / "deep"
    clone(
        ["git", "clone", "--quiet", "--no-hardlinks", f"file://{ROOT}", str(tree)],
        "the clone with the history",
    )
    return tree


#: What a checkout does not have and a developer's machine does.
#:
#: `actions/checkout` writes no `user.*`, so `git commit-tree` refuses on a
#: runner and answers here. Pointing both config files at an empty one is how
#: git is told there is no identity to find; the clone brings no local one.
NO_IDENTITY: dict[str, str] = {
    "GIT_CONFIG_GLOBAL": os.devnull,
    "GIT_CONFIG_SYSTEM": os.devnull,
}

#: `${{ env.NAME }}`, the one expression a step's command may carry that this
#: can resolve: the workflow's own `env:` block is in the file being read.
ENV_EXPRESSION = re.compile(r"\$\{\{\s*env\.(\w+)\s*\}\}")

#: Any expression at all. What is left after the `env.` ones are filled in is
#: the runner's to answer, and the gate must see that it is left rather than
#: hand the braces to bash.
ANY_EXPRESSION = re.compile(r"\$\{\{")


def resolved(command: str, environment: dict[str, str]) -> str | None:
    """Fill in `${{ env.X }}`, or answer `None` where anything is left.

    Every other expression -- `github.*`, `steps.*`, `matrix.*` -- is the
    runner's to answer, so a step carrying one is reported unresolved rather
    than guessed at. Checking only the `env.` ones would let `${{ github.sha }}`
    through untouched and hand the braces to bash, which is neither running the
    step nor refusing it.
    """
    missing = [
        name for name in ENV_EXPRESSION.findall(command) if name not in environment
    ]
    if missing:
        return None
    filled = ENV_EXPRESSION.sub(lambda m: environment[m.group(1)], command)
    return None if ANY_EXPRESSION.search(filled) else filled


def interpreter_env() -> dict[str, str]:
    """Where a developer's Python lives, which a runner does not have to say.

    The binding's tests link libpython, and a runner's system interpreter is on
    the default loader path while a virtual environment's is not. Passing it is
    not a deviation from the lane: it is what makes the same command mean the
    same thing here.
    """
    try:
        found = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import sys, sysconfig;"
                    "print(sys.executable);"
                    "print(sysconfig.get_config_var('LIBDIR') or '')"
                ),
            ],
            capture_output=True,
            text=True,
            encoding="locale",
            check=True,
        ).stdout.split()
    except (subprocess.CalledProcessError, OSError):
        return {}
    executable, libdir = [*found, "", ""][:2]
    return {
        "PYO3_PYTHON": executable,
        "LD_LIBRARY_PATH": f"{libdir}:{os.environ.get('LD_LIBRARY_PATH', '')}",
    }


def build_plan(spec: dict, jobs: list[str]) -> tuple[list[Step], list[str]]:
    """Collect the steps to run, and the ones only a runner can fill in.

    A runner hands every step the workflow's `env`, then its job's, then its
    own, each over the one before; so does this, keeping the literal values.
    Read only to fill in `${{ env.X }}`, the workflow's values would leave a
    step that reads one as `$X` unbound here and set on a runner.
    """
    workflow_env = {key: str(value) for key, value in (spec.get("env") or {}).items()}
    inherited = {
        key: value for key, value in workflow_env.items() if "${{" not in value
    }
    plan: list[Step] = []
    unresolved: list[str] = []
    for job in jobs:
        job_env = {
            key: str(value)
            for key, value in (spec["jobs"][job].get("env") or {}).items()
            if "${{" not in str(value)
        }
        for name, command, step_env in steps(spec, job):
            if not runnable(name):
                continue
            filled = resolved(command, workflow_env)
            if filled is None:
                unresolved.append(f"{job}: {name}")
                continue
            if name in NETWORK:
                filled = NETWORK[name][1]
            plan.append((job, name, filled, {**inherited, **job_env, **step_env}))
    plan += [
        (job, f"{name} (the part that runs here)", command, {})
        for job in jobs
        for name, _, _ in steps(spec, job)
        if name in STANDINS
        for command, _ in [STANDINS[name]]
    ]
    return plan, unresolved


def fetched(plan: list[Step], cwd: Path) -> bool:
    """Run each planned network step's fetch, so the step itself can be offline.

    A fetch that will not land is not a verdict about this tree, so the caller
    turns a `False` here into `EXIT_CANNOT_RUN`. Retried, because the failure
    this guards against is a moment of the network rather than a state of it.
    """
    wanted = {name for _, name, _, _ in plan if name in NETWORK}
    for name in sorted(wanted):
        fetch = NETWORK[name][0]
        for attempt in range(1, FETCH_TRIES + 1):
            print(f"\n=== fetch for {name} (try {attempt} of {FETCH_TRIES})")
            result = subprocess.run(
                ["bash", "-euo", "pipefail", "-c", fetch],
                cwd=cwd,
                check=False,
                env={**runner_environment(), "CI": "1"},
            )
            if result.returncode == 0:
                break
        else:
            print(f"gate: cannot fetch what {name!r} reads: {fetch}")
            return False
    return True


#: Variables whose only purpose is to override a tool's "am I a terminal?"
#: check. A runner sets none of them.
FORCED_COLOR = ("FORCE_COLOR", "CLICOLOR_FORCE")

#: The variable `uv run` sets for the process it starts, naming the caller's
#: environment. In the clone it points `uv pip` at the caller's venv while
#: `uv run` ignores it and uses the clone's own, so a wheel a step installs
#: lands where the next step cannot import it. A runner sets it nowhere.
CALLERS_VENV = ("VIRTUAL_ENV",)


def runner_environment() -> dict[str, str]:
    """Read the caller's environment, less what only a terminal would put in it.

    A step runs on the runner with no TTY and nothing forcing color, so a tool
    there writes plain text -- including into any file it generates. A
    developer's terminal sets `FORCE_COLOR`, some harnesses set it for every
    child process, and a tool that honors it writes escape codes into that
    file too: `uv export` redirected to a file writes them into it, and a tool
    reading that file refuses it, so the gate reports a failed step -- a
    verdict about the caller's terminal rather than about the tree, which is
    the one thing this gate must never give.

    Dropped rather than overridden with `NO_COLOR`, because the runner carries
    neither: what a step should see is the absence.

    `VIRTUAL_ENV` is dropped for the same reason from the other side: the gate
    is launched by `uv run`, which sets it to the caller's venv, and a step in
    the clone that runs `uv pip install` then installs into the caller's venv
    while the step after it, run by `uv run`, reads the clone's. The wheel the
    profile comparison times goes to the wrong environment that way, and the
    caller's venv keeps a wheel of a clone of `HEAD` it never asked for. Without
    the variable, `uv pip` finds the clone's `.venv` from the working
    directory, which is what a runner's step does.

    The same `uv run` put that venv's `bin` at the head of `PATH`, and it goes
    too. A lane runs its tools under `uv run --no-sync`, which finds a tool the
    clone's environment lacks on `PATH` -- the caller's pytest, importing the
    caller's package, reporting on the caller's tree from inside the clone.
    Without the entry such a step fails on a missing command instead.
    """
    dropped = FORCED_COLOR + CALLERS_VENV
    environment = {
        key: value for key, value in os.environ.items() if key not in dropped
    }
    callers = os.environ.get("VIRTUAL_ENV")
    if callers:
        tools = str(Path(callers) / ("Scripts" if os.name == "nt" else "bin"))
        entries = environment.get("PATH", "").split(os.pathsep)
        environment["PATH"] = os.pathsep.join(e for e in entries if e != tools)
    return environment


def step_environment(environment: dict[str, str], outputs: Path) -> dict[str, str]:
    """Compose the environment a planned step runs in.

    A runner's environment, the interpreter the binding's tests link, and the
    step's own variables, in that order -- so a workflow's `env:` wins over a
    default and the runner's terminal wins over nothing.

    Named rather than built inside the run, because what a step is handed is
    half of what "the gate runs the lane's steps" means: a `cargo test` that
    cannot find libpython fails on a missing shared object, which reads as a
    broken tree rather than as a caller's loader path.
    """
    return {
        **runner_environment(),
        **interpreter_env(),
        **environment,
        "CI": "1",
        # One build directory across the jobs and across runs. The clone is what
        # this reproduces; a cold Rust build is not, and paying for one per job
        # would make the gate something nobody runs.
        "CARGO_TARGET_DIR": str(ROOT / "target" / "gate"),
        # A step that records an output writes to a file the runner names.
        # Nothing here reads it back -- the steps that would are the ones this
        # gate cannot run -- but the write must land somewhere rather than
        # failing.
        "GITHUB_OUTPUT": str(outputs / "github_output"),
        "GITHUB_STEP_SUMMARY": str(outputs / "step_summary"),
    }


def whole_environment(environment: dict[str, str], outputs: Path) -> dict[str, str]:
    """Take the environment as given, and only name the files a step may write.

    `step_environment` composes a *step's* `env:` over the runner's and then
    wins on four names of its own -- which is right for a step read out of the
    workflow and wrong for the floor, whose whole point is that two of those
    four names point somewhere else.
    """
    return {
        **environment,
        "GITHUB_OUTPUT": str(outputs / "github_output"),
        "GITHUB_STEP_SUMMARY": str(outputs / "step_summary"),
    }


def run_step(
    name: str,
    command: str,
    cwd: Path,
    environment: dict[str, str],
    compose: Callable[[dict[str, str], Path], dict[str, str]] = step_environment,
) -> bool:
    print(f"\n=== {name}")
    with tempfile.TemporaryDirectory() as outputs:
        result = subprocess.run(
            ["bash", "-euo", "pipefail", "-c", command],
            cwd=cwd,
            check=False,
            env=compose(environment, Path(outputs)),
        )
    if result.returncode != 0:
        print(f"FAILED: {name} (exit {result.returncode})")
        return False
    return True


def list_plan(
    spec: dict,
    jobs: list[str],
    plan: list[Step],
    unresolved: list[str],
    *,
    floor: bool,
) -> None:
    """Print every step a run would take, in the order the run takes them."""
    show_plan(spec, jobs, plan, unresolved)
    for job, name, _ in NOTES_STEPS:
        print(f"run   {job}: {name}")
    runs, excused = perf_plan()
    for job, name, _ in runs:
        print(f"run   {job}: {name}")
    for row in excused:
        print(f"skip  {row}")
    for job, name, _ in floor_steps() if floor else ():
        print(f"run   {job}: {name}")


def notes_failures() -> list[str]:
    """Run the ledgers that read the notes, and give back what failed.

    A function of its own so the one caller stays a list of lanes: the step
    runs in the caller's tree rather than in a clone, which is the whole of
    what makes it different from the lanes around it.
    """
    return [
        f"{job}: {name}"
        for job, name, command in NOTES_STEPS
        if not run_step(f"{job}: {name}", command, ROOT, runner_environment())
    ]


def show_plan(
    spec: dict, jobs: list[str], plan: list[Step], unresolved: list[str]
) -> None:
    """Print what would run and what would not, with the reason for each skip."""
    for job, name, _, _ in plan:
        print(f"run   {job}: {name}")
    for step in unresolved:
        print(f"skip  {step} -- carries an expression only a runner answers")
    for job in jobs:
        for name, _, _ in steps(spec, job):
            if not runnable(name):
                print(f"skip  {job}: {name} -- {NEEDS_A_RUNNER[name]}")
                if name in STANDINS:
                    print(f"      stands in: {STANDINS[name][0]} ({STANDINS[name][1]})")


def main() -> int:
    parser = arguments(__doc__)
    parser.add_argument("--list", action="store_true", help="show the plan and stop")
    parser.add_argument("--job", help="run one job's steps")
    parser.add_argument(
        "--here",
        action="store_true",
        help="use this working tree instead of a fresh shallow clone",
    )
    args = parser.parse_args()

    spec = workflow()
    jobs = [args.job] if args.job else required_jobs(spec)
    unknown = [job for job in jobs if job not in spec.get("jobs", {})]
    if unknown:
        print(f"gate: no such job: {', '.join(unknown)}")
        return EXIT_CANNOT_RUN

    plan, unresolved = build_plan(spec, jobs)
    # A second interpreter is `uv`'s to fetch, and one job asked for by name is
    # not the matrix. Decided here so `--list` says the same thing the run does.
    floor_runs = not args.job and shutil.which("uv") is not None
    if args.list:
        list_plan(spec, jobs, plan, unresolved, floor=floor_runs)
        return EXIT_OK

    holder = None
    try:
        if args.here:
            tree = ROOT
            print("gate: running in this working tree (--here)")
        else:
            # Made inside the `try`, so a clone that does not land still leaves
            # no directory behind.
            holder = Path(tempfile.mkdtemp(prefix="valgebra-gate-"))
            tree = shallow_clone(holder)
            print(f"gate: shallow clone of HEAD, no tags, at {tree}")
        if not fetched(plan, tree):
            print()
            print("gate: a step's fetch did not land, so the gate could not run.")
            return EXIT_CANNOT_RUN
        failures = [
            f"{job}: {name}"
            for job, name, command, environment in plan
            if not run_step(f"{job}: {name}", command, tree, environment)
        ]
        # And the steps the shallow clone is the wrong shape for, in a clone
        # that is the right one. `holder` is the temporary directory both
        # clones live in, and it is `None` exactly when `--here` gave the
        # caller's tree instead -- so asking for it is the same condition as
        # asking for `--here`, and it is the one that also says where to clone.
        deep = ROOT
        if holder is not None:
            deep = deep_clone(holder)
            failures += [
                f"{job}: {name}"
                for job, name, command in DEEP_HISTORY_STEPS
                if not run_step(f"{job}: {name}", command, deep, NO_IDENTITY)
            ]
        # The ledgers no runner can run, in the tree that has what they read.
        failures += notes_failures()
        # And the instruction gate, which the bench lane owns and which wants
        # only a comparison of two builds -- not the wheel, the interpreter or
        # the system package the rest of that lane does -- in the clone that
        # keeps the history, or in the caller's tree under `--here`.
        failures += perf_failures(deep)
        # And the release the suite is read on rather than written on. This runs
        # in the same tree as the plan: what makes it a second lane is the
        # environment, not the checkout.
        if floor_runs:
            failures += [
                f"{job}: {name}"
                for job, name, command in floor_steps()
                if not run_step(
                    f"{job}: {name}",
                    command,
                    tree,
                    floor_environment(),
                    whole_environment,
                )
            ]
    finally:
        if holder is not None:
            shutil.rmtree(holder, ignore_errors=True)

    print()
    if failures:
        print(f"gate: {len(failures)} step(s) failed: {', '.join(failures)}")
        return EXIT_FAIL
    deep_steps = 0 if args.here else len(DEEP_HISTORY_STEPS)
    floor_count = len(floor_steps()) if floor_runs else 0
    # Every lane the run took, including the two that are neither the plan nor
    # the clone: a step that runs and is not counted is a step a green line
    # does not cover.
    total = (
        len(plan) + deep_steps + floor_count + len(NOTES_STEPS) + len(perf_plan()[0])
    )
    print(
        f"gate: {total} step(s) passed in a clone shaped like the runner's, in a "
        "clone that keeps the history and has no committer, on the floor "
        "interpreter, against the base the instruction gate measures from, and "
        "over the notes no runner carries."
    )
    report_what_was_not_run(here=args.here, floor=floor_runs)
    return EXIT_OK


#: What no arrangement of this gate reaches, **by the job name it is**, so a
#: green run is read for what it is.
#:
#: `NEEDS_A_RUNNER` is per step and held to the workflow, and these are whole
#: jobs, so nothing carried them: three sentences of prose that a job added
#: tomorrow would not appear in, under a closing line that would still read
#: complete. Keyed by job instead, and `tests/test_local_gate.py` holds every
#: merge-gate job to being planned, excused step by step, or named here.
UNREACHED = {
    "python": (
        "the floor is built and the product suite runs on it; what is left "
        "unread is every release between the floor and the caller's, the "
        "newest release, and the free-threaded builds"
    ),
    "pypy": "the first leg runs; each later PyPy series is left unread",
    "bench": "cachegrind and a base built beside the head",
    "bench-free-threaded": "the optimized wheel, and a second interpreter",
    "wheel": "the release build matrix",
    "binding-coverage": "an instrumented rebuild of the whole workspace",
    "mutants-diff-core": "a mutation sweep, tens of minutes",
    "mutants-diff-walk": (
        "a mutation sweep, and its verdict is the embedded interpreter's -- "
        "run it in a venv of the 3.13 `ci.yml` names, its `bin` first on PATH, "
        "as docs/dev/tooling-ci.md's recipe does, or a mutant reads "
        "differently here than on the lane"
    ),
}


def report_what_was_not_run(*, here: bool, floor: bool) -> None:
    """Say what a green gate did not check, because a green gate is read as more.

    The audit's standing rule is that a slice names the lanes this gate cannot
    run and what was done about each, and a list the reader has to remember is
    one a lane goes red on. Printed on success only: a failure is already
    telling the reader to look somewhere.
    """
    print(
        f"gate: {len(NEEDS_A_RUNNER)} step(s) excused by name, and "
        f"{len(UNREACHED)} job(s) this gate does not reach at all:"
    )
    for job, why in UNREACHED.items():
        print(f"  - {job}: {why}")
    if here:
        print("  - python (fetch-depth: 0): --here skips the history checks")
    if not floor:
        print(
            f"  - python {floor_interpreter()}: `uv` is not on PATH, or one job "
            f"was asked for by name, so the floor interpreter was not built"
        )


if __name__ == "__main__":
    sys.exit(main())
