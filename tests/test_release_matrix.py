"""Every platform the release builds for has a wheel for every release it names.

`pyproject.toml` names the CPython releases the package supports in its
classifiers, and its free-threaded build as stable; the `wheels` matrix of
`release.yml` names, per platform, the interpreters a wheel is built for.
Nothing else compares the two. A release classified and missing from a
platform's list sends every installer there to the source distribution, which
compiles the extension on the user's machine -- the failure a per-version wheel
exists to spare them -- and the lifecycle ledger, which moves the classifiers on
the calendar, does not read the matrix.

Held both ways: every platform row builds every classified release, and its
free-threaded build from the first release that supports one, or the gap is
named with its reason; every gap is one the matrix has; and a row that leaves
its interpreters to the build image says so by name. A macOS row installs the
interpreters of the architecture it builds for, which on a cross-build is not
the runner's: an interpreter running arm64 code, a universal2 build's included,
loads no x86_64 wheel, and the profile run fails on the wheel it trains.

And what ships has a lane. A wheel is a separate artifact a caller installs, and
one no push runs is one nothing exercised until somebody reported it, so each
free-threaded build the classifiers name is a blocking leg of the `python` job,
and each PyPy series a wheel is built for is a leg of the `pypy` job, both ways.
Those wheels carry one ABI, PyPy 8.0's, so a wheel for an interpreter no push runs
cannot return unnoticed, and each leg names its PyPy by patch release, which a
uv release does not move to another PyPy. The push lane that installs the
manylinux wheels builds what the release's row for that image builds, by name,
so a release reaches it when the row does.

LEDGER: every classified release has a wheel or a named gap, and what ships has a lane
"""

from __future__ import annotations

import re

import pytest

from _expressions import forgives, legs
from _toml import load
from _tree import ROOT, WORKFLOWS, read_workflow

# The repository checks are not the product suite: this file reads the
# packaging metadata and the release workflow, neither of which ships.
pytestmark = pytest.mark.repository


#: The first release whose free-threaded build is supported rather than
#: experimental (PEP 779), and the first the installation page names.
FREE_THREADED_FROM = (3, 14)

#: Releases a platform does not build, by platform, each with the reason.
GAPS: dict[tuple[str, str], str] = {}

#: Rows that name no interpreters, leaving them to the build image.
UNNAMED: dict[str, str] = {
    "ubuntu-26.04 x86_64 musllinux_1_2": (
        "`--find-interpreter` builds for every interpreter the musllinux image "
        "carries that `requires-python` admits"
    ),
    "ubuntu-26.04 aarch64 musllinux_1_2": (
        "`--find-interpreter` builds for every interpreter the musllinux image "
        "carries that `requires-python` admits"
    ),
}


def _rows() -> list[dict[str, str]]:
    workflow = read_workflow(WORKFLOWS / "release.yml")
    return workflow["jobs"]["wheels"]["strategy"]["matrix"]["platform"]


def _platform(row: dict[str, str]) -> str:
    """Name a row's platform: the runner, the target, and a musl image's tag."""
    image = str(row.get("manylinux", ""))
    musl = f" {image}" if image.startswith("musllinux") else ""
    return f"{row['runner']} {row['target']}{musl}"


def _named(row: dict[str, str]) -> set[str] | None:
    """Give the releases a row builds, `3.14t` for a free-threaded one, or None.

    A row names them as `python3.N` executables or as the `3.N` versions it
    installs first; one naming neither builds whatever its image carries.
    """
    spelled = f"{row.get('interpreter', '')} {row.get('pythons', '')}"
    found = set(re.findall(r"(?<![\d.])3\.\d+t?\b", spelled))
    return found or None


def _cpython_rows() -> list[dict[str, str]]:
    """Give the build rows for CPython; the smoke ledger holds PyPy's."""
    return [
        row for row in _rows() if not str(row.get("variant", "")).startswith("pypy")
    ]


def _built() -> dict[str, set[str]]:
    """Give each platform the releases its rows build between them."""
    built: dict[str, set[str]] = {}
    for row in _cpython_rows():
        named = _named(row)
        if named is not None:
            built.setdefault(_platform(row), set()).update(named)
    return built


def _classified() -> set[str]:
    """Give the releases the classifiers name, free-threaded builds included."""
    classifiers = load(ROOT / "pyproject.toml")["project"]["classifiers"]
    releases = {
        match.group(1)
        for classifier in classifiers
        if (
            match := re.fullmatch(
                r"Programming Language :: Python :: (3\.\d+)", classifier
            )
        )
    }
    stable = any(
        c.startswith("Programming Language :: Python :: Free Threading :: 3")
        for c in classifiers
    )
    threaded = {
        f"{release}t"
        for release in releases
        if stable and tuple(map(int, release.split("."))) >= FREE_THREADED_FROM
    }
    return releases | threaded


def test_the_matrix_and_the_classifiers_were_read() -> None:
    assert len(_classified()) >= 5, sorted(_classified())
    assert len(_built()) >= 4, sorted(_built())


def test_every_platform_builds_every_release_the_classifiers_name() -> None:
    classified = _classified()
    missing = sorted(
        f"{platform}: {release}"
        for platform, releases in _built().items()
        for release in classified - releases
        if (platform, release) not in GAPS
    )
    assert not missing, (
        f"classified releases a platform ships no wheel for: {missing}. Name the "
        "interpreter in the platform's row, or record the gap with its reason."
    )


def test_no_platform_builds_a_release_the_classifiers_do_not_name() -> None:
    classified = _classified()
    extra = sorted(
        f"{platform}: {release}"
        for platform, releases in _built().items()
        for release in releases - classified
    )
    assert not extra, f"wheels for releases the classifiers do not name: {extra}"


def test_every_gap_is_one_the_matrix_has() -> None:
    built = _built()
    classified = _classified()
    stale = sorted(
        f"{platform}: {release}"
        for platform, release in GAPS
        if platform not in built
        or release in built[platform]
        or release not in classified
    )
    assert not stale, (
        "gaps naming a platform the rows lack, a release they build, or a "
        f"release the classifiers do not name: {stale}"
    )


def test_every_row_names_its_interpreters_or_says_why() -> None:
    unnamed = {_platform(row) for row in _cpython_rows() if _named(row) is None}
    assert unnamed == set(UNNAMED), (
        f"rows leaving their interpreters to the image: {sorted(unnamed)}; "
        f"excused: {sorted(UNNAMED)}"
    )


#: The value the steps read a row's interpreters' architecture from.
_ROW_ARCH = "${{ matrix.platform.arch }}"


def _runner_arch(runner: str) -> str:
    """Give a macOS runner's own architecture: aarch64, but for the Intel labels."""
    return "x86_64" if runner.endswith(("-intel", "-large")) else "aarch64"


def test_every_macos_row_installs_the_interpreters_its_target_loads() -> None:
    """A macOS row's interpreters are its target's: uv's builds on a cross row.

    python.org's macOS builds, which `setup-python` installs, are universal2 and
    run their arm64 half on Apple silicon, where the profile run's venv refuses
    an x86_64 wheel. So a row whose target is not its runner's names the target
    in `arch`, skips `setup-python`, and has the lookup install and find uv's
    build of that architecture alone, which Rosetta 2 runs whatever starts it.
    uv then leaves `PATH`, so maturin makes the profile's venv with
    `python -m venv` and pip, as on the arm64 row.
    """
    macos = [row for row in _rows() if str(row["runner"]).startswith("macos-")]
    assert macos, "no macOS row was read"
    wrong = {
        _platform(row): row.get("arch") or _runner_arch(str(row["runner"]))
        for row in macos
        if (row.get("arch") or _runner_arch(str(row["runner"]))) != row["target"]
    }
    assert not wrong, (
        f"macOS rows installing interpreters their target does not load: {wrong}; "
        "name the target in the row's `arch`"
    )

    steps = read_workflow(WORKFLOWS / "release.yml")["jobs"]["wheels"]["steps"]
    setup = next(
        step
        for step in steps
        if str(step.get("uses", "")).startswith("actions/setup-python@")
    )
    assert "!matrix.platform.arch" in str(setup.get("if", "")), (
        "`setup-python` must leave a cross row alone: its builds are universal2"
    )
    uv = [step for step in steps if step.get("uses") == "$/.github/actions/setup-uv"]
    assert [step.get("if") for step in uv] == [_ROW_ARCH], (
        f"one uv install, on the rows naming `arch`: {uv}"
    )
    naming = next(step for step in steps if step.get("name") == "Name the interpreters")
    assert steps.index(uv[0]) < steps.index(naming), "uv must come before the lookup"
    assert naming["env"].get("ARCH") == _ROW_ARCH, (
        f"the interpreter lookup must read `{_ROW_ARCH}` as `ARCH`"
    )
    run = str(naming["run"])
    assert 'key="cpython-$version-macos-$ARCH"' in run, (
        "a cross row's lookup must ask uv for the build of `ARCH`"
    )
    assert 'uv python install "$key"' in run, "the lookup must install that build"
    assert 'rm -f "$(command -v uv)" "$(command -v uvx)"' in run, (
        "uv must leave `PATH` before maturin makes the profile's venv"
    )


#: The ABI every PyPy wheel carries, and the series and ABI a build row's
#: interpreter spells: `/opt/python/pp311-pypy311_pp80/bin/python`.
PYPY_ABI = "pp80"
_PYPY_WHEEL = re.compile(r"pypy3(\d+)_(pp\d+)")


def _pypy_shipped() -> set[str]:
    """Give the PyPy series a wheel is built for, as uv names one: `pypy-3.11`."""
    return {
        f"pypy-3.{series}"
        for row in _rows()
        for series, _ in _PYPY_WHEEL.findall(str(row.get("interpreter", "")))
    }


def test_every_free_threaded_build_the_classifiers_name_is_a_blocking_leg() -> None:
    job = read_workflow()["jobs"]["python"]
    blocking = {
        leg["matrix.python-version"]
        for leg in legs(job)
        if leg["matrix.python-version"].endswith("t")
        and not forgives(job.get("continue-on-error"), leg)
    }
    classified = {release for release in _classified() if release.endswith("t")}
    assert classified, "no free-threaded build is classified to hold"
    assert blocking == classified, (
        f"the python job blocks on the free-threaded builds {sorted(blocking)}; the "
        f"classifiers name {sorted(classified)}. A release's free-threaded build "
        "is a wheel of its own, supported from 3.14: give each one a leg in ci.yml "
        "that is not forgiven, and no other."
    )


def test_every_pypy_series_a_wheel_is_built_for_has_a_leg() -> None:
    job = read_workflow()["jobs"]["pypy"]
    running = {
        ".".join(leg["matrix.python-version"].split(".")[:2]) for leg in legs(job)
    }
    shipped = _pypy_shipped()
    assert shipped, "no PyPy wheel is built, so this reads nothing"
    assert running == shipped, (
        f"the pypy job runs {sorted(running)}; the release builds wheels for "
        f"{sorted(shipped)}. A series shipped with no leg is one no push runs: add "
        "the leg to ci.yml, or stop building the wheel."
    )


#: A PyPy named down to its patch release: `pypy-3.12.14`.
_PYPY_PATCH = re.compile(r"pypy-3\.\d+\.\d+")


def test_every_pypy_leg_names_its_patch_release() -> None:
    """A `pypy` leg names its PyPy by patch release, never by its series alone.

    uv resolves a series named alone to the newest PyPy of its newest patch, and
    a uv release moves it: 0.13.12 resolves `pypy-3.12` to PyPy 8.0.1, and 0.13.15
    to 8.1.1, whose `pp81` no wheel carries. A PyPy implements a series at the
    newest patch of its day, so an older patch stays on the PyPy that
    implemented it, as 3.12.14 is PyPy 8.0.0 under both.
    """
    job = read_workflow()["jobs"]["pypy"]
    named = [leg["matrix.python-version"] for leg in legs(job)]
    assert named, "the pypy job runs no leg, so this reads nothing"
    for name in named:
        assert _PYPY_PATCH.fullmatch(name), (
            f"the pypy job names `{name}`: name the patch release the wheels' PyPy "
            "implements, `pypy-3.12.14`, so no uv release moves the leg to another "
            "PyPy"
        )


def test_every_pypy_wheel_carries_the_abi_of_the_pypy_a_push_runs() -> None:
    """A row builds PyPy by the path naming its ABI, and only that ABI.

    An installer matches the ABI tag exactly, so a wheel for another PyPy is an
    artifact the `pypy` job, on the PyPy 8.0 its legs name, never runs. A row
    naming a bare `pypy3.11` takes whichever PyPy its image answers to.
    """
    rows = [row for row in _rows() if "pypy" in str(row.get("interpreter", "")).lower()]
    assert rows, "no build row names PyPy"
    for row in rows:
        spelled = str(row["interpreter"])
        abis = {abi for _, abi in _PYPY_WHEEL.findall(spelled)}
        assert abis == {PYPY_ABI}, (
            f"{_platform(row)} builds PyPy for {sorted(abis) or spelled}: PyPy wheels "
            f"carry `{PYPY_ABI}` alone. Name the interpreter by its path under "
            "`/opt/python`, or move the push lane and this ABI together."
        )
        assert len(spelled.split()) == len(_PYPY_WHEEL.findall(spelled)), spelled


def test_the_push_lane_builds_what_the_release_row_for_its_image_builds() -> None:
    """`wheel (linux)` names the interpreters the release's profiled row names.

    It installs every wheel it builds, so a release left out of its list is a
    wheel a push does not load, and `--find-interpreter` would build the PyPy 7.3
    the image carries as well.
    """
    release = next(
        row
        for row in _rows()
        if row["runner"] == "ubuntu-26.04"
        and row["target"] == "x86_64"
        and row.get("pgo")
    )
    build = next(
        step
        for step in read_workflow()["jobs"]["wheel"]["steps"]
        if str(step.get("uses", "")).startswith("PyO3/maturin-action@")
    )
    args = str(build["with"]["args"])
    assert args.endswith(f"--interpreter {release['interpreter']}"), (
        f"the wheel lane builds with `{args}`; the release's row names "
        f"`{release['interpreter']}`"
    )
