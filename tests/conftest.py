"""Shared pytest configuration: hypothesis example budgets, and `typing`'s memo.

Four property-test profiles select the example budget by the
``HYPOTHESIS_PROFILE`` environment variable, defaulting to ``dev``:

- ``dev`` (default, local): the fast budget for an edit-test loop.
- ``ci`` (pull requests): a wider budget that still finishes a merge gate, drawn
  derandomized so a red merge gate is the same red on a re-run. One leg of the
  matrix draws it, the newest release on Linux, beside the lanes run once.
- ``matrix`` (every other leg of the matrix): a fifth of ``ci``'s budget, drawn
  derandomized as it is. The one leg asks the 500 once a push, and each other
  leg asks a fifth of that on its own interpreter. Of 58 Rust mutants of the
  walk and the decision procedures drawn at random, the properties catch 20 at
  500 examples and 17 of them within 100, and the suite's examples or the
  core's tests catch the other three.
- ``nightly`` (scheduled): the deep budget that hunts the long tail, drawn at
  random with a database, so each night asks examples the last one did not and
  a failure is kept for the replay.

``ci``, ``matrix`` and ``nightly`` say ``derandomize`` and ``database``
themselves rather than inheriting them; ``dev`` names neither, so on a runner it
inherits both.
Hypothesis reads ``CI`` from the environment and makes its own ``ci``
profile the default a registration inherits from, which is derandomized with no
database: a ``nightly`` that named neither replayed the same examples every
night on a runner and hunted nothing.

The decision and completeness suites read these so the hole-hunting fuzzers run
shallow locally and deep on a schedule without per-test settings. A property
that draws less than the profile gives takes a fraction of the profile's budget
rather than a number, so it deepens with the rest at night;
``tests/test_property_profiles.py`` refuses a number.

No per-example wall-clock deadline is set. A global deadline is a flaky guard on a
loaded shared runner, and too coarse to catch a superlinear regression that still
finishes one example under the ceiling. Algorithmic regressions are caught instead
by the deterministic cachegrind instruction-count gate (``scripts/perf_gate.py``,
core and binding), and the decision procedures are bounded by their own work
budget so they cannot run unbounded; a genuine hang is caught by the job timeout.
"""

import os
import typing
from collections.abc import Iterator

import pytest
from hypothesis import HealthCheck, settings
from hypothesis.database import DirectoryBasedExampleDatabase

settings.register_profile("dev", max_examples=100, deadline=None)
settings.register_profile(
    "ci",
    max_examples=500,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
    derandomize=True,
    database=None,
)
settings.register_profile(
    "matrix",
    max_examples=100,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
    derandomize=True,
    database=None,
)
settings.register_profile(
    "nightly",
    max_examples=5000,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
    derandomize=False,
    database=DirectoryBasedExampleDatabase(".hypothesis/examples"),
)

settings.load_profile(os.environ.get("HYPOTHESIS_PROFILE", "dev"))


@pytest.fixture(autouse=True)
def _a_memo_of_its_own() -> Iterator[None]:
    """Give each test `typing`'s memo of the forms it builds empty.

    `typing` memoizes `Annotated[...]` and `Literal[...]` by equality, and a test
    of a hostile operand writes one equal to the ordinary one another spells:
    `Ge(Loud("a"))` is `Ge("a")` to the memo. Left there, it is handed to
    whichever test that worker runs next.
    """
    for cleanup in getattr(typing, "_cleanups", ()):
        cleanup()
    yield
    for cleanup in getattr(typing, "_cleanups", ()):
        cleanup()
