"""Run a `cargo mutants` sweep on GitHub, and refuse it anywhere else.

A push sweeps the functions it changes and the night sweeps every one, so no
change waits on a sweep here: one mutant is a build and a test run, a sweep holds
every core for hours, and a mutated loop can take the machine's memory. Off
GitHub this exits 2, the gates' "could not run", unless `--local` is given: for
the repair of a red lane, over the mutants it names, and for work on the sweeps.
Each process of a local one may take 8 GiB of address space, and the copies of the
tree it builds in, gigabytes each, are under `target/`: `/tmp` is memory on many
machines.

A bare `cargo mutants` stops too, before it tests a mutant. `.cargo/mutants.toml`
and `.cargo/mutants-pytest.toml` name a build profile no manifest defines, and
this passes the one the tests are built with. `cargo mutants --list` builds
nothing, and runs bare anywhere.

Usage:
    python3 scripts/sweep.py cargo mutants --package valgebra-core ...
    python scripts/sweep.py --local cargo mutants --package valgebra-core --re ...
"""

from __future__ import annotations

import argparse
import os
import sys

from _lib import EXIT_CANNOT_RUN, ROOT, arguments

#: The command a sweep is, as `ci.yml` spells it.
SWEEP = ["cargo", "mutants"]
#: The profile `cargo test` builds with, in place of the one the configurations name.
PROFILE = ["--profile", "test"]
#: The address space one process of a local sweep may take, in bytes.
LOCAL_BYTES = 8 << 30
#: Where a local sweep lays its copies of the tree.
COPIES = ROOT / "target" / "mutants-tmp"


def _hold_memory() -> None:
    """Hold this process, and each one it starts, to `LOCAL_BYTES` of address space."""
    if sys.platform == "linux":
        import resource  # noqa: PLC0415  # Unix alone has it

        resource.setrlimit(resource.RLIMIT_AS, (LOCAL_BYTES, LOCAL_BYTES))


def main(argv: list[str]) -> int:
    """Become the sweep `argv` names, or say why it is not run."""
    parser = arguments(__doc__)
    parser.add_argument(
        "--local", action="store_true", help="run it off GitHub, to repair a red lane"
    )
    parser.add_argument(
        "command", nargs=argparse.REMAINDER, help="the sweep: cargo mutants ..."
    )
    args = parser.parse_args(argv)
    if args.command[:2] != SWEEP:
        parser.error("name the sweep to run: cargo mutants ...")
    if not args.local and not os.environ.get("GITHUB_ACTIONS"):
        print(
            "sweep: it runs on GitHub alone, where ci.yml sweeps each push and the "
            "night; --local runs it here, over the mutants a red lane names",
            file=sys.stderr,
        )
        return EXIT_CANNOT_RUN
    if args.local:
        _hold_memory()
        COPIES.mkdir(parents=True, exist_ok=True)
        os.environ["TMPDIR"] = str(COPIES)
    command = [*SWEEP, *PROFILE, *args.command[2:]]
    try:
        os.execvp(command[0], command)  # noqa: S606  # the sweep's own exit code
    except OSError as error:
        print(f"sweep: {command[0]} does not start: {error}", file=sys.stderr)
        return EXIT_CANNOT_RUN


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
