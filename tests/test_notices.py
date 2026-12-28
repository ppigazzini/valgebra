"""The wheel carries the notice of every crate compiled into it.

The MIT license asks that its copyright and permission notice go with each copy, and
a crate linked into the extension module is copied with every wheel. A dependency
the lock gains, or a holder its new version names, changes no line of this tree but
the lock, so nothing else here would say a notice is missing.

Held to the lock by `scripts/notices.py --check`, which writes the file again from
the crates Cargo links for the targets a wheel is built for, and to the wheel by
`license-files`, the list the build copies into `dist-info/licenses/`.

LEDGER: every crate linked into a wheel has its notice in the wheel
"""

from __future__ import annotations

import subprocess
import sys

import pytest

from _toml import load
from _tree import ROOT

# The repository checks are not the product suite: this file reads the lock and
# the crates' packages, none of which a wheel ships.
pytestmark = pytest.mark.repository


def test_every_linked_crate_has_its_notice() -> None:
    """The file is what the lock's crates ship, and it names their holders."""
    checked = subprocess.run(
        [sys.executable, "scripts/notices.py", "--check"],
        cwd=ROOT,
        capture_output=True,
        check=False,
        text=True,
        encoding="locale",
    )
    assert checked.returncode == 0, checked.stdout + checked.stderr
    held = (ROOT / "THIRD-PARTY-NOTICES").read_text(encoding="utf-8")
    # `jiter` is offered under MIT alone, so its notice is owed in any reading.
    assert "\njiter " in held
    assert "Copyright (c) 2022 to present Samuel Colvin" in held


def test_the_wheel_is_given_the_notices() -> None:
    project = load(ROOT / "pyproject.toml")["project"]
    assert "THIRD-PARTY-NOTICES" in project["license-files"]
