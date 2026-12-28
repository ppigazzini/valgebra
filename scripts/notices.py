"""Write the notices of the crates compiled into the wheel, and check them.

The extension module holds the code of every crate it links, and the MIT license
asks that its copyright and permission notice go with each copy. `THIRD-PARTY-NOTICES`
carries them, and `license-files` in `pyproject.toml` puts it into the wheel beside
valgebra's own license texts.

    python scripts/notices.py --check     # compare, and say what moved
    python scripts/notices.py --update    # rewrite the file

The crates are the ones Cargo resolves for the targets a wheel is built for, from the
lock, less the workspace's own and the ones that run in the compiler and leave no code
behind: a procedural macro and what only it reads. Each text is the one the crate's
own package ships. A crate offered under MIT or another license is taken under MIT,
whose text names its holders, and a text for a part of the crate alone, as the
Unicode tables of `regex-syntax` have, is kept beside it.

**It refuses rather than guessing.** A linked crate whose package ships no license
text is a notice nobody can write from here, and Cargo not answering is a question
not asked. Both exit 2.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from _lib import EXIT_CANNOT_RUN, EXIT_FAIL, EXIT_OK, ROOT, arguments

NOTICES = ROOT / "THIRD-PARTY-NOTICES"

#: One target of each system and architecture `release.yml` builds a wheel for.
TARGETS = (
    "x86_64-unknown-linux-gnu",
    "aarch64-unknown-linux-gnu",
    "x86_64-unknown-linux-musl",
    "aarch64-unknown-linux-musl",
    "x86_64-apple-darwin",
    "aarch64-apple-darwin",
    "x86_64-pc-windows-msvc",
    "aarch64-pc-windows-msvc",
)

HEADER = """\
Notices of the crates compiled into valgebra
============================================

valgebra is offered under the MIT license or the Apache License 2.0, whose texts are
LICENSE-MIT and LICENSE-APACHE. Its extension module also holds the code of the
crates below, each under the license printed with it.

It holds the parts of Rust's standard library it uses as well, copyright The Rust
Project Developers (https://thanks.rust-lang.org), offered under the MIT license or
the Apache License 2.0. A Rust toolchain ships the notices of what that library itself
holds, in share/doc/rust/COPYRIGHT-library.html.

`python scripts/notices.py --update` writes this file from Cargo.lock.
"""


class UnansweredError(RuntimeError):
    """A question Cargo or a crate's package did not answer."""


def _cargo(*args: str) -> str:
    """Give what `cargo` prints for the locked workspace."""
    try:
        done = subprocess.run(
            ["cargo", *args, "--locked"],
            cwd=ROOT,
            capture_output=True,
            check=False,
            text=True,
            encoding="utf-8",
        )
    except OSError as error:
        message = f"cargo did not run: {error}"
        raise UnansweredError(message) from error
    if done.returncode:
        message = f"cargo {args[0]} failed: {done.stderr.strip()}"
        raise UnansweredError(message)
    return done.stdout


def linked() -> set[tuple[str, str]]:
    """Name each crate linked into a wheel, as its name and version."""
    tree = ["tree", "--package", "valgebra-py", "--edges", "normal,no-proc-macro"]
    found = set()
    for target in TARGETS:
        listed = _cargo(*tree, "--target", target, "--prefix", "none", "--format={p}")
        for line in listed.splitlines():
            name, version = line.split()[:2]
            found.add((name, version.removeprefix("v")))
    return found


def _texts(crate: Path) -> list[str]:
    """Give the license texts a crate's package ships that its notice needs.

    `lexical`'s `LICENSE.md` is no text of its own: it says which terms the parts
    behind its `write-floats`, `compact` and `radix` features carry, and the parser
    linked here is built with none of them.
    """
    files = sorted(
        path
        for path in crate.rglob("*")
        if path.is_file() and path.name.upper().startswith("LICENSE")
    )
    named = [path for path in files if path.suffix.lower() != ".md"]
    mit = [path for path in named if path.name.upper() == "LICENSE-MIT"]
    whole = mit or [path for path in named if path.parent == crate]
    parts = [path for path in named if path.name.upper() == "LICENSE-UNICODE"]
    texts = [
        "\n".join(line.rstrip() for line in text.strip().splitlines())
        for text in (path.read_text(encoding="utf-8") for path in (*whole, *parts))
    ]
    return list(dict.fromkeys(texts))


def notices() -> str:
    """Write the file: each linked crate, and the texts its package ships."""
    crates = linked()
    metadata = json.loads(_cargo("metadata", "--format-version", "1"))
    # A text several crates ship word for word is printed once, under all of them.
    under: dict[str, list[str]] = {}
    for package in sorted(metadata["packages"], key=lambda one: one["name"]):
        name, version = package["name"], package["version"]
        if package["source"] is None or (name, version) not in crates:
            continue
        texts = _texts(Path(package["manifest_path"]).parent)
        if not texts:
            message = f"{name} {version} ships no license text"
            raise UnansweredError(message)
        title = f"{name} {version} ({package['license']}), {package['repository']}"
        under.setdefault("\n\n".join(texts), []).append(title)
    blocks = ("\n".join(titles) + "\n\n" + text for text, titles in under.items())
    rule = "\n" + "-" * 80 + "\n\n"
    return HEADER + "".join(rule + block + "\n" for block in blocks)


def main() -> int:
    """Compare the file with the lock, or rewrite it."""
    parser = arguments(__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="compare, writing nothing")
    mode.add_argument("--update", action="store_true", help="rewrite the file")
    options = parser.parse_args()
    try:
        written = notices()
    except UnansweredError as error:
        print(f"notices: {error}", file=sys.stderr)
        return EXIT_CANNOT_RUN
    if options.update:
        NOTICES.write_text(written, encoding="utf-8", newline="\n")
        return EXIT_OK
    held = NOTICES.read_text(encoding="utf-8") if NOTICES.exists() else ""
    if held == written:
        print("notices: every linked crate's notice is in the file")
        return EXIT_OK
    moved = set(held.splitlines()) ^ set(written.splitlines())
    print("notices: the file is not the lock's. Run `scripts/notices.py --update`.")
    for line in sorted(line for line in moved if line)[:20]:
        print(f"  {line}")
    return EXIT_FAIL


if __name__ == "__main__":
    sys.exit(main())
