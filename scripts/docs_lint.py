"""The mechanical half of documentation rot.

Reads every tracked Markdown file and fails on the things below, none of which a
reader can be expected to catch by eye. A count of them belongs here about as
well as a budget belongs in a page, so there is not one. Most are per-file
claims:

* **A dead internal link.** Any ``[text](target)`` that is not a URL or a
  ``mailto:`` must resolve relative to the linking file, and its ``#anchor`` to a
  heading of the page it names -- under GitHub's slugs, which render every page,
  and under the site's too where both pages are on the site. A heading whose two
  slugs differ, such as one spelling ``==``, cannot be linked from the site, and
  that is the point: a link that works on one renderer is a link half the
  readers follow into nothing.
* **A link from the site into the developer set.** ``mkdocs.yml`` excludes
  ``docs/dev/``, so a published page linking there resolves in the tree and
  answers 404 on the site, where ``zensical build --strict`` reports it only at
  INFO. A published page links such a page by its GitHub address instead.
* **A link whose text is a page's file name.** ``[decision.md](decision.md)``
  says where the page is, which the target already says, and not what the
  reader finds there: a link's text names the page's topic, or the heading its
  anchor names.
* **A relative path on the page an index serves.** PyPI renders ``README.md`` at
  the project's own URL, where ``docs/guides/json.md`` resolves to nothing, so that
  page names a page of the site or a file of the tree by its URL. Each such URL
  is resolved here as a relative link is, to its page, heading or file.
* **A table row of another width.** A row whose cells are not as many as its
  header's stands in the wrong table, or carries a ``|`` no backslash escapes: the page
  builds, the extra cells are dropped, and a check that finds its rows by their
  shape reads the row wherever it stands.
* **A named path that does not exist.** A ``crates/...``, ``scripts/...``,
  ``tests/...`` or ``.github/...`` path written in prose is a claim about this
  tree. A path holding a placeholder (``*``, ``<``, ``>``, ``...``) is skipped,
  which is what lets ``crates/<name>/`` be written at all. A path ``.gitignore``
  names is skipped too: the repository decided not to carry it, and a doc naming
  one is usually documenting the tool that writes it. **The exemption is asked of
  git, not of the filesystem**, so the answer does not depend on whether the
  reader happens to have run that tool -- a check whose verdict changes with
  local build output is measuring the machine rather than the tree.
* **A reference into the internal surface.** ``__DEV/`` is gitignored, so a
  tracked file naming it leaves a reference that dangles for every reader but its
  author. The path check above cannot see this class: it exempts what
  ``.gitignore`` names, on the grounds that an ignored path is usually the output
  of the tool being documented.
* **A gate's number quoted in prose.** The instruction budgets live in
  ``scripts/perf_budget.json`` and move when the budget is re-recorded. A figure
  copied into a page is stale the next time it moves, and a stale number is worse
  than an absent one -- it tells a reader to hold the wrong invariant. Every
  recorded count is read, not a chosen few: a check that reads some of the keys
  holds the rest to nothing. The changelog is exempt, as it is below.

* **A comparison multiplier that names no interpreter.** A ratio against another
  checker cancels the machine and not the interpreter: one gated shape takes
  0.516 of pydantic's time under CPython 3.12 and 0.155 under 3.14, on one box.
  A page stating "5x" without saying which interpreter states something true for
  one reader and false for the next, so the version is part of the claim and
  lives in the section that makes it. The changelog is exempt, being a dated
  record rather than a description of this tree.
* **A sentence about what this tree was.** A word of ``HISTORY`` on a page, in
  a comment or a Python docstring of the sources ``COMMENTED_SOURCES`` names,
  or in a baseline's comment field fails. The list is narrow and the rule is
  not: a reader applies the rest of it.
* **A package built on valgebra.** A name ``BUILT_ON`` matches on a page, in a
  comment or in a Python docstring fails, the changelog included: a claim rests
  on the sets it is about and the result that settles it, which a reader can
  check, and not on what such a package asked. A test oracle and a library
  valgebra is compared with are neither.
* **A British spelling.** A word of ``BRITISH`` anywhere in a tracked text
  file, or in its path, fails: prose, code, a string, a name. A name is read a
  word at a time, so ``build_unrecognised`` and ``NonNegativeMetres`` each
  fail. GitHub's own status, spelled ``cancelled``, passes where the code names
  it: called, quoted, or in an alternation.

The rest hold a specific list to the tree in **both** directions, because a
hand-written index satisfies the direction it was written for and misses the
other:

* **The developer set's index.** A page in ``docs/dev/`` that no row of its
  ``README.md`` names fails, and a row naming a page that does not exist fails.
  The user pages keep no such table: the site's ``nav`` is their list.
* **The table of products.** A test carrying a ``PRODUCT:`` marker with no row
  in the products table of ``docs/dev/testing.md`` fails, and a row naming a
  test that declares no product fails. The ledger rule below is satisfied by a
  mention anywhere on the page; this one is about the table a reader counts.
* **The table of ledgers.** A test carrying a ``LEDGER:`` marker with no row in
  ``docs/dev/testing.md`` fails, and a row naming a test that does not exist
  fails. The pages state no count of them: a count in prose is a second copy
  of the table, and it drifts by one entry at a time.
* **The table of zones.** A production ``.rs`` file under ``crates/*/src`` that
  no row of the zone table in ``docs/dev/architecture.md`` names fails, and
  a row naming a path the tree does not hold fails. A row naming a directory
  owns every file below it. "Fix the page that owns the zone in the same
  commit" is a rule only where every file has a zone, and a file that has none
  is the one whose change nobody's page records.
* **The llms.txt manifest.** A page in the site's ``nav`` that the ``llmstxt``
  sections of ``mkdocs.yml`` do not name fails, and the reverse; so does a
  manifest line whose summary is not its page's ``description:``.
* **The packages the examples import.** A package an example imports, beyond
  the standard library and valgebra, that no ``pip install`` line of the
  installation page names fails, and so does a package such a line installs
  that no example imports. An example runs as printed only where what it
  imports is installed, and the installation page is where a reader learns
  what that is. A module is read as the distribution its name spells with
  ``-`` for ``_``, which every package the examples import follows.

Three classes stay out of its reach, and they are the common ones: a real
symbol attributed to the wrong file, a list in prose with the wrong count or
order, and a behavior described as absent from a build that has it. **It cannot
tell you a sentence is false.** It buys the mechanical half so review can spend
its attention on the half that needs a reader.

Usage:
    python scripts/docs_lint.py

Three outcomes, three exit codes: 0 clean, 1 a claim is wrong, 2 the check could
not run.
"""

from __future__ import annotations

import ast
import functools
import json
import re
import subprocess
import sys
import textwrap
import unicodedata
from pathlib import PurePosixPath
from typing import TYPE_CHECKING

from _lib import (
    EXIT_CANNOT_RUN,
    EXIT_FAIL,
    EXIT_OK,
    ROOT,
    arguments,
    is_test_module,
)

if TYPE_CHECKING:
    from collections.abc import Collection
    from pathlib import Path

INTERNAL = "__DEV"

# The other half of the internal surface: the notes and plans that live under it.
# A page or a commit naming one of these dangles exactly as a `__DEV/` path does,
# and the path check cannot see it, because the name is written as prose rather
# than as a path -- "REPORT-31 asked for", "what M19 left open". Held by name
# because there is no path to match.
INTERNAL_NAMES = re.compile(
    r"REPORT-[0-9]+|ITERATION-[0-9]+|\b[0-9]-(?:MILESTONES|THEORY|REFERENCES|PROJECT)\b"
    r"|\b00-CONTRACT\b|\bPROMPT\.md\b|\bM[0-9]+(?:\.[0-9]+)?\b"
)

# `[text](target)`, excluding image embeds, which carry the same rule but are
# matched by the same expression.
LINK = re.compile(r"\[[^\]]*\]\(([^)]+)\)")
# A path claim: one of the tree's real roots followed by a path component.
NAMED_PATH = re.compile(
    r"(?<![\w/.-])((?:crates|scripts|tests|benches|fuzz|python|docs|\.github)/[\w./-]+)"
)
PLACEHOLDER = re.compile(r"[*<>]|\.\.\.")
# A tree with fewer pages than this has not been read; the glob is the detector.
MIN_TRACKED_PAGES = 5


def tracked_files(pattern: str = "*") -> list[Path]:
    """Every file git tracks, or every one matching `pattern`.

    Untracked notes are not shipped, so they are not held to these rules. The
    default is every tracked file rather than every page: a reference to a
    gitignored surface dangles wherever it is written, and the rule that forbids
    it is about the reference rather than about prose.
    """
    result = subprocess.run(
        ["git", "ls-files", pattern],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="locale",
        check=False,
    )
    if result.returncode != 0:
        print(f"docs_lint: git ls-files failed: {result.stderr.strip()}")
        raise SystemExit(EXIT_CANNOT_RUN)
    return [ROOT / line for line in result.stdout.split() if line]


def tracked_markdown() -> list[Path]:
    """Every Markdown file git tracks."""
    return tracked_files("*.md")


#: A fence opening or closing a code block, whose lines hold no heading.
FENCE = re.compile(r"^\s*(`{3,}|~{3,})")

#: An ATX heading, and a snippet line pulling another file's text into a page.
HEADING = re.compile(r"^#{1,6}\s+(.*?)\s*#*\s*$")
SNIPPET = re.compile(r'^--8<--\s+"([^"]+)"\s*$')


def _heading_texts(path: Path) -> list[str]:
    """Give a page's headings as rendered text, snippets followed, fences skipped."""
    texts: list[str] = []
    fence = ""
    for line in path.read_text(encoding="utf-8").splitlines():
        opening = FENCE.match(line)
        if fence:
            if (
                opening
                and opening.group(1)[0] == fence[0]
                and len(opening.group(1)) >= len(fence)
            ):
                fence = ""
            continue
        if opening:
            fence = opening.group(1)
        elif heading := HEADING.match(line):
            texts.append(heading.group(1))
        elif (snippet := SNIPPET.match(line)) and (ROOT / snippet.group(1)).is_file():
            texts += _heading_texts(ROOT / snippet.group(1))
    return texts


def _rendered(text: str) -> str:
    """Drop the inline markup a heading's rendered text does not carry."""
    text = re.sub(r"!?\[([^\]]*)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"<[^>]+>", "", text).replace("`", "")
    return re.sub(r"(\*\*|__|\*|_)(.+?)\1", r"\2", text)


def _github_slug(text: str) -> str:
    return re.sub(r"[^\w\- ]", "", _rendered(text).strip().lower()).replace(" ", "-")


def _site_slug(text: str) -> str:
    """Python-Markdown's `toc` slug, which the site renders its anchors with."""
    ascii_text = unicodedata.normalize("NFKD", _rendered(text))
    ascii_text = ascii_text.encode("ascii", "ignore").decode()
    return re.sub(r"[-\s]+", "-", re.sub(r"[^\w\s-]", "", ascii_text).strip().lower())


@functools.cache
def _anchors(path: Path, renderer: str) -> frozenset[str]:
    """Give the anchors a page's headings render to, repeats numbered as each does."""
    slug, suffix = (_github_slug, "-") if renderer == "github" else (_site_slug, "_")
    seen: dict[str, int] = {}
    anchors = set()
    for text in _heading_texts(path):
        base = slug(text)
        count = seen.get(base)
        seen[base] = 0 if count is None else count + 1
        anchors.add(base if count is None else f"{base}{suffix}{count + 1}")
    return frozenset(anchors)


def _on_the_site(path: Path) -> bool:
    """Answer whether mkdocs renders the page: under `docs/`, outside `docs/dev/`."""
    try:
        parts = path.resolve().relative_to(ROOT).parts
    except ValueError:
        return False
    return len(parts) > 1 and parts[0] == "docs" and parts[1] != "dev"


def _unpublished(path: Path) -> bool:
    """Answer whether the page is in the developer set `mkdocs.yml` excludes."""
    try:
        parts = path.resolve().relative_to(ROOT).parts
    except ValueError:
        return False
    return parts[:2] == ("docs", "dev")


def check_links(path: Path, text: str) -> list[str]:
    problems = []
    for raw in LINK.findall(text):
        target = raw.split(" ")[0].strip()
        if target.startswith(("http://", "https://", "mailto:")):
            continue
        name, _, anchor = target.partition("#")
        page = (path.parent / name).resolve() if name else path.resolve()
        if not page.exists():
            problems.append(f"dead link {target!r}")
            continue
        # The page resolves in the tree and not on the site, which renders
        # neither the target nor a warning: `zensical build --strict` reports a
        # link to an excluded page at INFO, and the published page answers 404.
        if _on_the_site(path) and _unpublished(page):
            problems.append(
                f"link {target!r} leaves the site: `docs/dev/` is not published, "
                "so link the page by its GitHub address"
            )
            continue
        if not anchor or page.suffix != ".md":
            continue
        renderers = ["github"]
        if _on_the_site(path) and _on_the_site(page):
            renderers.append("site")
        missing = [f for f in renderers if anchor not in _anchors(page, f)]
        if missing:
            problems.append(
                f"dead anchor {target!r} under {' and '.join(missing)} slugs"
            )
    return problems


#: The page an index serves as the project's description, at a URL of its own.
INDEX_PAGE = "README.md"
#: Where that page finds a page of the site and a file of the tree.
SITE_URL = "https://ppigazzini.github.io/valgebra/"
TREE_URL = "https://github.com/ppigazzini/valgebra/blob/main/"
#: What the site's build writes, which no page in the tree stands for.
SITE_GENERATED = frozenset({"llms.txt", "llms-full.txt"})


#: A link whose text is a file name or a path to a Markdown page.
FILE_NAMED = re.compile(r"\[`?([\w./-]+\.md)`?\]\(")


def check_link_text(text: str) -> list[str]:
    """Refuse a link whose text is a page's file name rather than its topic."""
    problems, in_fence = [], False
    for line in text.splitlines():
        if FENCE.match(line):
            in_fence = not in_fence
        elif not in_fence:
            problems += [
                f"link text {name!r} names a file; say what the page holds"
                for name in FILE_NAMED.findall(line)
            ]
    return problems


def check_index_page_links(text: str) -> list[str]:
    """Hold the index page's links to URLs, each resolved in this tree."""
    problems = []
    for raw in LINK.findall(text):
        target = raw.split(" ")[0].strip()
        url, _, anchor = target.partition("#")
        if url.startswith(TREE_URL):
            if not (ROOT / url.removeprefix(TREE_URL)).is_file():
                problems.append(f"dead link {target!r}")
        elif url.startswith(SITE_URL):
            name = url.removeprefix(SITE_URL).rstrip("/")
            page = ROOT / "docs" / f"{name}.md"
            if name in SITE_GENERATED:
                continue
            if not page.is_file() or not _on_the_site(page):
                problems.append(f"dead link {target!r}")
            elif anchor and anchor not in _anchors(page, "site"):
                problems.append(f"dead anchor {target!r} under site slugs")
        elif url and not url.startswith(("http://", "https://", "mailto:")):
            problems.append(
                f"relative link {target!r}: an index serves this page at a URL of "
                f"its own, where a path resolves to nothing; link {SITE_URL} or "
                f"{TREE_URL}"
            )
    return problems


def ignored_paths(candidates: list[str]) -> set[str]:
    """Ask git which of these `.gitignore` names.

    Asked of git rather than of the filesystem on purpose: a generated path is
    absent from a fresh clone and present on a machine that has run the tool, and
    a check whose verdict differs between the two is measuring the machine.
    """
    if not candidates:
        return set()
    # NUL-separated, in binary mode. Text mode translates "\n" to the platform
    # line ending on write, so on Windows git received every path with a trailing
    # carriage return, matched none of them, and the check reported paths as
    # missing that `.gitignore` names. Bytes and `-z` remove both the newline
    # translation and any question about a path containing whitespace.
    result = subprocess.run(
        ["git", "check-ignore", "--stdin", "-z"],
        cwd=ROOT,
        input=b"\0".join(path.encode() for path in candidates),
        capture_output=True,
        check=False,
    )
    # Exit 0 = some ignored, 1 = none ignored, anything else = it could not run.
    if result.returncode not in (0, 1):
        print(f"docs_lint: git check-ignore failed: {result.stderr.decode().strip()}")
        raise SystemExit(EXIT_CANNOT_RUN)
    return {chunk.decode() for chunk in result.stdout.split(b"\0") if chunk.strip()}


def check_named_paths(text: str, ignored: set[str] | None = None) -> list[str]:
    named = [
        raw.rstrip(".,;:)`")
        for raw in NAMED_PATH.findall(text)
        if not PLACEHOLDER.search(raw)
    ]
    if ignored is None:
        ignored = ignored_paths(named)
    return [
        f"named path does not exist: {path}"
        for path in named
        if path not in ignored and not (ROOT / path).exists()
    ]


def check_internal_reference(text: str) -> list[str]:
    problems = []
    if INTERNAL in text:
        problems.append(
            f"names the internal surface ({INTERNAL}/), which is gitignored: "
            "the reference dangles for every reader but its author"
        )
    problems.extend(
        f"names {name}, which is an internal note or a milestone code: it "
        "dangles for every reader but its author, and the sentence has to "
        "stand on its own instead"
        for name in sorted(set(INTERNAL_NAMES.findall(text)))
    )
    return problems


def gate_numbers() -> list[str]:
    """Collect the figures a gate owns, in the forms prose would write them.

    Every recorded instruction count, not a chosen two. The check read the core
    and binding walk budgets alone while the file held sixteen `*_irefs` keys,
    so a page quoting any of the other fourteen -- the record walk, the JSON
    document, a decision workload -- passed a rule written against exactly it.
    The rule is about what moves when a budget is re-recorded, and all of them
    do.
    """
    budget = json.loads(
        (ROOT / "scripts" / "perf_budget.json").read_text(encoding="utf-8")
    )
    numbers = []
    for key, value in budget.items():
        if not key.endswith("_irefs"):
            continue
        numbers += [f"{int(value):,}", str(int(value))]
    return numbers


#: The JSON baselines whose `_comment` fields are prose about this tree, and are
#: the one prose surface no rule reached: a recorded budget quoting its own
#: number, or a count from the run that recorded it, reads as current forever.
COMMENTED_BASELINES = (
    "scripts/perf_budget.json",
    "scripts/perf_compare.json",
    "scripts/mutation_baseline.json",
    "scripts/mutation_baseline_walk.json",
    "scripts/metamorphic_reference.json",
)


def baseline_prose() -> list[tuple[str, str]]:
    """Every comment field of the JSON baselines, with the file it sits in.

    A baseline's argument lives in keys the gate ignores and a reader does not,
    so it is prose by every rule that governs prose, and the count most likely
    to go stale in it is one the file itself records.
    """
    prose: list[tuple[str, str]] = []
    for relative in COMMENTED_BASELINES:
        path = ROOT / relative
        if not path.exists():
            continue
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        prose += [
            (relative, value)
            for key, value in _commented(loaded)
            if key.startswith("_") and isinstance(value, str)
        ]
    return prose


def _commented(node: object) -> list[tuple[str, object]]:
    """Every key and value of a JSON tree, at any depth."""
    if isinstance(node, dict):
        return [
            pair
            for key, value in node.items()
            for pair in [(key, value), *_commented(value)]
        ]
    if isinstance(node, list):
        return [pair for item in node for pair in _commented(item)]
    return []


#: Words that state what this tree was rather than what it is. Narrow on
#: purpose: `no longer` states a rule a reader applies to a *run* -- a baseline
#: entry that is no longer a survivor fails -- and a list that refused it would
#: be a list nobody could keep.
HISTORY = re.compile(
    r"\b(previously|formerly|historically|originally|used to|at one point"
    r"|in the past|back then|before this change|this was fixed in"
    r"|the old behaviou?r|we had|until now|was tried|went red)\b",
    re.IGNORECASE,
)
COMMENTED_SOURCES = frozenset({".rs", ".py", ".pyi", ".toml", ".yml", ".yaml"})
#: The sources whose docstrings are read beside their comments.
PYTHON_SOURCES = frozenset({".py", ".pyi"})
#: The nodes a docstring can open.
DOCUMENTED = (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
#: Where a history word is the subject rather than the claim: the changelog is a
#: record of releases and is read as one, and the rule has to spell the words to
#: forbid them.
HISTORY_EXEMPT = {
    "CHANGELOG.md",
    "docs/dev/writing.md",
    "scripts/docs_lint.py",
    "tests/test_docs_lint.py",
}
#: A line comment, in the four shapes the tree spells one. The lookbehind keeps
#: a URL's `//` and a fragment's `#` out: both follow a character a comment
#: marker does not.
LINE_COMMENT = re.compile(r"(?:(?<=^)|(?<=[\s(\[{,;]))(?://+|#)[^\n]*", re.MULTILINE)
#: A quoted run, removed before a comment marker is looked for, so a `#` or a
#: `//` inside a string is not read as the start of one.
QUOTED = re.compile(r'"(?:[^"\\\n]|\\.)*"' + r"|'(?:[^'\\\n]|\\.)*'")


def comments(text: str, documented: Collection[int] = ()) -> str:
    """Read the comment lines of a source file, with code and strings removed.

    A comment is prose about this tree that no page carries, and it goes stale
    the same way -- so the rules that govern prose read it too. The quoted runs
    are blanked to find where a comment starts: a `#` inside a string starts no
    comment, and a scan that read one as prose would refuse a pattern for the
    words it matches. The comment itself is read as written, since an
    apostrophe in it opens no string. A line numbered in `documented` belongs to
    a docstring and is read whole.
    """
    # Line for line with the file, so a problem names the line a reader opens.
    return "\n".join(
        line if number in documented else _comment(line)
        for number, line in enumerate(text.splitlines(), start=1)
    )


def _comment(line: str) -> str:
    """Read the comment a source line ends in, or nothing."""
    blanked = QUOTED.sub(lambda run: " " * len(run.group(0)), line)
    found = LINE_COMMENT.search(blanked)
    return line[found.start() :] if found else ""


def docstring_lines(text: str) -> set[int]:
    """Find the lines of a Python source its docstrings cover, counted from 1.

    A docstring is a comment the interpreter keeps: prose about this tree that
    `help()` prints and the API page renders, and it ages as a `#` line does. A
    source that does not parse has none to read; the suite reports it.
    """
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return set()
    return {
        number
        for node in ast.walk(tree)
        if isinstance(node, DOCUMENTED) and ast.get_docstring(node) is not None
        for number in range(
            node.body[0].lineno, (node.body[0].end_lineno or node.body[0].lineno) + 1
        )
    }


def check_history(text: str) -> list[str]:
    """Refuse a sentence about what this tree was.

    A page states the rule a reader applies. What the tree did before is the
    changelog's business and the history's, and a sentence carrying it ages into
    a false one: the incident it describes is fixed, the reader cannot tell
    whether the behavior it names is current, and every sweep that reads the
    surface reads the sentence as a claim about today.
    """
    problems = []
    for number, line in enumerate(text.splitlines(), start=1):
        problems += [
            f"line {number}: says {found.group(0)!r}, which states what this "
            "tree was; state the rule a reader applies instead"
            for found in HISTORY.finditer(line)
        ]
    return problems


#: A package built over this one's public surface, in the forms prose names one: its own
#: name, the library one of them carries over, and the noun for them all. `the companion
#: of` an item is the plain word, so the noun is read where it stands for a package:
#: possessed, counted, or introduced.
BUILT_ON = re.compile(
    r"\bvalgebra[-_](?:jsonschema|planning|vtjson)\b|\bvtjson\b"
    r"|\bcompanions?'|\bcompanions\b|\ba companion\b",
    re.IGNORECASE,
)
#: The files that spell the names to forbid them: this script and its test.
BUILT_ON_EXEMPT = frozenset({"scripts/docs_lint.py", "tests/test_docs_lint.py"})


def check_built_on(text: str) -> list[str]:
    """Refuse the name of a package built on valgebra.

    Such a package is one caller of the public surface. A claim that names it
    asks a reader to check another tree, where the sets a claim is about and the
    theorem that settles it are checked in this one.
    """
    return [
        f"line {number}: names {found.group(0)!r}, a package built on valgebra; "
        "state the sets and the result that settles them instead"
        for number, line in enumerate(text.splitlines(), start=1)
        for found in BUILT_ON.finditer(line)
    ]


#: A British word, by family: `-our`, `-ise` with its inflections and nouns,
#: `-yse`, `-re`, `-ence`, `-ogue`, `-ement`, a doubled `l` before a suffix, and
#: a few words of their own. Each form is one codespell's British-to-American
#: dictionary lists, or a member of a family it lists. Matched against one whole
#: word, after any prefix: `unrecognised` and `relabelled` are words of it.
BRITISH = re.compile(
    r"[a-z]*(?:"
    r"(?:behavio|colo|endeavo|favo|flavo|harbo|hono|humo|labo|neighbo|rumo"
    r"|vapo)ur(?:s|ed|ing|er|ers|al|ally|able|ably|ite|ites|ful|less|hood)?"
    r"|(?:amorti|authori|canonicali|capitali|categori|characteri|customi"
    r"|determini|emphasi|finali|formali|generali|initiali|lineari|locali|materiali|maximi"
    r"|memoi|minimi|moderni|normali|optimi|organi|parameteri|parametri"
    r"|parenthesi|prioriti|randomi|rationali|reali|recogni|saniti|seriali|speciali|stabili"
    r"|standardi|summari|symboli|synthesi|tokeni|utili|vectori|visuali)"
    r"s(?:e|es|ed|er|ers|ing|ation|ations|able)"
    r"|(?:analy|cataly|paraly)s(?:e|ed|er|ers|ing)"
    r"|(?:cent|fib|lit|met|theat)re[sd]?"
    r"|(?:defen|licen|offen|preten)ces?"
    r"|(?:analog|catalog)ue[sd]?"
    r"|(?:acknowledg|judg)ements?"
    r"|(?:cancel|channel|dial|fuel|label|level|marshal|model|signal|total"
    r"|travel|tunnel)l(?:ed|ing|er|ers)"
    r"|artefacts?|whilst|amongst|programmes?|grey|learnt|spelt|fulfils?"
    r"|fulfilment)",
    re.IGNORECASE,
)
#: One word of prose, or one word of a name: `build_unrecognised` is two, and
#: `NonNegativeMetres` three.
WORD = re.compile(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])")
#: GitHub Actions' own status, which it spells with two `l`s. Called, quoted or
#: in an alternation, the word is that name rather than the English verb.
GITHUB_STATUS = re.compile(r"cancelled(?=\()|(?<=[`'\"|])cancelled(?=[`'\"|])")
#: The files that spell the words to forbid them: this script and its test.
SPELLING_EXEMPT = frozenset({"scripts/docs_lint.py", "tests/test_docs_lint.py"})


def british_words(line: str) -> list[str]:
    """Give each British word of a line, a name read a word at a time."""
    return [
        found.group(0)
        for found in WORD.finditer(line)
        if BRITISH.fullmatch(found.group(0))
        and not GITHUB_STATUS.match(line, found.start())
    ]


def check_spelling(text: str) -> list[str]:
    """Refuse a British spelling anywhere in a file: prose, code or a name.

    `AGENTS.md` states the rule this holds.
    """
    return [
        f"line {number}: spells {word!r} the British way; write the American form"
        for number, line in enumerate(text.splitlines(), start=1)
        for word in british_words(line)
    ]


def check_tree_spelling() -> list[str]:
    """Read every tracked text file whole, and its path, for a British word.

    A spelling is a property of every word the tree writes -- a page, a comment,
    a message, a name -- so no part of a file is skipped.
    """
    failures: list[str] = []
    for path in tracked_files():
        relative = path.relative_to(ROOT).as_posix()
        if relative in SPELLING_EXEMPT:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue  # a binary file spells nothing a reader reads
        failures += [
            f"{relative}: the path spells {word!r} the British way"
            for word in british_words(relative)
        ] + [f"{relative}: {problem}" for problem in check_spelling(text)]
    return failures


def check_fences(text: str) -> list[str]:
    """Refuse a code fence that carries prose where its language belongs.

    ``` followed by a sentence is an *opening* fence with a long info string,
    not a closing one, so everything after it renders as code -- including the
    headings, which then have no anchors for a link to reach. Nothing else sees
    it: a fence closed with "``` On a `TypedDict`, ..." takes the section after
    it and its anchor into a code block, and the page still builds and the prose
    still reads as prose in the source.

    A real info string is one word: `python`, `bash`, `text`, `json`,
    `mermaid`, or one of those with a brace-delimited attribute list. Anything
    with a space in it is this mistake.
    """
    problems = []
    for number, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped.startswith("```"):
            continue
        info = stripped[3:].strip()
        if not info or " " not in info or info.startswith("{"):
            continue
        problems.append(
            f"line {number}: a fence whose language is a sentence "
            f'("{info[:40]}...") opens a code block rather than closing one'
        )
    return problems


#: The line under a table's header, which is what makes the lines around it one.
TABLE_RULE = re.compile(r"\|[\s:|-]+\|")


def _cells(row: str) -> int:
    """Count a table row's cells as GitHub does: a bar splits one unless escaped.

    A code span is no shelter there, so a bar in code is escaped as any other.
    """
    read = row.replace(r"\|", "").removeprefix("|").removesuffix("|")
    return read.count("|") + 1


def check_table_widths(text: str) -> list[str]:
    """Refuse a table row that holds more or fewer cells than its header.

    A row of the bounds table filed in the zone table renders with its last
    three cells dropped, and the bounds check still finds it, since it reads
    rows by their shape and not by the table they stand in. The width is what
    tells the two tables apart.
    """
    problems = []
    fence, width, above = "", 0, ""
    for number, line in enumerate(text.splitlines(), start=1):
        row, mark = line.strip(), FENCE.match(line)
        if fence:
            if mark and mark[1].startswith(fence):
                fence = ""
            continue
        if mark or not row.startswith("|"):
            fence, width, above = mark[1] if mark else "", 0, ""
            continue
        if not width and above and TABLE_RULE.fullmatch(row):
            width = _cells(above)
        if width and _cells(row) != width:
            problems.append(
                f"line {number}: a row of {_cells(row)} cells in a table of {width}"
            )
        above = row
    return problems


#: A multiplier a page states about another checker: `5x`, `2.6x`, `2,600x`,
#: spelled with either the letter or the multiplication sign.
MULTIPLIER = re.compile(r"(?<![\w.])\d{1,3}(?:,\d{3})*(?:\.\d+)?\s*[x\u00d7](?![\w])")

#: The interpreter a comparison is measured on. A ratio between two checkers is
#: a property of the pair *and* the interpreter running them, so the version is
#: part of the claim rather than part of the setup.
INTERPRETER = re.compile(r"(?:CPython|Python) 3\.\d+")

#: The library a multiplier is a comparison against. jsonschema rides along with
#: pydantic in every table that carries one, so naming the fast one is enough.
COMPARED = re.compile(r"pydantic", re.IGNORECASE)


def check_comparison_claims(text: str) -> list[str]:
    """Refuse a multiplier against another checker that names no interpreter.

    A ratio cancels the machine, which is why the gate reads one: a slower box
    slows both sides. It does not cancel the *interpreter*, and one shape here
    moves by three and a half times across two of them -- a large list of
    integers reads 0.155 of pydantic's time on CPython 3.14 and 0.516 on 3.12,
    on one box, because reading an element costs more there than checking it.

    A page that states "5x on a large list" without saying which interpreter
    therefore states something true of one reader and false of the next. So a
    multiplier in a section that compares against another checker names the
    interpreter it holds on, in that same section, beside the number. The
    changelog is exempt: a released entry records what a release measured, under
    a heading that dates it, and is not re-measured or amended.
    """
    problems = []
    heading, body, start = "the opening", [], 1
    sections = []
    fenced = False
    for number, line in enumerate(text.splitlines(), start=1):
        if line.lstrip().startswith("```"):
            fenced = not fenced
        elif not fenced and line.startswith("#"):
            sections.append((heading, "\n".join(body), start))
            heading, body, start = line.strip("# ").strip(), [], number
            continue
        if not fenced:
            body.append(line)
    sections.append((heading, "\n".join(body), start))
    for name, section, number in sections:
        if not COMPARED.search(section) or INTERPRETER.search(section):
            continue
        problems.extend(
            f"line {number}: {name!r} states {figure} against another checker "
            "and names no interpreter; a ratio moves with the interpreter, so "
            "the claim carries the one it holds on"
            for figure in MULTIPLIER.findall(section)
        )
    return problems


def check_pinned_numbers(text: str, numbers: list[str]) -> list[str]:
    """Refuse a recorded instruction budget copied into a page.

    The changelog is exempt on the same argument the comparison check exempts it
    for: an entry records what a change measured, under a heading that dates it,
    and is not re-measured when the budget is. A page describes this tree and is.
    """
    return [
        f"quotes a number the perf budget owns ({n}); name the file instead"
        for n in numbers
        if n in text
    ]


def check_index(relative: str) -> list[str]:
    """Hold a documentation set's index to the set, in both directions.

    ``relative`` is the directory under the repository root: the developer set,
    which GitHub renders and nothing publishes, so its ``README.md`` is where a
    reader finds the pages, in the order to read them. The user pages have no
    such table; the site's ``nav`` lists them, and the build fails on a page it
    leaves out.
    """
    directory = ROOT / relative
    if not directory.is_dir():
        return []
    index = directory / "README.md"
    if not index.exists():
        return [f"{relative}/ has no README.md index"]
    # An index row names a sibling page by bare filename. A link that walks out
    # of the directory is prose, not a row, and is checked by the link rule.
    listed = {
        target
        for target in LINK.findall(index.read_text(encoding="utf-8"))
        if "/" not in target and target.endswith(".md")
    }
    pages = {p.name for p in directory.glob("*.md")} - {"README.md"}
    problems = [
        f"{relative}/{missing} is in no row of {relative}/README.md"
        for missing in sorted(pages - listed)
    ]
    problems += [
        f"{relative}/README.md lists {stale}, which does not exist"
        for stale in sorted(listed - pages)
    ]
    # The index is the detector; an empty set would pass having checked nothing.
    if not pages:
        problems.append(f"{relative}/ holds no pages")
    return problems


def check_ledger_table() -> list[str]:
    """Hold the table of ledgers to the ledgers, in both directions.

    Every list in this repository that could rot is held to the tree both ways,
    and this is the list *of* those lists.

    A ledger declares itself with a ``LEDGER:`` marker in its own docstring, so
    the universe is read from the tests rather than restated here. The marker is
    explicit rather than inferred from prose: the phrasing varies between these
    files ("held in both directions", "held to the tree in both directions"), and
    a universe built by matching a sentence silently omits whichever file worded
    it differently -- which is the failure this rule exists to stop.
    """
    page = ROOT / "docs" / "dev" / "testing.md"
    tests = ROOT / "tests"
    if not page.exists() or not tests.is_dir():
        return []
    declared = {
        path.name
        for path in sorted(tests.glob("test_*.py"))
        if "LEDGER:" in path.read_text(encoding="utf-8")
    }
    text = page.read_text(encoding="utf-8")
    # A *row*, not a mention. Every ledger worth having is discussed in a
    # paragraph somewhere on this page, so a rule searching the whole text is
    # satisfied by the discussion and the table can fall behind the tree
    # without the lint noticing. A row is a table line, which is a line that
    # starts with the column separator.
    rows = "\n".join(
        line for line in text.splitlines() if line.lstrip().startswith("|")
    )
    problems = [
        f"docs/dev/testing.md: tests/{name} is a ledger with no row"
        for name in sorted(declared)
        if name not in rows
    ]
    listed = set(re.findall(r"`tests/(test_\w+\.py)`", text))
    problems += [
        f"docs/dev/testing.md: names tests/{name}, which does not exist"
        for name in sorted(listed)
        if not (tests / name).exists()
    ]
    # The scan is the detector: no ledgers at all would pass having read nothing.
    if not declared:
        problems.append("no test declares itself a ledger")
    return problems


#: Where the products table begins. The header is the anchor rather than a
#: heading, because a heading is prose a rewrite moves and a header is the
#: table's own first row.
PRODUCTS_HEADER = "| Product | Derived from | Covered means | Held by |"


def check_product_table() -> list[str]:
    """Hold the table of products to the products, in both directions.

    A **product** is a universe derived from the tree -- every schema node,
    every public name, every ordered pair of variants -- and the testing page's
    table is what says which ones there are and, per row, what "covered" means
    for that one. `check_ledger_table` asks only that a ledger be named
    *somewhere* on the page, and a paragraph satisfies that: a product described
    in prose and in the ledger table passes it while the products table omits
    it. A reader counting products counts the table.

    So a file declaring itself a product with a ``PRODUCT:`` marker has a row,
    and a row names a file that declares itself one. The marker is explicit for
    the reason the ledger marker is: a universe inferred from a sentence omits
    whichever file worded it differently.
    """
    page = ROOT / "docs" / "dev" / "testing.md"
    tests = ROOT / "tests"
    if not page.exists() or not tests.is_dir():
        return []
    text = page.read_text(encoding="utf-8")
    lines = text.splitlines()
    if PRODUCTS_HEADER not in lines:
        # The detector. A parse that finds no table reports no problems, which
        # reads exactly like a page whose table is right.
        return [f"docs/dev/testing.md: no products table ({PRODUCTS_HEADER})"]
    start = lines.index(PRODUCTS_HEADER)
    rows = []
    for line in lines[start + 1 :]:
        if not line.startswith("|"):
            break
        rows.append(line)
    table = "\n".join(rows)
    listed = set(re.findall(r"`tests/(test_\w+\.py)`", table))
    declared = {
        path.name
        for path in sorted(tests.glob("test_*.py"))
        if "PRODUCT:" in path.read_text(encoding="utf-8")
    }
    problems = [
        f"docs/dev/testing.md: tests/{name} is a product with no row"
        for name in sorted(declared - listed)
    ]
    problems += [
        f"docs/dev/testing.md: the products table names tests/{name}, "
        f"which declares no product"
        for name in sorted(listed - declared)
    ]
    return problems


BOUND = re.compile(
    r"^(?:pub(?:\([a-z()]+\))? )?const ([A-Z][A-Z0-9_]*): "
    r"(?:usize|u8|u16|u32|u64|i32|i64) = (.+);$",
    re.MULTILINE,
)
BOUND_ROW = re.compile(r"^\| `([^`]+)` \| `([^`]+)` \| `([^`]+)` \|", re.MULTILINE)
#: A constant whose value is read off a table rather than chosen: the width of a
#: partition is a property of the partition, and moves only when the table does.
DERIVED_WIDTH = re.compile(r"\.len\(\)")
#: Where a source file's test module begins: a `cfg(test)` attribute on a `mod`,
#: and not on whatever else a file gates behind one.
TEST_MODULE_START = re.compile(
    r"^#\[cfg\((?:test|all\(test[^\n]*)\)\]\n(?:pub(?:\([a-z()]+\))? )?mod ",
    re.MULTILINE,
)
#: `#[cfg(test)] mod name;` -- a module whose body is a sibling file, whatever
#: visibility it is declared with: `pub(crate) mod tests;` lets a sibling's
#: tests read its fixtures, and is as test-only as a private one.
TEST_MODULE = re.compile(
    r"#\[cfg\((?:test|all\(test[^\n]*)\)\]\s*\n(?:pub(?:\([a-z()]+\))? )?mod (\w+);"
)


def before_the_test_module(text: str) -> str:
    """Read a source file down to where its test module starts.

    What a file *defines* is what is compiled into the library, and a fixture in
    a test module is not that. The two are told apart by the `mod` a
    `cfg(test)` sits on rather than by the attribute alone: a file may gate a
    re-export or an import behind one and go on defining constants below it.
    """
    start = TEST_MODULE_START.search(text)
    return text if start is None else text[: start.start()]


def test_module_files(sources: list[Path]) -> set[str]:
    """The files among `sources` a parent module declares under a `#[cfg(test)]`.

    A long test module lives in a sibling file -- `decision.rs` declares
    `#[cfg(test)] mod tests;` and the body is `decision/tests.rs` -- so a file
    with no `#[cfg(test)]` in it can still be test-only. `is_test_module` reads
    the declaration, which every script and ledger asking the question shares.
    """
    return {
        source.relative_to(ROOT).as_posix()
        for source in sources
        if is_test_module(source)
    }


def chosen_constants() -> dict[tuple[str, str], str]:
    """Every file-scope integer constant a crate's source chooses, with its value.

    Keyed by the file, spelled from the root, and the name. This is the universe
    the bounds table is held to here, and the one `tests/test_bound_ledger.py`
    holds to a driving test, so the two read one scan.
    """
    sources = [
        source
        for source in tracked_files("*.rs")
        # A bench, a fuzz target and a build script hold no bound.
        if "/src/" in source.relative_to(ROOT).as_posix()
    ]
    test_only = test_module_files(sources)
    tree: dict[tuple[str, str], str] = {}
    for source in sources:
        # Spelled the way the page spells it. A `Path` prints with the host's
        # separator, and on Windows that is a backslash the table never carries,
        # so every row read as naming no constant there.
        where = source.relative_to(ROOT).as_posix()
        if where in test_only:
            continue  # a test module's constants are fixtures, not bounds
        text = before_the_test_module(source.read_text(encoding="utf-8"))
        for name, value in BOUND.findall(text):
            if DERIVED_WIDTH.search(value):
                # A width read off a table's length is not a number somebody
                # chose: it moves when the table does, and a row for it would
                # record the table's size in a second place.
                continue
            tree[where, name] = value.strip()
    return tree


def check_bounds_ledger() -> list[str]:
    """Hold the table of bounds to the constants, in both directions and by value.

    Every limit in this tree is a number somebody chose, and they accumulated one
    at a time across eight files with no list anywhere. A reader could not tell a
    measured bound from a guessed one, and a new one cost nothing to add, which is
    how a project ends up refusing schemas for reasons nobody can restate.

    The universe is mechanical: a **file-scope integer constant** in a crate's
    source whose value is a figure somebody chose. A constant read off a table's
    length is a width rather than a bound and is outside it -- that much the rule
    can tell, and a row for one would record the table's size in a second place.
    What is left reads a couple of things that are not bounds -- an arity, say --
    and the table carries them with a row saying so, which is cheaper than an
    exclusion list nobody maintains and honest about what the rule can see. A
    constant inside a test module is not in it: the scan stops where the test
    module begins, so a fixture is not a bound. It stops *there* rather than at
    the first ``#[cfg(test)]`` in the file, because a file gates other things
    behind one -- a re-export a sibling's tests read, say -- and stopping at the
    attribute hid every bound below it. Three constants left this table that
    way, and the table reported no problems.

    Values are compared too, verbatim. A bound whose figure moves in the source
    and not on the page is the failure this exists to catch, and it is the one a
    both-directions name check would miss.
    """
    page = ROOT / "docs" / "dev" / "architecture.md"
    if not page.exists():
        return []
    tree = chosen_constants()
    listed = {
        (where, name): value
        for where, name, value in BOUND_ROW.findall(page.read_text(encoding="utf-8"))
    }
    problems = [
        f"docs/dev/architecture.md: {where} defines {name}, which has no row"
        for where, name in sorted(tree)
        if (where, name) not in listed
    ]
    problems += [
        f"docs/dev/architecture.md: names {name} in {where}, which defines no "
        "such constant"
        for where, name in sorted(listed)
        if (where, name) not in tree
    ]
    problems += [
        f"docs/dev/architecture.md: says {name} is `{listed[where, name]}`; "
        f"{where} says `{tree[where, name]}`"
        for where, name in sorted(listed.keys() & tree.keys())
        if listed[where, name] != tree[where, name]
    ]
    # The scan is the detector: a table read as empty would pass one direction
    # having found nothing, and a tree read as empty would pass the other.
    if not tree or not listed:
        problems.append(
            "docs/dev/architecture.md: the bounds table or the scan reads as empty"
        )
    return problems


#: A row of the bounds table, whole: where, bound, value, kind, what it stops,
#: and what measures it.
BOUND_HOLDER_ROW = re.compile(
    r"^\| `([^`]+)` \| `([^`]+)` \| `[^`]+` \| [^|]+ \| [^|]+ \| ([^|\n]+) \|$",
    re.MULTILINE,
)
#: A path a holder cell names: a source file or a test file, in backticks.
HOLDER_PATH = re.compile(r"`([^`\s]+\.(?:rs|py))`")


def own_tests(where: str) -> list[Path]:
    """Give the test modules of the source file `where`, as Rust resolves them.

    The file's own text from its inline test module on is one, read through
    `before_the_test_module`'s marker, and a `#[cfg(test)] mod name;` is a
    file: a sibling of `mod.rs` or `lib.rs`, and `x/name.rs` beside any other
    `x.rs`. A file whose tests sit in another module's corpus has none of its
    own, and a row saying "its own tests" for it names nothing.
    """
    source = ROOT / where
    if not source.is_file():
        return []
    text = source.read_text(encoding="utf-8")
    found: list[Path] = []
    if TEST_MODULE_START.search(text):
        found.append(source)
    for name in TEST_MODULE.findall(text):
        if source.stem in {"mod", "lib", "main"}:
            candidate = source.parent / f"{name}.rs"
        else:
            candidate = source.parent / source.stem / f"{name}.rs"
        if candidate.is_file():
            found.append(candidate)
    return found


def holder_texts(where: str, cell: str) -> list[str]:
    """Read the text of every holder a row's last cell names.

    "Its own tests" is the bound's own file's test modules; a path followed by
    "tests" is that file's test modules; any other path is the file itself.
    The inline test module of a source file is read from where it starts, so
    the definition a file opens with names nothing.
    """
    paths: list[Path] = []
    if "its own tests" in cell:
        paths += own_tests(where)
    for named in HOLDER_PATH.findall(cell):
        if f"`{named}` tests" in cell:
            paths += own_tests(named)
        elif (ROOT / named).is_file():
            paths.append(ROOT / named)
    texts = []
    for path in paths:
        text = path.read_text(encoding="utf-8")
        start = TEST_MODULE_START.search(text)
        texts.append(text[start.start() :] if path.suffix == ".rs" and start else text)
    return texts


def check_bound_holders() -> list[str]:
    """Hold every row of the bounds table to a holder that names its bound.

    The table's last column says what measures each bound, and nothing read it:
    a row named a test file that does not mention the constant, or "its own
    tests" for a file with no test module, and read as complete. A holder that
    names the bound -- by identifier in a Rust test, in a `# BOUND:` marker, or
    in the prose of the test that drives it -- is a link a reader can follow
    from either end, and a row whose holders all fail to name it is a claim
    nobody checked. At least one holder must name it: a row may also name a gate
    that measures the bound's cost without spelling it.
    """
    page = ROOT / "docs" / "dev" / "architecture.md"
    if not page.exists():
        return []
    rows = BOUND_HOLDER_ROW.findall(page.read_text(encoding="utf-8"))
    problems = [
        f"docs/dev/architecture.md: the row for {name} in {where} names no "
        "holder that names it"
        for where, name, cell in rows
        if not any(
            re.search(rf"\b{re.escape(name)}\b", text)
            for text in holder_texts(where, cell)
        )
    ]
    if not rows:
        problems.append(
            "docs/dev/architecture.md: no row of the bounds table read whole"
        )
    return problems


#: The zone table: the rows between the page's "The zones" heading and the next.
ZONE_SECTION = re.compile(r"^## The zones\n(.*?)(?=^## )", re.MULTILINE | re.DOTALL)
#: A row's first cell, which names the zone's files and directories.
ZONE_CELL = re.compile(r"^\| (`[^|]+) \|", re.MULTILINE)
#: A name in that cell spelled from the repository root rather than beside the
#: name before it.
ROOTED = ("crates/", "python/")


def zone_paths(cell: str) -> list[str]:
    """Read the paths one zone cell names, each spelled from the repository root.

    A cell writes its first path from the root and the ones after it beside
    that one -- `crates/valgebra-py/src/errors.rs`, `render.rs` -- until a name
    spelled from the root again moves the directory the rest sit in. A name
    ending in ``/`` is a directory.
    """
    paths: list[str] = []
    beside = ""
    for name in re.findall(r"`([^`]+)`", cell):
        path = name if name.startswith(ROOTED) else f"{beside}{name}"
        beside = path[: path.rstrip("/").rfind("/") + 1]
        paths.append(path)
    return paths


def zone_problems(page: str, production: list[str], held: set[str]) -> list[str]:
    """Hold the zone table to the production files, in both directions.

    `production` is every production source file, spelled from the root;
    `held` is every path the tree holds, directories with their trailing
    ``/``. A file is owned by a row naming it or naming a directory above it.
    """
    section = ZONE_SECTION.search(page)
    zones = [
        path
        for cell in ZONE_CELL.findall(section.group(1) if section else "")
        for path in zone_paths(cell)
    ]
    files = {path for path in zones if not path.endswith("/")}
    directories = tuple(path for path in zones if path.endswith("/"))
    problems = [
        f"docs/dev/architecture.md: {source} is in no zone"
        for source in sorted(production)
        if source not in files and not source.startswith(directories)
    ]
    problems += [
        f"docs/dev/architecture.md: a zone names {path}, which the tree does not hold"
        for path in zones
        if path not in held
    ]
    # The table is the detector: a page whose table reads as empty owns
    # nothing, and every file would fail for a reason that is not theirs.
    if not zones:
        problems.append("docs/dev/architecture.md: the zone table reads as empty")
    return problems


def check_zone_table() -> list[str]:
    """Hold every production source file to the zone that owns it.

    The developer set's rule is that a change fixes the page owning its zone in
    the same commit, and the zone table is how a reader finds that page. A file
    in no zone is a change whose page nobody can name, and a table that reads
    as complete with a file missing is how such a file goes unseen.
    """
    page = ROOT / "docs" / "dev" / "architecture.md"
    if not page.exists():
        return []
    sources = [
        source
        for source in tracked_files("*.rs")
        if re.match(r"crates/[^/]+/src/", source.relative_to(ROOT).as_posix())
    ]
    test_only = test_module_files(sources)
    production = [
        where
        for where in (source.relative_to(ROOT).as_posix() for source in sources)
        if where not in test_only
    ]
    held = {path.relative_to(ROOT).as_posix() for path in tracked_files()}
    held |= {
        f"{parent.as_posix()}/"
        for path in list(held)
        for parent in PurePosixPath(path).parents
        if parent != PurePosixPath()
    }
    return zone_problems(page.read_text(encoding="utf-8"), production, held)


#: A page's one-line summary in its front matter.
DESCRIPTION = re.compile(r"^description: (.+)$", re.MULTILINE)


def check_llms_manifest() -> list[str]:
    """Hold the machine-readable manifest to the nav, in both directions and in order.

    ``mkdocs.yml`` names every user page twice: once in ``nav``, which builds the
    site, and once in the ``llmstxt`` sections, which build ``/llms.txt`` for a
    reader that is not a browser. Nothing else compares them, so a page added to
    one is silently absent from the other -- and the half that goes missing is the
    half no human opens.

    A manifest line also carries its page's summary, which is a copy of the
    page's own ``description:``, and is held to it: a copy that moves apart
    describes to that reader a page the site no longer has. The manifest lists
    the pages in the nav's order, so the two lists are one list written twice.
    """
    config = ROOT / "mkdocs.yml"
    if not config.exists():
        return []
    text = config.read_text(encoding="utf-8")
    body = text.partition("  - llmstxt:")
    if not body[1]:
        return []
    order = re.findall(r"^ +- [^:\n]+: ([A-Za-z0-9/-]+\.md)$", body[0], re.MULTILINE)
    nav = set(order)
    lines = dict(re.findall(r"^ +- ([A-Za-z0-9/-]+\.md): (.+)$", body[2], re.MULTILINE))
    if not nav or not lines:
        return ["mkdocs.yml: the nav or the llms.txt manifest reads as empty"]
    problems = [
        f"mkdocs.yml: {page} is in the {here} but not the {there}"
        for pages, here, there in (
            (nav - lines.keys(), "nav", "llms.txt manifest"),
            (lines.keys() - nav, "llms.txt manifest", "nav"),
        )
        for page in sorted(pages)
    ]
    if not problems and order != list(lines):
        problems.append(
            "mkdocs.yml: the llms.txt manifest lists the pages in another order"
        )
    for page, summary in sorted(lines.items()):
        source = ROOT / "docs" / page
        if not source.exists():
            continue
        described = DESCRIPTION.search(source.read_text(encoding="utf-8"))
        if described is None or described.group(1).strip() != summary.strip():
            problems.append(
                f"mkdocs.yml: the llms.txt line for {page} is not its description"
            )
    return problems


#: The page that says what to install, relative to the root.
INSTALL_PAGE = "docs/get-started/installation.md"
#: A fenced python block, which is what the example runner executes.
PYTHON_BLOCK = re.compile(r"```python\n(.*?)```", re.DOTALL)
#: What a ``pip install`` line installs: every word after it but an option.
PIP_INSTALL = re.compile(r"^[^\S\n]*pip install ([^\n#]+)", re.MULTILINE)


def _example_pages() -> list[Path]:
    """Give every page whose examples the example runner executes."""
    return [
        ROOT / "README.md",
        ROOT / "CHANGELOG.md",
        *sorted((ROOT / "docs").rglob("*.md")),
    ]


def example_packages() -> dict[str, set[str]]:
    """Name every package an example imports beyond the standard library.

    Keyed by the distribution the module's name spells, with the pages that
    import it. Read through the parse rather than a pattern, so an import in a
    string or a comment is not one, and a block that does not parse is left to
    the example runner, which reports it.
    """
    found: dict[str, set[str]] = {}
    for page in _example_pages():
        if not page.exists():
            continue
        for block in PYTHON_BLOCK.findall(page.read_text(encoding="utf-8")):
            try:
                tree = ast.parse(textwrap.dedent(block))
            except SyntaxError:
                continue
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    modules = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom) and node.level == 0:
                    modules = [node.module or ""]
                else:
                    continue
                for module in modules:
                    top = module.partition(".")[0]
                    if not top or top == "valgebra" or top in sys.stdlib_module_names:
                        continue
                    found.setdefault(top.replace("_", "-"), set()).add(
                        page.relative_to(ROOT).as_posix()
                    )
    return found


def check_example_installs() -> list[str]:
    """Hold the installation page's packages to the examples' imports, both ways."""
    page = ROOT / INSTALL_PAGE
    if not page.exists():
        return []
    named = {
        word
        for line in PIP_INSTALL.findall(page.read_text(encoding="utf-8"))
        for word in line.split()
        if not word.startswith("-")
    } - {"valgebra"}
    imported = example_packages()
    problems = [
        f"{INSTALL_PAGE}: an example imports {package} "
        f"({', '.join(sorted(imported[package]))}), and no `pip install` line "
        "here names it"
        for package in sorted(imported.keys() - named)
    ]
    problems += [
        f"{INSTALL_PAGE}: a `pip install` line names {package}, which no "
        "example imports"
        for package in sorted(named - imported.keys())
    ]
    return problems


def main(argv: list[str]) -> int:
    parser = arguments(__doc__)
    parser.parse_args(argv)
    files = tracked_markdown()
    if len(files) < MIN_TRACKED_PAGES:
        print(f"docs_lint: found only {len(files)} tracked Markdown files")
        return EXIT_CANNOT_RUN
    # The internal-surface rule is about the reference, not about prose, so it
    # reads every tracked file.
    # This file names the surface to forbid it, a test of the rule has to write
    # one to check it, and `.gitignore` is where the surface is declared ignored.
    # The commit-message ledger is the same case a second time: it carries the
    # names in order to refuse them, and holds its pattern to examples that have
    # to be spelled to mean anything.
    exempt = {
        ROOT / "scripts" / "docs_lint.py",
        ROOT / "tests" / "test_docs_lint.py",
        ROOT / "tests" / "test_commit_messages.py",
        ROOT / ".gitignore",
    }
    referencing = [path for path in tracked_files() if path not in exempt]
    numbers = gate_numbers()
    # One `git check-ignore` for the whole set rather than one per file.
    every_named = [
        raw.rstrip(".,;:)`")
        for path in files
        for raw in NAMED_PATH.findall(path.read_text(encoding="utf-8"))
        if not PLACEHOLDER.search(raw)
    ]
    ignored = ignored_paths(every_named)

    failures: list[str] = []
    for path in files:
        text = path.read_text(encoding="utf-8")
        rel = path.relative_to(ROOT)
        failures += [
            f"{rel}: {problem}"
            for problem in check_links(path, text)
            + check_link_text(text)
            + (check_index_page_links(text) if rel.as_posix() == INDEX_PAGE else [])
            + check_named_paths(text, ignored)
            + check_internal_reference(text)
            + check_fences(text)
            + check_table_widths(text)
            + (
                []
                if path.name == "CHANGELOG.md"
                else check_pinned_numbers(text, numbers) + check_comparison_claims(text)
            )
            + ([] if rel.as_posix() in HISTORY_EXEMPT else check_history(text))
            + check_built_on(text)
        ]
    for path in referencing:
        if path.suffix == ".md":
            continue  # already read above, with every rule applied
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue  # a binary or unreadable file names nothing
        relative = path.relative_to(ROOT).as_posix()
        failures += [
            f"{relative}: {problem}" for problem in check_internal_reference(text)
        ]
        # A comment is prose about this tree, kept beside the code it describes
        # and read by nobody who is checking pages. It states the rule a reader
        # applies, on the same terms a page does.
        if path.suffix in COMMENTED_SOURCES:
            documented = (
                docstring_lines(text) if path.suffix in PYTHON_SOURCES else set()
            )
            prose = comments(text, documented)
            failures += [
                f"{relative}: {problem}"
                for problem in (
                    [] if relative in HISTORY_EXEMPT else check_history(prose)
                )
                + ([] if relative in BUILT_ON_EXEMPT else check_built_on(prose))
            ]
    failures += check_tree_spelling()
    # A baseline's own comment fields are prose about this tree, held to the
    # rules that govern prose. A count in them is a count the same file
    # records, which is the shape the pinned-number rule exists for.
    failures += [
        f"{relative}: {problem}"
        for relative, prose in baseline_prose()
        for problem in check_pinned_numbers(prose, numbers)
        + check_internal_reference(prose)
        + check_history(prose)
        + check_built_on(prose)
    ]
    failures += check_index("docs/dev")
    failures += check_example_installs()
    failures += check_ledger_table()
    failures += check_product_table()
    failures += check_bounds_ledger()
    failures += check_bound_holders()
    failures += check_zone_table()
    failures += check_llms_manifest()

    if failures:
        for failure in failures:
            print(failure)
        print(f"\ndocs_lint: {len(failures)} problem(s) in {len(files)} files")
        return EXIT_FAIL
    print(
        f"docs_lint: {len(files)} tracked Markdown files and "
        f"{len(referencing)} tracked files, no problems"
    )
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
