# AGENTS

valgebra is a Rust-core Python library for runtime validation, and an algebra of
sets. A schema denotes a set of values: Python's objects are the universe it
reads, and JSON's, TOML's and an array's are sets inside it. Validation is
membership testing on the object the caller already holds — zero-copy,
zero-coercion. Schemas compile once into a Rust validator tree that the hot path
crosses into exactly once per call.

It is not a faster pydantic. pydantic and msgspec own parse-and-ingest; valgebra
owns check-and-contract. Keep that framing in code, docs, and commits.

**The algebra is minimal, and that is the definition rather than a preference.**
The node set is a **generating set plus named representatives** (beside the two
build markers, `Ref` and `SelfRef`, which denote no set of their own): a generator
denotes a set no combination of the others reaches, and a representative denotes
one they do reach, kept because the normal form has to name it — `A & ~A` folds
to *something*, and `Nothing` is what it folds to. A proposed node is one of
those two or it does not go in, and the case for a generator must be that the
domain is unreachable without it. Convenience, a downstream user's wish, and
"the code nearly does it already" are the same argument wearing three hats, and
none of them is the test. `tests/test_closure_ledger.py` holds every variant to
one of the columns, and every representative to the derivation it stands for.
[The schema IR page](docs/dev/schema-ir.md) states the test and the
three arguments that look like they pass it and do not.


## Read first

[docs/dev/](docs/dev/README.md) is the developer documentation set: one page per
zone of the source, each the live claim about it. Read the page that owns the
zone you are changing before changing it, and fix that page in the same commit.

| Changing | Read |
|---|---|
| what a schema means | [The schema IR page](docs/dev/schema-ir.md), [the type design page](docs/dev/type-design.md) |
| what is decidable | [The decision page](docs/dev/decision.md) |
| an annotation form | [The frontend page](docs/dev/frontend.md) |
| what a value matches | [The walk page](docs/dev/walk.md) |
| an error or a code | [The errors page](docs/dev/errors.md) |
| a gate or a lane | [The tooling and CI page](docs/dev/tooling-ci.md), [the testing page](docs/dev/testing.md) |
| whether new work is a recipe, a frontend form, a decider or a node | [Where new work goes](docs/dev/architecture.md#where-new-work-goes) |
| whether the algebra may gain a node | [The schema IR page](docs/dev/schema-ir.md) |
| code that implements a paper's result | [Citing a paper](docs/dev/writing.md#citing-a-paper), [the theory page](docs/dev/theory.md) |
| a release, from its first commit to its advisory | [The releasing page](docs/dev/releasing.md) |
| any prose at all | [The writing page](docs/dev/writing.md) |

[The glossary](docs/dev/glossary.md) defines the words this project
uses without stopping to define them, and collects the ones that collide with an
unrelated sense used nearby, where both senses are live. It owns that list;
counting it here would be a second copy that drifts.

## Setup

```bash
uv sync                 # resolve and install dev dependencies into .venv
uv run --no-sync maturin develop --uv   # build the Rust extension into the
                                        # venv (rerun after any change under
                                        # crates/)
```

Stable Rust (edition 2024, MSRV 1.88) and `uv` must be on PATH.


## Build Health Gate

A change is not done until every command exits 0 on the GitHub CI lanes, which do
the heavy lifting: a push runs them, and a local run is the important subset of
them, below. Trust exit codes, not log text — a process can print progress and
then fail. If a gate cannot run, say so and list what was checked instead. The
list is the one `CONTRIBUTING.md` carries under
[The gate](CONTRIBUTING.md#the-gate), which owns it: a command added there
belongs here in the same change, and `tests/test_build_surfaces.py` holds the two
fences equal.

```bash
cargo fmt --check
cargo clippy --all-targets --all-features -- -D warnings
# The workspace links libpython: a virtual environment's interpreter is not on
# the default loader path, and a test binary that cannot find it does not start.
# `scripts/gate.py` sets the same two variables for the steps it runs.
export PYO3_PYTHON="$(uv run --no-sync python -c 'import sys; print(sys.executable)')"
export LD_LIBRARY_PATH="$(uv run --no-sync python -c 'import sysconfig; print(sysconfig.get_config_var("LIBDIR"))'):${LD_LIBRARY_PATH:-}"
cargo test
cargo check --manifest-path fuzz/Cargo.toml --all-targets
uv run --no-sync python scripts/docs_lint.py
uv run --no-sync maturin develop --uv   # after any Rust change
uv run --no-sync ruff check . && uv run --no-sync ruff format --check .
uv run --no-sync ty check
uv run --no-sync python -X warn_default_encoding -m pytest
```

**Every `uv run` carries `--no-sync`**, and [The gate](CONTRIBUTING.md#the-gate)
says why. Sync deliberately -- `uv sync --locked` -- and build after it.

**Locally, run the important subset, never the whole suite.** While a change is
made, `pytest` runs the files that test what it touches -- the suite of the
changed module, the ledgers that read a changed file, the doc-example checkers
for a changed example -- and `cargo test` the corpus or the named tests that
hold the changed code. The whole suite is too slow to run on every change, and
the owner's push runs it on GitHub CI: the product suite on every interpreter
the matrix names, the repository audit on the floor's; a red lane there is read
and fixed in the commit that caused it.

**An iteration takes minutes, not hours.** While the code is still changing,
run only fast tests: `cargo test -p <crate> --lib -- <filter>` on one
interpreter, and the pytest files that hold the change. The heavy instruments
-- a PGO wheel build or a timed comparison, `scripts/perf_gate.py`, coverage,
the corpora across interpreters -- run once, on the final code, and only the one
the change needs: the instruction gate for a hot-path change, a mutant planted by
hand against the named tests for new logic. A question about generated code is
answered from its assembly or one cachegrind count, not a gate run per variant.

**The mutation sweeps run on GitHub, never while a change is made.** A push sweeps
the functions it changes and the night sweeps every one, so no change waits on a
sweep here, before a commit or before a push. `scripts/sweep.py` exits 2 off GitHub,
and a bare `cargo mutants` stops too. Where a lane is red, read its survivors in its
log, write the tests they ask for, and run those mutants alone with `--local` to see
them caught: [the mutation ratchets](docs/dev/tooling-ci.md#the-mutation-ratchets)
gives the commands.

**Work on one interpreter locally, the one `.venv` holds.** Another is for fixing
a lane that failed on it, and only that lane's failed command runs there.

**Before a push, run what a lane fails on in seconds,** on the tip, after the last
commit, in `ci.yml`'s own spelling, since a narrower one is not the same check:

```bash
cargo fmt --all --check
cargo clippy --locked --all-targets --all-features -- -D warnings
cargo clippy --locked --all-targets -- -D warnings
cargo clippy --locked --lib --all-features -- -D clippy::indexing_slicing -D clippy::unwrap_used -D clippy::expect_used
RUSTDOCFLAGS='-D warnings' cargo doc --locked --workspace --no-deps
RUSTDOCFLAGS='-D warnings' cargo doc --locked --workspace --no-deps --document-private-items
uv run --no-sync python scripts/docs_lint.py
uv run --no-sync ruff check . && uv run --no-sync ruff format --check .
uv run --no-sync ty check
PYTHONWARNDEFAULTENCODING=1 uv run --no-sync python -m pytest -n 8 -m "repository and not interpreter"
```

Beside them run the changed code's own tests, and after a change under `decision`
or `descr` the core's, `cargo test -p valgebra-core --lib`, and
`scripts/metamorphic_gate.py --against` a recording of the last release's wheel,
which times a decision against that release before a push does.
`tests/test_theory_ledger.py` and `tests/test_citation_ledger.py` read the working
notes, which no runner holds, so the run above is the only one of their directions
that read them.

**Do not run `scripts/gate.py`, the whole suite, a whole-window sweep, coverage or
the suites across interpreters locally.** They are the lanes', and the push runs
them. A green `gate.py` says nothing of what it excuses, the free-threaded
interpreters, the bench lane, the wheels and the sweeps among them, and it costs
forty minutes. Push, and read the lanes. Stop anything local that was gating a
push once that push is made. A red lane is repaired by running the one command
that failed, as `ci.yml` spells it, and reading the rest off the run.
`scripts/gate.py --list` answers which steps a lane holds.

**A cut follows [The releasing page](docs/dev/releasing.md), from
[Before the bump](docs/dev/releasing.md#before-the-bump) on**, every step in its
order. Performance is read for the code the window changed and for no other. A
push, a dispatch, a tag and an advisory each wait for the maintainer's word,
given for that one.


## Layout

- `crates/valgebra-core/` — pure Rust: schema IR, validator tree, error model.
  No PyO3 here.
- `crates/valgebra-py/` — PyO3 bindings; built as the `_valgebra` extension.
- `python/valgebra/` — the importable package. `_valgebra` is private; import
  from `valgebra`, never `valgebra._valgebra`.
- `tests/` — pytest suites.

Style, naming, and formatting are enforced by ruff, clippy, and ty — follow
their output rather than restating rules here.


## Project Rules

These are the invariants tooling cannot enforce. Each pairs a prohibition with
what to do instead.

- **An uncertain change does not land.** If it is not settled that a change is
  correct, it does not go in — not behind a flag, not "to be reviewed later",
  not as a small fix while passing. There is no state between refused and
  landed, and a change whose justification is still being argued is refused.
  Write it up with the test it fails; the write-up is the deliverable.

- **A refusal is written down where the next proposal starts.** A reason that
  lives only in a review comment gets re-litigated by the next reader, who is
  usually the same agent a week later. `docs/dev/schema-ir.md` holds the
  refused algebra changes, `docs/dev/frontend.md` the refused frontend ones,
  each with the test it fails rather than a verdict.

- **Analysis is not authorization.** A request to review, audit, measure or write
  a report is a request for a document. It does not license a commit to this
  tree, a dependency bump, or a "small fix while I was in there". Propose the
  change in the document — the diff belongs in the report as a candidate, and
  the decision belongs to whoever asked. A report that books its own unreviewed
  edits as progress is measuring itself.

- **Write the denotation before the combinator.** A new schema construct must
  state, in the same change, which set of values it accepts. Do not land
  a combinator described only as "works like some other tool".

- **Argue from the theory, never from a package built on valgebra.** Docs,
  comments, tests, the changelog and commit messages name no such package and take
  nothing of one as evidence: not its schemas, its studies or its figures. A gap
  or a defect found through one is written as the sets it is about and the result
  that settles it, cited from [the theory page](docs/dev/theory.md), and measured
  on a shape this tree holds. A library compared with valgebra to explain it and a
  test oracle are named freely. [The writing rules](docs/dev/writing.md#the-rules)
  state it whole.

- **Check a claim about meaning where meaning is written.** What a node denotes
  is its doc comment in `crates/valgebra-core/src/ir.rs`. A `Validator` probe
  shows what the walk does, and the two can agree by accident — a node that
  refuses a value for its carrier looks exactly like one refusing it for its
  structure. Never argue from behavior, or from what the implementation
  computes internally, to what the algebra denotes.

- **Prove laws, don't assert them.** Any claimed algebraic equivalence
  (associativity, De Morgan, top/bottom identity, the folds a constructor
  applies) ships with a property test — proptest on the Rust side, hypothesis on
  the Python side. Do not document a law without covering it.

- **Keep the hot path Rust-only, and allocation-free except where a measured
  reading pays for its own storage.** `validate` and `is_valid` check
  membership of the actual object; they do not coerce it or return a copy of
  it. A reading that allocates for itself — the list snapshot, on the
  interpreters where an owned element costs more than the copy — names the
  allocation and its measurement at its site, and
  [the walk page](docs/dev/walk.md) says which readings do. When a
  value must be returned after checking, use the explicit `ensure` (or `load`
  for JSON) mode. User predicates and custom types run as a documented
  Python-callback slow path — name it as such, never let it become a silent
  fallback on the default loop.

- **Cross the Python/Rust boundary once per call.** Push tree walks, key
  lookups, and bound checks into the Rust validator tree. Do not add Python work
  inside the per-element validation loop.

- **Prefer ecosystem crates over custom Rust.** Reach for PyO3, jiter, and
  rustc-hash first. If you write custom core Rust anyway, record why in
  the same change. Never add ruff or ty crates as dependencies — they are design
  references only.

- **Never vendor oracle or reference source.** pydantic-core, ruff, and ty
  source does not enter this tree; they are design references only. Pull any
  comparison oracle in as a pinned dev dependency rather than copying it.

- **Use plain names that shadow none of a caller's.** An export is not named
  for a builtin (`compile`, `filter`) or for a standard-library name a caller
  imports bare (`time`, `date`), since `from valgebra import *` would shadow
  it; name it for the set it builds, as `union` and `instance_of` are. ruff's
  flake8-builtins rules, which `select = ["ALL"]` turns on, refuse the builtin
  half over the package and its stub: an export (A001, A004) and a parameter
  (A002). The standard-library half is a reviewer's. A method may carry its
  domain's word, since attribute lookup reads no caller's name.

- **Write American English, names included.** `behavior`, `normalize`,
  `color`, `analyze`, `labeled`, `canceled`: in prose, comments, messages,
  identifiers and file names, as Rust's standard library states for its own
  (RFC 1574) and CPython, pydantic, mypy, ruff and ty write theirs. Rename a
  British name with every citation of it in the change that finds it; what the
  rename costs the push sweep is reported, never a reason to keep it. The one
  spelling kept is a name another system owns: GitHub Actions' job status
  `cancelled`. `scripts/docs_lint.py` refuses a British word anywhere in a
  tracked file but the lint and its test, which spell the words to forbid them,
  a name read a word at a time.

- **Lead every example with the typing-annotation form.** Show a valgebra
  combinator only for what annotations cannot express. Examples run as written
  with full imports, or are labeled planned.


## Commits

Conventional commits, body wrapped at 80 columns. Describe the system as it
stands after the change in authoritative mood — not "added X" or "this commit".
No meta commentary. No references to gitignored files, and none to a package
built on valgebra: the message argues from the theory.

```
feat: short imperative summary

Authoritative body wrapped at 80 columns describing what the system does
now, not the act of changing it.
```
