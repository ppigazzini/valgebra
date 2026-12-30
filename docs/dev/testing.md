# Testing

Correctness here is checked against the **denotation**, not against itself. A
test that asserts the validator agrees with the validator proves nothing about
what a schema means.

## Two suites in one directory

`tests/` holds two kinds of file, and only one of them says anything about the
library. Most exercise valgebra. The rest read *this repository* -- its
configuration, its gate scripts, its documentation, its CI workflows -- and
answer for the project rather than for the product. They carry the `repository`
marker:

```bash
pytest -m "not repository"   # the product suite
pytest -m repository         # the project's own audit
pytest                       # both, which CI's floor leg runs
```

The split is worth drawing because a repository check counted as a product test
makes the library look tested by work that never touched it.

It is not a line between needing the checkout and not needing it. A product test
that holds the library to a claim the tree writes down -- a page's table, the
variants of the IR, the stub's signatures -- reads both. So the product suite
runs from a checkout with the library installed beside it rather than built
from it, which is how every release lane runs it against the wheels it built.

The marker is not maintained by hand. A test file that never imports `valgebra`
exercises nothing and must carry it; a marked file that *does* import valgebra
is a product test the marker would silently drop. `test_suite_partition.py`
reads both facts from the syntax and fails either way round, so a new file lands
on one side the day it arrives. It also names every product module that reads
the tree, with what it reads, from the module's import of `_tree`: a product
test that starts reading a page arrives there with no row.

## What the suite shares

A few modules under `tests/` hold no tests. Each says one thing that many tests
would otherwise say again, and a copy is how the first one drifts.

- **`_tree.py` is where the checkout is.** It names the root, the workflows and
  the core's `ir.rs` and `kind.rs`. It parses a workflow once per run and gives
  every caller a copy of its own, and `runs` gives the shell of every step, so
  a flag quoted in a comment is not a lane passing it. `variants` reads a core
  enum with one pattern, so every table held to `Schema`, `Constraint` or
  `Kind` is held to the same variants. `load_script` imports a gate script the
  way it runs, with `scripts/` on the import path; `scripts` lists every script
  but the shared module; and `lay_script` copies one into a tree of a test's
  own, with `_lib.py` beside it. `test_suite_partition.py` refuses a module that
  finds the checkout from its own file.
- **`_toml.py` parses TOML on every interpreter the suite runs on**, through
  `tomli` where `tomllib` is not there yet.
- **`_reason.py` is what a ledger's written reason is held to**: a sentence,
  and not a placeholder.
- **`_deferred.py` holds the classes whose annotations are strings**, because
  `from __future__ import annotations` applies to a whole module.
- **`_edges.py` holds the edges of the scalar kinds**: `nan`, the infinities,
  `-0.0`, the integers at the ends of the carriers, two newlines and a lone
  surrogate. The denotation, law and subtyping suites ask every relation of
  them beside their own values and their draws. A shared spread is a shared
  blind spot, so it holds only what each of those suites would otherwise copy,
  and each keeps the values its own schemas are built from.

Two more are refused, each by a test:

- **One table of representatives.** Two ledgers each hold a dictionary named
  `REPRESENTATIVES`, and they mean different things. The closure ledger's are
  the algebra's named representatives, such as `Nothing`, `Bool` and
  `Intersection`, each with the derivation it stands for. The relation
  ledger's are one schema per variant, the pairs it decides. That second table
  also differs from the node matrix's on purpose. The node matrix's
  intersection, `int & ~str`, is the set `int`, and the relation ledger
  refuses two columns that are one set:
  `test_the_representatives_are_that_many_different_sets` fails on a merged
  table.
- **A `_floor.py` of named release gates.** A name such as `needs_313` can
  stand in for a `skipif` decorator, but not for an `if sys.version_info >=
  (3, 13):` block guarding an import. `test_floor_names.py` reads the
  comparison itself, so an import under `if HAS_313:` reads as one the floor
  makes, and
  `test_no_module_reads_a_name_outside_the_releases_that_have_it` fails. The
  decorators would still go one at a time when the floor moves, because
  `test_version_gates.py` refuses a gate with no lane below it, so a name
  would save the move nothing.

## The layers, and what each can see

| Layer | Judges | Blind to |
|---|---|---|
| Denotation oracle | the walk, against an independent Python predicate over generated values | what the generator does not draw |
| Model oracle (Rust) | the IR, the constructors' normal form and the decision procedure, against a value model | the walk — the core cannot see Python |
| Differential | the walk, against pydantic-core and jsonschema | the fragment where the semantics deliberately differ |
| Boundary | the claims about *why* a check-only tool differs from a parser, as verdicts against pydantic | anything the two libraries answer the same way |
| Metamorphic | the JSON path against the object path; fast mode against explain mode | a defect both sides share |
| Algebra laws | every claimed equivalence, against membership | a law nobody thought to claim |
| Completeness ledger | that the procedure *decides* an enumerated relation | a relation nobody enumerated |
| Completeness probe | that every `False` has a value witnessing it | a gap no value in its universe can expose |
| Metamorphic gate | every membership and every decision against the last release, each schema's emptiness by both spellings: no value moves, no answer is lost, turned or raised, and `is_empty` proves empty no set the relation refutes below `nothing`; in the bench lane, no decision ten times slower than the release's past 50 ms | a shape its corpus does not compose |
| Snapshots | error messages and `repr` | whether the message is *right* |
| Fuzzing | panic-freedom, idempotence, the order laws | anything outside the budget |

The denotation oracle is the load-bearing one: it shares none of the validator's
frontend, so an agreement is evidence rather than a tautology.

## Enumerating and searching are not the same instrument

Read the "blind to" column of the ledger row again: *a relation nobody
enumerated*. That is not a small gap. Every layer above it shares a version of
it, and they share it at once:

- the algebra laws assert soundness, which inspects a `True` and has nothing to
  say about a `False`, so a relation wrongly answered `False` is examined by
  nothing;
- the ledger holds what a human wrote down, so a rule nobody thought of has no
  entry to fail;
- a mutation sweep changes code that **exists**. A missing arm is not a mutation
  of anything, so an adequacy figure of any size says nothing about it;
- a fuzz law that hardcodes an atom where a property is meant confirms the rule
  using the rule.

So a missing rule is invisible to all of them together, with every gate green.
`tests/test_completeness_probe.py` is the
direction none of them face. It takes a wide value universe, and for each pair
the procedure answers `False` it looks for a witness — a value in the subtype and
outside the supertype. **No witness means the relation looks true and the
procedure did not see it.** That is a suspected gap, and suspected is the honest
word: the universe is finite, so the result is a ledger to read rather than a
verdict to trust.

The lesson generalizes past this procedure. An enumerated list can only confirm
the rules it was built from. When the failure you fear is *a rule nobody wrote*,
no list will find it — only a search will.

## Two directions, always

Every list in this repository that could rot is held to the tree in **both**
directions, because a hand-written list satisfies the direction it was written
for and misses the other. The ledgers:

| Ledger | Holds |
|---|---|
| `tests/test_lane_coverage.py` | every gate script runs in a lane; no excuse is stale |
| `tests/test_mutation_scope.py` | every binding file is swept or excluded by name |
| `tests/test_sweep.py` | every sweep of `ci.yml` is started by `scripts/sweep.py` |
| `tests/test_sweep_skips.py` | every `SWEEP-SKIP` mark is skipped; every skip is marked |
| `tests/test_build_surfaces.py` | every manifest is a workspace member or a named detached surface |
| `tests/test_crate_attributes.py` | every crate root forbids unsafe code |
| `tests/test_harness_conditionals.py` | every `cfg(feature = ..)` site is test-only, or named |
| `tests/test_contract_inventory.py` | every gate script has a contract row; every row names a real source |
| `tests/test_pgo_training.py` | every shape the comparison and instruction gates measure is trained by the profile's workload, or named with what no call reads |
| `tests/test_completeness_probe.py` | every suspected completeness gap is accepted with a reason |
| `tests/test_completeness_ledger.py` | every relation the procedure must decide is decided; every relation it declines is still declined |
| `tests/test_suite_partition.py` | every test file is a product test or a marked repository check |
| `tests/test_metamorphic_gate.py` | every relation the metamorphic gate holds can be driven to fail |
| `tests/test_required_jobs.py` | the merge gate requires every job the workflow defines, every supported interpreter runs on every event, and every sharded sweep divides by the shards its matrix runs |
| `tests/test_changelog_ledger.py` | every `feat`/`fix` commit since the last release is on the changelog roll |
| `tests/test_closure_ledger.py` | every schema variant is a generator, a representative, or a marker |
| `tests/test_local_gate.py` | every merge-gate step is planned by the local gate or excused by name |
| `tests/test_commit_messages.py` | no commit message names the internal working area or a package built on valgebra |
| `tests/test_clock_ledger.py` | no test measures time except the three that argue for it |
| `tests/test_lane_interpreters.py` | no lane installs an interpreter without naming it |
| `tests/test_feature_lanes.py` | every crate feature runs in a test lane or is excused by name |
| `tests/test_version_gates.py` | every release a version gate names has an enforced lane on each side |
| `tests/test_doc_examples.py` | every python example in a tracked page is run or marked with a reason |
| `tests/test_doc_example_checkers.py` | every checker diagnostic on a published example is expected with a reason |
| `tests/test_code_table.py` | every failure code is a name the table declares, and every name is used |
| `tests/test_cited_commits.py` | every commit a tracked file cites is one a clone can reach |
| `tests/test_fuzz_lane.py` | the fuzz soak names its ceilings, forks its batches, and fails with them |
| `tests/test_floor_names.py` | every typing and enum name read at import time, and every stdlib module imported, exists on the floor |
| `tests/test_module_placement.py` | no inline test module is longer than a screen |
| `tests/test_proptest_seeds.py` | every persisted proptest seed sits beside the property tests that replay it |
| `tests/test_suite_installs.py` | every suite apart from dev installs the test group at the lock's versions |
| `tests/test_api_names_in_docs.py` | every method a user page names on a validator is one it has |
| `tests/test_theory_ledger.py` | every load-bearing theory result names a test, and every name is one; the rows that read the argument itself skip where it is absent, which is every lane |
| `tests/test_use_case_ledger.py` | every public name and every error code is named by the suite, or accepted with a reason |
| `tests/test_bound_ledger.py` | every declared bound is driven by a test, or accepted with a reason |
| `tests/test_coverage_scope.py` | every coverage lane names its scope, and the scope is the tree's |
| `tests/test_typed_consumer.py` | every public name is put through `assert_type` by the typed consumer |
| `tests/test_checker_readings.py` | every reading the checkers do not share is held per checker by a fixture |
| `tests/test_frontend_refusals.py` | every frontend refusal message is matched by a test, or accepted with a reason |
| `tests/test_pytest_sweep_scope.py` | every file the sweep excuses to pytest is examined under pytest |
| `tests/test_relation_ledger.py` | every ordered pair of schema variants is decided or declined with a reason |
| `tests/test_form_ledger.py` | every form the schema-language pages tabulate is driven by a test |
| `tests/test_surface_outcomes.py` | every outcome the binding's docstrings name is asserted by a test |
| `tests/test_citation_ledger.py` | every citation is a label the theory page tables, at a number its paper prints |
| `tests/test_boundary_ledger.py` | every entry of the published decidability boundary is driven by a test, in every spelling it names |
| `tests/test_constraint_matrix.py` | every constraint is driven against every kind, narrowing it or refused |
| `tests/test_python_lifecycle.py` | every supported interpreter is one CPython's calendar supports today |
| `tests/test_release_smoke.py` | every wheel the release builds is loaded, its ends tested; PyPy's is plain |
| `tests/test_release_matrix.py` | every classified release has a wheel or a named gap, and what ships has a lane |
| `tests/test_sdist.py` | the source distribution carries every build input and nothing else |
| `tests/test_notices.py` | every crate linked into a wheel has its notice in the wheel |
| `tests/test_oracle_ledger.py` | every question the core asks the oracle is on the decision page, and every reading that refutes |
| `tests/test_module_direction.py` | the definition, the term and the membership walk import nothing from the structural procedure |
| `tests/test_refusals_ledger.py` | every refusal on the architecture page names a test that holds it, every holder beside them is named by one, and the modules that import each other are the cycles it admits |
| `tests/test_memo_placement.py` | every table keyed by a goal in the coinductive procedure says how it reverts |
| `tests/test_workflow_actions.py` | every toolchain a workflow installs comes from the rustup wrapper |
| `tests/test_workflow_syncs.py` | every sync, cargo build and maturin reads the lock; every run runs on the sync |
| `tests/test_ledger_plants.py` | every ledger fails on the defect it exists to catch |

Each declares itself with a `LEDGER:` marker, and `scripts/docs_lint.py` holds
this table to those markers both ways, so a ledger added without a row fails
rather than passing quietly. No page states how many there are: a count in
prose is a second copy of this table, and the lint does not keep one.

**Which interpreter reads them.** A ledger is a repository check: it reads the
tree, the workflow and the scripts, none of which answers differently by
release. So one leg of the python matrix reads the audit, the **floor**'s, and
it is the leg the audit needs. `test_changelog_ledger.py`,
`test_commit_messages.py` and `test_cited_commits.py` read the history back to
the last release tag, and `actions/checkout` takes one commit and no tags, so
that leg takes the whole history, and its name says so; the two checks in
`test_mutation_scope.py` that list the mutants a sweep is offered need
`cargo-mutants`, which the same leg installs. The audit is most of what the
suite costs -- 313 of 385 seconds, measured on one interpreter -- and its
answer is the same on every leg, so one leg reads it rather than every leg the
matrix runs.

A few checks read the interpreter running them as well as the tree, and those
are the exception. `test_floor_names.py` holds its table to the running
release, `test_compare_ratchet.py` names the running build in a fingerprint,
and the pages written in 3.12 syntax are parsed by `test_doc_examples.py`, and
read by mypy in `test_doc_example_checkers.py`, with a grammar the floor does
not have. They carry the `interpreter` marker as well, and every leg reads
them. `test_suite_partition.py` holds that a repository check reading
`sys.version_info`, `sys.implementation` or `sys.stdlib_module_names` carries
it, and a plant whose every tripped check carries it runs where they do.
`scripts/gate.py` builds the floor beside the caller's interpreter and runs the
product suite and the marked checks on it, which is what a leg other than the
floor reads.

**And two directions no runner can read at all.** The theory ledger holds the
tracked page to the maintainer's working notes, and the citation ledger holds a
numbered result to the paper on the shelf; neither the notes nor the shelf is
in the distribution, so both directions stand down in every clone but the
author's. They fail where the notes are at hand and the one they read is not,
since a note renamed or moved would otherwise stand them down there too
(`working_note` in `tests/_tree.py`). A check that stands down everywhere it
runs is a check nobody runs, so those two run in the working tree before a push,
as `AGENTS.md` lists, where what they read is present. What that buys is bounded
and worth saying plainly: the page and the notes are held together on one
machine, and a green matrix says nothing about them.

The last is a ledger over the rest, and it exists because reading a
ledger cannot tell you whether it can fail. A filter of the shape `X and not
X` selects nothing on any workflow, so an assertion over it passes on any tree,
including one that breaks the claim, and reads exactly like one that checked
something. `tests/test_ledger_plants.py`
plants the defects the ledgers exist to catch: a schema variant in no column, a
gate script in no lane, a job the merge gate does not require, a `feat` commit
off the roll. Each is planted in a throwaway clone of the working tree, the
tests the plant names are run there, and each must **fail by name**: a ledger
file holds several independent assertions, and a plant that trips the first
says nothing of the rest. Every test function of every ledger file is named by
a plant or excused with its reason -- it builds the violating input itself, it
holds an answer of the installed extension, which no edit to the clone's source
moves, or it reads notes a clone does not carry. A ledger with no plant fails
the list, so the next one arrives with the evidence that it works.

**Every suite runs in parallel.** Each suite a workflow runs starts a worker a
core, `-n auto --dist worksteal`, and `tests/test_required_jobs.py` holds the
flags: a suite in one process holds a runner of four cores for the time of one.
Work stealing rather than fixed shares, because one test runs a hundred times as
long as another. Two tests may run at once, so none shares a file, a port or a
module name with another; the audit's plants each run in a clone, and a worker
clones the tree once and repairs its own copy between plants. The same flags run
it locally:
`PYTHONWARNDEFAULTENCODING=1 pytest -m repository -n auto --dist worksteal`,
the variable being what turns the encoding warning on in a worker.

`tests/test_node_matrix.py` is the same shape one level in: it reads the `Schema`
variants out of the IR and fails when one carries no row, so the universe is
derived from the tree rather than restated.

Each ledger asserts it read something. A check over an empty universe passes
having checked nothing, which is worse than a bare failure.

## Where a test module lives

A test module that is more than a screen long sits in a **sibling file**, not in
the file it tests: `decision.rs` declares `#[cfg(test)] mod tests;` and the body
is `decision/tests.rs`. It is still a child module -- it reaches private items
through `use super::*`, which an integration test in `tests/` cannot -- and it is
still compiled only under `cfg(test)`, so nothing about the shipped build
changes.

What changes is reading. A module holding more assertions than code makes a
reader looking for the subtype rules scroll past them to find the rules, and
makes a bound something to tell apart from a test fixture by its indentation.

**A screen is a hundred lines**, and `tests/test_module_placement.py` holds the
rule to that number. It needs one: a bar stated in prose and held by nothing
drifts a module at a time, and the file that owns the count is the test rather
than this page. The bar is generous, and the modules under it stay where they
are: a module short enough to read past is in nobody's way. What the bar catches
is the drift, one case at a time, until a file is mostly not the thing it is
named for.

**A module's seeds move with it.** proptest persists the seed of a failing case
at the path of the source file whose `proptest!` block drew it, under
`proptest-regressions/`, and replays the seeds at that path before it draws. So
moving a module moves its seed file to the sibling's path --
`proptest-regressions/decision/tests.txt` for `decision/tests.rs` -- or the
seeds are replayed by nothing. `tests/test_proptest_seeds.py` holds every seed
file to a property test beside it.

**A module imports at its top only what every lane's interpreter ships.** PyPy
has no `_tracemalloc` and no `gc.set_threshold`, so a test reading CPython's
allocator or its collection thresholds imports the module inside the test its
`skipif` stands down. Imported at the top, the module fails to collect on the
PyPy lane, and every test in it goes with it at exit 2:
`tests/test_walk_edges.py`'s transient row is the shape.

Every check that tells a test file from a shipped one asks one predicate,
`is_test_module` in `scripts/_lib.py`, which reads the declaration the way Rust
does -- the `#[cfg(test)]` on the `mod NAME;` in the file's parent module --
rather than a naming convention: `tests.rs` is a name a shipped module could
take, and a corpus could take any other. So `tests/test_mutation_scope.py` does
not ask a test module to be swept, and `tests/test_harness_conditionals.py` does
not read a feature gate inside one as reaching production. The coverage lanes
take a filename pattern and cannot ask, so `tests/test_coverage_scope.py` holds
each lane's pattern to the predicate's answer, in both directions.

## The binding's own corpora

`cargo test` cannot reach the binding without an interpreter, so the files
where a mistake changes what a schema means carry their own corpus under the
`interpreter-tests` feature, which links an embedded Python.

**Where they run.** Every `ubuntu-26.04` leg of the `python` matrix runs them,
against the interpreter that leg installs, and `tests/test_feature_lanes.py`
holds the rule that puts them there: a feature a crate declares is passed to a
`cargo test` by some lane that is not itself a measurement, or it is excused
there by name. A feature driven only by a measuring lane is one whose stale row
reddens the lane whose job is to print a percentage, while
`cargo test --workspace` stays green on every operating system and says
nothing.

Running them against **every** supported interpreter rather than one is what a
corpus of live objects is for: a `typing` member arrives in a release, and the
floor is where the tree finds out. The corpora name `typing` members and
syntax that releases after the floor add -- 3.12's `type` aliases and 3.13's
`warnings.deprecated` among them; below the release a row needs, the interpreter
answers `AttributeError` or a `SyntaxError` the row does not expect. So a row
states the release it needs as `Since(n)` -- the one spelling the corpora use
for one -- and stands down below it, which is the `skipif` the Python suite
writes one layer up.

**A row that reads what a process has imported runs in a process of its own.**
The interpreter keeps a module it imported for the process, and the frontend
holds `typing_extensions` once it finds it loaded, so a row asking what a form
reads where that module was never imported cannot share a process with the
rows that import it: it answers either way, by the order the rows ran in.
`rusty_fork_test!` runs such a row in a child process of the test binary,
`typing_unpack_reads_where_typing_extensions_was_never_loaded` among them, as
the Python suite runs one through `sys.executable` in a subprocess.

**On CPython 3.15, two corpora can hang each other's first imports.** The defect
is the interpreter's, and 3.15.0rc2 has it: resolving a `lazy import`
(`_PyImport_LoadLazyImportTstate`) holds the interpreter's global import lock
while it waits for the module's own lock, and a thread running a module's body
needs that global lock for every import the body makes (`_imp.acquire_lock`).
`importlib` detects a cycle among module locks only, so a thread resolving a
lazy import of a module that a second thread is importing for the first time
waits on the second for good, and the second waits on it. `typing` holds
`annotationlib` as `lazy import annotationlib` and resolves it in `NamedTuple`'s
and `TypedDict`'s metaclasses, in `get_type_hints` and `_eval_type`, in its
protocol hooks and in the module `__getattr__` that serves `ForwardRef`;
`dataclasses` and `inspect` import `annotationlib` eagerly. So two test threads
whose first Python stands on either side -- one corpus defining a `NamedTuple`,
another importing `dataclasses` -- hang the binary at no CPU, with no frame of
the extension on either stack. Filtered to that pair,
`annotations_as_written_are_the_hints_get_type_hints_returns` and
`a_builtin_base_holding_no_annotations_is_not_asked_for_them` in
`crates/valgebra-py/src/build/tests.rs` hang nine runs in ten on 3.15. The same
two module sources started together on two threads of a plain interpreter, with
no valgebra loaded, hang sixteen runs in twenty on 3.15, four in ten on 3.15t,
and none on 3.14, which has no lazy imports. The whole binary on four cores
hangs in none of twenty, because a test that imports `annotationlib` reaches the
interpreter before the pair meet. The matrix step's five-minute `timeout` is
what turns a hang there into a failing step rather than a canceled job.

A hung binary is this defect when one thread's native stack holds
`_PyImport_LoadLazyImportTstate` and another's `_imp_acquire_lock` or a module
lock's `acquire`, and then it is the interpreter's before it is the change's:
run the same filter on the base, where it hangs the same. A filtered run of the
corpora on 3.15 takes `--test-threads=1`. Reading the stacks takes a tracer the
kernel admits: with `ptrace_scope` at 1, `gdb -p` refuses a process that is not
its child, so the binary runs with a preloaded library whose constructor calls
`prctl(PR_SET_PTRACER, PR_SET_PTRACER_ANY)`, and `gdb -p <pid> -batch -ex
"thread apply all bt"` reads it. `faulthandler.dump_traceback_later` gives the
Python frames of the plain-interpreter reproduction. What the frontend does
about the race, and the part of it a program keeps, is on [the frontend
page](frontend.md#what-a-parametrized-form-says).

**A corpus module is named by the test that reads it.** `PyModule::from_code`
runs its source in the `sys.modules` entry of the name it is given when there
is one, not in a module of its own, so two tests that build a module under one
name rebind each other's classes. On a free-threaded interpreter the two run at
once, and one test's pooled class stops being the class of the instances it
reads next. Two tests sharing one module therefore pass on one test thread
and fail at several on 3.14t. A helper that builds a module takes the name from
its caller.

A release written onto a row is a claim about the lanes, and
`tests/test_version_gates.py` holds it to them: each release a gate names has a
lane below it, where the guard is taken, and an **enforced** lane at or above
it, where the guarded code runs. A gate above every lane is code that runs
nowhere and passes; one below the floor is a guard always taken; and a gate
whose only interpreter above it is a prerelease leg is a gate nothing enforces,
since such a leg runs under `continue-on-error`. The same ledger refuses
a corpus that compares `version_info` for itself, because a release spelled any
other way is one it cannot read -- which would reopen the hole a file down.

The **walk** carries a value corpus in
`crates/valgebra-py/src/check/walk/interpreter.rs`, a child module of `walk.rs`.
Every case runs in **both** the fast and the explaining mode with the two
required to agree, and with the violation count asserted where it distinguishes
the modes. A corpus driven only fast leaves half of every composite unobserved.
Beside it, `crates/valgebra-py/src/check/walk/memo_tests.rs` holds the walk's
memo to the walk without it, answer for answer and violation for violation in
every mode inside the bounds, and the definitions a walk enters to a count
linear in the value's depth. A test that reads a value at the bounds runs the
shallow checks first -- at least one entry a level, a stop found again on a
chain ten deep -- and the test of a room's two counts fills the trail to nine
short of its bound rather than nesting a dict a hundred deep, so a sweep that
disables the memo reads a failure rather than a walk that does not end.

A reading the walk chooses for its cost answers as the reading beside it does,
so no case of the corpus tells which one ran, and a mutant that sends a value
to the other passes every one. Each such site notes the reading it took in
`crates/valgebra-py/src/check/walk/taken.rs`, behind a `cfg(test)` at the site,
so the shipped extension carries none of it, and
`crates/valgebra-py/src/check/walk/taken_tests.rs` holds each value to the
reading chosen for it: a list read through a snapshot at each end of the band
the running interpreter compiles and in place one past it, a `dict[str, int]`
by the loop written for it, a parsed object by its record's plan or by a search
as the record's width says, an explained record holding exactly its keys
without the scan for undeclared ones, the readers of the index's readings asked
only where the index holds one, and a kept list's scalars by their type.

The **frontend** carries an annotation corpus in
`crates/valgebra-py/src/build/interpreter.rs`: a table of annotations as a
caller writes them beside the schema each must build, spelled as that schema's
render, plus the refusals and the message each carries. It exists so the
frontend can be swept: pytest exercises those files thoroughly and a mutation
harness cannot observe pytest, so without the corpus every mutant of them reads
as a survivor. It reads a marker by *attribute* rather
than importing `annotated_types`, because an embedded interpreter starts on the
base prefix and sees no virtual environment -- which would make the corpus depend
on how the harness was launched.

The **oracle** carries a question corpus in
`crates/valgebra-py/src/oracle/interpreter.rs`: one row per question
`LeafRelations` asks, each handing the oracle two pool slots or a class and a
kind and reading the `Option` it answers. It exists for the reason the
frontend's does, and its number is the sharpest of the four: without a corpus
the only Rust rows reaching that file build the pool and read it back, so a
sweep reports most of `oracle.rs` as surviving.
`scripts/mutation_baseline_walk.json`, the baseline of the sweep that examines
`oracle.rs`, records what survives with the corpus in place.

What it deliberately does not do is compile a schema and ask `is_subtype_of`.
That is what the decision suite in `tests/` does, and a Rust row shaped the same
way would prove the decision rather than the answer the decision was made from,
leaving the same mutants alive. The distinction matters most for the third
answer: `None` is "this oracle cannot read that", which the core folds
conservatively, and `false` is a refutation it may act on — so every row that
expects a decline says so rather than reading it as a negative.

**Equality** carries a corpus in `crates/valgebra-py/src/equality/interpreter.rs`,
for the half of `==` and `hash` a pure-Rust test cannot reach: a schema's
leaves name their constants by pool slot, and the comparison reads through the
slot to the pooled object. Its rows build two validators whose constants pooled
in different orders and hold them equal, put a constant at a different slot on
each side inside every node that holds another, and hold the hash blind to the
slot and to an order the schema does not carry.

That feature enables an embedded interpreter for the test binary and nothing
else: all its sites are inside test modules and the shipped wheel is built
without it. **An option that exists only because the project has a harness is a
defect** — it makes the tested build differ from the shipped one, and every gate
passes on the difference because the tests run one build and the wheel is
another.

`tests/test_harness_conditionals.py` holds it: a `cfg(feature = ...)` on a
production path fails, and a ledger entry naming a feature the manifest no
longer declares fails. The ledger is empty, which is the claim. An option that
is neither allowed nor banned is a decision nobody has made.

## Property depth

The Rust suites run at the library default locally and deeper on the merge gate;
the Python suites take a per-profile example count. Both knobs are set in the
workflow and `tests/conftest.py` — read them there.

`tests/conftest.py` sets no hypothesis deadline, and says why: the job timeout is
the bound. Every job carries one.

**`ci`, `matrix` and `nightly` name their own randomness; `dev` inherits it.** On a
runner Hypothesis makes its own `ci` settings -- derandomized, no database --
the default a registered profile inherits, so a deep profile that names neither
replays the same examples every night. `ci` and `matrix` are derandomized on
purpose, so a red merge gate is the same red on a re-run; `nightly` draws at random and keeps what fails in `.hypothesis/examples`,
which the nightly lane restores before its deep suite and saves after it, red or
green, so a kept failure is replayed first on the next night; a red night also
uploads it. `tests/test_property_profiles.py` reads each profile in a child
interpreter with `CI` set, where the inheritance happens, and the lane's steps
around the deep suite. It also holds the deep suite to every file a property is
drawn in: a file the nightly lane does not name asks only the merge gate's
derandomized examples, the same ones on every push -- which would leave out the four
properties that hold the walk to pydantic-core and jsonschema, which the deep
suite asks with the oracles installed and required.

**A budget beside a property is a fraction of the profile's.** A
`max_examples` written as a number draws that many under every profile, so
the nightly asks it what the merge gate asks, so a budget beside a property
is written as a fraction of the profile's, as the refinement leaves of the
denotation suite take a tenth. `tests/test_property_profiles.py` refuses a
number there, spelled
as a literal or as a module constant.

## What a use case is, and how many there are

"Every use case is covered" is a claim only once a use case is a thing something
can count, and neither of the obvious candidates is one. A line count says a line
ran, not that anything checked what it did. A list written beside the code grows
a row when a reader remembers to.

So the universe is **derived from the tree**, in products, and each product has a
ledger that holds it in both directions:

| Product | Derived from | Covered means | Held by |
|---|---|---|---|
| every schema node, in every walk mode | the `Schema` enum in `ir.rs` | the node is driven through each entry point and the answer asserted | `tests/test_node_matrix.py` |
| every public name a caller reaches | the type stub the package ships | the product suite *names* the cell, read from the syntax tree with the prose cut | `tests/test_use_case_ledger.py` |
| every error code a report can carry | the walk that writes them | the same: the suite names the code | `tests/test_use_case_ledger.py` |
| every result, obligation and deviation the design rests on | `theory.md`'s tags, with the debt it admits recorded | a `HELD-BY:` names a test that fails when the sentence is false | `tests/test_theory_ledger.py` |
| every `SOURCE:` line, against the argument it quotes | the argument, which the distribution does not carry | the quotation is found where the line says it is -- **on a clone that has the argument only**, so these rows skip in every lane and run on the maintainer's gate | `tests/test_theory_ledger.py` |
| every refusal the frontend writes | the error constructors in `build*.rs` | a test matches the message the constructor writes | `tests/test_frontend_refusals.py` |
| every code a report can carry, in both modes and on both paths | the same walk | the code is driven at that mode and on that path | `tests/test_error_matrix.py`, held by `tests/test_use_case_ledger.py` |
| every ordered pair of schema variants | the `Schema` enum in `ir.rs`, one representative each | the pair is proved, refuted with a value the walk checks, or declined with a reason | `tests/test_relation_ledger.py` |
| every form the schema-language pages tabulate | the tables in `guides/schema-language.md` and `guides/refinements.md` | the form is accepted with its `repr` and a member, or refused with the refusals ledger's pattern | `tests/test_form_ledger.py` |
| every entry of the published decidability boundary | the three lists in `explanation/decidability.md` | a decided entry is driven to its answer, a conservative one to `undecided`, an undecidable one to its refusal or its atom | `tests/test_boundary_ledger.py` |
| every constraint, against every kind a base's values have | `Constraint` in `ir.rs` and `Kind` in `kind.rs` | the constraint narrows the base, with a value it holds of and one it does not, or the build is refused with the words naming what the base cannot answer | `tests/test_constraint_matrix.py` |
| every outcome a method's docstring names | the binding's `Raises:` blocks | the call sits inside a `pytest.raises` for it, read from the syntax tree | `tests/test_surface_outcomes.py` |
| every code under every location shape | the error-model page's location grammar, over the code table | the code is driven at that shape in both modes with the path segment asserted | `tests/test_error_matrix.py` |
| every declared bound | every file-scope integer `const` a crate chooses, the scan `scripts/docs_lint.py` holds the bounds table to, less the rows that table kinds "not a bound", and the three the stub exports | a test names it by identifier or by a `# BOUND:` marker, or it is accepted with a reason | `tests/test_bound_ledger.py` |

The number is computed rather than written down, and where this page repeats
one, a test holds the copy to the computation. A cell with no test fails; a
cell a test cannot reach is accepted with a reason, and a reason for a cell that
*is* reached fails too, so an excuse cannot outlive the gap it excuses. The
"covered" column is the third direction, and the reason each row needs its own
words: reaching a node is not asserting its answer, naming a method is not
driving its documented failure, and a pair of variants is covered by a
*witness* or by a reason, never by silence. A table that said only "a test
touches it" would report every product above as one claim, and be wrong about
all but one of them.

A cell is covered when a test *does* something with it, not when a paragraph
mentions it: the search runs over the code with the comments and docstrings cut,
and reading it with them in must find no cell the tighter reading misses. A test
that cannot spell a cell's name claims it with a `# USE-CASE:` marker instead,
and a marker naming no cell fails -- rare by design, because a marker is
bookkeeping a reader keeps true and a name in the code is not.

The largest is the public surface and the error codes together, and the lane
prints them **apart**, because one figure over two products hides which of the
two is growing. The public surface counts the operator surface too -- the
dunders the stub declares behind `in`, `|`, `==`, `hash`, `copy` and `pickle`
-- each reached only where the suite writes the operator:

| Product | Cells | Named | Asserted | Empty, with a reason |
|---|---|---|---|---|
| every public name a caller reaches | 36 | 36 | 36 | 0 |
| every error code a report can carry | 41 | 36 | 36 | 5 |

**Named and asserted are two different claims**, and the ratio the lane prints
is the second. A cell is *named* when the suite spells it, which is what a
search over the source can see and is satisfied by a call whose result nothing
reads. It is *asserted* when it appears inside an `assert` or a
`pytest.raises`, which is the suite saying what the cell answers. Reporting
only the first counts a name the suite never asks a question about, which is
the half a mention count cannot see; the two figures are printed apart, so the
day they part is a day the page shows it.

**And a cell is read by its receiver, not by its word.** A method is a call on
a receiver, an attribute is a read off one, and a read off the name a
`pytest.raises` block binds is pytest's exception rather than the cell: the
word `value` is on every line that catches an error and names
`ValidationError.value` on almost none of them, and a search over words
would report the attribute as asserted by the whole suite. The reading is the
syntax tree's, so `caught.value.code` counts `code` and not `value`.

Every empty cell is a **code**, and splitting the figure is what makes that
readable: five are arms no schema a caller can build reaches, and the sixth is
`validation_error`, the exception's type name carried where a report is built
from no violation at all -- a code the walk can write, however much the name
reads like a class. The public surface has none: every name the stub ships is
named by the suite, so a single total would have reported a gap against the
product that does not have one. `scripts/use_case_ledger.py` prints those
figures and `tests/test_use_case_ledger.py` holds this table to them, so the
page is what fails on the commit that adds a name -- where an approximation of
the two figures added together could not fail at all. What the *ledger* holds is
still a floor rather than a count: the universe grows with the tree, and a test
pinning the total would fail on the commit that adds a name rather than on the
one that leaves it unreached.

**The outcomes a method documents are a product of their own.**
`tests/test_surface_outcomes.py` reads the binding's `Raises:` blocks — every
`(method, exception)` pair the doc comments promise — and holds each to a test
that puts the call inside a `pytest.raises` for it, read from the syntax tree
rather than from the text. That is the half the name ledger says it cannot see,
for the one outcome a derivation can name: a documented failure nobody drives is
how a page promises a `TypeError` while the suite calls the method only on
values that succeed. `BaseException` is read as the top of the exception
lattice, because a docstring saying it means whatever signal reaches the caller
and the suite drives the concrete ones.

What a ledger cannot see is the half that matters most: naming a method is not
asserting its documented outcome, and reaching a node is not checking every
answer it gives. That is what the matrices beside them are for — the node matrix
runs each node through every entry point the stub declares
(`_ASKED_ENTRY_POINTS` in `tests/test_node_matrix.py`), and `test_error_contract.py` holds
each promise the error model makes at each site that makes it. The ledger's job
is narrower and nothing else does it: a name the tree grows and the suite never
mentions, which is the state every one of them starts in.

**The denotation oracle reads every case at the boundaries.** It pairs a drawn
schema with an independent predicate and checks a drawn value, and a boundary
reached only by the draw is one the suite reaches on some runs and not others:
over six hundred draws, three of five boundary kinds never appear. So
each case is checked against a fixed spread as well -- `nan`, the infinities,
`-0.0`, the ends of the integer carriers, a newline in text and in bytes -- and
a disagreement about one of those is a failure rather than a flake.

**The set representations' laws are one body.** `descr/lattice_tests.rs`
states them once: both operations idempotent, commutative and associative, each
absorbing the other and distributing over the other, and a set and its
complement disjoint, covering, undone by a second complement and related by De
Morgan both ways. Each representation's suite asks that body with its own
operations and its own reading of one set -- equality where its form is
canonical (the word automata, the descriptors), agreement over a universe of
values where a bound or a polarity gives one set two spellings -- so no
representation is held to fewer laws than another. A law with a term that
refused past a bound is not asked, since a bound may turn an answer into a
refusal and never into another answer; the canonical representations hold, in
rows of their own, that a refusal is the same in both orders.

**The lattice laws draw their schemas rather than sampling a list.** A law held
over a fixed spread of atoms and containers is a law about that spread. The
strategy builds around a drawn element, so a refinement can sit inside a list,
and it reaches three shapes the list never had: a refinement, whose meet
compares constraints rather than kinds; a class, whose membership is
`isinstance`; and a fixpoint, which the descriptor cannot hold, so every law
over one is decided by the rules. The witness spread carries the boundaries a
drawn value reaches only by luck — `nan`, the infinities, `-0.0`, the ends of
the integer carriers, and a newline.

**And each case runs under the allowance a relation builds its difference
under.** A law asks the descriptor operations directly, where a relation asks
them through `decision`, and the operations hold no ceiling of their own: each
lattice's width bound refuses a result too wide to represent and says nothing
about how long reaching a narrow one may take. So a law without an allowance
costs whatever its draw asks, and a suite whose cost is a property of its draw
is one the sweep cannot be sized against -- a mutant's timeout is a multiple of
the baseline's test time, so a baseline free to move between runs makes every
verdict in the shard a statement about the seed rather than about the mutation.
The laws that read a refusal as a skip arm one per case through `budget::law`,
over whole descriptors in `descr/tests.rs` and over each lattice in its own
`tests.rs`, with three exceptions that run unarmed: the lattice laws over
`descr()` and the lattice and complement laws over the sequence automata
(`descr/symbolic/tests.rs`). Each reads a refusal in the shared body as a skip,
so what one of their cases costs is a property of its draw; the descriptors'
law also compares the two orders' refusals, which an allowance spent by the
first order could part, so arming it is not a one-line change.

**A bounded shrink is the other half and does not stand in for it.** Each law
block bounds `max_shrink_time` so a broken invariant cannot outlast a sweep,
which is what a *failure* costs; the allowance is what a *passing case* costs.
The two come apart under a mutation that deletes a pruning shortcut: every case
grows dear and none of them breaks, so there is no failure to shrink, and a
mutant the sweep cannot finish returns no verdict at all --
`scripts/mutation_gate.py` reads that as a rig fault rather than as a survivor,
which is the one outcome a sweep cannot ratchet. To see what an unarmed law
costs under such a mutation, run one:

```bash
python scripts/sweep.py --local cargo mutants -p valgebra-core -j 2 --timeout-multiplier 20 \
  -F 'MapLattice<G>::complement'
```

## What is not tested here, deliberately

**Denotation preservation is not re-checked in the fuzz targets.** They assert
procedure-agnostic laws — panic-freedom, reflexivity,
the top and bottom bounds, equivalence as mutual inclusion, and the order's
five characterizations (`check_the_order_s_characterizations` in
`fuzz/src/lib.rs`), never one spelling proved and another refuted — over the **full**
IR, including the opaque fragment a value oracle cannot model. `decision_oracle`
asks them again under a pool drawn beside the schemas (`fuzz/src/world.rs`),
which answers the literal, bound and class questions as the interpreter would,
and adds the one law between two oracles: an inclusion proved knowing nothing
of the pool is never refuted knowing it, nor the other way round. Membership
preservation is oracle-tested over the decidable fragment in the core law suite.
Duplicating it in the fuzzer would only cover the sub-fragment its wide generator
is built to exceed.

**A table with no fixpoint is asked for panic-freedom alone.** The laws are
about the sets a schema denotes, and a definitions table denotes them only when
every definition is contractive, the condition the types of a theory of
recursion meet by definition [LN26, Def. 2.1]. The generator also draws
`d0 = d0`, or two definitions naming each other with no constructor between,
and every producer of a table refuses those (`recursive` and a PEP 695 alias
ask `Schema::occurs_unguarded_under`). Over `d0 = d0` the rules read `~d0` as
empty and as the universe at once, and not below `int`, which is no defect
where no set is there to be wrong about. So both checks in `fuzz/src/lib.rs`
ask the relations over such a table, kept from the optimizer, and assert no law
of it (`every_definition_is_contractive`;
`a_table_with_no_fixpoint_is_asked_no_law` holds it).

**Completeness is held by what is known, not by what is drawn.** A pair drawn at
random has no known answer, so its `undecided` cannot be told from a gap. Three
things are known: a relation true by construction, which the ledger asserts
decided; a `False` with no witness in a universe, which the probe reports; and
the answer the last release gave, which the metamorphic gate holds without
knowing whether it is right. The last is the one that sees an answer lost on a
shape nobody listed as a relation -- as far as its corpus reaches. The rules that
read a meet are where answers move, so the corpus composes them: guarded records
nested four deep, a recursive record met with a closed one, a meet of two unions,
a literal set met with a complement. Beside them it asks, as written, the pairs a
change since a release regressed on: a tuple and a record against the corners
that cover them, two discriminated unions, a list against a union of length
bounds, a guarded record against the complement of a record.

**Another language's type system is not a differential oracle.** Elixir's
`Module.Types.Descr` decides the same algebra over BEAM values, where a boolean
is an atom rather than an integer and nothing is a class, a refinement, a
pattern or a length bound. A lane asking it needs a translator from Python's
values into the BEAM's -- a second model that must be right before any
disagreement means anything -- and its answer is about a different set. The
procedure is judged against its own denotation instead: the value model, the
witness each refutation stands on, and the enumerated universes.

**The stack a walk needs is the shipped build's, not a development build's.**
`maturin develop` builds without optimization, and there a walk to the depth
bound needs 1.5 to 1.9 MiB of native stack on Linux, against the 1 MiB thread
[the limits page](../guides/limits.md) promises for the wheels. A test that runs a
deep walk on a thread of its own overflows that thread on a development build.
The suite runs on the main thread, which has 8 MiB on Linux and macOS; the
Windows rows build at `opt-level=1`, where every walk to the bound in the suite
passes on 800 KiB, since uv's Windows interpreter reserves 2,000,000 bytes.

## The limit

**Adequacy is measured per harness, and every file has one.** Two of the three
sweeps run `cargo test`, so a survivor of either is a gap in the *Rust* corpus:
that is the reason a swept binding file carries a corpus of its own. The seven
files the extension is the only caller of carry no corpus -- `errors.rs` and
`validator.rs` hold a few unit rows of their own -- so a `cargo test` sweep over
them measures the harness more than the tests, whatever the Python suite does.

The third sweep is those seven files, with a test command that loads the
extension. `crates/valgebra-py/tests/pytest_sweep.rs` rebuilds it from the
mutated copy and runs the Python suite against it, so a mutant one of them
carries is caught by that suite or by nothing, and the survivors are ratcheted
against a baseline of their own. Their scope is held rather than excused:
`tests/test_pytest_sweep_scope.py` holds the two configurations to a partition
of the binding, so a file excused to the suite and examined nowhere
fails.

**What a coverage figure leaves over, and why.** Reading the annotated report
for the core's shipped scope leaves **under a hundred** statement lines no
test executes, and they are three kinds rather than a backlog. The figure is
rounded on purpose: an exact one is right for a day and no gate reads it, and a
page carrying a number nothing holds is wrong the day the number moves. Take the
reading in a fresh `CARGO_TARGET_DIR` -- a profile merged against objects
from an earlier tree reports lines as unreached that are not -- and the
per-file floors in `scripts/branch_coverage.json` are the figures a gate does
hold.

- a `debug_assert!(false, ...)` and the `return` beside it. Each states an
  invariant a *constructed* value cannot break -- the guards leaving a state
  cover the letters, two components of one kind meet -- so the arm is reachable
  only from a table built by hand, and a test that built one would be asserting
  about a value the tree cannot produce;
- the arms past a width bound. A union too wide to rebuild is a shape the
  representation refuses, and driving one means building it, which the same
  bound refuses first. `budget::under` reaches some of them by shrinking the
  allowance instead, which is how the map lattice's declining verdict is
  driven, and the rest are the same arm one representation over;
- an arm only the binding reaches. A label a report carries, a path segment a
  key renders into: the core writes them and the Python suite reads them, so
  the *line* runs on the other side of the boundary from the crate whose figure
  this is.

**A branch the caller already answered is not a fourth kind.** A reflexivity
check whose caller returns on schema equality one frame up, a region comparison
its caller makes four lines above, the arm of a search for a class the guard
beside it matches: they read like the first kind and are not -- an invariant a
*value* cannot break is a line worth keeping, while a question answered one
frame up is a line to delete. What separates them is whether the answer comes
from the shape of the data or from the shape of the call, and the second is
closed by deletion rather than by a test.

None of the three is closed by a test worth writing, and saying so is what
separates them from lines a test can reach: a table over the node set closes a
file's worth of those at once, because they are reachable and nobody asked.

**Some arms only a free-threaded interpreter reaches, and no lane measures
one.**
The walk snapshots a container and compares the snapshot against what it read,
because the container can move underneath the reading -- and under a global
interpreter lock another thread cannot be the one that moves it. Three tests
skip for that reason -- five items, since the one about a container written
underneath a walk is parametrized over the shapes that can move -- the arms they
would drive sit in the sequence and record walks,
and the binding's coverage lane runs on a single-threaded release. So those
arms are executed on the free-threaded legs of the python matrix and *measured*
nowhere: the figure the lane prints is a figure about the interpreter it ran on.
Naming that here is the honest reading, because the alternative -- a second
instrumented build per push -- buys a number for arms the matrix already drives.

**A coverage floor is read with its scope or it misleads.** The Python package
floor covers the re-export package, which is a hundred-odd lines; the extension
the Python suite exercises is Rust and is measured by the other two lanes.

Those two measure the code that **ships**. The core's
property suites and the binding's four interpreter corpora are compiled into
their crates because they reach private items, so a coverage report counts
them — and a corpus is a table and a loop, so it runs by construction, arrives
at full coverage, and lifts the figure for the code around it. Counted, the
corpora would be nearly half the lines the binding's figure is computed over, so
both lanes exclude them, and `tests/test_coverage_scope.py` holds that scope to the corpus
files the tree has, in both directions.

**A coverage figure read from a shared target directory is not the lane's, and
the difference can be one file.** `cargo llvm-cov` merges the profile against
every instrumented object the directory holds, and an object built from an
earlier tree maps zero counts onto code whose body has changed since: a shared
directory can read `decision.rs` about half covered, with hundreds of its
regions landing on doc-comment lines, blank lines and `use` items -- lines no
program executes -- where a fresh `CARGO_TARGET_DIR` reads the same file at 99%.
Each lane runs `cargo llvm-cov clean --workspace` before it measures
(`.github/workflows/ci.yml`), and a figure taken by hand is taken in a fresh
`CARGO_TARGET_DIR`; [the tooling and CI page](tooling-ci.md) names the tell.

A difference of that size in a **total** is indistinguishable from a real hole
of the same size, and neither figure alone settles which it is. What settles it
is the per-file column: a file whose zero-count lines are comments has a mapping
artifact, and a file whose zero-count lines are statements has untested code.
So the rule is to compare *a file's* figure between the two runs and read the
annotated report for that file, never to compare totals -- a total absorbs the
artifact and the hole equally well, and says the same number for both.

**And one floor per file beside the scope-wide one.** A total absorbs a hole
the size of a file: half of the decision procedure going unreached moves a
scope-wide figure by about the width of the tolerance any figure carries
between machines, so the two readings are indistinguishable in a total and only
one of them is a defect. `scripts/branch_coverage.json` therefore records a
region floor per file beside the branch figure, ratcheted the same way, and a
file that loses its tests fails under its own name. Both directions: a floor
for a file the measurement no longer carries fails too, since a scope that
quietly stops measuring a file would otherwise read as a file that never
regressed. `test_every_file_that_runs_carries_a_floor` holds the recorded names
to the core's files, so a file added with no floor fails where it is pushed and
not at night.

And a nightly lane counts the **arms**. A region is a span the compiler emits,
and a two-armed branch inside one span contributes one region — so the core's
branch figure reads several points under its line and region figures on the same
files, and those points of arms sit under a floor both other figures pass. The
line and region floors are the `rust coverage` job's in `ci.yml`, and the branch
floor is `scripts/branch_coverage.json`'s. `cargo llvm-cov` has no
`--fail-under-branches`, so the number is recorded in
`scripts/branch_coverage.json` and ratcheted the way the mutation baseline
ratchets survivors: measured, compared, and moved up with the measurement and
never ahead of it.

Each lane enforces a **region** floor beside its line floor. A line counts as
covered when any part of it ran, so a branch with two arms on one line passes
having taken one; a region does not, and on the shipped scope the binding reads
several points lower in regions than in lines. The floor that notices an
unreached arm is the region one.
