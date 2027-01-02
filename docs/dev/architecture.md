# Architecture

Two Rust crates and a Python package. This page owns the split between them, the
direction their dependencies run, how a value and a pair of schemas pass through
them, the invariants every zone keeps, every bound, and the designs refused for
the shape of the whole. `ARCHITECTURE.md` at the root is a map onto this page and
the ones beside it, and carries no claim of its own.

## The zones

| Zone | Owns | Page |
|---|---|---|
| `crates/valgebra-core/src/ir.rs`, `ir/` | the schema IR: the node set, what each node denotes, the sharing of nodes built alike (`ir/intern.rs`), and the rewrites from one node to another (`ir/transform.rs`) | [The schema IR page](schema-ir.md) |
| `crates/valgebra-core/src/lib.rs` | the core crate's root: the modules it declares, the names the binding imports from it, and the `forbid(unsafe_code)` below | this page |
| `crates/valgebra-core/src/kind.rs`, `verdict.rs`, `oracle.rs` | the value-universe partition, its region summary, the two three-valued answers, and `LeafRelations`, the questions only the host can answer and the default that answers none — the frame both deciders and the constructors read | [The decision page](decision.md) |
| `crates/valgebra-core/src/carries.rs` | whether the values a base admits can answer a constraint: the one rule the frontend refuses a refinement by and the laws' generator draws its refinements by | [The frontend page](frontend.md) |
| `crates/valgebra-core/src/pattern.rs` | a pattern's text read as its tree, once for the walk's program and the deciders' automata, with the one class `regex-syntax` negates wrongly written so that it reads it right | [The walk page](walk.md) |
| `crates/valgebra-core/src/decision.rs`, `decision/` | the structural rules: subtyping, equivalence and disjointness in the file, emptiness and the constructor rules one module each beside it | [The decision page](decision.md) |
| `crates/valgebra-core/src/descr/` | the set representation: one component per kind, each closed under the three operations. `lower.rs` maps a term to a set and holds the build's `Bounds`; the components are `integers.rs` and its span arithmetic (`interval.rs`), `floats.rs`, `regular.rs` for the two word kinds, `records.rs`, `maps.rs`, `sets.rs` and `symbolic.rs` for the sequence automaton, `classes.rs` for the class atoms; `lines.rs` is the per-kind normal form they share, `automaton.rs` the state bound and the walks the two automata share, `polar.rs` the union of summands under a polarity that a lattice built from parts holds its set as, `values.rs` the `T⊥` a key or attribute holds, and `budget.rs` what a build may spend | [The decision page](decision.md) |
| `crates/valgebra-py/src/build.rs`, `build/` | typing annotations and native forms into the IR: the dispatch, the pool and the guard in the file, the marker protocol in `build/refine.rs`, what a class declares in `build/classes.rs`, the typing introspection in `build/generics.rs`, and the regex forms the two engines read as two languages, refused in `build/dialect.rs` | [The frontend page](frontend.md) |
| `crates/valgebra-py/src/check.rs`, `check/` | the membership walk: the aggregator that re-exports it in `check.rs`, the dispatcher in `walk.rs`, the leaves in `walk/scalar.rs`, the containers in `walk/record.rs` and `walk/sequence.rs`, what a refused value's tags say of a union in `walk/tags.rs`, the per-validator precompute in `check/index.rs`, and in `check/pattern.rs` a pattern's program, built for whether a whole text matches. `check/ctx.rs` holds the read-only context a walk threads, its two depth bounds and the trail that refuses a cyclic value; `check/violation.rs` builds the structured failure a walk records, whose type is `crates/valgebra-core/src/violation.rs` | [The walk page](walk.md) |
| `crates/valgebra-py/src/input.rs` | the `Value` the walk runs over: a borrowed Python object or a borrowed parsed JSON value, and the decoders that turn a caller's `str` or `bytes` into one — which is what keeps the two input paths membership-equivalent by construction | [The walk page](walk.md) |
| `crates/valgebra-py/src/constant.rs` | what makes two Python objects one constant: the key a pool finds a slot by, the comparison `==` makes through two pools and the digest `hash` feeds, which name the same constants | [The frontend page](frontend.md) |
| `crates/valgebra-py/src/equality.rs` | `==` on two validators, read through the constant pools rather than slot for slot: whether two schemas *are* the same set, which is what the constructors settle and not what the decision procedures prove | [The schema IR page](schema-ir.md) |
| `crates/valgebra-core/src/violation.rs`, `codes.rs` | the structured failure a walk records, and the codes a node reports that the binding's walk reports too, spelled once | [The errors page](errors.md) |
| `crates/valgebra-py/src/errors.rs`, `errors/`, `exception.rs`, `codes.rs`, `panics.rs`, `render.rs` | the Python exception, named in the leaf `exception.rs` and raised from a `Violation` by `errors.rs`; the text a message writes for a value, in `errors/summary.rs`; the failure codes the walk writes, named once in `codes.rs`; the panic of a refused allocation, read in `panics.rs` and raised as `MemoryError` by `errors.rs`; and the annotation render | [The errors page](errors.md) |
| `crates/valgebra-py/src/oracle.rs` | the binding's half of `LeafRelations`: the questions the core cannot decide alone — whether a literal belongs to a set, whether two sets of constants share a value, how two bounds order, what an enumeration lists | [The decision page](decision.md) |
| `crates/valgebra-py/src/finite.rs` | a relation from finitely many constants, read where the rules decline, before the readings past them: the subject's values built as Python objects, at most `FINITE_VALUES` of at most `FINITE_PARTS` parts each, and the supertype walked on each, a proof where no atom of it runs code a second call may answer differently; and the bounds a pair holding such code is read between | [The decision page](decision.md) |
| `crates/valgebra-py/src/difference.rs` | a refutation from a value of the subject outside the supertype, searched for in both spellings at once where the rules and the finite reading decline, before the readings past the rules: within `DIFFERENCE_STEPS` steps and `DIFFERENCE_DEPTH` containers, the one value found walked through both sides, and refuting where the subject admits it and the supertype refuses it, where every atom of both walks alike | [The decision page](decision.md) |
| `crates/valgebra-py/src/difference/numbers.rs` | the numbers a set of goals leaves, read of the goals once as one range with a sorted list of ranges out of it, and a candidate of the search looked up in it: a goal it does not read is asked of the candidate, and the value found is walked whole, so what it reads wrong costs an answer and gives none | [The decision page](decision.md) |
| `python/valgebra/` | the Python half of the package: `__init__.py` re-exports the extension's names and is what `import valgebra` costs, `_markers.py` defines `Regex`, the one refinement marker neither typing nor `annotated_types` provides, `_items.py` defines `ErrorItem`, the type of a report's items, read when a caller asks for the name because it needs `typing`, and `_valgebra.pyi` is the stub `stubtest` holds against the built extension | [The frontend page](frontend.md) |
| `crates/valgebra-py/src/validator.rs` | the compiled `Validator`: the object a caller holds and every method on it, the three construction limits, and `checked`, which refuses a schema past them and prunes the definitions nothing reaches | [The frontend page](frontend.md) |
| `crates/valgebra-py/src/lib.rs` | the module: what the extension exports, the three set combinators (`union`, `intersection`, `complement`), the `recursive` fixpoint, `instance_of` for a class alone, and the two lattice bounds `anything` and `nothing` | [The frontend page](frontend.md) |
| `crates/valgebra-py/src/workload.rs` | the instruction gate's instrument: the shapes `scripts/perf_gate.py --binding-*` measures, which no caller reaches and no suite runs, so coverage and the mutation sweep skip it by name | [The tooling and CI page](tooling-ci.md) |

`scripts/docs_lint.py` holds the table to the tree: a production source file
under `crates/*/src` that no row names fails, as does a row naming a path the
tree does not hold, and a row naming a directory owns every file below it.
A file's page is the one a change to it fixes in the same commit.

`crates/valgebra-core` is pure Rust. `crates/valgebra-py` is the PyO3 binding.
`python/valgebra/` re-exports the compiled extension and adds one marker class,
`Regex`, beside it.

## The direction

`valgebra-py` depends on `valgebra-core`. `valgebra-py` builds as a `cdylib`, the
extension the wheel ships, and as an `rlib` for its own
`crates/valgebra-py/examples/binding_workload.rs`
(`crates/valgebra-py/Cargo.toml`); no other crate depends on it.

```mermaid
flowchart TB
    subgraph PY["crates/valgebra-py -- the PyO3 binding"]
        direction LR
        BUILD["build.rs<br/>annotations into the IR"]
        VAL["validator.rs<br/>the compiled validator"]
        WALK["check/<br/>the membership walk"]
        ORACLE["oracle.rs<br/>implements LeafRelations"]
    end

    subgraph CORE["crates/valgebra-core -- pure Rust, no pyo3"]
        direction TB
        DECISION["decision.rs, decision/<br/>the structural rules -- asked first"]
        DESCR["descr/<br/>the set representation -- asked where the rules decline"]
        IR["ir.rs<br/>the node set and what each denotes"]
        FRAME["kind.rs, verdict.rs, oracle.rs<br/>the partition, the two three-valued answers,<br/>and the questions only the host answers"]
        DECISION -->|"asks only where its own rules decline"| DESCR
        DECISION --> IR
        DESCR --> IR
        DECISION --> FRAME
        DESCR --> FRAME
    end

    BUILD --> IR
    VAL --> DECISION
    WALK --> IR
    ORACLE -.->|"answers the questions only Python can:<br/>a class, a constant, an ordering"| FRAME

    classDef frame fill:#0d47a1,stroke:#90caf9,color:#ffffff
    classDef definition fill:#4a148c,stroke:#ce93d8,color:#ffffff
    class FRAME frame
    class DESCR definition
```

Three edges in that picture are the ones a change has to respect. **The frame
sits below both deciders**, not inside either. **The edge from the rules to the
descriptor runs one way**, and there is no edge back. And the dotted edge is
not a dependency at all -- it is a trait the core defines and the binding
implements, which is how a pure-Rust crate asks a question only Python can
answer.

**Inside the core, the set representation imports nothing from the structural
rules.** The two are sound deciders with partly disjoint reach: the descriptor
builds the set a schema denotes from the term alone and decides every relation
between two sets it builds, and the rules decide by shape, reaching the
recursive schemas, predicates and hooked classes the descriptor cannot build.
The descriptor is what the rules hand a pair they decline, and built from a
rule it would carry that rule's defect into the answer given where the rule
declined. So the frame both read — the `Kind` partition, its `Region` summary,
the `Verdict`/`Relation` answers and the `LeafRelations` questions — sits in
`kind.rs`, `verdict.rs` and `oracle.rs` below the pair rather than inside
either. The reverse edge is allowed and used: `decision.rs` asks
`descr::lower` where its own rules decline. `tests/test_module_direction.py`
holds both halves, and [the decision page](decision.md) says what each decider
reaches.

Where modules import each other, the cycle is named with what crosses it in
`ADMITTED_CYCLES` of `tests/test_refusals_ledger.py`, which fails on a cycle it
does not name and on a named one the tree does not hold. Within the binding,
`crates/valgebra-py/src/validator.rs` and `crates/valgebra-py/src/build.rs`
depend on each other, and that pair is a dependency rather than a placement:
the frontend needs the validator because an already compiled validator is
itself a schema description, and the validator needs the frontend to compile
one. The validator also renders its schema through
`crates/valgebra-py/src/render.rs`, which asks the frontend's `declares_fields`
whether a class declares fields, so the three are one cycle.
`crates/valgebra-py/src/check/walk.rs` calls the violation builders in
`check/violation.rs`, which call back into the walk's `record_if_fatal`. Two
groups sit inside one zone and cross only functions. In `check/walk/`, the
record and scalar walks call each other, and a list's and a mapping's walks
ask the readers of a tree of scalars in `tree.rs`, which read the container
through those walks' own scans and each value through the scalar walk's leaf
test, so the four are one cycle. In `build/`, what a class declares and the
typing introspection. In the core, `ir.rs` folds the complement law through `oracle.rs`,
which reads the `Schema` it is asked about and the `Constants` a lowering is
given, so the term, the oracle and the descriptor's lowering are one cycle,
with the components a lowering builds and the budget they spend, which reads
the allowance `descr/lower.rs` defines. A type the binding's modules share
lives outside the aggregator that re-exports it --
`crates/valgebra-py/src/exception.rs`, `crates/valgebra-py/src/check/ctx.rs` --
so no member imports its parent back and no call site spells a longer path.

In `decision/`, the emptiness rules hand a goal to `decision/held.rs`, which asks
them how many meets are being unfolded to say what an answer rests on. They ask
`decision/readings.rs` for the parts every value of a container holds, and its
readings of a pair ask them for the counts a length bound leaves and a refinement's
verdict. They ask `decision/copies.rs` whether an element holds a value with copies a
set keeps apart, which it reads off their verdict of the element a kind at a time, so
the four are one cycle.

No cycle costs anything the build can see. rustc's compilation unit is the crate,
and the shipped artifact is one `.so` statically linking `valgebra-core`, so at
the granularity the build has this is one node.

## Two invariants the compiler holds

**`#![forbid(unsafe_code)]` in both crates.** Zero `unsafe` blocks, and a future
one fails the build. The security policy's no-unsafe guarantee is a fact of the
compiler rather than a sentence in a document.

**`valgebra-core` has no `pyo3` dependency.** The core owns the IR, its
denotation and the decision procedure, and cannot see a Python object. That is
what lets the decision procedure be tested against a Rust value model with no
interpreter in the loop, and it is checkable in one line of
`crates/valgebra-core/Cargo.toml`.

The second invariant is why the core asks the binding about anything it cannot
decide alone, through the `LeafRelations` trait: a class hierarchy and a concrete
value are Python facts, and the core takes them as answers rather than reaching
for them. [The decision page](decision.md) owns that boundary.

## How a value flows

```mermaid
flowchart LR
    subgraph py["valgebra-py (PyO3 bindings)"]
        direction TB
        FE["build.rs<br/>frontend"]
        CHK["check/walk.rs<br/>membership walk"]
        INP["input.rs<br/>Value: object | JSON"]
        ERRM["errors.rs<br/>ValidationError"]
        REN["render.rs<br/>repr"]
    end
    subgraph core["valgebra-core (pure Rust)"]
        IR["Schema IR<br/>+ denotations + Violation"]
    end

    SPEC["typing annotation /<br/>native form / compiled validator"] --> FE
    FE --> IR
    FE -. interns .-> POOL[("constants pool<br/>literals · classes · predicates")]
    IR --> CV(["Validator"])

    OBJ["Python object"] --> INP
    JS["JSON str/bytes<br/>(jiter)"] --> INP
    CV --> CHK
    INP --> CHK
    CHK -->|fast mode| BOOL["bool"]
    CHK -->|explain mode| VIO["Violation"]
    VIO --> ERRM
    CV --> REN
```

**Compile once.** The frontend (`crates/valgebra-py/src/build.rs`) reads a
typing annotation, a native form (a dict literal as a closed record, a constant
as a typed literal), or an already compiled validator, and builds the `Schema`
IR, interning any literal, class or predicate it references into the constants
pool. `checked` in `crates/valgebra-py/src/validator.rs` refuses a schema past
the construction limits and prunes the definitions nothing reaches, and the
result is wrapped in a `Validator`, which never changes after it is built.

**Validate fast.** Each call crosses into Rust once. The value -- a Python object
or a JSON document -- is presented through one `Value`
(`crates/valgebra-py/src/input.rs`), and one membership walk
(`crates/valgebra-py/src/check/walk.rs`) decides it, in one of the modes `WalkMode`
names: a
*fast* mode that returns a bool and allocates only the storage a reading or the
walk's memo says it needs, each at its site ([the walk page](walk.md)); a
*settle* mode, the fast mode a complement's inner walk runs in, where a stop is
a third value read in Kleene's strong logic; an *explain* mode that builds a
`Violation` with the path, the expected label and a value summary for each
independent failure; the same mode *limited*, which stops once its report holds as many as
the caller asked for; and a *fail-fast* explain mode that builds the first. A
`Violation` becomes the `ValidationError` (`crates/valgebra-py/src/errors.rs`)
that `validate` raises.

`is_valid_json` walks the parsed document in place, and `validate_json` and
`load` walk the Python value the parser builds, so a document gets the decision
and the errors `json.loads` of it would, except where the JSON grammar is
stricter (`docs/guides/json.md`).

The constants pool is one `Vec<Py<PyAny>>` holding four kinds of object — a
literal's constant, a class, a comparison operand, a user predicate — addressed
by four distinct index types. [The type design page](type-design.md) owns why.

## How two schemas are compared

`is_subtype_of`, `relation_to`, `is_equivalent` and `is_empty` take no value, so
they run entirely in the core. Two sound deciders answer them, each in three
values -- proved, refuted, or neither: the structural rules in `decision.rs`
recurse over the two trees, and the set representation in `descr/` builds the
set each schema denotes and asks whether `a ∧ ¬b` admits a value. The rules are
asked first and the descriptor only where they decline, because building a set
costs about two orders of magnitude more than a rule that already answered
(`scripts/perf_gate.py --decision-sets` against `--decision-rules`, one corpus
asked of both); the rules alone reach a recursive schema, a predicate or a
hooked class. A question about a class, a constant or a comparison operand is
asked back through `LeafRelations`, which `crates/valgebra-py/src/oracle.rs`
implements. [The decision page](decision.md) owns the detail and
`docs/explanation/decidability.md` the published boundary.

## The invariants every zone keeps

A change that breaks one of these is a defect, not a trade-off.

- **One walk.** Deciding and explaining are one `member` function parameterized
  by the walk's mode. Where a reading has a reader per mode, a test rather than
  the construction holds the pair to one verdict ([the walk page](walk.md)).
- **One boundary crossing.** Tree walks, key lookups and bound checks run in the
  Rust validator tree, and no per-element Python work is added to the loop. A
  user predicate is a documented Python-callback slow path, never a silent
  fallback.
- **Check, don't parse.** `validate` and `is_valid` check membership of the
  object the caller holds and never copy or coerce it. `ensure` is the
  separate, value-returning mode, and `load` the one for JSON.
- **Immutable validators.** A compiled validator never changes after it is
  built, so one is shared across threads. The extension declares
  `gil_used = false` (`crates/valgebra-py/src/lib.rs`), so a free-threaded
  CPython imports it without re-enabling the GIL, and `tests/test_concurrency.py`
  validates in parallel there.

## One zone a file

**A production file is one zone of the table above, or the readers of one node
family inside a zone, and a test file is the test module of the file that
declares it.** `check/walk/sequence.rs` is the sequences, `descr/records.rs` the
record atoms, `decision/tests.rs` the tests `decision.rs` declares. A file
holding neither is split along what it holds. A file holding one is not split
for its length: the zone table, the mutation sweeps and the per-file coverage
floors each take a file as their unit, so one family across two files is half a
family to all three.

## What the core does not contain

No Python. No coercion: validation is a membership test on the object the caller
already holds, and no value is copied or converted on the accept path. No I/O:
the JSON parse is the binding's, in `crates/valgebra-py/src/input.rs` over
`jiter`, and `crates/valgebra-core/Cargo.toml` carries no parser.

## Where new work goes

Ask in this order and stop at the first row that answers. Each costs more than the one
above it, and each is refused where an earlier row reaches the same thing.

| What it is | Where it goes | What it costs | For example |
|---|---|---|---|
| a set the existing forms reach | a **recipe**: a section of a page, no code | a paragraph, and a block the doc lanes run | a conditional field, JSON's values, an `int` that is no `bool` |
| a set typing syntax spells, which the frontend refuses and the nodes reach | the **frontend** (`build/`) | a form, what it denotes, and a refusal for what it does not name | `np.ndarray[S, np.dtype[T]]` |
| a set the forms reach, which a decider declines | a **decider** (`descr/`, `decision*`), and no node | a reading, its laws, the release differential, a gate shape | a step over floats, a key narrowed by a pattern |
| a set no combination reaches, in the domain | a **node**, by the [admission test](schema-ir.md#whether-to-add-a-variant) | every match over the IR, and the ledgers | |
| another language's schemas | **outside this package**: a frontend over the public surface | nothing here | a JSON Schema document |

**A recipe is the default.** The algebra expressing a pattern is the point of it, so a wrapper
around one line is not shipped: it would be a second spelling to document, test and keep, and
shorter is no reason. A recipe's block runs in the doc lanes, so it stays true, and a claimed law
gets a property test as a node's would.

**A recipe that answers `undecided` names a decider gap, and no wrapper.** The recipe stays as
written and the decider learns the set, so a caller writing plain Python gains the answer too:
JSON's integers are a recipe, the step over floats they read is in the decider, and nothing about
JSON is in the core. A decider change shows who asks, since every gate after it holds what it costs.
A dyadic step asks for a table and 3 of the 243 `multipleOf` in JSONSchemaBench write one, so it
[stays out](decision.md); `0.01`, which no table holds, is 147 of them.

**A value universe is a recipe.** Python's objects are the universe the core reads, and what a
format holds is a set inside it: a set to write and a meet to ask inside, with no crate, trait or
package ([the universes page](../explanation/universes.md)). JSON needs none: its universe is a
recipe and its reader is `input.rs`. An array needs none either, since numpy's generic is a typing
form and an array's other readings are a `Protocol`.

**A schema language stays outside, on three tests.** It has no annotation form for an example to
lead with. Its refusals are a dialect's rather than the algebra's. And its conformance suite would
make each dialect's fix a release of this package. A keyword denotes a set in each universe ([the
universes page](../explanation/universes.md#another-languages-schemas)), so what a frontend needs of
the algebra is one of the rows above, and it is argued there as any other proposal is: from the set
and the result that settles it, never from [who
asked](schema-ir.md#arguments-for-the-carrier-change-and-why-each-fails).

## Every bound, and what holds it

Nothing here is unbounded. A schema is built under limits, a walk descends under
one, a decision spends a budget, and every representation in the descriptor
refuses past a size rather than returning a set it cannot hold. They live across
both crates, so without one list a reader cannot tell a measured bound from a
guessed one, and adding another costs nothing.

The rule is: **no bound without a gate that measures it.** Adding one means
adding a row here and a test that reaches it. The table is held to the tree in
both directions by `scripts/docs_lint.py`, values included, so a number that
moves in the source and not here fails, and a row naming a constant that is gone
fails too.

Each row says which of five kinds its bound is, because they are not the same
sort of thing and only one of them is a defect.

* **limit** -- past it this representation holds no sound answer, so the
  operation refuses rather than approximating. A set too wide is complemented
  into one too narrow, which is why rounding is never the alternative. These are
  the bounds the algebra asks for.
* **shape** -- a bound on a value or a schema a caller wrote: how deep it nests,
  how many members it has, how much of it an error message prints. A caller can
  see these and work within them.
* **debt** -- a budget on *work*, standing in for a termination argument that is
  not written. Each names the work that removes it, and none of them is called a
  limit in the meantime.
* **cost** -- a budget on *work* the procedure finishes without: it terminates
  by an argument written beside the bound, and the bound caps how long a caller
  waits on an input whose finite work is exponential. Raising one decides more
  relations and costs more, as a reach does, but it caps what a reading spends
  rather than what it is given.

* **reach** -- how much of a schema a reading is *given to build from*, rather
  than what it may spend building. Raising one decides more relations and costs
  more; nothing is unsound at any setting, which is what separates it from a
  limit, and no caller writes it, which is what separates it from a shape.

A bound that is `debt` carries the change that retires it in its own doc
comment, and a `cost` carries where its termination argument is written. A
`limit`, a `shape` or a `reach` carries the reason it is where it is.

**A bound that protects the stack is a reading of the shipped wheel on a 1 MiB
thread.** The profile-guided build inlines a walk's arms into frames several
times a plain release build's, so a depth bound is set from the profile-guided
wheel's frames against 1 MiB, the least stack any thread CPython creates has,
and `tests/test_adversarial_bounds.py` runs the deepest walks and relations on a
thread of that size, which the release smoke runs on every wheel it loads. A
plain or unoptimized build fits another figure and is a build nothing ships; a
thread a host starts smaller can overflow before the bound refuses, which
`docs/guides/limits.md` tells a caller.

A row kinded **not a bound** is possible. The scan that holds this table to the
tree reads every file-scope integer constant in a crate's source whose value is a
figure somebody chose, and some of those are capacities rather than bounds -- how
much a buffer reserves up front, how wide a table may be and sit on the stack. The
table carries each with a row saying so, which is cheaper than an exclusion list
nobody maintains and honest about what the rule can see; the kind column is where
a reader sees it without reading to the end of the row. A width read off a
table's length is outside the scan: it is the table's size, in one place.

| where | bound | value | kind | what it stops | what measures it |
|---|---|---|---|---|---|
| `crates/valgebra-py/src/validator.rs` | `MAX_SCHEMA_DEPTH` | `128` | shape | nesting in a constructed schema | `tests/test_adversarial_bounds.py` |
| `crates/valgebra-py/src/validator.rs` | `MAX_DEFINITIONS` | `128` | shape | recursive definitions chained in one schema | `tests/test_adversarial_bounds.py` |
| `crates/valgebra-py/src/validator.rs` | `MAX_SCHEMA_NODES` | `100_000` | shape | a schema that is shallow and exponentially wide, combined in a loop or read from an annotation whose shared parts multiply, which the frontend refuses as it reads | `tests/test_adversarial_bounds.py`, `crates/valgebra-py/src/build/tests.rs` |
| `crates/valgebra-py/src/build.rs` | `MAX_BUILD_DEPTH` | `crate::validator::MAX_SCHEMA_DEPTH + 1` | shape | the frontend descending past what `checked` will accept, so the schema past the bound is built and refused by name | `tests/test_adversarial_bounds.py` |
| `crates/valgebra-py/src/build.rs` | `COMPARED` | `4` | cost | comparing a new constant with each one a pool holds, which grows with the square of their number; past it their keys are read and an index answers | `a_pool_that_reads_no_key_pools_as_one_that_holds_them` in `crates/valgebra-py/src/build/interpreter.rs` |
| `crates/valgebra-py/src/build/generics.rs` | `BY_PAIRS` | `8` | cost | comparing each field's name with every earlier one in a record that holds an optional key, which grows with the square of the fields; past it the names are read through a table | `test_a_field_named_twice_is_refused` in `tests/test_frontend_forms.py` |
| `crates/valgebra-py/src/build/classes.rs` | `MAX_ANNOTATION_DEPTH` | `64` | shape | the walk that decides whether a class's annotations can be read as written overflowing the stack on a nested alias; past it the reading declines and `get_type_hints` answers | `annotations_as_written_are_the_hints_get_type_hints_returns` in `crates/valgebra-py/src/build/tests.rs` |
| `crates/valgebra-py/src/build/generics.rs` | `MAX_QUALIFIER_DEPTH` | `8` | shape | a dict-literal field whose `Annotated` or `ReadOnly` wrapper names itself as what it wraps, so reading through it for a `Required` or `NotRequired`, which the literal refuses, never ends; past it the field is refused as nesting too deep, a finite stack as deep as a wrapper naming itself, rather than built with a qualifier under it unread | `test_a_field_wrapping_itself_is_refused_by_depth` and `test_a_qualifier_past_the_wrappers_read_is_refused_by_depth` in `tests/test_records.py` |
| `crates/valgebra-py/src/build/refine.rs` | `MAX_MARKER_TYPES` | `256` | shape | the per-type cache of which attributes a refinement marker carries growing with a program that builds a marker class per call, since a cache entry keeps its type alive | `tests/test_adversarial_bounds.py` |
| `crates/valgebra-py/src/build/refine.rs` | `MAX_GROUPING_DEPTH` | `8` | shape | a marker that stands for the constraints it yields answering with itself, so following it runs off the stack | `tests/test_frontend_forms.py` |
| `crates/valgebra-py/src/oracle.rs` | `MAX_KEPT_NAMESPACES` | `256` | shape | the namespace readings kept across relations growing with a program that makes a class per call; past it the table is emptied and refilled as classes are read, and an entry holds strings alone, so it keeps no class alive | `the_kept_namespaces_stop_at_their_bound` in `crates/valgebra-py/src/oracle/interpreter.rs`, and `test_a_class_a_relation_read_is_collected` in `tests/test_lifetime.py` |
| `crates/valgebra-py/src/render.rs` | `MAX_RENDER_DEPTH` | `MAX_SCHEMA_DEPTH` | shape | `repr` writing a chain of definitions as an expression nested deeper than Python's parser reads, and descending a frame per link; past it the definitions print as equations | `tests/test_repr.py`, at the step across it for five shapes of link |
| `crates/valgebra-py/src/render.rs` | `MAX_REPEATED_TEXT` | `1 << 20` | cost | the text a `repr` writes again where a definition is referred to more than once, which doubles with each link of a chain; past it the definitions print as equations | `tests/test_repr.py`, at the step across it |
| `crates/valgebra-py/src/constant.rs` | `MAX_CONSTANT_DEPTH` | `128` | shape | a key read into a tuple or a frozen set nested past the thread stack; past it the constant is keyed by its address, so two equal ones are two, the direction `==` errs in | `a_tuple_nested_past_the_bound_is_keyed_by_address` in `crates/valgebra-py/src/build/interpreter.rs` |
| `crates/valgebra-py/src/equality.rs` | `MAX_COMPARISON_DEPTH` | `384` | shape | `==` or composition overflowing a 1 MiB thread stack where a tower of fixpoints, each naming the one around it, adds its bodies' depths up; past it the comparison answers no, the direction `==` errs in | `a_comparison_holds_its_depth_and_its_steps` in `crates/valgebra-py/src/equality/tests.rs`, and `tests/test_adversarial_bounds.py` on a 1 MiB thread |
| `crates/valgebra-py/src/equality.rs` | `MAX_COMPARISON_STEPS` | `400_000` | cost | a renaming search trying in turn members whose digests part only past a reference, which multiplies with the nesting; room for every member-by-member reading of two equal schemas | `a_comparison_holds_its_depth_and_its_steps` in `crates/valgebra-py/src/equality/tests.rs` |
| `crates/valgebra-py/src/check/walk.rs` | `MAX_LABEL_UNFOLDS` | `4` | shape | a union's branch label following a chain of references, where a definition naming another names one forever | `tests/test_union_messages.py` |
| `crates/valgebra-py/src/check/ctx.rs` | `MAX_WALK_DEPTH` | `3 * MAX_RECURSION_DEPTH` | shape | a walk overflowing a 1 MiB thread stack on the profile-guided wheel; three levels an unfolding, so the smallest recursive body is walked to the unfolding bound | its own tests, and `tests/test_adversarial_bounds.py` on a 1 MiB thread, which the release smoke runs on every wheel it loads |
| `crates/valgebra-py/src/check/ctx.rs` | `MAX_RECURSION_DEPTH` | `128` | shape | a pathologically deep *value* overflowing the stack | its own tests, and `tests/test_adversarial_bounds.py` |
| `crates/valgebra-py/src/check/ctx.rs` | `CALL_OUT_RESERVE` | `32_768` | shape | on CPython before 3.14 and off musl, a predicate called with less native stack left, read from the thread's own bounds, is not called and the walk raises `RecursionError`: the room the predicate's Python frame, a walk of its validator at the root and the error that ends a chain of re-entries need, where no interpreter check stands between two re-entries | `tests/test_adversarial_bounds.py`, a predicate re-entering its validator on threads of 128 KiB to 1 MiB and on the main thread under a limit of 10,000, in a child; `a_predicate_is_called_only_with_the_reserve_left` in `check/ctx/descent_tests.rs` |
| `crates/valgebra-py/src/check/ctx.rs` | `NO_LIMIT` | `usize::MAX - CALL_OUT_RESERVE` | not a bound | on CPython before 3.14 and off musl, the limit a thread whose stack bounds are not read is given: the reserve above it is the top of the address space, where no platform maps a thread's stack, so every predicate is called | its own tests, `a_predicate_is_short_only_between_the_limit_and_the_reserve_above_it` |
| `crates/valgebra-py/src/check/ctx.rs` | `ROOM_RESERVE` | `12_288` | shape | on PyPy, a walk reaching the stack PyPy sizes by the recursion limit, past which a C-API call fails and ends the process: the stack kept free below the walk for a level's Python and the errors it raises | `tests/test_adversarial_bounds.py`, under every recursion limit from 37 to 64 and under 200 in a PyPy child; its doc comment's readings at 32 KiB and 16 KiB |
| `crates/valgebra-py/src/check/ctx.rs` | `ROOM_STEP` | `512` | not a bound | how far below its entry a walk goes on PyPy before its first question, so a walk of a flat container asks nothing | `tests/test_adversarial_bounds.py`, beside `ROOM_RESERVE` |
| `crates/valgebra-py/src/check/ctx.rs` | `LEFT_PER_LIMIT` | `49` | not a bound | the bytes of a sixteenth of PyPy's stack for each unit of the recursion limit, a thousandth of 768 KB by the docstrings of `sys.setrecursionlimit` and `__pypy__.stack_almost_full`: what a yes leaves below the frame it was asked from | `tests/test_adversarial_bounds.py`, beside `ROOM_RESERVE` |
| `crates/valgebra-py/src/check/ctx.rs` | `ROOM_GRAIN` | `128` | not a bound | the stack each frame of the descent to a question's point spends on PyPy, so a question lands at most that far past its point | `tests/test_adversarial_bounds.py`, beside `ROOM_RESERVE` |
| `crates/valgebra-py/src/check/pattern.rs` | `PATTERN_SIZE_LIMIT` | `32 << 20` | cost | the memory a validator keeps for one pattern's program, which a counted Unicode class multiplies, the class copied once a repetition; three times the `regex` crate's default, which refused `\w{1,255}` | its own tests, and `tests/test_adversarial_bounds.py` |
| `crates/valgebra-py/src/check/index.rs` | `PATTERNS_HELD` | `256 << 20` | cost | the memory a validator keeps for all of its patterns' programs together, eight at the one pattern's bound: the `regex` crate bounds one program and leaves a collection to its caller, and unbounded, a hundred and twenty `\w{1,255}` held 1.7 GB and the allocation past the memory aborted the interpreter | its own tests |
| `crates/valgebra-py/src/check/ctx.rs` | `FIRST_TRAIL` | `16` | not a bound | nothing: the pairs the recursion trail reserves on its first level, so a value nested that deep asks the allocator once rather than once per doubling | `the_first_level_reserves_the_levels_after_it` in `crates/valgebra-py/src/check/ctx/descent_tests.rs`, and `--binding-recursive` |
| `crates/valgebra-py/src/check/memo.rs` | `PLANNED_DEFINITIONS` | `u128::BITS as usize` | not a bound | nothing: the definitions the memo's plan names, one bit each; the validator's `MAX_DEFINITIONS` sits inside it, which a compile-time assertion beside it holds | the assertion, and `crates/valgebra-py/src/check/walk/memo_tests.rs` |
| `crates/valgebra-py/src/check/memo.rs` | `UNARMED_MEETS` | `3` | not a bound | the meets one path of a schema holds, outside every definition, with none of them keeping the answers its members share: each reads the levels below it again, which three do in less time than keeping takes, and past it every meet of the path keeps | `a_meet_no_definition_holds_arms_nothing` in `crates/valgebra-py/src/check/walk/memo_tests.rs` |
| `crates/valgebra-core/src/ir.rs` | `LONGEST` | `isize::MAX.unsigned_abs()` | not a bound | nothing: the longest length a value has, `sys.maxsize`, past which the data model has `len()` raise; a length bound reads lengths up to it, and the frontend refuses one past it | `crates/valgebra-core/src/decision/tests.rs`, and `tests/test_constraints.py` |
| `crates/valgebra-core/src/ir.rs` | `REACHED` | `LONGEST / 128` | limit | a refutation, or an emptiness read inhabited, standing on a container longer than the interpreter builds: a container holds its items in one allocation the allocator refuses past `sys.maxsize` bytes, so CPython's lists stop at `sys.maxsize // 8` and its sets near a fifty-third, PyPy's dicts near a thirty-sixth; past it a witness length is declined both ways, 2.4 times below the tightest kind | `a_refutation_stands_on_a_length_every_interpreter_builds` in `crates/valgebra-core/src/laws.rs`, and `tests/test_constraints.py` |
| `crates/valgebra-py/src/check/walk/record.rs` | `FOUND_ON_STACK` | `16` | not a bound | nothing: how wide a record's per-object field table may be and sit on the stack when a parsed JSON object is read; a wider record takes a heap table and decides alike | `test_a_record_reads_a_document_at_every_width` in `tests/test_json.py`, and `--binding-json` |
| `crates/valgebra-py/src/oracle.rs` | `MAX_ENUM_MEMBERS` | `512` | shape | one relation turning into a membership question per member of an enumeration | its own tests, and `tests/test_algebra_closure.py` |
| `crates/valgebra-py/src/oracle.rs` | `ROUNDED_DIGITS` | `4300` | cost | a relation rounding a `Decimal` bound with a vast exponent to an `int`, which takes time quadratic in its digits, thirteen seconds at a million; CPython's own default for converting an `int` to text, past which the integer-interval rule declines | `a_decimal_bound_past_the_rounded_digits_is_not_rounded` in `crates/valgebra-py/src/oracle/interpreter.rs` |
| `crates/valgebra-py/src/check/walk/sequence.rs` | `SNAPSHOT_MIN_ELEMENTS` | `16` | shape | a list too narrow for a snapshot of it to pay for its own allocation | `tests/test_walk_edges.py`, and `scripts/perf_gate.py --binding` |
| `crates/valgebra-py/src/check/walk/sequence.rs` | `SNAPSHOT_MAX_ELEMENTS` | `262_144` | shape | a snapshot large enough that walking the copy costs more cache than the reference counts it avoids, and two mebibytes of transient with it | `tests/test_walk_edges.py`, and `scripts/perf_gate.py --binding` |
| `crates/valgebra-py/src/check/walk/tree.rs` | `TO_AN_ELEMENT` | `3` | not a bound | nothing: the levels from a container's reference to its elements' in a tree of scalars -- the union, the container's member, the element's reference -- which the tree's reading leaves free under a container it reads | `a_tree_of_scalars_is_read_as_far_as_the_bounds_let_it` in `crates/valgebra-py/src/check/walk/interpreter.rs` |
| `crates/valgebra-py/src/check/by_text.rs` | `SHORT_MAX` | `16` | not a bound | nothing: the bytes of a word or a tag two machine words read, and a longer one is held and compared as text, with the same answer | `a_long_text_is_held` in `crates/valgebra-py/src/check/by_text/tests.rs` |
| `crates/valgebra-py/src/check/index.rs` | `TAGGED_POOLED_MAX` | `8` | shape | a tagged union whose `str` and `int` constants are too many to compare a tag with by address: a tag that is none of them, as a `str` parsed from text is, compares each address where a constant's address sets the bit its own does, so past eight the `str`s alone are compared, and past eight of those the tag is read by its value alone | `a_tagged_plan_finds_its_constants_by_address` in `crates/valgebra-py/src/check/index/tests.rs` |
| `crates/valgebra-py/src/check/index.rs` | `UNION_POOLED_MAX` | `8` | shape | a union of literals whose constants are too many to find a value among by comparing their addresses in turn: past eight the bits their addresses set are mostly set and the comparisons many, so the addresses are a hash set behind the same bits | `a_union_plan_asks_an_address_its_bit_and_then_compares` in `crates/valgebra-py/src/check/index/tests.rs` |
| `crates/valgebra-py/src/check/index.rs` | `TAGGED_MIN_RECORDS` | `3` | shape | a tagged union too narrow for reading its tag first to pay: the record the tag names reads it again, which costs two records read in turn more than the scan, and from three records on it costs less | `a_tagged_plan_names_the_record_its_tag_pins` in `crates/valgebra-py/src/check/index/tests.rs` |
| `crates/valgebra-py/src/check/walk/record.rs` | `SMALL_OBJECT` | `8` | shape | an object narrow enough that a table of its keys costs more than looking forward for a repeat of each, and a record whose clause reads keys declaring so few fields that searching a parsed object for each costs less than resolving its keys through the plan | the walk's corpus in `crates/valgebra-py/src/check/walk/interpreter.rs`, and `scripts/compare_gate.py` |
| `crates/valgebra-py/src/check/walk.rs` | `CLOSEST_BRANCH_PROBE_LIMIT` | `64` | shape | the error path's second walk costing the branch count | `tests/test_union_messages.py` |
| `crates/valgebra-py/src/check/walk/tags.rs` | `DEFINITIONS_UNFOLDED` | `256` | cost | a report unfolding a definition for every branch that names it: a union of a hundred names of unions of a hundred would unfold ten thousand; past it a branch may hold any dict, and the report is chosen as with no tag | `the_definitions_a_report_unfolds_are_bounded` in `crates/valgebra-py/src/check/walk/interpreter.rs`, and `tests/test_adversarial_bounds.py` |
| `crates/valgebra-py/src/check/index.rs` | `REFUSAL_TEXTS_HELD` | `1 << 20` | cost | the memory a validator keeps for the texts its unions and patterns refuse by, a pattern written whole in each union over it and a union inside another in both: past it a text is written at each refusal | `a_validator_keeps_its_refusal_texts_within_a_bound` in `crates/valgebra-py/src/check/walk/interpreter.rs` |
| `crates/valgebra-py/src/check/walk.rs` | `UNION_LABEL_LIMIT` | `64` | shape | a union naming a thousand labels in one `expected` | its own tests |
| `crates/valgebra-core/src/descr/lower.rs` | `UNFOLDS` | `1` | reach | a fixpoint unfolded past its own body, which multiplies the schema the descriptor must build against its node bound for relations nobody asks about | `crates/valgebra-core/src/laws.rs`, and `tests/test_completeness_ledger.py` |
| `crates/valgebra-core/src/decision.rs` | `MAX_DECISION_DEPTH` | `512` | shape | a relation overflowing the stack where the coinductive hypothesis is met only far down -- two cycles of coprime length, a long chain of definitions -- or where a product is split across a wide union a branch a level, which the step budget never counts: a level is about 1 KiB on the profile-guided wheel, so the bound fits half of a 1 MiB thread | `the_depth_bound_declines_and_gives_its_levels_back` and `the_product_rule_takes_a_level_for_each_branch_it_narrows_by` in `crates/valgebra-core/src/decision/budget_tests.rs`, and `tests/test_adversarial_bounds.py` on a 1 MiB thread |
| `crates/valgebra-core/src/oracle.rs` | `SCANNED` | `32` | cost | the members of a list scanned for one of them, whatever its order; a longer list is put in order and searched, since `n` scans of a list of `n` are `n²` comparisons. It moves no answer | `a_complementary_pair_is_found_in_a_long_list_as_in_a_short_one` and `a_long_list_alone_is_put_in_order` in `crates/valgebra-core/src/decision/tests.rs` |
| `crates/valgebra-core/src/decision/emptiness.rs` | `COMPLEMENTS_READ_DEARLY` | `3` | cost | a meet whose complements `is_empty` reads one at a time, each a relation of the rest, where one build of the whole meet answers it: below the bound the relations cost less than the build, and from it up the build does | `a_meet_the_sets_find_a_value_in_is_not_read_a_complement_at_a_time` and `a_meet_of_two_complements_is_read_a_complement_at_a_time` in `crates/valgebra-core/src/decision/tests.rs`, and `scripts/perf_gate.py --decision-emptiness` |
| `crates/valgebra-core/src/decision/emptiness.rs` | `UNIONS_BRANCHED` | `2` | cost | a meet every asking left open rebuilt for each union it is read a branch at a time by, which no step pays for: a second union finds what a first leaves, and a third one set in 7,500 more | `a_meet_is_read_by_the_branches_of_two_of_its_unions` in `crates/valgebra-core/src/decision/tests.rs` |
| `crates/valgebra-core/src/decision/emptiness.rs` | `MAX_DISTRIBUTED_TERMS` | `4` | cost | a meet with no reference distributed into more clauses than a decline should spend, each a decision: the product of its unions' widths, the bound ty's intersection builder caps its normal form at | `a_union_holding_a_reference_is_distributed_into_the_meet` in `crates/valgebra-core/src/decision/tests.rs` |
| `crates/valgebra-core/src/decision.rs` | `DECISION_BUDGET` | `1_000_000` | cost | one query spending more work than a caller waits for: every goal is drawn from a finite closure of the query's subterms, so the decision terminates without this figure, and the figure caps the search that closure allows, which is exponential | its own tests, `crates/valgebra-core/src/decision/goal_tests.rs`, and `tests/test_decision_adversarial.py` |
| `crates/valgebra-core/src/decision.rs` | `RESPELLING` | `4096` | cost | in a question's first asking, the steps a pair every decider declined spends again in the spellings the algebra gives it, and the steps `is_empty` spends on each complement of a meet it reads a complement at a time (`complements_allowance`): the respelled goals are drawn from the query's closure, so they end without this figure, and the figure keeps a pair that declined cheaply from declining dearly | `crates/valgebra-core/src/decision/tests.rs` |
| `crates/valgebra-core/src/decision.rs` | `SPLITS` | `4` | cost | the sets a pair every decider declined is split on, each split asking two halves under the respelling's allowance: the halves are meets of the query's signed subterms, so they end without this figure, and the figure keeps a supertype negating many sets from asking a pair of halves for each | `a_declined_pair_is_split_on_a_set_its_supertype_negates` in `crates/valgebra-core/src/decision/tests.rs` |
| `crates/valgebra-core/src/decision.rs` | `FURTHER_ASKING` | `1 << 18` | cost | one further asking of a question that ends undecided spending as much as all the others: a question left open may spend the figure whole, so it is what a decline costs beside the first asking | `a_further_asking_has_steps_of_its_own` in `crates/valgebra-core/src/decision/held/tests.rs` |
| `crates/valgebra-core/src/decision/held.rs` | `HELD_AFTER` | `256` | cost | a question of a few dozen steps, which asks next to no goal twice, hashing and keeping two schemas for each goal it asks, three times what it costs; past the figure a goal asked again is read back, so a nesting whose levels each reach the next twice costs a few steps a level | `a_goal_is_held_for_its_asking` in `crates/valgebra-core/src/decision/tests.rs` |
| `crates/valgebra-core/src/decision/held.rs` | `NODES_HASHED` | `7` | cost | a memo's key hashed by every node of a schema of hundreds, for each goal a query asks; two schemas that differ past it share a slot and are told apart by comparing them | `a_key_is_hashed_by_the_head_of_its_schema` in `crates/valgebra-core/src/decision/held/tests.rs` |
| `crates/valgebra-core/src/decision.rs` | `RESPELLING_AGAIN` | `65_536` | cost | the same allowance in a question's second asking, made only where the first ended undecided at a bound with steps of its own left: the first asking's answer stands wherever it decides, so the figure buys back answers that sat at the first allowance's edge and takes none away | `a_question_declined_at_a_bound_is_asked_again_with_more` in `crates/valgebra-core/src/decision/tests.rs` |
| `crates/valgebra-core/src/decision/readings.rs` | `KIND_WALK` | `1024` | cost | the schema nodes one kind reading reads before it answers as though a schema might hold any kind; the walk ends with the term, a node named again read once, and the figure caps what a wide term costs a pair the rules declined. A literal spends none, so a table of constants is read for its union's one node | `crates/valgebra-core/src/decision/tests.rs` |
| `crates/valgebra-core/src/decision/readings.rs` | `PLAIN_WALK` | `64` | cost | the schema nodes a reading of one kind's plain values reads before it leaves the meet open: it reads a node at each naming, once for each scalar kind, and a meet it leaves open is distributed. A literal spends one | `crates/valgebra-core/src/decision/tests.rs` |
| `crates/valgebra-core/src/decision/readings.rs` | `READ_AGAIN` | `8` | cost | keeping the kinds of a union of two ranges, dearer than reading it again: a combination read in more nodes is kept by where its members are, so a node named again is read once, and one read in fewer is read once more for each naming | `crates/valgebra-core/src/decision/tests.rs` |
| `crates/valgebra-core/src/decision/readings.rs` | `TEXTS_READ` | `64` | cost | the texts of a string subject one relation puts to the walk, each a membership question the oracle answers with the validator's own matcher; past it the subject is read by a guess at a text, which refutes and proves nothing | `a_string_subject_is_read_by_its_texts` in `crates/valgebra-core/src/decision/tests.rs` |
| `crates/valgebra-core/src/descr/regular.rs` | `LISTED_PER_BYTE` | `8` | cost | the bytes the words of a pattern are written in, for each byte of its text, before it is read as no list of words: an alternation of words is written in the bytes its text holds, prefixes shared or not, and a product of classes in as many as their sizes multiply to; past it the pattern is read by an engine, and by its table in a relation | `a_list_is_written_in_the_bytes_its_text_allows` in `crates/valgebra-core/src/descr/regular/tests.rs` |
| `crates/valgebra-core/src/descr/regular.rs` | `WORDS_COUNTED` | `64` | cost | the words of a finite language listed to count them against a length of a mapping; past it a longer length declines | `a_language_holds_as_many_words_as_it_is_counted_to` in `crates/valgebra-core/src/descr/regular/tests.rs` |
| `crates/valgebra-core/src/decision.rs` | `LEAF_READING` | `64` | cost | the steps a goal read by the sets is charged in the asking that reads a pair's leaves, since no step counts a lowering: sixty-four lowerings under `RESPELLING`, and a decline ends without it | `crates/valgebra-core/src/decision/tests.rs` |
| `crates/valgebra-core/src/decision.rs` | `GOALS_WORK` | `crate::descr::lower::WORK` | cost | the goals holding a reference one query declines lowered by the sets, each arming builds of its own: they draw one build's allowance between them (`budget::pooled`), all that is left of it in a question's first asking and half in its second, and a goal holding no reference draws on none | `a_query_s_declined_goals_are_lowered_from_one_pool` and `a_goal_leaves_half_the_pool_in_a_second_asking` in `crates/valgebra-core/src/decision/tests.rs` |
| `crates/valgebra-core/src/decision.rs` | `NODES_A_STEP` | `8` | cost | the schema nodes of a refinement, a meet or a complement the sets read for a value that one step pays for, since no step counts a lowering; a two-node bound over a kind is one step, and charged `LEAF_READING` apiece the asking lost answers to its own small refinements; a name read through a mapping's key is charged by the key's nodes alike | `crates/valgebra-core/src/decision/tests.rs` |
| `crates/valgebra-core/src/descr/lower.rs` | `BUDGET` | `1024` | cost | the schema nodes one lowering reads, ending without it since a schema is a finite tree and a reference is unfolded once; the numbers of a list spend one for each `NUMBERS_A_NODE`; a meet holding complements below `nothing` reads it a complement (`nodes_for_complements`), the nodes its reading a complement at a time would read | its own tests, and `crates/valgebra-core/benches/core.rs` |
| `crates/valgebra-core/src/descr/lower.rs` | `NUMBERS_A_NODE` | `64` | cost | a list of numbers charged a node each, where one sorted list reads a number for a sixtieth of what a node may cost: a range asked beside a list of a thousand declined, and one of 65,536 is the longest a lowering reads | `a_union_of_constants_spends_by_what_it_reads` in `crates/valgebra-core/src/descr/lower/tests.rs` |
| `crates/valgebra-core/src/descr/lower.rs` | `CUT_WALK` | `1 << 16` | cost | the schema nodes the walk of where a cut sits reads before it answers every part, which refutes nothing; a once-unfolded schema ends the walk without it, and the figure caps a walk far past any schema a lowering reads | `crates/valgebra-core/src/decision/tests.rs` |
| `crates/valgebra-core/src/descr/lower.rs` | `DEPTH` | `5` | cost | the depth at which one lowering still starts a container -- an automaton, a powerset, a record lattice, whose cost no product charges -- which is the exponential, read off the schema before the build; a scalar node past it is read; the lowering ends without it, a recursion over a finite tree | its own tests, and `crates/valgebra-core/benches/core.rs` |
| `crates/valgebra-core/src/descr/lower.rs` | `WORK` | `8192` | cost | the multiplying work one build spends before refusing; the build ends without it, a product over finitely many atoms | its own tests, and `crates/valgebra-core/benches/core.rs` |
| `crates/valgebra-core/src/descr/budget.rs` | `TABLE_ENTRIES` | `1024` | cost | the residues and spans of a step's table, or the transitions of a product of two automata, one unit of `WORK` reads, so what a table holds is what a build pays for it; a build ends without it, and the figure holds the memory it may keep | `crates/valgebra-core/src/descr/integers/tests.rs`, `floats/tests.rs` |
| `crates/valgebra-core/src/descr/lines.rs` | `MAX_LINES` | `256` | limit | the lines one kind carries, which a meet multiplies and a complement doubles | `crates/valgebra-core/src/descr/mod.rs` tests |
| `crates/valgebra-core/src/descr/sets.rs` | `MAX_LINES` | `256` | limit | the lines a set lattice holds | its own tests |
| `crates/valgebra-core/src/descr/maps.rs` | `MAX_ATOMS` | `256` | limit | the atoms a map union holds | its own tests |
| `crates/valgebra-core/src/descr/maps.rs` | `MAX_ASSIGNMENTS` | `4096` | cost | the keys one map atom's emptiness tries when it gives each constraint no fresh key meets a key of its own, a search that is a product of the keys each could take | its own tests |
| `crates/valgebra-core/src/descr/records.rs` | `MAX_ATOMS` | `256` | limit | the atoms a record union holds, which a complement multiplies | its own tests |
| `crates/valgebra-core/src/descr/automaton.rs` | `MAX_STATES` | `4096` | limit | a product of two automata, word or sequence, multiplying the state counts past memory, and a complement of a product doing it again; and a leaf built a state per symbol, a long literal word or a long length bound, which no product past it could take | `crates/valgebra-core/src/descr/regular.rs` tests, `crates/valgebra-core/src/descr/symbolic.rs` tests |
| `crates/valgebra-core/src/descr/symbolic.rs` | `MAX_ROW` | `MAX_STATES` | limit | one row of a product growing past the alternatives a shape has | its own tests |
| `crates/valgebra-core/src/ir/intern.rs` | `SLOTS` | `1024` | shape | the table of shared handles growing into a record of every schema a process has built: it is direct-mapped, so a collision evicts | its own tests, and `scripts/perf_gate.py --decision`, which reads higher with the table answering nothing; the doc comment on `SLOTS` carries the reading |
| `crates/valgebra-core/src/ir/intern.rs` | `SUMMARY` | `4` | shape | a wide list paying a hash per entry for a table that is about to compare the entries anyway; the hash chooses a slot and the comparison decides, so reading fewer costs a collision and never an answer | its own tests, and `scripts/perf_gate.py --core`, which reads higher when the hash reads every entry; the doc comment on `SUMMARY` carries the reading |
| `crates/valgebra-core/src/violation.rs` | `SUMMARY_CHARS` | `80` | shape | a value summary built in full and then cut, so a huge repr is paid for and thrown away; a key a location writes whole into every failure under it | `tests/test_error_contract.py`, `tests/test_error_model.py` |
| `crates/valgebra-py/src/finite.rs` | `FINITE_VALUES` | `64` | cost | the values a subject of constants is enumerated into and walked through the supertype where the rules declined, each built as a Python object and walked with no step counted; and the constants each predicate of an open pair is asked of | `a_subject_past_the_bound_is_not_enumerated` and `a_predicate_is_asked_of_so_many_constants` in `crates/valgebra-py/src/finite/tests.rs` |
| `crates/valgebra-py/src/errors/summary.rs` | `SUMMARY_ENTRIES` | `21` | shape | the entries of a dict copied out before a summary writes one, each of which writes four characters at least, so a dict of a million entries costs its summary what one of twenty-one does; one entry fewer ends a summary of blank texts at the bound as if it were whole | `a_summary_is_the_head_of_the_repr` in `crates/valgebra-py/src/errors/tests.rs` |
| `crates/valgebra-py/src/finite.rs` | `FINITE_PARTS` | `FINITE_VALUES * FINITE_VALUES` | cost | the items or fields one value of such a subject holds, read before it is built, so a length the caller writes allocates nothing past it | `a_value_past_the_bound_on_its_parts_is_not_built` in `crates/valgebra-py/src/finite/tests.rs` |
| `crates/valgebra-py/src/difference.rs` | `DIFFERENCE_STEPS` | `1 << 13` | cost | the goals read, the ways of a choice weighed, the parts built and the letters written, sixty-four a step, in the search for a value outside the supertype, which a relation the rules decline pays before the readings past them | `a_search_ends_when_its_steps_are_spent` in `crates/valgebra-py/src/difference/tests.rs` |
| `crates/valgebra-py/src/difference.rs` | `LETTERS_A_STEP` | `64` | cost | the letters of a text that search writes for one step, to reach a length the caller chooses: half a million at most in one search | `a_text_is_as_long_as_the_steps_pay_for` in `crates/valgebra-py/src/difference/tests.rs` |
| `crates/valgebra-py/src/difference.rs` | `DIFFERENCE_DEPTH` | `24` | shape | the containers that search builds a value through, one inside another, each a few native frames; a reference read through its definition spends none | `a_value_nests_no_deeper_than_the_bound` in `crates/valgebra-py/src/difference/tests.rs`, and `tests/test_adversarial_bounds.py` |
| `crates/valgebra-core/src/descr/symbolic.rs` | `MAX_EDGES` | `1 << 16` | limit | a table inside both dimensions and still too large: 4,096 states each with a 4,096-wide row is sixteen million edges | its own tests |
| `crates/valgebra-core/src/descr/regular.rs` | `BUILD_SIZE_LIMIT` | `MAX_STATES * 514 * 4` | limit | a pattern whose determinization is exponential, which reaches `MAX_STATES` only after the table it refuses has been built | its own tests, which build the widest table the state bound admits |
| `crates/valgebra-core/src/descr/regular.rs` | `WITNESS_BYTES` | `4096` | shape | a guess at a text of a pattern whose repetition counts in the thousands writing a text no caller is waiting on; past it the guess names none | `a_guess_reads_each_part_at_its_least` in `crates/valgebra-core/src/descr/regular/tests.rs` |
| `crates/valgebra-core/src/decision.rs` | `READINGS_HELD` | `4096` | shape | the emptiness answers one thread holds for its queries before the memo is emptied; a query repeats a reading within a few hundred goals, and the figure keeps the finished queries' answers from piling up on a thread that asks millions | `the_readings_held_are_bounded` in `crates/valgebra-core/src/decision/tests.rs` |
| `crates/valgebra-core/src/decision.rs` | `MEMBERS_HELD` | `u64::BITS as usize` | not a bound | nothing: the members of a meet supertype whose answers at a query's root are kept for the parts reading, one bit each; a wider meet's members are asked of the rules again, and decide alike | `a_meet_supertypes_members_are_asked_once_a_query` in `crates/valgebra-core/src/decision/tests.rs` |
| `crates/valgebra-core/src/decision/counted.rs` | `LONGEST_ASKED` | `8` | cost | a goal a length, each a sequence's of that many items, for a container the branches of a union hold between them and none whole; a longer length no branch holds whole declines | `a_sequence_of_one_length_is_the_product_of_its_items` in `crates/valgebra-core/src/decision/tests.rs` |
| `crates/valgebra-core/src/decision.rs` | `ROUNDS_JOINED` | `64` | cost | the rounds in which the branches of a union are joined, each looking every branch up once a part; a join may make two branches agree in all but one part, a record cut at each of its fields taking a round a field, and past the last round the union is read as joined so far | `a_union_each_join_of_which_makes_the_next_takes_a_round_a_branch` in `crates/valgebra-core/src/decision/tests.rs` |
| `crates/valgebra-core/src/descr/regular.rs` | `LENGTH_STEPS` | `1 << 18` | cost | the transitions read for a word of a length beside a pattern: the states one length leads to repeat after the least common multiple of the cycles they stand in, so the walk ends without it, and not soon. And those a pattern's automaton reads of one word, its states at each letter: a name of a megabyte against ten thousand states | `crates/valgebra-core/src/decision/tests.rs` |
| `crates/valgebra-core/src/ir/transform.rs` | `BESIDE_STEPS` | `1 << 16` | cost | the comparisons made as the members of a schema are read beside one another, for a question the rules decline: each member holding others is compared with every other of its list, so a union of a thousand meets would ask a million | `a_wide_schema_is_read_beside_itself_to_the_bound` in `crates/valgebra-core/src/schema_tests.rs` |
| `crates/valgebra-core/src/descr/regular.rs` | `COMPILED_BYTES` | `4 * MAX_STATES * 256 * 4` | shape | the languages a thread built growing into a record of every pattern and length bound a process has asked a relation about, and the products of two of them and the tables it handed one handle a language likewise: past it each memo starts over, and a language, a product or a table heavier than it alone is built and not kept | `the_memo_starts_over_at_its_bound` in `crates/valgebra-core/src/descr/regular/tests.rs` |
| `crates/valgebra-core/src/descr/floats.rs` | `STRETCHES` | `2048` | not a bound | nothing: more stretches of equally spaced whole floats than the floats have, so the search for a class's next float is a counted loop that its ceiling ends first | `a_class_search_is_the_floats_a_walk_finds` in `crates/valgebra-core/src/descr/floats/tests.rs` |
| `crates/valgebra-core/src/descr/lower.rs` | `WIDE_BITS` | `1024` | limit | an integer bound built at the width it is written with, a `Decimal` or an `int` of a million digits a million-digit integer at every end it reaches; 1024 bits holds every bound a float writes | `test_a_bound_within_1024_bits_is_decided_by_a_value_between` and `test_a_bound_past_the_carrier_declines` in `tests/test_carrier_edges.py` |
| `crates/valgebra-core/src/descr/integers.rs` | `MAX_PERIOD` | `4096` | limit | a step set holding one interval set per residue, of the integers or of the whole floats, and the period two steps share | its own tests, and `crates/valgebra-core/src/descr/floats/tests.rs` |

Two of them bound a depth for different reasons, and the difference matters
when one moves: `MAX_SCHEMA_DEPTH` is what a *caller* may build, and
`DEPTH` is what a *lowering* will descend. A schema at the first is refused by
the second, and answered by the structural rules instead.

## Refused, and what each one stands on

A proposal to change the shape of the whole starts here. Each entry is the rule
the tree keeps in the proposal's place and what that rule stands on -- a figure
with the command or the page that reproduces it, or the reason where no figure
exists -- and it ends with the tests that hold it. `tests/test_refusals_ledger.py`
holds every entry to holders that exist and every holder it defines to an
entry. The algebra's refusals are on [the schema IR page](schema-ir.md) and the
frontend's on [the frontend page](frontend.md), each with the test it fails.

**Breaking the module cycles, or gating a coupling metric over them.** The crate
is rustc's compilation unit and the wheel one `.so` statically linking the core,
so a cycle between two modules costs no compile time, link edge or rebuild the
build can see, and a coupling figure computed over modules measures a cost this
build does not have. What a cycle costs is a reader's, and naming it pays that:
"The direction" names the five, and a sixth fails until it is named. Held by
`test_the_module_cycles_are_the_ones_the_page_admits` and
`test_every_admitted_cycle_says_what_crosses_it` in
`tests/test_refusals_ledger.py`.

**A validator tree of trait objects, or `enum_dispatch` over one.** The walk
dispatches with an exhaustive `match` over the closed `Schema` enum: no vtable
stands between a node and its reader, the reader can be inlined into the
dispatch, and a variant added to the IR fails to compile at every walk until it
has an arm. No figure is measured either way; the exhaustiveness is the reason,
and the holder refuses a trait object in the walk's production files and the
crate in the lockfile. Held by `test_the_walk_dispatches_by_match` in
`tests/test_refusals_ledger.py`.

**A stable-ABI wheel, `abi3` or `abi3t`.** A release builds one wheel per
interpreter version ([the releasing page](releasing.md)), because the walk
chooses its readings by the interpreter it is built against:
`crates/valgebra-py/build.rs` re-emits the interpreter's `Py_3_x` and
`Py_GIL_DISABLED` flags, and which reading of a list is cheaper differs by
interpreter, as the doc comment on `SNAPSHOT_BAND` in
`crates/valgebra-py/src/check/walk/sequence.rs` measures. A stable-ABI build
compiles once against the floor's flags, so every interpreter would take the
floor's reading, and against the limited API. The mechanism is the reason, and
no figure for the limited API's cost is kept: it moves with every change to the
walk, every new interpreter and every toolchain, so a number measured once is
stale within weeks, and keeping one current is hours of measurement at each of
those. Profile guidance is not what a stable-ABI build gives up: training needs
an interpreter to run the instrumented build, and nothing about the ABI. Held by
`test_no_build_targets_the_stable_abi` in `tests/test_refusals_ledger.py`.

**Publishing the core as a crate.** The core has one consumer, the bindings, and
its Rust interface moves with every reading a decider gains, so a version of it on
an index would promise what the next commit changes. The core also reads no value:
an embedder states its own through `LeafRelations` and `Constants`, and one
that states them wrong is answered wrong with no sign of it. A number's two
spellings kept apart, a pattern's `\d` read over Unicode where the schema means ASCII,
a universe wider than the values the embedder holds, each is the embedder's, and the
core alone would hand every user the same mistakes to make. A Rust caller depends on a
release's tag by git. A proposal starts from a Rust project that asks for it, and is
one crate, `valgebra`, from this repository, holding a reader of JSON values beside the
core with the tests that hold it to them. Held by `test_no_crate_is_published` in
`tests/test_refusals_ledger.py`.

**One decider in place of two.** Each reaches what the other cannot: the
descriptor builds no cycle, predicate or hooked class, and the rules decline
pairs it decides. Where both reach, a set costs about two orders of magnitude
more than a rule that answers (`scripts/perf_gate.py --decision-sets` against
`--decision-rules`), and [the decision page](decision.md) owns both halves. Held
by `test_the_pages_give_the_gap_between_the_deciders_the_record_holds` in
`tests/test_perf_gate.py`, and `test_the_two_deciders_are_measured_against_each_other`
in `tests/test_completeness_probe.py`.

**Normalizing a query's arguments where a decision starts.** The lattice laws
are settled once, where a schema is built
([which laws construction settles](schema-ir.md#which-laws-construction-settles)), so the
deciders read a schema already in the constructors' normal form and rebuild none
per query: a construction happens once, a query many times. No figure for the
per-query cost is recorded, and the holder refuses a normalizing pass, named
`simplify`, in the deciders' production files. Held by
`test_the_deciders_never_normalize_a_query` in `tests/test_refusals_ledger.py`,
and `test_eq_is_the_normal_form_and_not_the_set` in `tests/test_operators.py`.

**A streaming JSON check.** [the walk page](walk.md) refuses it: a stream saves
at most the tree's construction and drop, and nothing where a node reads its
value again, and it answers differently from the tree on three documents. Held
by `test_invalid_utf8_in_an_unread_value_is_not_a_document`,
`test_the_nesting_limit_counts_from_the_root` and
`test_a_predicate_sees_only_what_a_parsed_document_holds` in
`tests/test_json.py`.

**A wall-clock gate.** The performance gates count instructions under
cachegrind, which a build reads alike on every run, and compare with
pydantic-core as a per-call ratio, which cancels the runner's speed; no absolute
time gates a merge. The ratio's ratchet is armed from a window of the lane's
readings, never one run, since the bench lane reads one tree on several classes
of machine further apart than a tolerance
([the tooling and CI page](tooling-ci.md)). Held by
`test_only_the_argued_tests_read_a_clock` in `tests/test_clock_ledger.py`, and
`test_a_tolerance_is_a_spread_rather_than_a_wish` and
`test_no_reading_of_the_recorded_window_drifts` in
`tests/test_compare_ratchet.py`.

**A zero-survivor mutation target.** Whether a mutant is equivalent to the code
it mutates is undecidable, so no procedure tells an equivalent survivor from a
weak test. Every sweep accepts the survivors its baseline lists, each with its
argument beside it, and fails on a survivor it does not list and on a listed one
that is killed. Held by `test_a_baselined_survivor_passes` and
`test_a_killed_baseline_survivor_fails_until_the_baseline_shrinks` in
`tests/test_mutation_gate.py`.

**A `cargo xtask` crate for the gates.** The gates are Python scripts under
`scripts/`, run by `python` and tested by pytest beside the suite. An xtask crate
is a third build surface with a manifest and a lane of its own, which buys a
vocabulary rather than a check, and the holder keeps the root workspace to its
two members and the cargo configuration to no alias. Held by
`test_the_workspace_is_the_two_crates` in `tests/test_refusals_ledger.py`.

**A crate or a trait for the value universe.** A universe whose values embed in
Python's is a set below the top ([the theory page](theory.md)), so it has no second
instance of a component to share: `Schema`, the deciders and the walk read it as
they stand, and a trait over the kinds would be designed from one implementor, as
an uncertain change is. A trait over the terms has less to go on: such a universe
writes the one node set, so one set of structural rules reads it and no second reader
says which rules are generic. What such a crate would hold is already free of the value
model, which the holder reads, and the move waits on a carrier that does not embed
in Python's: a crate is two lines of a manifest then, and the zone table, the
sweeps and the per-file floors read a third crate from that day. Held by
`test_no_kernel_names_a_fact_of_the_value_model` in
`tests/test_module_direction.py`, and `test_the_workspace_is_the_two_crates` in
`tests/test_refusals_ledger.py`.

**A per-file lint ratchet.** The lints are one rule for the workspace --
clippy's pedantic group under `-D warnings`, which every member takes, and three
restriction lints on the library targets -- rather than a baseline per file that
may only improve, which is a weaker rule under a stricter name. Held by
`test_every_crate_takes_the_workspace_lints` in `tests/test_refusals_ledger.py`.

**A constructor that keeps a repeated member.** A union and a meet sort their
members and keep each once where they are built, so `==` compares normal forms
under every law the constructors apply: `union(int, int)` is `int` exactly as
`union(int, complement(int))` is the top. A constructor folding some laws and
not others makes `==` an equality of nothing in particular. Held by
`test_eq_is_the_normal_form_and_not_the_set` in `tests/test_operators.py`.

**An arena of nodes addressed by id.** Nodes built alike share one handle:
`crates/valgebra-core/src/ir/intern.rs` keeps a per-thread, direct-mapped table
of weak handles, so a schema built twice is one tree of shared nodes, and a node
drops when nothing holds it, where an arena keeps every node until the arena
goes. The `SLOTS` row above carries what the table saves. Held by
`a_node_built_twice_is_one_node_in_every_family` in
`crates/valgebra-core/src/ir/intern/tests.rs`.

**Keeping the construction limits private.** `MAX_SCHEMA_DEPTH`,
`MAX_DEFINITIONS` and `MAX_SCHEMA_NODES` are importable from `valgebra`, since a
number a caller may not import is not published. Held by
`test_the_construction_limits_are_importable_from_the_package` in
`tests/test_public_surface.py`.

**CPython's recursion guard around a call into Python.** A predicate that asks
its own validator again stacks the walk's native frames between two Python
calls, which the recursion limit does not count, and on CPython 3.12 and 3.13
past a raised limit, or on a small thread at the default one, the stack runs
out before the limit does. `Py_EnterRecursiveCall` would count each call-out
against the interpreter's own guard, but `pyo3` 0.29 offers no safe wrapper for
it, and calling it through `pyo3-ffi` is `unsafe`, which both crates forbid.
Before 3.14 the walk reads the thread's own stack bounds before it calls a
predicate instead (`CALL_OUT_RESERVE`, read through `stacker`), as 3.14 reads
them at a Python frame. Held by `test_no_source_file_writes_unsafe` in
`tests/test_crate_attributes.py`.

**A projection, the set one field of a record set takes.** That set is the least
the record set is below a record requiring the field in [Cas23, §4.2], so each
question of it is a relation on the record set: it is below `T` where the record
set is below the record requiring the field in `T`, and it holds a value where
the record set meets the record fixing the field to that value. Both are
relations the deciders answer, the second as an emptiness, and an array field's
items are asked the same way, through the record requiring them. What a relation
does not give is the set as a value to walk or to draw members from, and drawing
members of a schema is [not this package's](../explanation/boundaries.md).
Exported, the operator would be a second spelling of those questions, and exact
only where the record set splits into record atoms [Cas23, Thm. 4.2]. Through a
predicate or a class's hook it would be a superset, so a value drawn from it
need be no field of any member. A proposal starts from a question no relation
answers, and the operator's law over records, maps, complements and fixpoints,
each with its property test. Held by
`test_a_field_s_set_is_asked_of_the_record_holding_it` in
`tests/test_records.py`.

## Where to look next

A change to what a schema *means* is [the schema IR page](schema-ir.md) and
[the type design page](type-design.md). A change to what is *decidable* is
[the decision page](decision.md). A change to what a value *matches* is
[the walk page](walk.md), and it is the file where soundness is decided.
