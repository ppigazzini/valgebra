# References

What this project is checked against. A claim in this set is expected to be
traceable to something here or to the live tree.

Papers are [the theory page](theory.md). This page is implementations and
toolchain.

## Reference implementations

These are **read-only design references**, consulted as checkouts elsewhere on
disk. None is vendored into this tree. jiter is a dependency of the binding
(`crates/valgebra-py/Cargo.toml`); pydantic, which carries pydantic-core, is
the `bench` group's differential oracle, and ruff and ty are `dev` tools
(`pyproject.toml`); none of the three is linked as design.

- **pydantic-core** — <https://github.com/pydantic/pydantic/tree/main/pydantic-core>. The
  compile-once, validate-fast architecture valgebra's shape follows: a validator
  built once from a schema description and reused, with the walk in Rust and the
  boundary crossings named. It is also a differential oracle: the same schemas
  and values run through both over the fragment where the semantics agree.
- **jiter** — <https://github.com/pydantic/jiter>. The JSON parser valgebra
  uses, and the reason `is_valid_json` can decide in place rather than
  materializing Python objects first.
- **ruff and ty** — <https://github.com/astral-sh/ruff>. ty's semantic crates are
  a set-theoretic type system in Rust, read for how a lattice of types is
  represented and decided. valgebra does not link them.

**The divergences from pydantic-core on the schemas
`tests/test_differential.py` draws are enumerated in that module's docstring**,
each with the choice behind it; read them there — a second list drifts. Outside that
fragment there are more, each a choice another page owns: `MultipleOf` refuses
`nan` and `inf` where pydantic admits them, a `NamedTuple` refuses a plain
tuple, and a held dataclass is re-checked (`tests/test_pydantic_boundary.py`).

## The typing spec

- **The Python typing specification** —
  <https://typing.python.org/en/latest/spec/>. What an annotation means. Where
  valgebra's runtime semantics and a static reading differ, the difference is a
  valgebra decision and is stated in `docs/` as one.

The distinction this page keeps: a **fact** is verified from a reference; a
**decision** is a valgebra policy choice. Do not blur them.

## The binding

- **PyO3** — <https://github.com/PyO3/pyo3> and its guide. Classes, conversions,
  and the free-threading rules the validator's shared-across-threads guarantee
  rests on. Its global reference pool is compiled out (`.cargo/config.toml`,
  held by `tests/test_build_flags.py`); the guide's "Disable the global
  reference pool" says what that removes from each call and what a drop while
  detached does instead.
- **maturin** — <https://github.com/PyO3/maturin>. The mixed Rust/Python layout
  and the wheel build, including the profile-guided build the release lane uses.

## Rust

- **The Rust Reference** — <https://doc.rust-lang.org/reference/>. Particularly
  type layout, which is what makes `#[repr(transparent)]` a property of the type
  rather than a hope, and the overflow rules
  ([the type design page](type-design.md)).
- **The Cargo book, on profiles** —
  <https://doc.rust-lang.org/cargo/reference/profiles.html>.
- **Rust API Guidelines** — <https://rust-lang.github.io/api-guidelines/>.
  Particularly the type-safety chapter: arguments convey meaning through types
  rather than through positional convention.

## Type design

The value-domain design rests on these; [the type design page](type-design.md)
is where they are applied.

- **matklad, "Newtype Index Pattern"** —
  <https://matklad.github.io/2018/06/04/newtype-index-pattern.html>. One index
  type per collection, constructed in one place. This is the five index spaces.
- **`rustc_index::newtype_index!`** — the same pattern at compiler scale, named
  as the reference implementation and not as a dependency: valgebra writes the
  four pool indices with a macro of its own, `pool_index!` in `ir.rs`, and
  `DefIx` by hand.
- **Wlaschin, "Designing with types: making illegal states unrepresentable"** —
  <https://fsharpforfunandprofit.com/posts/designing-with-types-making-illegal-states-unrepresentable/>.
  The sealed walk mode: its states in one ordered enum, where a pair of
  booleans would admit a combination that means nothing.
- **King, "Parse, Don't Validate"** —
  <https://lexi-lambda.github.io/blog/2019/11/05/parse-don-t-validate/>. The
  frontend is a parser from annotations into the IR, and the indices it mints are
  the proofs that would otherwise evaporate into `usize`.
- **"When Zero Cost Abstractions Aren't Zero Cost"** —
  <https://blog.polybdenum.com/2021/08/09/when-zero-cost-abstractions-aren-t-zero-cost.html>.
  Read alongside every claim above: a newtype is free in layout and not always
  free in codegen, which is why adding one here ends with a budget run.

## Testing and measurement

- **Just et al., "Are Mutants a Valid Substitute for Real Faults?" (FSE 2014)**.
  Mutant detection correlates with real-fault detection independently of
  coverage — the reason the sweeps exist beside the coverage floors.
- **Inozemtseva & Holmes, "Coverage Is Not Strongly Correlated with Test Suite
  Effectiveness" (ICSE 2014)** —
  <https://www.cs.ubc.ca/~rtholmes/papers/icse_2014_inozemtseva.pdf>. Why a line
  floor is a floor and never the primary claim.
- **Papadakis et al., "Mutation Testing Advances" (2019)** —
  <https://mutationtesting.uni.lu/survey.pdf>. The equivalent-mutant problem, and
  why a zero-survivor target is the classic failure mode.
- **Mytkowicz et al., "Producing Wrong Data Without Doing Anything Obviously
  Wrong!" (ASPLOS 2009)**. Why a wall-clock CI budget cannot gate, and why the
  instruction count does.
- **McKeeman, "Differential Testing for Software" (1998)**.
- **Kaner & Bond, "Software Engineering Metrics: What Do They Measure and How Do
  We Know?" (2004)** — <https://kaner.com/pdfs/metrics2004.pdf>. Construct
  validity: ask what a number measures before asking whether it is high.

## Tooling

cargo-mutants <https://mutants.rs/>; cargo-llvm-cov; cargo-fuzz; hypothesis;
proptest; cachegrind
<https://valgrind.org/docs/manual/cg-manual.html>; cargo-deny; zizmor;
gh-actions-lock <https://github.com/github/gh-actions-lock>.

## The toolchain baseline

Read the pins from the files that own them, not from prose: `Cargo.toml` for the
Rust edition and MSRV, `pyproject.toml` for the supported Python range and the
tools' floors, `uv.lock` for the Python tools' versions, `.github/workflows/`
and `.github/actions/` for the Rust tools, zizmor, uv and maturin,
`.github/workflows/actions.lock` for the commit each action runs, and
`.github/workflows/ci.yml` for the interpreter matrix and the nightly the fuzz
lane uses. A pin quoted in prose goes stale the
release it moves.
