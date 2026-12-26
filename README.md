# valgebra

MIT or Apache-2.0, at your option.

**A closed, minimal Boolean algebra of sets of values.** A schema denotes a *set of
values*, written as a Python type annotation, or with a combinator where an
annotation cannot spell the set. Validating asks whether a value you already hold is
a member — no copy, no coercion — and comparing two schemas asks whether one set lies
inside the other. Python's objects are the universe the sets are read in, and the
values of JSON, of TOML and of an array are
[sets inside it](https://ppigazzini.github.io/valgebra/explanation/universes/).

`union`, `intersection`, `complement`, refinement, and fixpoints are the
combinators; they **close** into a lattice whose laws are property-tested, and
every other pattern is **derived** from them by composition rather than bundled as
a special combinator. The schema compiles to a Rust validator, so a check is cheap
enough to run on every request.

📖 **Documentation: <https://ppigazzini.github.io/valgebra/>**
[How it works](https://ppigazzini.github.io/valgebra/explanation/how-it-works/) follows a schema
from its annotation to its two answers, membership and inclusion, a diagram for each step.

🤖 **For AI assistants and coding agents:** the documentation is also published as
[`llms.txt`](https://ppigazzini.github.io/valgebra/llms.txt) (a curated manifest)
and [`llms-full.txt`](https://ppigazzini.github.io/valgebra/llms-full.txt) (the
full text, including the API reference) per the [llmstxt.org](https://llmstxt.org)
convention.

> [!WARNING]
> **Pre-alpha.** Published to PyPI; the API works, and every `0.0.x` release
> may break it, saying where in its notes
> ([versioning](https://ppigazzini.github.io/valgebra/changelog/#versioning-and-what-counts-as-a-break)).

## Schemas are sets; the operators are *or*, *and*, *not*

The everyday case looks like any validator — a type annotation is a schema, and
checking it asks whether a value belongs to the set the annotation denotes:

```python
from typing import TypedDict

from valgebra import ValidationError, Validator


class User(TypedDict):
    name: str
    age: int


is_user = Validator(User)

assert is_user.is_valid({"name": "Ada", "age": 36})
assert not is_user.is_valid({"name": "Ada", "age": "unknown"})

# validate() raises a structured error pointing at the offending value
raised = False
try:
    is_user.validate({"name": "Ada", "age": "unknown"})
except ValidationError as err:
    raised = True
    assert err.code == "int_type"
    assert err.path == ("age",)
assert raised
```

What sets valgebra apart starts when you treat schemas *as the sets they denote*.
Because membership is Boolean, `union`, `intersection`, and `complement` are
exactly *or*, *and*, and *not* on every value the walk finishes, and they compose
any schema into a lattice:

```python
from valgebra import Validator, complement, intersection

non_bool_int = intersection(int, complement(bool))  # an int that is not a bool
assert non_bool_int.is_valid(5)
assert not non_bool_int.is_valid(True)

# Schemas are first-class values you can compare as sets — soundly.
assert Validator(bool).is_subtype_of(int)  # subtyping is set inclusion
assert Validator(bool | int).is_equivalent(int)  # same set, different syntax
assert intersection(int, complement(int)).is_empty()  # provably no value
```

## What makes it peculiar

- **A real, closed Boolean algebra.** Schemas compose with `union`,
  `intersection`, and `complement` into a lattice with `anything` as top and
  `nothing` as bottom. Every Boolean law — associativity, idempotence, absorption,
  distributivity, De Morgan, double negation — is *property-tested against the
  membership relation*, not asserted. A walk that stops — at the depth bound,
  on a value holding itself, at a predicate that raised — decides nothing, and
  where nothing else decided, a schema and its complement both refuse the value
  ([the laws](https://ppigazzini.github.io/valgebra/guides/algebra/#the-laws-hold)).
- **Minimal: a derived pattern does not ship.** valgebra bundles no
  `conditional`, no `at_least_one`, no `one_of`. Those are **derived** by
  composition (see [below](#everything-else-is-derived)). A named wrapper for a
  one-line composition would make a standard library, not a schema algebra.
- **Schemas are comparable values.** `is_subtype_of` (inclusion),
  `is_equivalent` (mutual inclusion), and `is_empty` (unsatisfiable) form a
  **sound** decision procedure: a `True` is correct for every value that answers
  Python's questions consistently ([the trust base](https://ppigazzini.github.io/valgebra/explanation/soundness/#what-this-argument-assumes)),
  and the procedure decides a wide fragment completely and stays conservative
  beyond it. Keep `is_equivalent` (semantic) distinct from `==` (the schema's
  normal form).
- **A normal form by construction.** A schema is built in the lattice normal
  form, so `repr` shows it and `==` compares it: `union(int, int)` is `int` and
  `union(str, int)` is the schema `union(int, str)` is.
- **`Any` is the top, spelled.** A validator asks one question — does this
  value belong — and to it `Any` admits every value, exactly as `anything` does.
  They are the same schema and obey the same laws; what you wrote is kept for
  `repr`, not for the algebra.
- **Check, don't parse.** `validate`/`is_valid` never copy or coerce; the proof
  is about the object you keep, not a reconstructed copy. `ensure` is the
  separate, explicit value-returning mode.
- **Typing-first.** Standard annotations are the primary notation, read through
  the typing spec's own introspection. Union has the operator typing already
  uses, `|`; intersection and complement stay spelled out because typing has no
  operator for them and valgebra invents none.

```python
from typing import Any

from valgebra import Validator, anything, complement, union

# A schema is built in the lattice normal form, so `repr` shows it.
assert repr(complement(complement(int))) == "int"  # double negation
assert repr(union(int, int)) == "int"  # idempotence
assert repr(union(str, int)) == "int | str"  # commutativity

# `anything` is the lattice top, and `Any` is the same set under another name.
assert repr(complement(anything)) == "nothing"  # top obeys the laws
assert repr(Validator(Any)) == "Any"  # the spelling is kept

# Union has typing's `|`; intersection and complement stay spelled out.
assert (Validator(int) | str | None).is_equivalent(union(int, str, None))
```

## Everything else is derived

Because the algebra is closed, the patterns other libraries ship as built-in
combinators are one-line compositions here. "If it is an `int`, it must be
non-negative" is a `union` of two intersections — no `implies` primitive exists,
you derive it:

```python
from typing import Annotated

import annotated_types as at

from valgebra import anything, complement, intersection, union


def implies(condition, then, otherwise=anything):
    return union(
        intersection(condition, then),
        intersection(complement(condition), otherwise),
    )


non_negative_if_int = implies(int, Annotated[int, at.Ge(0)])
assert non_negative_if_int.is_valid(5)
assert not non_negative_if_int.is_valid(-1)
assert non_negative_if_int.is_valid("not an int")  # not an int: admitted
```

The same handful of operators derives first-matching-case dispatch, key
cardinality ("at least one of these keys", "exactly one", "not both"),
length-bounded lists, and conditional records. The recipes — each runnable and
explained — live in the **[Boolean algebra guide](https://ppigazzini.github.io/valgebra/guides/algebra/#composition-recipes)**.

## Recursive schemas and JSON

Recursive (`recursive`) schemas describe trees and JSON-like data, and JSON input
is parsed in Rust and checked by the same walk: `is_valid_json` reads the parsed
tree in place, with no Python objects for its structure, while `validate_json`
and `load` build the Python value, since a report summarizes it and `load`
returns it ([JSON input](https://ppigazzini.github.io/valgebra/guides/json/)):

```python
from valgebra import Validator

assert Validator(list[int]).is_valid_json(b"[1, 2, 3]")  # parse + check in Rust
assert Validator(list[int]).load("[1, 2, 3]") == [1, 2, 3]  # and keep the value
```

`load` is the one to reach for when the document is data you go on to use: it
returns the parsed value, so an untrusted payload is parsed once instead of once
by `json.loads` and again by the check.

## One algebra, several value universes

Python's objects are the universe a schema reads, and what a format holds is a set
inside it: a set you can write, and asking about its values is a meet with it.
JSON's values, TOML's, and arrays by their `shape` and `dtype` take no node, mode
or keyword, and the relations hold inside them as they do outside ([Several value universes](https://ppigazzini.github.io/valgebra/explanation/universes/)):

```python
from valgebra import complement, intersection, recursive, union

number = intersection(int | float, complement(bool))
json_value = recursive(
    lambda value: union(None, bool, number, str, [value], {str: value})
)

assert json_value.is_valid({"a": [1, 2.5, None]})
assert not json_value.is_valid((1, 2))  # a tuple is no JSON value
assert intersection(json_value, bytes).is_empty()
assert intersection(json_value, list[int]).is_subtype_of(list[int | float])
```

## Two ways to use it

### As a contract in your codebase

Reach for valgebra when you **already hold a Python object** — a parsed request
body, a config dict, an LLM tool-call argument, a function input — and need to
*check* it against a composable, inspectable contract on the hot path, cheaply
enough to run on every request or every agent turn. Because the algebra is
closed, a subsystem's contract is the *intersection* of its parts' contracts, an
exclusion is a *complement*, and a migration is "old schema *or* new" — contracts
refactor like code instead of decaying into opaque predicate functions.

Start at the [tutorial](https://ppigazzini.github.io/valgebra/get-started/tutorial/); the [recipes](https://ppigazzini.github.io/valgebra/get-started/recipes/)
do three of those tasks end to end, and the [algebra guide](https://ppigazzini.github.io/valgebra/guides/algebra/)
covers composition.

### As a harness over a codebase that has none

A schema is an ordinary annotation, so valgebra reads the annotations a codebase
**already has** and answers questions about them the interpreter cannot. Nothing
is added to the code under study: the schemas live in the script asking the
question, and valgebra stays a development dependency. This is the mode that
suits an agent working on a codebase it did not write. A constraint is read off
the `annotated_types` vocabulary; metadata another library writes for itself,
such as msgspec's `Meta` or pydantic's `Field`, is that library's and is
ignored, so a field carrying it reads as its base.

The sharpest question it can settle is whether a contract the code *implies* is
one anything *enforces*. A parameter used as a divisor must not be zero; one
whose attribute is read must not be `None`. The body states that by using the
value that way, and `declared ∧ ¬implied` is exactly the set of values that pass
the type check and break the function:

```python
from valgebra import Validator, complement, intersection


def unenforced(declared: object, implied: object) -> list[object]:
    """Values the declaration admits and the body cannot survive."""
    breaking = intersection(Validator(declared), complement(Validator(implied)))
    probes: list[object] = [None, 0, "", []]
    return [p for p in probes if breaking.is_valid(p)]


# `def make_grid(columns: int)` whose body computes `idx // columns`:
# the annotation is correct, the code typechecks, and zero breaks it.
assert unenforced(int, complement(Validator(0))) == [0]
```

Others in the same shape — a branch its own annotation makes unreachable, a union
arm another already covers, an annotation that admits nothing, an override that
narrows its base, and which arms of a union a test run never reached:

```python
from valgebra import Validator, intersection

# `if isinstance(key, bytes)` inside `def __setitem__(self, key: str, ...)`.
# The branch is dead, so the code and its annotation disagree about what arrives.
assert intersection(Validator(str), Validator(bytes)).is_empty()

# `bool | int` is `int`: bool is a subclass, so the arm adds nothing.
assert Validator(bool | int).is_equivalent(int)

# `except (OSError, TimeoutError)` names one class that contains the other.
assert Validator(TimeoutError).is_subtype_of(OSError)
```

**[Inspecting a codebase](https://ppigazzini.github.io/valgebra/guides/inspection/)** is the full set of recipes, with
what each cannot see.

Neither mode requires the other. A codebase can adopt valgebra as a runtime
contract, or never import it in its own source and still be studied with it.

## How it compares

valgebra **checks an object you already hold**; it never coerces or constructs.
That makes it different from the tools you might already use:

- **pydantic** parses untrusted input into typed models *with coercion and
  defaults*, and guarantees the type of what it *returns*. Use it for ingestion;
  use valgebra to check a value you already hold — including one pydantic built.
- **msgspec** *deserializes* bytes into structs, and it checks on that path
  only. A `Struct` constructor validates nothing, and
  `convert` hands back a `Struct` you already hold without re-examining it —
  there is no membership call to ask instead. Use it to decode; use valgebra
  to check what you decoded.
- **jsonschema** validates a document against a JSON Schema. valgebra reads type
  annotations and no JSON Schema document;
  [valgebra-jsonschema](https://ppigazzini.github.io/valgebra-jsonschema/) reads one
  into a valgebra set, which answers membership and inclusion as any other does.

### The difference is not only speed

The benchmark below measures one operation: how long a passing check takes.
Three differences do not appear in it, because each is a verdict rather than a
duration. [`tests/test_pydantic_boundary.py`](https://github.com/ppigazzini/valgebra/blob/main/tests/test_pydantic_boundary.py)
runs all three libraries over the same values and asserts every claim here.

**An object you already hold is re-examined.** Handed a value that is already an
instance of the target class, `TypeAdapter.validate_python` returns it without
checking its fields, and `msgspec.convert` returns it under `strict` and
`from_attributes` alike. pydantic's re-check is a config it reads off the
class (`revalidate_instances`): `TypeAdapter` raises `PydanticUserError` rather
than take it, so a class re-checks only once its declaration, or a
`__pydantic_config__` attribute set on it, asks to. msgspec has no such
setting: its checking runs on the decode path, from untyped input. valgebra
reads the schema off the class, and every call asks the same membership
question. Where the class alone is the contract, `instance_of(cls)` asks
that and nothing more, as `isinstance` does.

**A value stays checkable after it changes.** A check that runs at construction
answers about the value handed to the constructor. Membership is a call you
repeat on the same object, with no rebuild:

```python
from dataclasses import dataclass

from valgebra import Validator


@dataclass
class Config:
    lr: float
    steps: int


is_config = Validator(Config)  # derived from the dataclass, never redeclared
config = Config(lr=0.1, steps=10)
assert is_config.is_valid(config)

config.steps = "ten"  # something mutates it later
assert not is_config.is_valid(config)  # the same question, asked again
```

**Schemas answer questions with no value involved.** `is_subtype_of`,
`is_equivalent` and `is_empty` take no value at all, so a contract
no value satisfies is decided from the schemas: `intersection(int, str)` reports
empty without a test case reaching it. Neither `TypeAdapter` nor
`msgspec.inspect` exposes any of the three, and the suite asserts that by
reading both surfaces, so the claim fails if either library grows one.
`complement` is the other half: a set defined by what it *excludes* is a schema
here, and a Python predicate — carried and run, but not reasoned about —
elsewhere.

Where the boundary runs the other way: pydantic in `strict` mode rejects without
coercing on the ingestion path, msgspec reaches a held value through
`convert(to_builtins(value), type=T)` — a check that costs building two objects
and discarding them — and valgebra deep-checks neither a pydantic `BaseModel`
nor a msgspec `Struct`: each reaches the frontend as a bare class, denoting the
set of its instances. Check either one's fields through a mapping view of them.

On a synthetic benchmark a passing check is faster than a strict pydantic
`TypeAdapter` on every shape measured, and far faster than pure-Python
jsonschema. The margins differ by shape and by interpreter, and the
free-threaded build reads differently again, where every element of a mutable
container is read under that container's lock — so the numbers live on one page
with the harness, the machine and the versions beside them rather than being
quoted here. The comparison is not
apples-to-apples and is gated against regression in CI; see the
[performance page](https://ppigazzini.github.io/valgebra/guides/performance/) for the method, the matrix, and the limits.

## Install

valgebra ships prebuilt wheels to PyPI, so installing it needs no Rust toolchain
(Python ≥ 3.11):

```bash
pip install valgebra
# or
uv add valgebra
```

valgebra has no runtime dependency, so a deployment pins its version. A
companion is a package of its own over it:
[valgebra-jsonschema](https://github.com/ppigazzini/valgebra-jsonschema) reads a JSON
Schema into a valgebra set, and
[valgebra-planning](https://github.com/ppigazzini/valgebra-planning) proves a program of
tool calls well-typed over those sets. Each companion's `constraints.txt` at a
release's tag names the valgebra release that companion was tested with, and is the
set to pin together.

To build from source instead — for development or an unsupported platform —
requires [`uv`](https://docs.astral.sh/uv/) and stable Rust (edition 2024, MSRV
1.88):

```bash
git clone https://github.com/ppigazzini/valgebra && cd valgebra
uv sync                 # create .venv and install dev dependencies
uv run --no-sync maturin develop --uv  # build the Rust extension into the venv
```

## Why valgebra (in one screen)

- **Schemas are sets; validation is membership.** Subtyping is set inclusion and
  equivalence is mutual inclusion — sound, deciding a wide fragment and staying
  deliberately conservative beyond it ([foundations](https://ppigazzini.github.io/valgebra/explanation/foundations/),
  [decidability](https://ppigazzini.github.io/valgebra/explanation/decidability/), [soundness argument](https://ppigazzini.github.io/valgebra/explanation/soundness/)).
- **A closed, minimal algebra.** `union`, `intersection` and `complement` close
  over every schema, and the node set is a generating set plus the
  representatives its normal form names, each held to its column by
  [`tests/test_closure_ledger.py`](https://github.com/ppigazzini/valgebra/blob/main/tests/test_closure_ledger.py). The laws are
  property-tested against membership, and a schema is *built* in the lattice
  normal form, so `repr` shows it and `==` compares it.
- **Check, don't parse.** `validate`/`is_valid` never copy or coerce; `ensure` is
  the explicit value-returning mode.
- **One boundary crossing.** Tree walks, key lookups, and bound checks run in
  Rust; a comparison against a Python object — a literal, a refinement predicate,
  or an instance or attribute check — is the documented step into Python, never a
  silent fallback.
- **Immutable and thread-safe** by design. Free-threaded (no-GIL) CPython 3.14
  and 3.15 are supported, with `cp314t` and `cp315t` wheels for Linux, macOS and
  Windows x64.

## Project

- **Versioning** follows [SemVer](https://semver.org/); changes are recorded in
  [the changelog](https://github.com/ppigazzini/valgebra/blob/main/CHANGELOG.md). Releases are dispatch-driven and published to PyPI
  through trusted publishing — no tag push publishes.
- **Contributing**: [the contributing guide](https://github.com/ppigazzini/valgebra/blob/main/CONTRIBUTING.md) and [the agent instructions](https://github.com/ppigazzini/valgebra/blob/main/AGENTS.md)
  cover the build-health gate and the project's rules;
  [the architecture map](https://github.com/ppigazzini/valgebra/blob/main/ARCHITECTURE.md) places the components.
- **Security**: the load-bearing property is *soundness of acceptance* — an
  accepted value really belongs to the schema's set, and a relation proved
  holds. Report issues privately per [the security policy](https://github.com/ppigazzini/valgebra/blob/main/SECURITY.md). valgebra is
  pre-alpha and unaudited.

## License

Licensed under either of [Apache License, Version 2.0](https://github.com/ppigazzini/valgebra/blob/main/LICENSE-APACHE) or
[MIT license](https://github.com/ppigazzini/valgebra/blob/main/LICENSE-MIT) at your option. Contributions are dual-licensed as
above unless you state otherwise.
