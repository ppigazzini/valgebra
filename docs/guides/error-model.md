---
description: Exception type, error codes, and the violation path format.
---

# Error model

When a value does not satisfy a schema, `validate` raises `ValidationError`. The
exception is not just a message: it carries a stable, machine-readable model
meant to be read by tools and agents, not only humans.

## The shape

A `ValidationError` exposes:

- `errors` — a tuple of structured items, one per failure. Each item is a plain
  dict, of the type `ErrorItem` a caller annotates with, with these keys:
  - `code` — a stable, machine-readable code (e.g. `int_type`, `missing_key`,
    `too_short`).
  - `path` — the location of the offending value from the root, a tuple of
    string keys, integer keys and integer indices (empty at the root). A string
    key is itself, in full, and an **integer key is itself as an integer** —
    within the interpreter's limit on the decimal digits it converts
    (`sys.set_int_max_str_digits`), and `True`/`False` with them, since
    `d[True]` and `d[1]` are one entry — so walking the path back down reaches
    the value: `d[2]` and `d["2"]` are different entries and the path says
    which. A key past that limit is its hexadecimal text, `'0x...'`: the
    standard library's JSON encoder writes an integer in decimal and refuses
    one past the limit, and no JSON document holds such a key. A key that is
    neither, and a string holding a lone surrogate, has no spelling here and
    appears as its `repr` — naming the key rather than being one a caller can
    index back with. That entry is text, so it can equal a string key's:
    `{None: "x"}` and `{"None": "x"}` both fail at `("None",)`. A caller
    walking a path back down over keys of other types tells the two apart by
    the container, where `"None"` is no key of the first. A failure of a key,
    and one at a place inside it, a position of a tuple key, end their path at
    the key, since no subscript reaches into one.
  - `message` — the rendered one-line human message, `at <location>: expected
    <expected>, got <value> [<code>]`. The location writes a key as itself and
    an index or an integer key in brackets, `items[2].id`, an integer longer
    than the interpreter converts to decimal (`sys.set_int_max_str_digits`) in
    hexadecimal, `[0x...]`; a key that is not a
    bare name — empty, or holding a `.`, a bracket, whitespace or a control
    character — is written as a subscript of its Python literal, `['a.b']`, so
    no two string or integer keys read alike and the message stays on one
    line. A string key past eighty characters is written as a subscript of its
    first eighty, quoted, and `...` where the quote would close, as a value
    summary is cut: `['kkk...]`; an integer key of more digits is cut to its
    first eighty characters the same way, `[1000...]`. A document's key is written
    into the message of every failure under it, so written whole the report would
    grow as the key's length times the failures' count; the `path` keeps the key
    whole. A key of any other type is written as its `repr`, and reads as the
    string key with that text. A refused key is followed by `, key`: `at a, key`
    is the key `"a"` and `at a` the value under it, and `('x',), key[0]` is
    position 0 of the key where `('x',)[0]` is position 0 of its value.
  - `expected` — a short label of the expected set (e.g. `int`).
  - `value` — the first eighty characters of the offending value's `repr`, and
    `...` where it has more.
  - `part` — `"key"` where the failure is of the key the path ends at, or of a
    place inside it. No other item has it, so `item.get("part") == "key"` tells
    a refused key from the value under it.
- `message`, `code`, `path`, `expected`, `value` — scalar convenience
  attributes mirroring the first item. `str(exc)` is a summary of every failure.

A key and the value under it stand at one path, and a value can print as its key
does. The message and `part` say which was refused:

```python
from valgebra import ErrorItem, ValidationError, Validator


def refused_keys(items: tuple[ErrorItem, ...]) -> list[tuple[str | int, ...]]:
    return [item["path"] for item in items if item.get("part") == "key"]


raised = False
try:
    Validator(dict[int, int]).validate({"a": "a", 1: "b"})
except ValidationError as err:
    raised = True
    assert [item["message"] for item in err.errors] == [
        "at a, key: expected int, got 'a' [int_type]",
        "at a: expected int, got 'a' [int_type]",
        "at [1]: expected int, got 'b' [int_type]",
    ]
    assert refused_keys(err.errors) == [("a",)]
assert raised
```

`ErrorItem` is a `TypedDict`, so a type checker reads each key's type, and as a
schema it is the set of the items: `Validator(tuple[ErrorItem, ...])` admits every
report, in the process that made it or decoded from another's JSON with its paths
as tuples.

Every one of the six is present on every `ValidationError`, however it was made.
The model describes *failures*, so an error you construct yourself reports none
and reads as empty — empty strings and empty tuples — rather than raising
`AttributeError` for an attribute the type declares:

```python
from valgebra import ValidationError

error = ValidationError("something went wrong")
assert str(error) == "something went wrong"
assert error.code == ""
assert error.errors == ()
```

## Crossing a process boundary

The exception pickles, and the structured model travels with it. A worker that
validates and fails delivers the failure itself — code, path and every item of
`errors` — rather than a message it has flattened by hand:

```python
import pickle

from valgebra import ValidationError, Validator

raised = False
try:
    Validator({"a": int}).validate({"a": "x"})
except ValidationError as err:
    raised = True
    restored = pickle.loads(pickle.dumps(err))
    assert restored.code == "int_type"
    assert restored.path == ("a",)
    assert restored.errors == err.errors
assert raised
```

That covers a `multiprocessing` worker, a process pool, a task queue, and a test
runner that forwards failures from a subprocess.

## Aggregation and a limit

By default the walk does not stop at the first failure: it collects every
independent failure — each record field, each sequence or tuple element, each
mapping entry — into `errors`, so one call reports all the problems with a value.

```python
from valgebra import ValidationError, Validator

raised = False
try:
    Validator({"a": int, "b": str, "c": int}).validate({"a": "x", "b": 1, "c": "y"})
except ValidationError as err:
    raised = True
    assert [e["path"] for e in err.errors] == [("a",), ("b",), ("c",)]
assert raised
```

**There is no cap on how many failures come back unless the caller asks for
one.** A list of twenty thousand values of the wrong type reports twenty thousand
entries, and `str()` of that exception is about a megabyte. That is deliberate: a
cap the library chose would make `errors` a sample, and a caller counting entries
or looking for a particular path would be reading a truncated list with nothing
saying it was truncated. A failure costs about 230 bytes held by the exception and
about 790 once `errors` is read, so a document of a million wrong elements reaches
three quarters of a gigabyte. Bounding the cost is the caller's, and there are
two ways to do it — pass `limit=n`, or validate the value in pieces. Each
individual `value` *is* bounded, at eighty characters followed by `...`
(`SUMMARY_CHARS` in `crates/valgebra-core/src/violation.rs`).

`value` is the text `repr` writes, from its start: a dict in its own order, and a
long element cut only where the eighty characters end. Two things differ. The
members of a set are written sorted where they sort, since their order in a set is
the process's and one value reports alike in every process. And an element whose
`__repr__` raises is written `<unrepresentable>`, the rest of the value beside it:

```python
from valgebra import ValidationError, Validator

told = {
    "{'name': 'b', 'age': 1}": {"name": "b", "age": 1},
    "{'a', 'b', 'c'}": {"c", "a", "b"},
    "['" + "x" * 78 + "...": ["x" * 500, "y"],
}
for text, value in told.items():
    try:
        Validator(int).validate(value)
    except ValidationError as err:
        assert err.value == text
    else:
        raise AssertionError("no value here is an int")
```

Pass `limit=n` to stop once `n` failures are found. The report is the full
report's first `n`, in its order, so a caller reading three failures reads the
three the full report leads with, and the walk past them is not paid for:

```python
from valgebra import ValidationError, Validator

raised = False
try:
    Validator(list[int]).validate(["a", 1, "b", "c", "d"], limit=2)
except ValidationError as err:
    raised = True
    assert [e["path"] for e in err.errors] == [(0,), (2,)]
    assert str(err).splitlines()[0] == (
        "the first 2 validation errors (stopped at limit=2):"
    )
assert raised
```

The first line of `str(exc)` counts the failures the value has, `3 validation errors:`,
and names the limit where the walk stopped at it, since whether more follow is not known
there. A report of one failure is that failure's message, under `limit=1` as under none.

`limit` is a count of at least one, and `limit=0` raises `ValueError`. A set's
elements are reported in the order their reports sort, so every failing element
of a set is still walked to find the first `n`. `limit=1` stops at the first
failure, and a union is then refused at the cost of each branch's first.

`ensure`, `validate_json` and `load` take it and mean the same by it, and
`ensure` hands a member back as itself:

```python
from valgebra import ValidationError, Validator

checked = Validator(list[int])
items = [1, 2, 3]
assert checked.ensure(items, limit=1) is items
raised = False
try:
    checked.ensure(["a", 1, "b"], limit=1)
except ValidationError as err:
    raised = True
    assert [e["path"] for e in err.errors] == [(0,)]
assert raised
```

A node-level type mismatch (a value that is not a dict where a record is
expected) is terminal for that subtree: there is nothing to descend into. So is
a wrong length — a fixed shape's arity (`list_length`, `tuple_length`) or a
container's length bound (`too_short`, `too_long`) — which is read after the
kind and before any element, so the elements of a list too long for its bound
are not reported.

An `intersection` follows the same rule across its members. Each member is
checked and each failure collected, until one rejects the value *itself* rather
than something inside it — then the rest are not run, because they would
describe a value already known to be the wrong kind of thing. A class with
declared attributes is built as `isinstance` met with an attribute record, so a
value of the wrong class reports `instance_type` alone, not that same value's
missing attributes as well. A member that fails *inside* the value — an element,
a field, an attribute — leaves the others meaningful, and they are still
collected. A failure two members share, as a missing key both records require,
is reported once.

```python
from dataclasses import dataclass

from valgebra import ValidationError, Validator


@dataclass
class Point:
    x: int


raised = False
try:
    Validator(Point).validate(object())
except ValidationError as err:
    raised = True
    assert [(e["code"], e["path"]) for e in err.errors] == [("instance_type", ())]
assert raised
```

## Unions report the closest branch

When a value matches no branch of a union, valgebra does not dump every branch's
failure. It reports the **closest** branch — the one that descended furthest into
the value before failing, which is the branch whose first failure lies deepest —
and that branch's own (aggregated) errors:

```python
from valgebra import ValidationError, union

raised = False
try:
    union(int, {"a": int}).validate({"a": "x"})
except ValidationError as err:
    # The value is a dict, so the record branch is closer than `int`.
    raised = True
    assert err.errors[0]["path"] == ("a",)
    assert err.errors[0]["code"] == "int_type"
assert raised
```

When no branch makes any progress past the union's own location — for example
`int | str` against a float, where every branch is a flat type mismatch — there
is no closer branch, so a single `union_error` is the honest report. A
`complement` likewise reports one failure at its location.

Of several **record** branches, one is explained. Where every record branch pins
one key to constants, `None` among them — a tag — it is the record whose
constants hold the value's entry there, however much of the value another admits: every other record refuses
the tag itself. So a value tagged for one record of a union is reported against
that record:

```python
from typing import Literal

from valgebra import ValidationError, union

shapes = union(
    {"kind": Literal["circle"], "r": float},
    {"kind": Literal["square"], "side": float},
)
raised = False
try:
    shapes.validate({"kind": "square", "side": "two"})
except ValidationError as err:
    raised = True
    assert err.errors[0]["path"] == ("side",)
    assert err.errors[0]["code"] == "float_type"
assert raised
```

Where no record's constants hold the entry, no record is reported: the tag alone
refuses the value, and which record was meant is not known. The failure is at the
tag, and names the tags of every record, as a `Literal` of them would. A value that
leaves out a tag every record requires fails there too, with `missing_key`:

```python
from typing import Literal

from valgebra import ValidationError, union

shapes = union(
    {"kind": Literal["circle"], "r": float},
    {"kind": Literal["square"], "side": float},
)
told = [
    (
        {"kind": "hexagon", "side": 1.0},
        "union_error",
        "one of: the literal 'circle', the literal 'square'",
    ),
    ({"side": 1.0}, "missing_key", "required key 'kind'"),
]
for shape, code, expected in told:
    try:
        shapes.validate(shape)
    except ValidationError as err:
        (failure,) = err.errors
        assert (failure["path"], failure["code"]) == (("kind",), code)
        assert failure["expected"] == expected
    else:
        raise AssertionError("a tag no record holds is refused")
```

The other fields are reported once the tag names a record. Where every record pins
several keys, one that names a record is read first, and with none that does, each
key no record holds is a failure.

A union inside the union tells its tags the same way, whether it is written in place,
named, recursive, under a rule or inside an `intersection`, so a union built of smaller
ones reports as the one union it is:

```python
from typing import Literal

from valgebra import ValidationError, recursive, union

statement = recursive(
    lambda inner: union(
        {"kind": Literal["let"], "body": inner},
        {"kind": Literal["print"], "text": str},
    )
)
program = union({"kind": Literal["num"], "value": int}, statement)
told = [
    ({"kind": "print", "text": 1}, ("text",), "str"),
    (
        {"kind": "loop", "body": None},
        ("kind",),
        "one of: the literal 'num', the literal 'let', the literal 'print'",
    ),
]
for value, path, expected in told:
    try:
        program.validate(value)
    except ValidationError as err:
        (failure,) = err.errors
        assert (failure["path"], failure["expected"]) == (path, expected)
    else:
        raise AssertionError("neither value is one of the program's")
```

A mapping beside the records, as `dict[str, int]` is, holds a tag its clauses hold and
refuses any other, and a tag none of them holds is reported with the mapping's own
value type among the constants. An `intersection` of mappings refuses what any one of
them does, and names the value type of the first that refuses the tag.

Where the keys tell nothing — a record leaves the tag free, or may leave it out of
a value that has none, or two members hold it, or a member that may hold a dict no
record does stands beside them, a `complement` or a class — it is the record that admitted the
most of the value before refusing it: the most fields, read with the fields
decided by their own value first, or the most entries where a record is read by
its entries. Then one refused inside a field's nested value comes before one
refused at a field, and the earliest wins a tie.

A record under a rule or inside an `intersection` is a record branch too, read at
the record's own tag, and the tag may be a constant met with its type. The rule
runs on the one branch the tag names, and where it refuses, its failure is the
report, at the union's own location:

```python
from typing import Annotated, Literal, TypedDict

from annotated_types import Predicate

from valgebra import ValidationError, Validator


class Circle(TypedDict):
    kind: Literal["circle"]
    r: int


class Square(TypedDict):
    kind: Literal["square"]
    side: int


def has_an_even_side(shape: Square) -> bool:
    return shape["side"] % 2 == 0


shapes = Validator(Circle | Annotated[Square, Predicate(has_an_even_side)])

raised = False
try:
    shapes.validate({"kind": "square", "side": 3})
except ValidationError as err:
    raised = True
    assert [(e["path"], e["code"]) for e in err.errors] == [((), "predicate_failed")]
assert raised
```

A value the union admits builds no report at all: the union is decided before
any branch is explained, so explaining a branch never runs the `__repr__` of a
value another branch admits.

Under `limit=1` each branch is walked to its first failure and no further,
since that is all the choice reads, so refusing a union costs a walk to the
first failure of each branch rather than the size of the value. Without it every
branch is walked whole, the same branch is chosen, and all of its failures are
reported; `limit=1` reports the one they lead with.

A branch the walk could not answer for keeps its own report rather than the
summary. `recursion_limit`, `recursion_loop`, `mutated_during_validation`,
`predicate_error` and `unresolved_recursion` each say the *walk* stopped rather
than that the value is outside a set, and one can fail at the union's own location -- a predicate that
raised on the branch's own value -- where the progress rule would count it as no
progress and the summary would drop the one sentence saying what to do about it.

A `complement` reads the five the same way. A walk of its inner schema that
stopped has not said the value is outside that schema, so the complement does
not admit the value: it fails at its own location with the code the inner walk
stopped with, where a decided match fails with `unexpected_match`. A union
beside it that admits the value admits it, and a complement above it fails
with the same code.

The inner walk counts as stopped only where nothing in it decided. Its
answer is read in Kleene's strong logic, where a stop is the third value: a
part that refuses the value refuses a list, a record or a meet whatever a
part beside it stopped on, and a branch that admits it admits a union whatever
another branch stopped on. So `complement(list[lists])` admits `[deep, "x"]`
and `["x", deep]` alike, `"x"` deciding both, and the answer is the same
whatever order a dict's keys were inserted in or a record's fields are named.
A value that moved is the exception: the scan that meets the move ends there,
and the complement refuses the value with `mutated_during_validation` whatever
the rest decided. A move is met where a scan reads a container against the count
it took at entry -- a list's positions, a dict's entries, a set's members. A
record reads its fields by name, so a key a field's predicate pops from the dict
is read as missing rather than as a move: the record refuses with `missing_key`
and its complement admits, which is right about the dict as the read found it.

```python
from valgebra import ValidationError, complement, recursive, union

lists = recursive(lambda t: union(int, [t]))
loop: list[object] = []
loop.append(loop)
assert not complement(lists).is_valid(loop)
try:
    complement(lists).validate(loop)
except ValidationError as error:
    assert error.code == "recursion_loop"
else:
    raise AssertionError("a value that contains itself is refused")
```

The closest-branch search is a bounded, best-effort heuristic: it runs only when
a value has already failed the union, and it inspects at most the first 64
branches (`CLOSEST_BRANCH_PROBE_LIMIT` in
`crates/valgebra-py/src/check/walk.rs`). A union wider than that still reports
correctly — the membership decision always considers every branch — but its
error may fall back to the `union_error` summary rather than pinpointing a
branch past the cap, unless the value's tag names a record or no member holds it.
This keeps
building an error for a pathologically wide union (a large `Literal[...]`, say)
bounded; the successful path is unaffected.

## JSON output

Every item is JSON-serializable (the `path` is a tuple of strings and ints), so
the JSON output mode is the standard library:

```python
import json

from valgebra import ValidationError, Validator

schema = Validator({"name": str, "age": int})
raised = False
try:
    schema.validate({"name": "Ada", "age": "old"})
except ValidationError as err:
    raised = True
    payload = json.dumps(err.errors)
    restored = json.loads(payload)
    assert restored[0]["code"] == "int_type"
    assert restored[0]["path"] == ["age"]
    assert restored[0]["expected"] == "int"
assert raised
```

## When a comparison raises

Checking membership reads a value through Python operations that can raise: an
`__eq__` for a literal, a rich comparison for a numeric bound, `isinstance` for a
class, `getattr` for an attribute, `__len__` for a length, `__mod__` for a
multiple-of. A value whose comparison, instance check, or attribute access
**raises an ordinary exception is treated as a non-member** — a value that cannot
answer "are you in this set?" is not in it, the same pragmatic stance
pydantic-core takes. The one ordinary-exception case carved out is a user
predicate (`Annotated[..., some_callable]`): a predicate that raises an ordinary
exception is reported as a distinct `predicate_error`, not folded into an ordinary
failed match, so a buggy predicate stays visible. A warning is such an exception
where the interpreter is told to raise it: a predicate that calls
`warnings.warn` admits its value by default and refuses it with
`predicate_error` under `-W error`.

A predicate is named in its failure by its `__qualname__`: one that returns a
falsy value reads `expected a passing total_games_must_match`, and one that
raises reads the same with what it raised, `expected a passing
total_games_must_match (raised ValueError: ...)`, the exception's text whole,
since it is the predicate's own account of what is wrong. One that returned a
coroutine, a generator or another computation still to run has not answered
either, and reads `(returned an unfinished coroutine, which is no answer)` under
the same `predicate_error`. The code tells the two apart, and no article stands
before a name, which no rule could pick for every one: `is_email`, `user_ok`,
`<lambda>`. A lambda reads `<lambda>`, and a callable with no `__qualname__`, a
`functools.partial` or an instance with `__call__`, its type's name.

```python
from typing import Annotated

import annotated_types as at

from valgebra import ValidationError, Validator


def total_games_must_match(run: dict) -> bool:
    tasks, total = sum(run["tasks"]), run["total"]
    if total != tasks:
        raise ValueError(f"From tasks: {tasks}. From the run: {total}")
    return True


checked = Validator(Annotated[dict, at.Predicate(total_games_must_match)])
raised = False
try:
    checked.validate({"tasks": [60, 40], "total": 102})
except ValidationError as err:
    raised = True
    assert err.errors[0]["expected"] == (
        "a passing total_games_must_match"
        " (raised ValueError: From tasks: 100. From the run: 102)"
    )
assert raised
```

A **fatal interpreter signal is never folded** — at every site, the predicate and
attribute access included. A base exception that is not an ordinary exception
(`KeyboardInterrupt`, `SystemExit`, `GeneratorExit`), or a `MemoryError` or
`RecursionError`, means the interpreter is unwinding, not that the value is a
non-member, so it propagates out of `validate`/`is_valid` rather than being
reported as "not a member" or a `predicate_error`. On CPython before 3.14, off
musl, the walk raises one itself where a predicate would run with less than 32 KiB of the
thread's stack left, as 3.14 raises one at the Python frame a predicate runs
in: a predicate that re-enters its validator without a base case ends there
([re-entry](../explanation/boundaries.md#your-code-runs-inside-the-check-and-may-call-back-in)). Building a message is one of
those sites: a `__repr__` of the value or of an element of it, of a constant
or bound the message names, or of a key in the path, and a class's `__name__`,
raise the signal out of `validate` rather than reading as `<unrepresentable>`,
which is what an ordinary exception there reads as: an element whose
`__repr__` raises one prints as `<unrepresentable>` inside its container.
Building a validator
and asking a relation are two more: a marker's attributes, a bound's conversion
and length, the repr a refusal names, and the predicate, `__eq__` or comparison
a relation probes a literal or a bound with, raise the signal rather than
answering `undecided`, a verdict or a refusal. Comparing, hashing and printing
a validator are the last: a constant whose `__eq__`, `__hash__` or `__repr__`
raises an ordinary exception reads as unequal, as adding nothing to the hash,
and as `<unrepresentable>`, and one raising a fatal signal raises it out of
`==`, `hash` or `repr`. Python's allocator refusing an object valgebra itself
builds raises `MemoryError` too
([limits](limits.md#what-the-bounds-do-not-bound)).

## The model is built when it is asked for

A raised `ValidationError` carries its failures, and the six attributes above
are built by the first access that wants one. A caller that logs `str(error)`
and moves on never pays for the rows; one that reads `errors` pays once, and the
value is kept on the exception so a second read is an ordinary attribute lookup.

The difference is large enough to state: over ten thousand failing rows, a
caller that reads none of them pays about a third of what building every row
would cost. Measure it against your own shape with

```bash
uv run --no-sync --group bench pytest benches/bench_validate.py -k error
```

Nothing about the model depends on it -- the same attributes, the same values,
the same `str()` -- and pickling carries the plain data, because crossing a
process boundary builds the model first.

A failure raised while another exception is being handled carries that
exception as its `__context__`, the way a `raise` inside the `except` block
would, and claims no `__cause__`.

## When a value changes while it is checked

Membership reads a container entry by entry and runs Python at almost every one,
so the container can move underneath the reading: a predicate that writes to the
dict it is checking, and — on a free-threaded interpreter — another thread
writing to a shared value. A reading interrupted that way decides nothing about
the contents, so it is reported rather than guessed: the value is a non-member.
`validate` names a list or a set that moved `mutated_during_validation`, and
reads a dict a second time and reports what it finds there -- the violation the
dict carries by then, or `mutated_during_validation` where it carries none.

```python
from typing import Annotated

import annotated_types as at

from valgebra import ValidationError, Validator

grown = {"a": 1, "b": 2}
schema = Validator(
    {
        "a": Annotated[int, at.Predicate(lambda _: bool(grown.setdefault("c", 3)))],
        "b": int,
        "c?": int,
    }
)

assert schema.is_valid(grown) is False
del grown["c"]  # the predicate added it during the check above
raised = False
try:
    schema.validate(grown)
except ValidationError as error:
    raised = True
    assert error.code == "mutated_during_validation"
assert raised
```

A **dict, a set and a list** are all read this way — each against a count taken
once, while it is read — so each reports rather than guesses; a tuple cannot be
resized and needs no guard. Only a change in the container's **size** costs the
reading, and only while that container is being read. A change that keeps the
size — a value rewritten in place, one key swapped for another, a `pop` and an
`append` — is not seen, and the check answers about what it read; neither is a
change to a container whose own reading has already finished, such as the first
element of a list while the second is walked. The
same code also reports the rarer case of a value that answers two readings
differently — a predicate or an `__eq__` that is not a function of the value —
because it is the same failure: the check has no stable value to decide about.

## The set of codes

There is no hand-maintained list of every code on this page, because a list that
drifts from the walk is worse than none. The codes are declared in three files —
`Schema::error_code` in `crates/valgebra-core/src/ir.rs` for a node's own code,
`crates/valgebra-py/src/codes.rs` for the codes the walk writes, and
`crates/valgebra-core/src/codes.rs` for the ones both read, spelled once — and
`tests/test_error_matrix.py` drives every code a report can carry, with the path
it reports. Read those as the enumeration.

What is guaranteed here is the property a caller depends on: a code is stable and
does not change meaning across releases, so branching on one written down today
keeps working. New codes may appear for node kinds that gain a distinct failure.

**The codes are valgebra's.** Twenty-two of them share the spelling of a member
of pydantic-core's `ErrorType` -- the scalar and container type codes, the
bounds, `too_short` and `too_long`, `multiple_of`, `string_pattern_mismatch`,
`literal_error`, `extra_forbidden`, `json_invalid`, `recursion_loop` -- and the
rest are this library's own: `missing_key`, `instance_type`, `none_type`,
`tuple_length`, `predicate_failed` and the others. No code is promised to be
pydantic-core's, and a failure both report may carry two spellings: a `str`
over its length bound is `too_long` here and `string_too_long` there.

**Every code is reported the same way on both entry paths.** `validate_json` and
`load` parse the document and then walk the *Python value* the parser built, so
a document reaches the same codes a value does, with the same `path`. Three are
the exception, and each because the parser cannot build the value that reaches
them:

| Code | Why no document reaches it |
|---|---|
| `tuple_length` | a document's array is a list, never a tuple, so a tuple schema refuses it by kind first and the code is `tuple_type` |
| `recursion_loop` | a parsed document is a tree, so no value contains itself |
| `mutated_during_validation` | nothing runs against a parsed value while it is read, so it cannot move under the walk |

`tests/test_error_matrix.py` drives every code through both modes and both
paths. For `tuple_length` it carries that reason beside the code a document
gets *instead*, and it names the test that drives each of the other two, so the
claim is one a test can refute. `missing_attribute` is reached through a
`Protocol`, whose attribute record stands with no class beside it: a parsed
object is a `dict`, which carries no attribute, so a protocol refuses a
document member by member with that code.

## Determinism

For a given schema and value the error model is deterministic: the same codes,
paths, and order across runs and platforms. Tools can diff it. A set has no
positions, so its failing elements are reported in the order of everything they
say -- the value each names, its code, its path inside the element, what it
expected -- rather than the order the interpreter hands them over, which moves
with the hash seed; `limit=1` keeps the first of that order. The exact output
is locked by snapshot tests (the message format on the Rust side, the structured
`errors` on the Python side), so any change to it is reviewed, never silent.

The order is the walk's, and it is the order `limit=n` cuts. A
record's failures -- a `TypedDict`'s, a dataclass's, a dict written as a schema
-- come by field name, whatever order the class declares its fields in and
whatever order the value holds its keys in, a missing key in its name's place,
and a key a closed record does not declare comes after them, in the value's
order. A mapping's failures come in the value's order, a key's before its
value's, and a sequence's by position. A record reads its fields in that order
and stops at the `n`th failure, so `limit=1` reads as many fields as it takes to
meet one: the key a value inserted first is known only once every field is read,
and naming it would cost the full report.

```python
from typing import TypedDict

from valgebra import ValidationError, Validator


class Point(TypedDict):
    z: int
    a: int


for value in ({"z": "x", "a": "y"}, {"a": "y", "z": "x"}):
    raised = False
    try:
        Validator(Point).validate(value)
    except ValidationError as err:
        raised = True
        assert [e["path"] for e in err.errors] == [("a",), ("z",)]
    assert raised
```

## Message style guide

Messages and codes follow a fixed style so they stay predictable:

- One line, present tense, of the form `expected <X>, got <Y> [<code>]`; a
  located failure prefixes `at <path>: `. The value's `repr` and a class's name
  are written as they are, so one whose text holds a newline spans lines.
- The `code` is stable and machine-readable; it is the field to branch on, not
  the prose. Codes do not change meaning across releases.
- `expected` names the set, `value` is a short repr of what was found, truncated
  so a large value cannot flood the message. A union names each of its branches,
  bounded, as each would name itself alone, a refined branch its base and its
  bounds: `one of: int and >= 10, int and < 0`, a predicate branch its callable:
  `str and a passing is_slug`, and a complement what it excludes:
  `not (int and >= 0)`. Clauses are a disjunction, so a key several of a mapping's
  clauses hold names each of their values the same way, a key one holds is refused by
  its value, and a key none holds is the failure alone.
- A `complement`, and a `union` on which no branch makes progress, report at the
  location of the combinator. A union whose closest branch descended into the
  value reports that branch's failures, never a discarded branch's, and a union
  of records and mappings none of which holds the value's tag, with no other member a
  dict may be in, reports at the tag.

## What a union's `expected` says

A union that no branch admits reports one failure at the union's own location,
and its `expected` names each branch the way that branch names itself when it is
the only thing that failed:

```python
import enum
from typing import Annotated, Literal

import annotated_types as at

from valgebra import ValidationError, Validator, complement, intersection, union


class Backend(enum.Enum):
    TORCH = "torch"


def is_slug(value: str) -> bool:
    return value.isidentifier()


def expected_of(spec: object, value: object) -> str:
    try:
        Validator(spec).validate(value)
    except ValidationError as err:
        return err.expected
    raise AssertionError("expected a failure")


assert (
    expected_of(Literal["torch", "jax"], "tensorflow")
    == "one of: the literal 'torch', the literal 'jax'"
)
assert expected_of(union(Backend, Literal["cpu"]), "arcfase") == (
    "one of: the literal 'cpu', Backend"
)
assert expected_of(union(str, intersection(int, complement(bool))), 1.5) == (
    "one of: str, int and not bool"
)
assert expected_of(complement(int | str), 1) == "not (int or str)"
assert expected_of(union(int, Annotated[str, at.Predicate(is_slug)]), "a b") == (
    "one of: int, str and a passing is_slug"
)
```

A `Literal[...]` builds a union of its constants, so its branches are the
constants and the message lists them. An `Enum` branch names the class, as it
does alone. A meet names what each of its members admits, joined with `and`,
and a class with declared attributes, which is a meet too, names the class. A
complement names what its inner schema admits after a `not`, with a union or a
meet in parentheses, alone as it does as a branch.

The list is bounded at 64 labels (`UNION_LABEL_LIMIT` in
`crates/valgebra-py/src/check/walk.rs`) and ends in `...` beyond that, so a
union wide enough to be a generated table reports a readable prefix. A branch
that is itself a union contributes its own members, so the label count and the
branch count are not the same number. See [resource limits](limits.md).

A validator writes the text at its first refusal and reads it at each one after,
so a function or a class renamed in between is named as it was. A constant's own
`repr`, and a name a metaclass or a callable object answers, are read each time.

**`expected` describes the schema as built, not a canonical name for the set.**
`int | str` and `~(~int & ~str)` denote one set and read differently, `one
of: int, str` and `not (not int and not str)`, in the same way `repr` renders
the schema that was built. Read
`expected` to see what was asked for; use [`is_equivalent`](algebra.md) to ask
whether two schemas mean the same thing.

*As built* rather than *as written*, because the constructors fold: `complement`
cancels a complement, `union` collapses a join carrying a schema beside its own
complement, and `intersection` collapses the meet of that pair.
`complement(complement(int))` is the schema `int`, so it reports `int_type` and
names `int` — there is no second schema left to report. `intersection(int,
complement(int))` is `nothing`, so it reports `no_match` and names `nothing`,
for the same reason.

## Which spelling produces which code

Two spellings of the same singleton denote the same set and are `is_equivalent`,
but they build different schema shapes and so report differently:

```python
from typing import Literal

from valgebra import ValidationError, Validator


def report(spec: object) -> tuple[str, str]:
    try:
        Validator(spec).validate("x")
    except ValidationError as err:
        return err.code, err.expected
    raise AssertionError("expected a failure")


assert report("active") == ("literal_error", "the literal 'active'")
# `Literal[x]` with one member *is* that literal: a join of one member is the
# member, settled where the schema is built.
assert report(Literal["active"]) == ("literal_error", "the literal 'active'")
```

`Literal[...]` builds a union of its constants, and a union of several reports
`union_error`. A union of **one** is that one, folded where the schema is built,
so `Literal["active"]` is the literal leaf: it reports `literal_error` and
compares equal to `Validator("active")` under `==`.

Branch on the code you actually observe for the spelling you actually write.
