"""A union has to name what its branches accept.

A value that matches no branch of a union is reported at the union's own
location, and `expected` is the only part of that report naming the alternatives.
The commonest shape a field has is a set of permitted values, so `expected` is
where a caller looks for them -- and if it names the *kinds* of the branches
instead, every caller writes the list out again by hand.

`docs/guides/error-model.md` states the rule these tests hold: `expected` names the
set.
"""

from __future__ import annotations

import enum
import sys
from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated, Any, Literal

import pytest
from annotated_types import Ge, Lt, MaxLen, MultipleOf, Predicate

from valgebra import (
    Regex,
    ValidationError,
    Validator,
    complement,
    intersection,
    recursive,
    union,
)

if TYPE_CHECKING:
    from collections.abc import Callable


class _Backend(enum.Enum):
    TORCH = "torch"
    JAX = "jax"


def _expected(spec: object, value: object) -> str:
    with pytest.raises(ValidationError) as info:
        Validator(spec).validate(value)
    return str(info.value.errors[0]["expected"])


@pytest.mark.parametrize(
    ("spec", "value", "wanted"),
    [
        # A literal union is the enum-shaped field; the members are the point.
        (Literal["torch", "jax"], "tensorflow", ["'torch'", "'jax'"]),
        # A single-constant Literal is a union of one, and must not say "union".
        (union(Literal["only"], int), 1.5, ["'only'", "int"]),
        # An Enum branch names the class, as it does when it fails alone.
        (union(_Backend, Literal["cpu"]), "arcfase", ["_Backend", "'cpu'"]),
        # Mixed scalars, each branch named by its kind.
        (int | str, 1.5, ["int", "str"]),
    ],
)
# PROMISE: What a union's `expected` says
def test_a_union_names_what_its_branches_accept(
    spec: object, value: object, wanted: list[str]
) -> None:
    expected = _expected(spec, value)
    for token in wanted:
        assert token in expected, expected


def test_a_complement_names_the_set_it_excludes() -> None:
    """A complement names what it negates, not the kind of node that is."""
    admin = complement(Literal["admin"])
    assert _expected(admin, "admin") == "not the literal 'admin'"
    assert _expected(union(intersection(str, admin), None), 5) == (
        "one of: None, str and not the literal 'admin'"
    )
    assert _expected(complement(int | str), 5) == "not (int or str)"


def test_a_branch_is_named_as_it_would_name_itself_alone() -> None:
    """The label a branch carries in a union is the one it carries by itself."""
    alone = _expected(Literal["torch"], "tensorflow")
    inside = _expected(union(Literal["torch"], int), "tensorflow")
    assert alone in inside, (alone, inside)


def test_a_wide_union_does_not_produce_an_unbounded_message() -> None:
    """The report stays bounded however wide the union is."""
    wide = union(*[Validator(f"code_{index:04d}") for index in range(500)])
    expected = _expected(wide, "absent")
    assert len(expected) < 2000, len(expected)
    assert expected.endswith("...")


def test_a_wide_union_renders_only_the_labels_it_names() -> None:
    """A label past the bound is not rendered, so a constant's code is not run.

    A literal's label is its constant's `repr`, which is code a caller wrote,
    and a refused union names sixty-four labels. Rendered for every member and
    dropped past the bound, five hundred members would run five hundred of them
    for a message that keeps sixty-four.
    """
    rendered: list[int] = []

    class Code:
        def __init__(self, index: int) -> None:
            self.index = index

        def __eq__(self, other: object) -> bool:
            return isinstance(other, Code) and other.index == self.index

        def __hash__(self) -> int:
            return self.index

        def __repr__(self) -> str:
            rendered.append(self.index)
            return f"Code({self.index})"

    wide = union(*[Validator(Code(index)) for index in range(500)])
    rendered.clear()
    expected = _expected(wide, "absent")
    assert expected.endswith("...")
    assert len(rendered) == expected.count("Code(") == 64


def test_the_label_bound_is_not_the_branch_bound() -> None:
    """A branch that is itself a union contributes many labels, not one.

    A nested union flattens into the label list, and `Literal[...]` builds one
    of its constants -- so a two-branch union can carry a hundred labels. The
    two counts are bounded separately because they are separate quantities.
    """
    hundred = union(*[Validator(f"c{index}") for index in range(100)])
    spec = union(hundred, int)  # two branches
    expected = _expected(spec, 1.5)
    # Sixty-four labels, of which `int` is one: the members of a join are held in
    # the normal form's order, and a kind sorts before a literal.
    assert expected.count("the literal") == 63
    assert expected.startswith("one of: int, ")
    assert expected.endswith("...")


# `CLOSEST_BRANCH_PROBE_LIMIT` in `crates/valgebra-py/src/check/walk.rs`. Not
# published, so it is written here and this test is what holds the two together:
# raise the constant and the first case stops falling back.
CLOSEST_BRANCH_PROBE_LIMIT = 64


@pytest.mark.parametrize(
    ("before", "explained"),
    [
        (CLOSEST_BRANCH_PROBE_LIMIT - 1, True),
        (CLOSEST_BRANCH_PROBE_LIMIT, False),
    ],
)
def test_the_closest_branch_probe_stops_at_its_cap(
    before: int, *, explained: bool
) -> None:
    """The probe re-walks the first branches only, and says so by falling back.

    A union that matches nothing is explained through its *closest* branch --
    the one that descended furthest -- and finding it costs a second walk per
    branch. That pass is capped, so a wide union's error stays linear in the cap
    rather than in the branch count, and a branch past the cap is not the one
    reported however deep it would have got.

    The branches are named so the order is the one the assertion needs: a union
    is built in a normal form, so its members are sorted rather than left in the
    order they were written.
    """
    deep = {"zz": {"b": int}}
    spec = union(*({f"a{at:03d}": int} for at in range(before)), deep)
    with pytest.raises(ValidationError) as info:
        Validator(spec).validate({"zz": {"b": "not an int"}})
    paths = [error["path"] for error in info.value.errors]
    assert (("zz", "b") in paths) is explained, paths


# BOUND: MAX_LABEL_UNFOLDS
def test_a_union_label_follows_four_references_and_then_names_the_kind() -> None:
    """A branch label follows a chain of definitions to a depth, not forever.

    A reference contributes the label of the definition it names, and a
    definition may name another. The chain is followed four references deep,
    which is far enough for the definitions a caller writes, and past it the
    node's own kind is the honest answer: a label is prose, and a label that
    followed a cycle would be a walk with no end.
    """
    chain = recursive(lambda t: union(int, list[t]))  # ty: ignore[invalid-type-form]

    def wrapped(depth: int) -> Validator:
        schema = chain
        for _ in range(depth):
            schema = recursive(lambda t, inner=schema: union(inner, {"n": t}))
        return Validator(union(schema, bytes))

    def expected(schema: Validator) -> str:
        with pytest.raises(ValidationError) as caught:
            schema.validate("x")
        return caught.value.expected

    # Three wrappers and the chain are four references: every one is followed,
    # and the chain's own branches are named.
    assert expected(wrapped(3)) == "one of: bytes, dict, dict, dict, int, list"
    # A fourth wrapper puts the chain a fifth reference away, which is not
    # followed: its label is the kind of a reference, `value`.
    assert expected(wrapped(4)) == "one of: bytes, dict, dict, dict, dict, value"
    # And a longer chain reads the same, since nothing past the bound is read.
    assert expected(wrapped(9)) == expected(wrapped(4))


def _is_short(text: str) -> bool:
    return len(text) < 1


def _told_twice(
    spec: object, value: object, between: Callable[[], object]
) -> list[str]:
    """Return what one validator says of ``value``, before and after ``between``."""
    validator = Validator(spec)
    told = []
    for step in (between, lambda: None):
        with pytest.raises(ValidationError) as info:
            validator.validate(value)
        told.append(str(info.value.errors[0]["expected"]))
        step()
    return told


@dataclass
class _Point:
    x: int


#: What is no member of any branch below, of a kind none of them holds.
_OUTSIDE = 1j


@pytest.mark.parametrize(
    "beside",
    [
        int,
        Literal["x"],
        Literal[7],
        Literal[True],
        Literal[b"x"],
        None,
        Annotated[float, Lt(0.5)],
        Annotated[int, Ge(3), MultipleOf(2)],
        Annotated[str, Regex("a+"), MaxLen(3)],
        complement(union(Annotated[str, Regex("b")], complex)),
        list[int],
        _Point,
    ],
    ids=str,
)
def test_a_union_of_the_schemas_own_parts_is_named_once(
    beside: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The text a union refuses by is written once, at its first refusal.

    A function's name is a string it stores, so one renamed between two refusals
    shows which of them read it: the first did, and the second reads the text.
    """
    spec = union(beside, Annotated[str, Predicate(_is_short)])
    told = _told_twice(
        spec,
        _OUTSIDE,
        lambda: monkeypatch.setattr(_is_short, "__qualname__", "renamed"),
    )
    assert told[0] == told[1]
    assert "a passing _is_short" in told[0]
    assert _expected(spec, _OUTSIDE) == told[0].replace("_is_short", "renamed")


class _Answering(type):
    """A class whose own class answers for its name."""

    says = "First"

    @property
    def __name__(cls) -> str:  # ty: ignore[incompatible-property-override]
        return _Answering.says


class _Named(metaclass=_Answering):
    pass


class _Rule:
    """A callable that answers for its name, and a constant that does for its text."""

    says = "First"

    def __getattr__(self, name: str) -> str:
        if name == "__qualname__":
            return _Rule.says
        raise AttributeError(name)

    def __call__(self, _: object) -> bool:
        return False


class _Spelled(enum.Enum):
    ONE = "one"

    def __repr__(self) -> str:
        return _Rule.says


@pytest.mark.parametrize(
    "beside",
    [
        _Named,
        Annotated[str, Predicate(_Rule())],
        Literal[_Spelled.ONE],
        complement(union(Annotated[str, Predicate(_Rule())], complex)),
    ],
    ids=["class", "callable", "constant", "inside a complement"],
)
def test_a_part_the_callers_code_names_is_asked_at_every_refusal(
    beside: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A name or a `repr` the caller's code answers may be another the next time."""

    def answer_another() -> None:
        monkeypatch.setattr(_Answering, "says", "Second")
        monkeypatch.setattr(_Rule, "says", "Second")

    first, second = _told_twice(union(beside, int), _OUTSIDE, answer_another)
    assert "First" in first
    assert second == first.replace("First", "Second")


def test_an_integer_past_a_word_is_written_at_every_refusal() -> None:
    """How many digits an `int` is written in is a setting of the interpreter's."""
    long = Literal[10**5000]  # ty: ignore[invalid-type-form]
    limit = sys.get_int_max_str_digits()
    try:
        first, second = _told_twice(
            union(long, str), 1.5, lambda: sys.set_int_max_str_digits(0)
        )
    finally:
        sys.set_int_max_str_digits(limit)
    assert first != second


def test_a_text_written_as_a_signal_unwinds_is_not_kept() -> None:
    """An interrupt cuts the naming short, and the next refusal names every branch."""
    interrupted = [True]

    def admits_none(value: object) -> bool:
        if interrupted:
            interrupted.pop()
            raise KeyboardInterrupt
        return False

    validator = Validator(union(Literal["x"], Annotated[str, Predicate(admits_none)]))
    with pytest.raises(KeyboardInterrupt):
        validator.validate("y")
    with pytest.raises(ValidationError) as info:
        validator.validate("y")
    assert "the literal 'x'" in str(info.value.errors[0]["expected"])
