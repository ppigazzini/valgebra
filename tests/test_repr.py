import dataclasses
import enum
import typing
from typing import Annotated, Any, Literal, TypedDict

import annotated_types as at
import pytest

from valgebra import (
    MAX_SCHEMA_DEPTH,
    Regex,
    Validator,
    anything,
    complement,
    instance_of,
    intersection,
    nothing,
    recursive,
    union,
)

#: What the renderer prints where it gives up: past its depth bound, and for the
#: transient self-reference a compiled validator never holds. Spelled here so the
#: tests below read it from one place, as `docs/reference/api.md` names it in one place.
TRUNCATED = "<...>"


@pytest.mark.parametrize(
    ("schema", "expected"),
    [
        (int, "int"),
        (str, "str"),
        (bool, "bool"),
        (float, "float"),
        (bytes, "bytes"),
        (None, "None"),
        (object, "anything"),
        (Any, "Any"),
        (list[int], "list[int]"),
        (set[int], "set[int]"),
        (frozenset[int], "frozenset[int]"),
        (dict[str, int], "dict[str, int]"),
        (tuple[int, str], "tuple[int, str]"),
        (tuple[int, ...], "tuple[int, ...]"),
        (tuple[str, int, ...], "tuple[str, int, ...]"),  # ty: ignore[invalid-type-form]
        (list[dict[str, int]], "list[dict[str, int]]"),
        (int | str, "int | str"),
        (Literal["a"], "Literal['a']"),
        (Literal["a", "b"], "Literal['a'] | Literal['b']"),
        ({"name": str, "age?": int}, "{'age?': int, 'name': str}"),
        (Annotated[int, at.Ge(0)], "Annotated[int, Ge(0)]"),
        (Annotated[str, at.MinLen(1)], "Annotated[str, MinLen(1)]"),
        # The nullary product. Python spells the empty subscript `tuple[()]`;
        # `tuple[]` is not an expression at all.
        (tuple[()], "tuple[()]"),
        # A union holding a display is the call, and a name is Python's repr.
        (union({"a": int}, {"b": str}), "union({'a': int}, {'b': str})"),
        (union([int, str], int), "union(int, [int, str])"),
        ({"a': str, 'zz": int}, "{\"a': str, 'zz\": int}"),
    ],
)
def test_repr_renders_the_annotation(schema: object, expected: str) -> None:
    assert repr(Validator(schema)) == expected


# The namespace the rendered form is evaluated in to re-parse it. It holds every
# name a round-trippable repr can mention.
_ROUNDTRIP_NS = {
    "int": int,
    "str": str,
    "bool": bool,
    "float": float,
    "bytes": bytes,
    "list": list,
    "set": set,
    "frozenset": frozenset,
    "tuple": tuple,
    "dict": dict,
    "Any": Any,
    "Literal": Literal,
    "Annotated": Annotated,
    "Ge": at.Ge,
    "Gt": at.Gt,
    "Le": at.Le,
    "Lt": at.Lt,
    "MinLen": at.MinLen,
    "MaxLen": at.MaxLen,
    # The package's own marker, which a pattern refinement renders as a call
    # to. It is not `annotated_types`', so a caller reading the repr of one
    # reaches for this name and not a third party's.
    "Regex": Regex,
    "anything": anything,
    "nothing": nothing,
    "union": union,
    "intersection": intersection,
    "complement": complement,
    "recursive": recursive,
    # A record or a fixed list refined prints as the validator it builds, which
    # Python 3.11's `typing` takes as `Annotated`'s base where a display is not.
    "Validator": Validator,
}

# The round-trippable subset: every form whose repr re-parses to the same schema.
# Two are excluded by design and no more: a class renders only its name and a
# predicate renders by its name where one reads back as it and as `Predicate(...)`
# where none does, and each is read back only in a session holding the name -- a
# class is an object, and a predicate is a callable.
# Everything else here is, the recursive form and the open record included.
ROUNDTRIP_SCHEMAS = [
    int,
    bool,
    float,
    bytes,
    None,
    nothing,
    object,
    Any,
    list[int],
    set[int],
    frozenset[int],
    dict[str, int],
    tuple[int, str],
    tuple[int, ...],
    tuple[str, int, ...],  # ty: ignore[invalid-type-form]
    list[dict[str, int]],
    int | str,
    Literal["a"],
    Literal["a", "b"],
    {"name": str, "age?": int},
    Annotated[int, at.Ge(0)],
    Annotated[str, at.MinLen(1)],
    union(int, str),
    intersection(int, complement(bool)),
    complement(int),
    # Three forms easy to render wrong: as something that is not an expression,
    # or as one that builds a different schema.
    tuple[()],
    recursive(lambda t: int | list[t]),  # ty: ignore[invalid-type-form]
    Validator({"name": str, anything: anything}),
    recursive(lambda t: {"value": int, "left?": t}),
    # Two definitions, written in the order that does not print first: the
    # repr orders them by their renderings, and reads back as this schema.
    union(
        recursive(lambda t: {"n": t, "v": int}),
        recursive(lambda t: int | list[t]),  # ty: ignore[invalid-type-form]
    ),
    # The package's own marker. It renders as a call and the call rebuilds it,
    # so it belongs in this list rather than beside the two exclusions -- and
    # the namespace below has to carry the name, or a repr a caller reads is
    # one they cannot evaluate.
    Annotated[str, Regex(r"[a-z]+")],
    Annotated[str, Regex(r"\\d+"), at.MinLen(2)],
    # Patterns the two languages spell differently. A control character is
    # `\u{7}` to Rust and `\x07` to Python, and the first is a syntax error in
    # the second; a quote picks the quoting. The pattern is a string the render
    # prints, so it has to be printed the way the reader's interpreter reads it.
    Annotated[str, Regex("\x07+")],
    Annotated[str, Regex("a'b")],
    Annotated[str, Regex("\u00e9+")],
    Annotated[Validator({"a": int}), at.MinLen(1)],  # ty: ignore[invalid-type-form]
    Annotated[Validator([int, str]), at.MinLen(1)],  # ty: ignore[invalid-type-form]
    # A union holding a display prints as the call: `|` between two dicts is
    # Python's merge, which read the two records back as one, and beside a list
    # it is a `TypeError`.
    union({"a": int}, {"b": str}),
    union([int, str], int),
    union(Validator({"a": int, anything: anything}), None),
    # A record's name is spelled as Python spells it: printed between quotes
    # as it stands, a name carrying a quote would close the string and read
    # back as two fields.
    {"a': str, 'zz": int},
    {'say "hi"': int, "b\n?": str},
]


def test_a_top_keeps_the_spelling_of_the_operand_on_its_left() -> None:
    """`Any` and `anything` are one set, and the join keeps one of the two names.

    The spelling is not part of the set -- two schemas differing only in it are
    equal, and compare and hash alike -- so the only thing that can be wrong
    about it is which one a reader is shown. The top absorbs, and it keeps the
    name of the member it absorbed first, which through an operator is the
    operand on the left. Read in the other direction, `a | b` would print `b`'s
    name for a set the reader wrote `a` for.
    """
    written_any = Validator(Any)
    written_top = Validator(object)

    assert repr(written_any | object) == "Any"
    assert repr(object | written_any) == "anything"
    assert repr(written_top | Any) == "anything"
    # `Any` on the *left* of the operator defers to the other operand, which
    # keeps the spelling on its left as the row above does.
    assert repr(Any | written_top) == "Any"

    # And the two are one schema whichever way round, which is what makes the
    # spelling the only thing the order decides here.
    assert written_any | object == object | written_any


class _Text(str):
    """A `str` subclass whose `repr` is `str`'s, which reads back as the `str`."""

    __slots__ = ()


def test_a_render_that_is_not_an_expression_refuses_rather_than_rebuilding() -> None:
    """The renders that cannot be read back are each refused, not quiet.

    Everything else `repr` gives back is an expression that builds the same
    schema, so a form that is *not* one has to fail where it is read rather than
    build something else. The pages list these beside the class name -- which
    is not an expression either, and is the one that names its subject rather
    than failing.

    Each fails in its own place: a constant whose `repr` is not an expression,
    a required key whose name ends in `?`, which no dict display spells, and a
    given-up render are syntax errors where they are parsed, and a predicate no
    name reads back as parses to a call the frontend refuses where the schema is
    built.
    """

    class Level(enum.Enum):
        LOW = 1

    member = Validator(Level.LOW)
    with pytest.raises(SyntaxError):
        eval(repr(member), dict(_ROUNDTRIP_NS) | {"Level": Level})  # noqa: S307

    marked = Validator(TypedDict("Marked", {"a?": int}))
    assert repr(marked) == "{<required: 'a?'>: int, str: anything}"
    with pytest.raises(SyntaxError):
        eval(repr(marked), dict(_ROUNDTRIP_NS))  # noqa: S307
    assert repr(Validator({"a??": int})) == "{'a??': int}"

    shape = "a sequence in a union"
    given_up = Validator(_chain(shape, _CHAIN_SHAPES[shape][1]))
    with pytest.raises(SyntaxError):
        eval(repr(given_up), dict(_ROUNDTRIP_NS))  # noqa: S307

    predicate = Validator(Annotated[int, at.Predicate(lambda value: value > 0)])
    namespace = dict(_ROUNDTRIP_NS) | {"Predicate": at.Predicate}
    parsed = eval(repr(predicate), namespace)  # noqa: S307
    with pytest.raises(NotImplementedError):
        Validator(parsed)


def _is_positive(value: int) -> bool:
    return value > 0


def test_a_named_predicate_renders_by_its_name_and_reads_back() -> None:
    """A predicate prints by a `__qualname__` that reads back as it.

    As a class prints by its name: in a session holding the name, the render is
    the schema.
    """
    named = Validator(Annotated[int, at.Predicate(_is_positive)])
    assert repr(named) == "Annotated[int, Predicate(_is_positive)]"
    namespace = dict(_ROUNDTRIP_NS) | {
        "Predicate": at.Predicate,
        "_is_positive": _is_positive,
    }
    assert Validator(eval(repr(named), namespace)) == named  # noqa: S307


def test_a_constant_prints_whole_and_reads_back() -> None:
    """A constant is part of the schema, and prints as much of itself as it is.

    An error message keeps eighty characters of a value, and a render that kept
    them printed a long constant as a syntax error: a string cut before its
    closing quote, a number before its last digit. Printed whole, each reads
    back as the schema it came from.
    """
    for schema in (
        Literal["x" * 500],  # ty: ignore[invalid-type-form]
        Literal[10**100],  # ty: ignore[invalid-type-form]
        Annotated[int, at.Ge(10**90)],
    ):
        original = Validator(schema)
        rebuilt = Validator(eval(repr(original), dict(_ROUNDTRIP_NS)))  # noqa: S307
        assert rebuilt == original, repr(original)


class _Mimic(str):
    """A `str` subclass whose own `repr` is `str`'s spelling of it."""

    __slots__ = ()

    def __repr__(self) -> str:
        return str.__repr__(self)


class _Shown(int):
    """An `int` subclass whose `repr` spells it as the call that builds it."""

    __slots__ = ()

    def __repr__(self) -> str:
        return f"_Shown({int(self)})"


class _Huge(int):
    """An `int` subclass with a `repr` of its own, past the digit limit."""

    __slots__ = ()

    def __repr__(self) -> str:
        return "_Huge()"


class _Level(enum.IntEnum):
    LOW = 1


class _F(float):
    __slots__ = ()


class _C(complex):
    __slots__ = ()


class _B(bytes):
    __slots__ = ()


class _Reversed(int):
    """An `int` ordered the other way round, which the walk reads reflected."""

    __slots__ = ()

    def __le__(self, other: object) -> bool:
        return int.__ge__(self, other)  # ty: ignore[invalid-argument-type]

    def __ge__(self, other: object) -> bool:
        return int.__le__(self, other)  # ty: ignore[invalid-argument-type]


class _Divides(int):
    """An `int` every number is a multiple of, read through `__rmod__`."""

    __slots__ = ()

    def __rmod__(self, other: object) -> int:
        return 0


def test_a_literal_of_a_builtins_subclass_is_marked_rather_than_misread() -> None:
    """A literal whose constant's `repr` reads back as another value refuses.

    A literal admits its constant's own type, so a literal of `_Text("a")`
    refuses the `str` `"a"`, and the `repr` the subclass inherits is `'a'`,
    which reads back as the `str`. Printed as that, the schema would rebuild as
    one admitting what it refuses. It prints the subclass's name beside the
    value in angle brackets, a syntax error where it is read. A constant whose
    `repr` is not the builtin's spelling of it prints by that `repr` -- `True`,
    an enum member, a subclass that spells itself, and one whose builtin
    spelling would raise. A bound of a subclass keeping the builtin's order
    rebuilds as one schema with the bound of the builtin and prints as the
    builtin's; one whose order or remainder is its own is another set, which
    the builtin's spelling would misread, and is marked.
    """
    assert not Validator(_Text("a")).is_valid("a")
    for constant in (_Text("a"), _Mimic("a"), _F(1.5), _C(2j), _B(b"a")):
        wanted = f"Literal[<{type(constant).__name__}: {constant!r}>]"
        assert repr(Validator(constant)) == wanted
        with pytest.raises(SyntaxError):
            eval(wanted, dict(_ROUNDTRIP_NS))  # noqa: S307
    kept = (3, 1.5, 2j, "a", b"a", True, _Level.LOW, _Shown(1), _Huge(10**5000))
    for constant in kept:
        assert repr(Validator(constant)) == f"Literal[{constant!r}]", constant
    bounded = Validator(Annotated[str, at.Ge(_Text("a"))])
    assert repr(bounded) == "Annotated[str, Ge('a')]"
    assert Validator(eval(repr(bounded), dict(_ROUNDTRIP_NS))) == bounded  # noqa: S307

    # `typing` caches `Annotated` by `==`, and `Ge(_Reversed(5)) == Ge(5)`: the
    # cache is cleared before each form is built, so none reads another's, and
    # after, so no form built here is what a later `Annotated[int, Ge(5)]`
    # anywhere in the session reads back.
    def fresh(marker: object) -> Validator:
        for cleanup in getattr(typing, "_cleanups", ()):
            cleanup()
        built = Validator(Annotated[int, marker])
        for cleanup in getattr(typing, "_cleanups", ()):
            cleanup()
        return built

    reversed_bound = fresh(at.Ge(_Reversed(5)))
    assert reversed_bound.is_valid(0)
    assert not fresh(at.Ge(5)).is_valid(0)
    for schema, wanted in (
        (reversed_bound, "Annotated[int, Ge(<_Reversed: 5>)]"),
        (
            fresh(at.MultipleOf(_Divides(3))),
            "Annotated[int, MultipleOf(<_Divides: 3>)]",
        ),
    ):
        assert repr(schema) == wanted
        with pytest.raises(SyntaxError):
            eval(wanted, dict(_ROUNDTRIP_NS))  # noqa: S307


@dataclasses.dataclass(frozen=True)
class X:
    """A class named as a binder would be, whose instances' `repr` names it."""

    a: int


def _holding(named: object) -> Validator:
    """`recursive(lambda t: union(None, {"c": named, "n": t}))`."""
    return recursive(lambda t: union(None, {"c": named, "n": t}))


def test_a_binder_is_a_name_the_body_does_not_print() -> None:
    """A recursive schema's back edge is bound to a name nothing else prints.

    The lambda's parameter is in scope over the whole body, so a class the body
    names by the same name reads back as the back edge: a record holding an
    instance of a class `X` would rebuild as one holding the record again. The
    binder skips every word the render spells -- a class's name, a constant's
    repr, a name the interpreter reads as `X` under NFKC normalization -- and
    takes the next spelling of its own letter. A word glued to a letter past
    ASCII is a longer name and takes nothing.
    """
    namespace = dict(_ROUNDTRIP_NS) | {"X": X}
    assert repr(_holding(X)) == "recursive(lambda X_1: union(None, {'c': X, 'n': X_1}))"
    constant = recursive(lambda t: union(Literal[X(1)], {"n": t}))  # ty: ignore[invalid-type-form]
    assert repr(constant) == "recursive(lambda X_1: union(Literal[X(a=1)], {'n': X_1}))"
    for schema in (_holding(X), constant):
        assert Validator(eval(repr(schema), namespace)) == schema  # noqa: S307
    for name, binder in (
        ("Leaf", "X"),
        ("X_1 X", "X_2"),
        ("X.Y", "X_1"),
        ("\uff38", "X_1"),
        ("X\u00e9", "X"),
    ):
        body = f"union(None, {{'c': {name}, 'n': {binder}}})"
        rendered = repr(_holding(type(name, (), {})))
        assert rendered == f"recursive(lambda {binder}: {body})", name


def test_a_name_holding_the_binder_mark_leaves_the_render_unreadable() -> None:
    """A render whose printed names carry the mark it names binders with refuses.

    Replacing the marks there would edit a class's name -- one spelling a whole
    mark would print as the binder and read back as the back edge -- so the
    render keeps them, and their control characters are a syntax error where it
    is read.
    """
    for name in ("A\x01B", "\x010\x02"):
        rendered = repr(_holding(type(name, (), {})))
        assert rendered.count("\x01") == 3, rendered
        assert f"'c': {name}," in rendered, rendered
        with pytest.raises(SyntaxError):
            eval(rendered, dict(_ROUNDTRIP_NS))  # noqa: S307


def test_nested_binders_stay_apart_and_move_one_level_at_a_time() -> None:
    """A name the body prints moves only the binder of the level it would meet."""

    def nested(named: object) -> Validator:
        return recursive(
            lambda t: {"n": t, "v": recursive(lambda u: {"c": named, "n": u, "o": t})}
        )

    for name, inner in (("Leaf", "Y"), ("Y", "Y_1")):
        wanted = (
            f"recursive(lambda X: {{'n': X, 'v': recursive(lambda {inner}: "
            f"{{'c': {name}, 'n': {inner}, 'o': X}})}})"
        )
        assert repr(nested(type(name, (), {}))) == wanted, name


def test_a_pattern_prints_as_python_spells_it() -> None:
    r"""The rendered marker is the marker's own repr, character for character.

    A pattern is a string, and a rendered schema claims to read back. Rust's
    debug spelling is not Python's -- it writes `\u{7}` where Python writes
    `\x07`, and double quotes where Python's repr picks single -- so a repr in
    Rust's spelling carrying a control character is a syntax error to the
    interpreter it is printed for, and one carrying none still disagrees with
    the marker beside it about how a string is written.
    """
    for pattern in ("[a-z]+", "\x07+", "a'b", "\u00e9+", '"'):
        marker = Regex(pattern)
        rendered = repr(Validator(Annotated[str, marker]))
        assert rendered == f"Annotated[str, {marker!r}]", rendered


def test_repr_of_class_and_recursive_forms() -> None:
    # A class renders as its name, which names the class rather than rebuilding
    # it -- the one form that stays a rendering, because a class is an object
    # and not an expression.
    class Color(enum.Enum):
        RED = 1

    @dataclasses.dataclass
    class Point:
        x: int

    assert repr(Validator(Color)) == "Color"
    assert repr(Validator(Point)) == "Point"
    # A class with attributes is a meet of its class atom and a record of them,
    # and a later meet flattens beside that pair: the class is still named, and
    # the other members render as themselves.
    assert repr(Validator(intersection(Point, int))) == "intersection(Point, int)"
    # A meet of two classes that both carry attributes flattens to four
    # members: each class alone, and each attribute record on its own. A class
    # alone renders as `instance_of`, since its name would read back as the
    # class met with its fields; a record standing alone renders in the
    # `object(...)` form, which names the attributes it requires and is a
    # rendering rather than a rebuild. Each run of one kind prints in the order
    # its renderings sort in, whichever class was named first.

    @dataclasses.dataclass
    class Labeled:
        x: int
        y: str

    assert (
        repr(Validator(intersection(Point, Labeled)))
        == "intersection(instance_of(Labeled), instance_of(Point), "
        "object(x=int), object(x=int, y=str))"
    )
    assert (
        repr(recursive(lambda s: {"v": int, "n?": s}))
        == "recursive(lambda X: {'n?': X, 'v': int})"
    )


class _Plain:
    pass


class _Pair(typing.NamedTuple):
    a: int


@dataclasses.dataclass
class _Point:
    x: int


class _NamedStr(typing.Protocol):
    x: str


def test_a_class_prints_as_its_name_only_where_its_name_builds_the_meet() -> None:
    # A dataclass and a named tuple are their class met with what they declare,
    # and a class met with a shape or a record from elsewhere has that shape
    # too. Printed as the class's name, such a meet read back as every instance
    # of the class; it prints as the meet it is, and reads back as itself.
    names = {
        "_Pair": _Pair,
        "_Plain": _Plain,
        "instance_of": instance_of,
        "intersection": intersection,
    }
    for meet, wanted in [
        (intersection(list[int], _Plain), "intersection(list[int], _Plain)"),
        (
            intersection(tuple[int, str], _Plain),
            "intersection(tuple[int, str], _Plain)",
        ),
        (
            intersection(instance_of(_Pair), tuple[bool]),
            "intersection(tuple[bool], instance_of(_Pair))",
        ),
        # The very shape the class declares is the class.
        (intersection(instance_of(_Pair), tuple[int]), "_Pair"),
    ]:
        assert repr(meet) == wanted
        assert Validator(eval(wanted, names)) == meet  # noqa: S307
    # A record the class does not declare prints apart from it, in the form no
    # constructor spells, and the record it does declare is the class.
    assert (
        repr(intersection(instance_of(_Point), _NamedStr))
        == "intersection(instance_of(_Point), object(x=str))"
    )
    assert (
        repr(intersection(_Plain, _NamedStr)) == "intersection(_Plain, object(x=str))"
    )


# A spread of values to witness that two validators accept the same set, rather
# than only that a repr string is stable.
_WITNESS_VALUES = [
    None,
    True,
    False,
    0,
    1,
    -1,
    1.5,
    "x",
    "",
    b"x",
    b"",
    [1],
    [1, "a"],
    [],
    {1},
    {"k": 1},
    (1,),
    (1, "a"),
]


@pytest.mark.parametrize("schema", ROUNDTRIP_SCHEMAS)
def test_repr_round_trips_through_eval(schema: object) -> None:
    # repr is a fixpoint on this subset: rendering, re-parsing, and rendering
    # again yields the same string, so the printed form really does reconstruct
    # the schema.
    rendered = repr(Validator(schema))
    rebuilt = Validator(eval(rendered, dict(_ROUNDTRIP_NS)))  # noqa: S307
    assert repr(rebuilt) == rendered
    # And it is the schema it came from: a repr that reordered something whose
    # order `==` reads would print a fixpoint and rebuild another schema.
    assert rebuilt == Validator(schema)
    # The fixpoint alone would pass for a wrong-but-stable repr; require the
    # reconstructed validator to accept exactly the same values as the original,
    # so the printed form preserves meaning, not just its own shape.
    original = Validator(schema)
    for value in _WITNESS_VALUES:
        assert rebuilt.is_valid(value) == original.is_valid(value)


# --- The nullary combinators repr as their identities -------------------------
#
# A union of no members denotes the bottom and a meet of none denotes the top.
# The repr is the annotation that rebuilds the validator, so it names the
# identity rather than printing the empty join of no members.


@pytest.mark.parametrize(
    ("built", "expected"),
    [(union(), "nothing"), (intersection(), "anything")],
)
def test_a_nullary_combinator_reprs_as_its_identity(
    built: Validator, expected: str
) -> None:
    assert repr(built) == expected


def test_a_nullary_combinator_denotes_its_identity() -> None:
    assert not union().is_valid(1)
    assert intersection().is_valid(1)


def test_the_binders_a_nested_fixpoint_names_are_distinct() -> None:
    """Each `recursive` in a repr binds a name of its own, and re-parses.

    A fixpoint's back edge renders as the lambda's own parameter, so nested
    ones need names that do not collide: two `X`es would make the inner one
    shadow the outer, and the rendered expression would build a schema where
    the outer back edge points at the inner fixpoint. Three letters, then a
    numbered spelling, which is what keeps the supply from running out.
    """

    def nest(depth: int) -> Validator:
        if depth == 0:
            return Validator(int)
        return recursive(lambda inner, d=depth: {"v": nest(d - 1), "s?": inner})

    three = repr(nest(3))
    assert "lambda X:" in three
    assert "lambda Y:" in three
    assert "lambda Z:" in three
    # Past the letters the names are numbered rather than repeated.
    four = repr(nest(4))
    assert "lambda T3:" in four
    assert four.count("lambda X:") == 1

    # And each re-parses to the schema it came from, which is the property the
    # distinct names exist for.
    for depth in (1, 2, 3, 4):
        schema = nest(depth)
        rebuilt = Validator(eval(repr(schema), dict(_ROUNDTRIP_NS)))  # noqa: S307
        assert rebuilt == schema, repr(schema)


def test_plain_nesting_never_reaches_the_renderer_s_bound() -> None:
    """One annotation's nesting is bounded below the renderer's own bound.

    The frontend refuses to compile a schema nested past `MAX_SCHEMA_DEPTH`, and
    the renderer's bound sits above it, so no *single* annotation can be written
    deep enough to truncate. Asserted at the deepest schema that compiles, so a
    change to either bound that reversed the order fails here.

    This is a fact about one annotation's depth and nothing more. A chain of
    definitions composes to a render deeper than either bound, which is what the
    test below is about.
    """
    deepest: object = int
    for _ in range(MAX_SCHEMA_DEPTH - 1):
        deepest = list[deepest]  # type: ignore[valid-type]
    rendered = repr(Validator(deepest))
    assert TRUNCATED not in rendered
    assert rendered.startswith("list[")

    # One past what compiles is a refusal rather than a truncated rendering.
    with pytest.raises(ValueError, match="too deep"):
        Validator(list[deepest])  # type: ignore[valid-type]


#: Each link shape of a chain of definitions, and the chain length at which its
#: render first gives up.
#:
#: The renderer's bound counts *levels*, and a link is worth as many levels as
#: its body has nodes -- so the length that reaches the bound is a property of
#: the shape, and every shape is listed with its own. The numbers are the edge
#: rather than a comfortable length either side of it: a bound is only tested at
#: the step across it, and either half alone passes for a bound one off.
#:
#: The shapes are chosen to reach the bound through *different* render arms --
#: a union beside a sequence, a meet under a complement, a keyed mapping -- so
#: an arm that stopped counting its own level shows up as a number that moved.
_CHAIN_SHAPES = {
    "a sequence in a union": (
        lambda inner: recursive(
            lambda body, i=inner: list[body] | i  # ty: ignore[invalid-type-form]
        ),
        100,
    ),
    "a meet under a complement": (
        lambda inner: recursive(
            lambda body, i=inner: intersection(
                list[body],  # ty: ignore[invalid-type-form]
                complement(i),
            )
        ),
        67,
    ),
    "a keyed mapping": (
        lambda inner: recursive(lambda body, i=inner: {"a": body, "b": i}),
        101,
    ),
}


def _chain(shape: str, links: int) -> object:
    """Build a chain of `links` definitions of this shape, innermost `int`."""
    link, _ = _CHAIN_SHAPES[shape]
    schema: object = int
    for _ in range(links):
        schema = link(schema)
    return schema


@pytest.mark.parametrize("shape", sorted(_CHAIN_SHAPES))
def test_a_chain_one_link_short_of_the_bound_renders_whole(shape: str) -> None:
    """The longest chain that fits renders whole, and re-parses.

    A single annotation cannot reach the renderer's bound -- the frontend
    refuses past `MAX_SCHEMA_DEPTH`, which is lower -- but a chain composes:
    the render descends into each definition in turn, so a hundred shallow
    links reach a depth no one annotation can be written to. The bound is
    therefore a behavior rather than dead code, and this is the side of it
    where nothing is lost.
    """
    schema = _chain(shape, _CHAIN_SHAPES[shape][1] - 1)
    rendered = repr(Validator(schema))
    assert TRUNCATED not in rendered
    rebuilt = Validator(eval(rendered, dict(_ROUNDTRIP_NS)))  # noqa: S307
    assert rebuilt == Validator(schema)


# BOUND: MAX_RENDER_DEPTH
@pytest.mark.parametrize("shape", sorted(_CHAIN_SHAPES))
def test_one_link_further_truncates_and_says_so(shape: str) -> None:
    """Past the bound the render gives up, and the mark is not valid Python.

    Every other render re-parses to the schema it came from. A truncated one
    cannot -- what is past the bound is not in the string -- so the mark has to
    be something no reader, and no `eval`, mistakes for a schema. An ellipsis is
    valid Python inside a subscript, so a mark of `list[...]` would parse, build
    and hand back a validator that is *not* the one printed: a lossy render with
    nothing to say it is lossy.
    """
    rendered = repr(Validator(_chain(shape, _CHAIN_SHAPES[shape][1])))
    assert TRUNCATED in rendered
    with pytest.raises(SyntaxError):
        eval(rendered, dict(_ROUNDTRIP_NS))  # noqa: S307


#: The chain length at which a link of two attribute-carrying classes first
#: truncates. The link is a meet of a fixed dataclass and one made per link
#: whose field carries the chain body, so the render descends through the
#: attribute record's own arm, which the shapes above never reach: their
#: records are keyed mappings. Held at the edge, as theirs are.
_ATTRIBUTE_CHAIN_BOUND = 67


def _attribute_chain(links: int) -> object:
    """Build a chain of meets of two classes with attributes, innermost `int`."""

    @dataclasses.dataclass
    class Point:
        x: int

    schema: object = int
    for _ in range(links):
        schema = recursive(
            lambda body, inner=schema: intersection(
                Point,
                dataclasses.make_dataclass("Rec", [("y", body), ("z", inner)]),
            )
        )
    return schema


def test_an_attribute_record_costs_a_level_of_the_render() -> None:
    """A field of an attribute record is one level deeper than the record.

    The `object(...)` form is the one arm the keyed-mapping chains above never
    render, so a record that stopped counting its fields as a level would
    truncate at a length none of them notices. Both sides of the edge: the
    chain one link short renders whole, and the chain at the bound gives up.
    """
    whole = repr(Validator(_attribute_chain(_ATTRIBUTE_CHAIN_BOUND - 1)))
    assert TRUNCATED not in whole
    assert "object(y=" in whole
    cut = repr(Validator(_attribute_chain(_ATTRIBUTE_CHAIN_BOUND)))
    assert TRUNCATED in cut


def test_past_the_bound_a_longer_chain_renders_the_same() -> None:
    """The bound is what makes the render finite, so past it nothing grows.

    A render that kept descending would reach the native stack; the whole
    reason the mark exists is that the walk stops. Two chains of different
    lengths, both past the bound, print the same string -- which is also what a
    depth that stops counting would break, since nothing would ever stop.
    """
    fits = _CHAIN_SHAPES["a sequence in a union"][1] - 1
    near = repr(Validator(_chain("a sequence in a union", fits + 3)))
    far = repr(Validator(_chain("a sequence in a union", fits + 21)))
    assert TRUNCATED in near
    assert near == far

    # Where it stops, spelled out. The bound counts levels rather than links,
    # and a link is two of them, so the render gives up part-way through one:
    # past the last whole link two more print their `recursive(` header and
    # nothing under it. A bound one level off prints one header fewer, which is
    # the whole difference between reading the bound as "past" and as "at" --
    # and a truncated render that is merely *a* truncated render tells those
    # two apart not at all.
    assert near.count("recursive(") == fits + 2
    assert near.count(TRUNCATED) == 2


def test_a_union_renders_its_literals_after_the_sets_they_sit_beside() -> None:
    """A union of a kind and some of its values renders in the lattice's order.

    The members are not kept as written -- a schema is built in the normal
    form, so two spellings of one union are one schema and print alike. What a
    reader sees is the sets first and the literals after, whatever order the
    call used, and each literal on its own rather than gathered into one
    `Literal[...]`: they are separate members of the union, and the rendering
    says so.
    """
    written_after = union(int, 1, 2, 3)
    written_among = union(1, 2, int, 3)
    assert repr(written_after) == "int | Literal[1] | Literal[2] | Literal[3]"
    assert repr(written_among) == repr(written_after)
    assert written_among == written_after

    # And where the run is not the last thing in the union. Every member that
    # sorts after a `Literal` -- every container, every combinator, every class
    # -- sits behind the run, so the run has an end as well as a beginning and
    # the ordering has to find it. With the literals last there is nothing after
    # them to find, which is a union the reordering cannot be wrong about.
    assert (
        repr(Validator(union(2, 1, list[int]))) == "Literal[1] | Literal[2] | list[int]"
    )
    assert repr(Validator(union(2, 1, list[int]))) == repr(
        Validator(union(1, 2, list[int]))
    )


def test_a_refined_display_prints_as_the_validator_it_builds() -> None:
    """A record or a fixed list is no type, which Python 3.11 refuses as a base.

    `Annotated[{'a': int}, MinLen(1)]` reads back from 3.12 on and raises on
    3.11; spelled through the validator it reads back on every interpreter.
    A base that is a type prints as itself.
    """
    record = Validator(Annotated[Validator({"a": int}), at.MinLen(1)])  # ty: ignore[invalid-type-form]
    assert repr(record) == "Annotated[Validator({'a': int}), MinLen(1)]"
    fixed = Validator(Annotated[Validator([int, str]), at.MinLen(1)])  # ty: ignore[invalid-type-form]
    assert repr(fixed) == "Annotated[Validator([int, str]), MinLen(1)]"
    listed = Validator(Annotated[list[int], at.MinLen(1)])
    assert repr(listed) == "Annotated[list[int], MinLen(1)]"


def test_a_refinement_of_a_refined_validator_prints_as_one_and_reads_back() -> None:
    """`typing` flattens `Annotated`, and a `Validator` between the two reads alike."""
    inner: Any = Validator(Annotated[list[int], at.MinLen(1)])
    twice = Validator(Annotated[inner, at.MaxLen(2)])
    once = Validator(Annotated[list[int], at.MinLen(1), at.MaxLen(2)])
    assert twice == once
    assert hash(twice) == hash(once)
    assert repr(twice) == repr(once)
    assert twice.is_equivalent(once)
    for value in ([], [0], [0, 0], [0, 0, 0]):
        assert twice.is_valid(value) == once.is_valid(value), value


def test_equal_constants_past_64_bits_are_one_constant() -> None:
    """A literal is its value within its type, however wide."""
    alias: Any = getattr(typing, "_LiteralGenericAlias")  # noqa: B009 - past the cache
    # Two objects on CPython, and one on PyPy, where `is` reads an `int` by its value.
    first, second = int("9223372036854775808"), int("9223372036854775808")
    one, two = alias(Literal, (first,)), alias(Literal, (second,))
    assert Validator(one) == Validator(two)
    assert union(one, two) == Validator(one)
    assert repr(union(one, complement(two))) == "anything"
