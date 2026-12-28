"""What the compiled surface promises about itself.

The stub says these things, and `stubtest` holds it to the runtime's
signatures. What it cannot say is why: that a validator names the public
package rather than the extension under it, that it cannot be subclassed, that
every argument is positional, and that an error built by hand still carries the
structured model's attributes. Each is a property a caller can rely on, so each
is asserted here rather than left to the stub alone.
"""

from __future__ import annotations

import builtins
import copy
import importlib
import re
import types
import typing

import pytest

import valgebra
from _tree import ROOT
from valgebra import ValidationError, Validator, anything, union


def test_a_validator_names_the_package_a_user_imports_it_from() -> None:
    # `repr(type(v))`, a pickle of a subclass, and every traceback read this. The
    # extension module is an implementation detail the API reference reserves the
    # right to rename, so it is not the name to bake in.
    assert Validator.__module__ == "valgebra"
    assert ValidationError.__module__ == "valgebra"
    assert getattr(valgebra, Validator.__qualname__) is Validator


def test_a_docstring_calls_only_names_the_package_has() -> None:
    """A call a docstring writes in backticks is one a reader can make.

    The API reference renders these strings, and a method taken out of the surface
    stays in the sentence that named it: nothing compiles the sentence.
    """
    members = [name for name in dir(Validator) if not name.startswith("_")]
    documented = {name: getattr(valgebra, name) for name in valgebra.__all__}
    documented |= {f"Validator.{name}": getattr(Validator, name) for name in members}
    known = {*valgebra.__all__, *members, *dir(builtins)}
    called = [
        (owner, name)
        for owner, value in documented.items()
        for name in re.findall(r"`(?:\w+\.)*(\w+)\([^`\n]*\)`", value.__doc__ or "")
    ]
    assert called, "no docstring writes a call: the scan reads nothing"
    assert [found for found in called if found[1] not in known] == []


def test_a_validator_cannot_be_subclassed() -> None:
    # Every method reads a schema this type built. A subclass overriding one
    # would be a validator whose answers are not the algebra's, and the type
    # system's `@final` says so only to a type checker.
    with pytest.raises(TypeError):
        type("Sub", (Validator,), {})  # ty: ignore[subclass-of-final-class]


def test_a_subscripted_validator_is_the_annotation_a_checker_reads() -> None:
    """`Validator[int]` exists at runtime, as the alias of the class it names.

    The stub makes the class generic, and an annotation is evaluated at runtime
    wherever something asks for it -- at import on 3.11 to 3.13, and by
    `get_type_hints` on every release -- so the subscript has to answer. It
    carries nothing a validator reads, and handed back as a schema it is
    refused rather than read as a constant.
    """
    alias = Validator[int]
    assert isinstance(alias, types.GenericAlias)
    assert typing.get_origin(alias) is Validator
    assert typing.get_args(alias) == (int,)

    class Holder:
        checked: Validator[int]

    assert typing.get_type_hints(Holder) == {"checked": Validator[int]}
    with pytest.raises(NotImplementedError, match="annotation a static checker"):
        Validator(alias)


@pytest.mark.parametrize(
    ("name", "keyword"),
    [
        ("Validator", "schema"),
        ("complement", "schema"),
        ("recursive", "builder"),
        ("instance_of", "cls"),
    ],
)
def test_every_module_level_argument_is_positional(name: str, keyword: str) -> None:
    # The stub writes them with `/`, and a stub that allowed a keyword would
    # type-check a call the runtime rejects. Reached through `getattr` because a
    # type checker reading this file would reject the call before it ran, which
    # is the stub being right rather than the runtime being tested.
    with pytest.raises(TypeError):
        getattr(valgebra, name)(**{keyword: int})


@pytest.mark.parametrize(
    ("method", "keyword"),
    [
        ("is_valid", "obj"),
        ("ensure", "obj"),
        ("validate", "obj"),
        ("is_subtype_of", "other"),
        ("is_equivalent", "other"),
        ("is_valid_json", "data"),
        ("validate_json", "data"),
        ("load", "data"),
    ],
)
def test_every_method_argument_is_positional(method: str, keyword: str) -> None:
    with pytest.raises(TypeError):
        getattr(Validator(int), method)(**{keyword: int})


def test_limit_is_keyword_only() -> None:
    # The one keyword the surface takes, and it cannot be passed positionally.
    # Reached through a name for the reason above: a type checker reading the
    # direct call rejects it, which is the stub agreeing rather than the runtime
    # being tested.
    validate = "validate"
    with pytest.raises(TypeError):
        getattr(Validator(int), validate)("x", 1)


def test_ensure_returns_the_object_it_was_given() -> None:
    # Validation is a membership test rather than a coercion, which is why the
    # stub types this as an identity: what comes back is the object that went in,
    # not a copy of it and not a widened view of it.
    value = [1, 2, 3]
    assert Validator(list[int]).ensure(value) is value


def test_an_error_built_by_hand_carries_the_model_s_attributes() -> None:
    # The structured model describes failures, and this error reports none -- so
    # it reads as empty rather than raising `AttributeError` for an attribute the
    # stub declares unconditionally.
    error = ValidationError("boom")
    assert str(error) == "boom"
    assert error.code == ""
    assert error.message == ""
    assert error.expected == ""
    assert error.value == ""
    assert error.path == ()
    assert error.errors == ()


def test_a_raised_error_shadows_the_defaults_with_its_failure() -> None:
    with pytest.raises(ValidationError) as info:
        Validator(int).validate("x")
    assert info.value.code == "int_type"
    assert info.value.errors[0]["code"] == "int_type"


def test_a_copy_is_the_same_validator() -> None:
    schema = Validator({"a": int})
    assert copy.copy(schema) == schema
    assert copy.deepcopy(schema) == schema


def test_the_construction_limits_are_importable_from_the_package() -> None:
    # The changelog says these are published, and the API reference says the
    # extension underneath is private -- so publishing them means naming them
    # here, not only on the module a caller is told not to import.
    limits = ("MAX_SCHEMA_DEPTH", "MAX_DEFINITIONS", "MAX_SCHEMA_NODES")
    for name in limits:
        assert name in valgebra.__all__
        assert isinstance(getattr(valgebra, name), int)


def test_the_extension_says_whether_it_was_built_for_speed() -> None:
    """`_debug_build` is on the extension, and is a bool.

    Not part of the package's public surface -- it is not in `__all__` and a
    caller has no use for it -- but it is in the stub, and the comparison gate
    reads it to refuse a timing run against an unoptimized build. A rename would
    make that gate measure a debug extension and report the numbers as a
    release's.
    """
    extension = importlib.import_module("valgebra._valgebra")
    assert isinstance(extension._debug_build, bool)  # noqa: SLF001
    assert "_debug_build" not in valgebra.__all__


def test_every_exported_name_exists() -> None:
    # `__all__` is what `from valgebra import *` reads and what the API
    # reference's "what is public" section describes, so a name in one and not
    # the other is a claim with nothing behind it.
    for name in valgebra.__all__:
        assert hasattr(valgebra, name), name


def test_no_method_reduces_a_schema() -> None:
    """A reduction of a schema is the schema a caller already holds.

    A schema is built in the lattice normal form, so `repr` shows it and `==`
    compares it. What a reducing method would fold beyond the laws is a
    decision, and the three relations make it without rewriting the term.
    """
    assert not hasattr(Validator, "simplify")


# THEORY: openness-is-the-default-field
def test_no_method_opens_or_closes_the_records_of_a_schema() -> None:
    """Openness is a clause of the record that writes it, so a record says its own.

    A method writing the clause into every record a schema declares reads the
    term and not the set. `{"a?": int}` and `union({}, {"a": int})` admit the
    same dicts, and the clause written into each record of the two gives two
    sets, which `{"a": "x"}` tells apart.
    """
    assert Validator({"a?": int}).is_equivalent(union({}, {"a": int}))
    one = Validator({"a?": int, anything: anything})
    other = union({anything: anything}, {"a": int, anything: anything})
    assert not one.is_valid({"a": "x"})
    assert other.is_valid({"a": "x"})
    assert other.relation_to(one) == "not_subset"
    assert not hasattr(Validator, "open")
    assert not hasattr(Validator, "close")


#: The methods the stub marks positional-only, with a value each takes.
#:
#: Derived rather than listed would mean reading the stub for the `/` and then
#: inventing an argument per parameter, and an invented argument is what decides
#: whether the call reaches the refusal or fails earlier for a different reason.
#: So the pairs are written and the *stub* is what says the list is complete.
_POSITIONAL_ONLY = [
    ("is_valid", "obj", 1),
    ("validate", "obj", 1),
    ("ensure", "obj", 1),
    ("is_subtype_of", "other", int),
    ("is_equivalent", "other", int),
    ("relation_to", "other", int),
    ("is_valid_json", "data", "1"),
    ("validate_json", "data", "1"),
    ("load", "data", "1"),
]


@pytest.mark.parametrize(("method", "parameter", "argument"), _POSITIONAL_ONLY)
def test_a_positional_only_parameter_refuses_a_keyword(
    method: str, parameter: str, argument: object
) -> None:
    """The `/` in the stub is a promise, and a promise nobody drives is prose.

    A parameter's *name* is API surface the moment a caller can pass it by
    keyword: renaming it then breaks code that reads. The stub marks these
    positional-only precisely so the names stay free to change, and the
    refusal is what makes that true rather than intended.
    """
    compiled = Validator(int)
    with pytest.raises(TypeError, match="positional"):
        getattr(compiled, method)(**{parameter: argument})


def test_the_stub_marks_no_positional_only_parameter_this_file_misses() -> None:
    """The list above is complete, and the stub is what says so.

    Both directions: a method that gains a positional-only parameter arrives
    here with no row, and a row naming a parameter the stub no longer marks
    fails rather than driving a refusal that is not promised.
    """
    stub = (ROOT / "python" / "valgebra" / "_valgebra.pyi").read_text(encoding="utf-8")
    marked: set[tuple[str, str]] = set()
    for name, params in re.findall(r"^    def (\w+)\(([^)]*)\)", stub, re.MULTILINE):
        # A dunder is a protocol Python calls by its own rules, and no caller
        # writes `a.__or__(other=b)`: the promise is about the names a caller
        # passes, which is the methods a caller writes.
        if name.startswith("__"):
            continue
        head, sep, _ = params.partition("/")
        if not sep:
            continue
        for part in head.split(","):
            argument = part.strip().split(":")[0].strip()
            if argument and argument != "self":
                marked.add((name, argument))
    assert len(marked) >= 8, sorted(marked)

    listed = {(method, parameter) for method, parameter, _ in _POSITIONAL_ONLY}
    assert listed == marked, sorted(listed ^ marked)
