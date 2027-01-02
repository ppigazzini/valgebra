use std::sync::Arc;

use super::classes::*;
use super::refine::*;
use super::*;
use crate::constant::{MAX_CONSTANT_DEPTH, hash_constant, same_constant};
use crate::render::render;
use pyo3::exceptions::PyKeyboardInterrupt;
use pyo3::types::PyBytes;
use rusty_fork::rusty_fork_test;
use std::ffi::{CStr, CString};
use std::hash::Hasher as _;
use valgebra_core::{
    Carries, Constraint, LONGEST, MapClause, SeqKind, SeqShape, StepGroup, carries_division,
    carries_length, carries_pattern, carries_through,
};

/// The release a corpus row needs, as `3.n`.
///
/// A corpus reads *live* objects, so a row naming `typing.Required` or a star
/// inside a subscript is a row about an interpreter that has them: below the
/// release that added one, the name is an `AttributeError` and the syntax is a
/// `SyntaxError`, and the row would be asserting about the release rather than
/// about this crate. The release rides on the row, which is what lets a reader
/// see which lane drives it -- and every lane above it does.
///
/// One spelling, because `tests/test_version_gates.py` holds each release to
/// the lanes and reads this one: a comparison written out here would carry a
/// release nothing holds. The Python suite writes the same condition as
/// `skipif(sys.version_info < (3, n))`, and the ledger reads both.
#[derive(Clone, Copy)]
struct Since(u8);

impl Since {
    /// Whether the interpreter this links is at or above the release.
    fn met(self, py: Python<'_>) -> bool {
        py.version_info() >= (3, self.0)
    }
}

/// The namespace a row's expression is evaluated in.
///
/// `at` holds the marker doubles, named for the vocabulary they stand in
/// for so a row reads as the line a caller would write. Each double carries
/// the vocabulary's module, because a constraint is read off that vocabulary
/// and no other; the embedded interpreter starts on the base prefix, where
/// `annotated_types` may not be installed.
fn namespace(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
    let namespace = PyDict::new(py);
    for module in ["typing", "dataclasses", "enum", "re", "types", "warnings"] {
        namespace.set_item(module, py.import(module)?)?;
    }
    py.run(&CString::new(STAND_INS)?, Some(&namespace), None)?;
    Ok(namespace)
}

/// The markers and classes the tests' annotations name, written in Python.
const STAND_INS: &str = "import types\n\
             class namespace(types.SimpleNamespace):\n\
             \x20   pass\n\
             class at:\n\
             \x20   Ge = staticmethod(lambda n: namespace(ge=n))\n\
             \x20   Le = staticmethod(lambda n: namespace(le=n))\n\
             \x20   MinLen = staticmethod(lambda n: namespace(min_length=n))\n\
             \x20   MultipleOf = staticmethod(lambda n: namespace(multiple_of=n))\n\
             \x20   Predicate = staticmethod(lambda f: namespace(func=f))\n\
             class slotted:\n\
             \x20   class Ge:\n\
             \x20       __slots__ = ('ge',)\n\
             \x20       def __init__(self, n): self.ge = n\n\
             \x20   class MinLen:\n\
             \x20       __slots__ = ('min_length',)\n\
             \x20       def __init__(self, n): self.min_length = n\n\
             class guarded:\n\
             \x20   __slots__ = ('ge',)\n\
             \x20   def __init__(self, n): self.ge = n\n\
             \x20   def __getattr__(self, name): raise AttributeError(name)\n\
             class hooked:\n\
             \x20   def __getattr__(self, name):\n\
             \x20       if name == 'ge': return 0\n\
             \x20       raise AttributeError(name)\n\
             class Timezone:\n\
             \x20   pass\n\
             class Unit:\n\
             \x20   def __init__(self, unit): self.unit = unit\n\
             class Doc:\n\
             \x20   def __init__(self, documentation): self.documentation = documentation\n\
             for vocabulary in (namespace, slotted.Ge, slotted.MinLen, guarded, hooked, Timezone, Unit, Doc):\n\
             \x20   vocabulary.__module__ = 'annotated_types'\n\
             class traced(namespace):\n\
             \x20   def __getattribute__(self, name):\n\
             \x20       if name == 'ge': return 0\n\
             \x20       return object.__getattribute__(self, name)\n\
             class deprecated:\n\
             \x20   def __init__(self, message): self.message = message\n\
             \x20   def __call__(self, value): raise TypeError(value)\n\
             class py_deprecated(deprecated):\n\
             \x20   pass\n\
             deprecated.__module__ = 'warnings'\n\
             py_deprecated.__module__ = '_py_warnings'\n\
             class Kilograms:\n\
             \x20   symbol = 'kg'\n\
             class grouped:\n\
             \x20   __is_annotated_types_grouped_metadata__ = True\n\
             \x20   def __init__(self, *items): self.items = items\n\
             \x20   def __iter__(self): return iter(self.items)\n\
             class endless:\n\
             \x20   __is_annotated_types_grouped_metadata__ = True\n\
             \x20   def __iter__(self): return iter([self])\n\
             class Floor(namespace):\n\
             \x20   pass\n\
             class Tagged(Timezone):\n\
             \x20   pass\n\
             Floor.__module__ = Tagged.__module__ = 'elsewhere'\n\
             class carrying(grouped):\n\
             \x20   ge = 5\n\
             carrying.__module__ = 'annotated_types'\n\
             class flagged_off(namespace):\n\
             \x20   __is_annotated_types_grouped_metadata__ = False\n\
             class hooked_group:\n\
             \x20   __slots__ = ('items',)\n\
             \x20   __is_annotated_types_grouped_metadata__ = True\n\
             \x20   def __init__(self, *items): self.items = items\n\
             \x20   def __iter__(self): return iter(self.items)\n\
             \x20   def __getattr__(self, name): raise AttributeError(name)\n\
             class flagged_here:\n\
             \x20   def __init__(self, *items):\n\
             \x20       self.items = items\n\
             \x20       self.__is_annotated_types_grouped_metadata__ = True\n\
             \x20   def __iter__(self): return iter(self.items)\n\
             class Len:\n\
             \x20   __is_annotated_types_grouped_metadata__ = True\n\
             \x20   def __init__(self, min_length=0, max_length=None):\n\
             \x20       self.min_length, self.max_length = min_length, max_length\n\
             \x20   def __iter__(self):\n\
             \x20       if self.min_length > 0: yield at.MinLen(self.min_length)\n\
             \x20       if self.max_length is not None: yield namespace(max_length=self.max_length)\n\
             Len.__module__ = 'annotated_types'\n\
             at.Len = Len\n\
             def nest(depth):\n\
             \x20   marker = at.Ge(0)\n\
             \x20   for _ in range(depth): marker = grouped(marker)\n\
             \x20   return marker\n\
             class loud:\n\
             \x20   def index(raised):\n\
             \x20       class Index:\n\
             \x20           def __index__(self): raise raised\n\
             \x20       return Index()\n\
             \x20   def repr(raised):\n\
             \x20       class Repr:\n\
             \x20           def __repr__(self): raise raised\n\
             \x20       return Repr()\n\
             \x20   def kind(raised):\n\
             \x20       class Meta(type):\n\
             \x20           def __repr__(cls): raise raised\n\
             \x20       return Meta('Kind', (), {})\n";

/// Build a schema from an annotation expression and render it back.
fn built(py: Python<'_>, expression: &str) -> PyResult<String> {
    let namespace = namespace(py)?;
    let annotation = py.eval(&CString::new(expression)?, Some(&namespace), None)?;
    let mut pool = Pool::default();
    let mut defs = Vec::new();
    let schema = build_schema(&annotation, &mut pool, &mut defs)?;
    render(py, &schema, pool.items(), &defs)
}

/// What a class or a marker yields is read item by item within the node
/// bound: one item past it is refused, the bound itself is read whole, and the
/// length hint a collect sizes its buffer by is the iterable's, held to the
/// bound.
#[test]
fn an_iterable_is_read_within_the_node_bound() {
    Python::attach(|py| {
        let range = |count: usize| {
            py.eval(
                &CString::new(format!("range({count})")).expect("no nul"),
                None,
                None,
            )
            .expect("a range")
        };
        let at = range(MAX_SCHEMA_NODES);
        let read: PyResult<Vec<_>> = each_within_the_bound(&at).expect("an iterable").collect();
        assert_eq!(
            read.expect("the bound is read whole").len(),
            MAX_SCHEMA_NODES
        );
        let past = range(MAX_SCHEMA_NODES + 1);
        let read: PyResult<Vec<_>> = each_within_the_bound(&past).expect("an iterable").collect();
        assert!(read.is_err(), "one item past the bound is refused");
        let five = range(5);
        assert_eq!(
            each_within_the_bound(&five)
                .expect("an iterable")
                .size_hint(),
            (5, None)
        );
        let wide = range(MAX_SCHEMA_NODES + 10);
        assert_eq!(
            each_within_the_bound(&wide)
                .expect("an iterable")
                .size_hint(),
            (MAX_SCHEMA_NODES, None)
        );
    });
}

/// Two aliases spelled alike name one definition, so a union of them is one
/// member, as a union of one schema with itself is.
#[test]
fn an_alias_definition_already_held_is_that_definition() {
    Python::attach(|py| {
        if !Since(12).met(py) {
            return;
        }
        let joined = "(lambda ns: (exec('type Left = int | list[Left]\\n\
                      type Right = int | list[Right]', ns), \
                      ns['Left'] | ns['Right'])[1])({})";
        assert_eq!(
            built(py, joined).expect("the union builds"),
            "recursive(lambda X: int | list[X])"
        );
    });
}

/// A class deriving from a generic record class applied reads the base's
/// arguments in its fields, though it is built with none of its own, and the
/// generic class written bare is refused for the parameter its field names.
#[test]
fn a_class_deriving_a_generic_one_applied_reads_its_arguments() {
    Python::attach(|py| {
        let class = |name: &str| {
            format!(
                r#"(lambda ns: (exec("import dataclasses, typing\nT = typing.TypeVar('T')\n@dataclasses.dataclass\nclass Box(typing.Generic[T]):\n    item: T\n@dataclasses.dataclass\nclass IntBox(Box[int]):\n    pass\n", ns), ns['{name}'])[1])({{}})"#
            )
        };
        assert_eq!(
            built(py, &class("IntBox")).expect("the derived class builds"),
            "IntBox"
        );
        let refused = built(py, &class("Box")).expect_err("the bare class is refused");
        assert!(refused.to_string().contains("is generic in T"), "{refused}");
    });
}

/// A generic record class binds each parameter to the argument it is applied
/// to, and two bases binding one parameter bind it once where they agree and
/// are refused where they do not.
#[test]
fn a_generic_class_binds_each_parameter_once() {
    Python::attach(|py| {
        let program = r"import dataclasses, typing\nT = typing.TypeVar('T')\n@dataclasses.dataclass\nclass A(typing.Generic[T]):\n    x: T\n@dataclasses.dataclass\nclass B(A[int]):\n    pass\n@dataclasses.dataclass\nclass C(A[int]):\n    pass\n@dataclasses.dataclass\nclass D(B, C):\n    pass\n@dataclasses.dataclass\nclass E(A[str]):\n    pass\n@dataclasses.dataclass\nclass F(B, E):\n    pass\n";
        let spelled =
            |form: &str| format!(r#"(lambda ns: (exec("{program}", ns), {form})[1])({{}})"#);
        // The class's name alone is refused for its parameter, so the applied
        // class prints as the meet it is, its field bound to the argument.
        assert_eq!(
            built(py, &spelled("ns['A'][int]")).expect("the applied class builds"),
            "intersection(instance_of(A), object(x=int))"
        );
        assert_eq!(
            built(py, &spelled("ns['D']")).expect("two bases agreeing build"),
            "D"
        );
        let refused = built(py, &spelled("ns['F']")).expect_err("two bases disagree");
        assert!(
            refused.to_string().contains("through one base and to"),
            "{refused}"
        );
    });
}

/// A type variable is its own class's parameter: a class binding a base's
/// parameter and reusing the same `TypeVar` for its own reads each field in the
/// scope of the class that declares it, and a base applied to the parameters
/// crossed binds them crossed. A `TypedDict`'s annotations merge its bases', so
/// the base holding a field under the same hint is the one that declares it.
#[test]
fn a_type_variable_is_its_own_classs_parameter() {
    Python::attach(|py| {
        let program = r"import typing\nT = typing.TypeVar('T')\nU = typing.TypeVar('U')\nclass Box(typing.TypedDict, typing.Generic[T]):\n    a: T\nclass IntBoxOf(Box[int], typing.Generic[T]):\n    b: T\nclass Pair(typing.TypedDict, typing.Generic[T, U]):\n    first: T\n    second: U\nclass Crossed(Pair[U, T], typing.Generic[T, U]):\n    pass\n";
        let spelled =
            |form: &str| format!(r#"(lambda ns: (exec("{program}", ns), {form})[1])({{}})"#);
        assert_eq!(
            built(py, &spelled("ns['IntBoxOf'][str]")).expect("the class builds"),
            "{'a': int, 'b': str, str: anything}"
        );
        assert_eq!(
            built(py, &spelled("ns['Crossed'][int, str]")).expect("the class builds"),
            "{'first': str, 'second': int, str: anything}"
        );
    });
}

/// A class reached again while its fields are being built is refused there only
/// under the arguments it is open under: `Box[Box]` reaches the bare `Box`, which
/// is another build, refused for the parameter its field names rather than as a
/// class reached again, and `Box[Box[int]]` reaches `Box[int]`, which builds.
#[test]
fn a_class_reached_under_other_arguments_is_another_build() {
    Python::attach(|py| {
        let program = r"import dataclasses, typing\nT = typing.TypeVar('T')\n@dataclasses.dataclass\nclass Box(typing.Generic[T]):\n    sub: T\n";
        let spelled =
            |form: &str| format!(r#"(lambda ns: (exec("{program}", ns), {form})[1])({{}})"#);
        let refused =
            built(py, &spelled("ns['Box'][ns['Box']]")).expect_err("the bare class is refused");
        assert!(refused.to_string().contains("is generic in T"), "{refused}");
        assert_eq!(
            built(py, &spelled("ns['Box'][ns['Box'][int]]")).expect("each level builds"),
            "intersection(instance_of(Box), object(sub=intersection(instance_of(Box), \
             object(sub=int))))"
        );
    });
}

/// Every spelling the frontend dispatches on, and the schema it must reach.
///
/// One row per arm rather than per feature: a mutant that folds two arms
/// together is killed by the row of either, and a mutant that drops an arm
/// is killed by its own.
#[test]
fn each_spelling_builds_its_own_schema() {
    Python::attach(|py| {
        for (expression, wanted) in [
            // The scalars and the two bounds, which are the leaves every
            // other row is built out of.
            ("int", "int"),
            // A literal whose constant *can* be asked the constraint narrows
            // exactly as its kind does, so the refusals above are about the
            // kind rather than about the form.
            (
                "typing.Annotated[typing.Literal['ab'], at.MinLen(1)]",
                "Annotated[Literal['ab'], MinLen(1)]",
            ),
            (
                "typing.Annotated[typing.Literal[4], at.Ge(0)]",
                "Annotated[Literal[4], Ge(0)]",
            ),
            // A marker standing for the constraints it yields, which is the
            // protocol `annotated_types` documents and the shape `Interval` and
            // `Len` are written in. Read by attribute alone it is metadata this
            // frontend does not recognize, which leaves the base admitting
            // everything the marker excludes.
            (
                "typing.Annotated[int, grouped(at.Ge(0), at.Le(10))]",
                "Annotated[int, Ge(0), Le(10)]",
            ),
            // A group of groups bottoms out, and the depth it is followed to is
            // counted rather than assumed.
            (
                "typing.Annotated[int, grouped(grouped(at.Ge(0)))]",
                "Annotated[int, Ge(0)]",
            ),
            ("typing.Annotated[int, nest(7)]", "Annotated[int, Ge(0)]"),
            ("bool", "bool"),
            ("float", "float"),
            ("str", "str"),
            ("bytes", "bytes"),
            ("None", "None"),
            ("type(None)", "None"),
            ("object", "anything"),
            ("typing.Any", "Any"),
            // A bare container class is its kind, which is what the typing
            // spec assigns an unparameterized generic.
            ("list", "list[anything]"),
            ("set", "set[anything]"),
            ("frozenset", "frozenset[anything]"),
            // The parameterized forms, one per container arm.
            ("list[int]", "list[int]"),
            ("set[str]", "set[str]"),
            ("frozenset[bytes]", "frozenset[bytes]"),
            ("dict[str, int]", "dict[str, int]"),
            // A tuple is four arms: fixed, homogeneous, prefix-tail, and
            // the unpacked spellings of the last two.
            ("tuple[int, str]", "tuple[int, str]"),
            ("tuple[int, ...]", "tuple[int, ...]"),
            ("tuple[()]", "tuple[()]"),
            // The list-literal spellings, which are this library's own and
            // the only place a prefix and a repeated tail are written
            // without `Unpack`.
            ("[int]", "list[int]"),
            ("[int, str]", "[int, str]"),
            ("[int, ...]", "list[int]"),
            ("[str, int, ...]", "[str, int, ...]"),
            ("[]", "[]"),
            // The connectives, in both spellings where there are two.
            ("int | str", "int | str"),
            ("typing.Union[int, str]", "int | str"),
            ("typing.Optional[int]", "None | int"),
            // A union inside a generic argument, in both spellings: the
            // argument is read by its own path, and each origin is one of
            // the two a union can have.
            ("list[int | str]", "list[int | str]"),
            (
                "dict[str, typing.Union[int, None]]",
                "dict[str, None | int]",
            ),
            // A literal is a typed singleton; several are a union of them.
            ("typing.Literal[1]", "Literal[1]"),
            ("typing.Literal['a', 'b']", "Literal['a'] | Literal['b']"),
            // A callable is a class here: what a runtime check can ask of a
            // value is whether it is one, not what it accepts or returns.
            ("typing.Callable[[int], int]", "Callable"),
            // Metadata the frontend does not recognize is ignored, as the
            // typing spec says to -- unless it is a constraint from the
            // vocabulary, which is the refusal below.
            ("typing.Annotated[int, 'a note']", "int"),
            // An object carrying `__metadata__` is no `Annotated` alias unless
            // it is a typing form, so in metadata it is ignored as one.
            (
                "typing.Annotated[int, types.SimpleNamespace(__metadata__=(at.Ge(0),), \
                 __origin__=int)]",
                "int",
            ),
            // And a class is such metadata, where it carries no name a
            // constraint is read through: a unit, a tag, an enumeration.
            ("typing.Annotated[float, Kilograms]", "float"),
            (
                "typing.Annotated[int, at.MultipleOf(3)]",
                "Annotated[int, MultipleOf(3)]",
            ),
            // A refinement carries its markers on the base it narrows, and
            // a nested one folds onto that base rather than nesting.
            ("typing.Annotated[int, at.Ge(0)]", "Annotated[int, Ge(0)]"),
            // The shapes a marker keeps its names in, which decide where the
            // frontend reads them from. `at` above keeps them in an instance
            // dictionary; the vocabulary this stands in for ships
            // `slots` dataclasses, which keep them on the *type* as
            // descriptors, and a marker may answer through `__getattr__`, or a
            // `__getattribute__` of its own, for a name no dictionary of either
            // holds. The corpus asks each: a reading held by pytest alone is
            // one the mutation sweep cannot see.
            (
                "typing.Annotated[int, slotted.Ge(0)]",
                "Annotated[int, Ge(0)]",
            ),
            (
                "typing.Annotated[str, slotted.MinLen(1)]",
                "Annotated[str, MinLen(1)]",
            ),
            ("typing.Annotated[int, hooked()]", "Annotated[int, Ge(0)]"),
            // A marker of the vocabulary's that answers through a
            // `__getattribute__` of its own carries no name on its type and
            // none in its dictionary, so it is read as the hook it is.
            ("typing.Annotated[int, traced()]", "Annotated[int, Ge(0)]"),
            // Both at once: the name is on the type *and* the type has a hook.
            // Its mask carries the vocabulary's bits beside the name's and the
            // hook's, so the mask that is exactly those two is a grouped
            // marker's, `hooked_group` in the vocabulary test.
            ("typing.Annotated[int, guarded(0)]", "Annotated[int, Ge(0)]"),
            (
                "typing.Annotated[str, at.MinLen(1)]",
                "Annotated[str, MinLen(1)]",
            ),
            (
                "typing.Annotated[typing.Annotated[int, at.Ge(0)], at.Le(9)]",
                "Annotated[int, Ge(0), Le(9)]",
            ),
        ] {
            let got = built(py, expression).unwrap_or_else(|error| {
                panic!("{expression} did not build: {error}");
            });
            assert_eq!(got, wanted, "{expression}");
        }
    });
}

/// An object carrying `__metadata__` and no `__origin__` is not an `Annotated`
/// form. It is read as every other object is, the literal of itself, rather
/// than failing on the name it lacks; with both names it is the refinement.
#[test]
fn metadata_without_an_origin_is_not_annotated() {
    Python::attach(|py| {
        let alone =
            built(py, "types.SimpleNamespace(__metadata__=(at.Ge(0),))").expect("an object builds");
        assert!(alone.starts_with("Literal["), "{alone}");
        let both = built(
            py,
            "types.SimpleNamespace(__metadata__=(at.Ge(0),), __origin__=int)",
        )
        .expect("a form builds");
        assert_eq!(both, "Annotated[int, Ge(0)]");
    });
}

/// The spellings a release after the first adds: the ones every supported
/// release spells, and the rest held where the release has it.
///
/// Apart from the table above because a row is read by whoever runs it, and
/// the later rows by fewer lanes: the release each needs rides on the row and
/// [`Since`] says what that means. Together they are one table -- a spelling
/// belongs to the frontend's dispatch whether or not the floor can write it.
#[test]
fn each_spelling_a_release_adds_builds_where_that_release_has_it() {
    Python::attach(|py| {
        let builds = |expression: &str, wanted: &str| {
            let got = built(py, expression).unwrap_or_else(|error| {
                panic!("{expression} did not build: {error}");
            });
            assert_eq!(got, wanted, "{expression}");
        };
        for (expression, wanted) in [
            ("typing.Never", "nothing"),
            // The two unpacked tuple spellings of a prefix and a tail.
            ("tuple[str, *tuple[int, ...]]", "tuple[str, int, ...]"),
            ("tuple[str, *tuple[int, bool]]", "tuple[str, int, bool]"),
            // What a splice carries is read as the carrier's own arguments: a
            // star inside it unpacks and a `...` in it repeats, in either
            // spelling, and a splice of nothing splices nothing.
            (
                "tuple[int, *tuple[str, *tuple[bool, ...]]]",
                "tuple[int, str, bool, ...]",
            ),
            (
                "tuple[int, typing.Unpack[tuple[str, typing.Unpack[tuple[bool, ...]]]]]",
                "tuple[int, str, bool, ...]",
            ),
            ("tuple[*tuple[*tuple[int, ...]]]", "tuple[int, ...]"),
            ("tuple[*tuple[int, str, ...]]", "tuple[int, str, ...]"),
            ("tuple[*tuple[int, *tuple[()]], str]", "tuple[int, str]"),
            // A clause's value has no presence a qualifier could contradict.
            ("{str: typing.NotRequired[int]}", "dict[str, int]"),
        ] {
            builds(expression, wanted);
        }
        for (since, expression, wanted) in [
            // A dict literal's field reads `ReadOnly` through.
            (Since(13), "{'a': typing.ReadOnly[int]}", "{'a': int}"),
            // An alias in metadata is read through to what it names, and one
            // naming no `Annotated` alias is metadata nobody reads -- as are
            // aliases naming each other in a cycle, which name no form.
            (
                Since(12),
                "typing.Annotated[int, typing.TypeAliasType('Plain', int)]",
                "int",
            ),
            (
                Since(12),
                "typing.Annotated[int, typing.TypeAliasType('Noted', \
                 typing.Annotated[int, 'a note'])]",
                "int",
            ),
            (
                Since(12),
                "typing.Annotated[int, (lambda ns: (exec('type Ping = Pong\\ntype Pong = Ping', \
                 ns), ns['Ping'])[1])({})]",
                "int",
            ),
        ] {
            if since.met(py) {
                builds(expression, wanted);
            }
        }
    });
}

/// A constraint is read off the vocabulary's markers and no other's: a name is
/// no protocol, and another library's `ge`, `pattern` or `func` means what that
/// library means by it.
#[test]
fn a_constraint_is_read_off_its_vocabulary_alone() {
    Python::attach(|py| {
        for (expression, wanted) in [
            ("typing.Annotated[int, types.SimpleNamespace(ge=0)]", "int"),
            (
                "typing.Annotated[str, types.SimpleNamespace(pattern='a')]",
                "str",
            ),
            (
                "typing.Annotated[int, types.SimpleNamespace(func=bool)]",
                "int",
            ),
            // A class deriving from the vocabulary is read as the class it
            // derives from, and one carrying nothing the frontend reads is
            // ignored rather than refused, instance or class: only the
            // vocabulary's own classes were written to narrow a schema.
            (
                "typing.Annotated[int, Floor(ge=3)]",
                "Annotated[int, Ge(3)]",
            ),
            ("typing.Annotated[int, Tagged()]", "int"),
            ("typing.Annotated[int, Tagged]", "int"),
            // The vocabulary's predicate carries its callable, and a pattern
            // is read off a compiled one.
            (
                "typing.Annotated[int, at.Predicate(bool)]",
                "Annotated[int, Predicate(bool)]",
            ),
            (
                "typing.Annotated[str, re.compile('a')]",
                "Annotated[str, Regex('a')]",
            ),
            // A group is unpacked before anything is read off it: what it
            // carries as attributes is its members' to say, and read off the
            // group as well it is said twice, or differently.
            (
                "typing.Annotated[int, carrying(at.Ge(0))]",
                "Annotated[int, Ge(0)]",
            ),
            // The flag says it, true or false, wherever the marker keeps it.
            (
                "typing.Annotated[int, flagged_off(ge=2)]",
                "Annotated[int, Ge(2)]",
            ),
            (
                "typing.Annotated[int, flagged_here(at.Ge(0))]",
                "Annotated[int, Ge(0)]",
            ),
            // A flag on the type behind a hook, and nothing else the type
            // carries: the one marker whose mask is exactly the probe's bit
            // beside the hook's, since a marker of the vocabulary carries
            // its class's bits beside them too.
            (
                "typing.Annotated[int, hooked_group(at.Ge(0))]",
                "Annotated[int, Ge(0)]",
            ),
        ] {
            let got = built(py, expression).unwrap_or_else(|error| {
                panic!("{expression} did not build: {error}");
            });
            assert_eq!(got, wanted, "{expression}");
        }
    });
}

/// A predicate whose call runs none of its body is refused where it is written: a
/// function written `async def` or holding a `yield`, itself, under a
/// `functools.partial` or `Not`, as a method, and as the `__call__` of a class.
/// Any other callable builds, and one that is handed such a function some other
/// way with it.
// THEORY: a-refinement-narrows-its-base
#[test]
fn a_predicate_that_answers_later_is_refused() {
    Python::attach(|py| {
        let source = r#"
import functools, types
class Predicate:
    def __init__(self, func): self.func = func
class Not(Predicate):
    def __call__(self, value): return not self.func(value)
Predicate.__module__ = Not.__module__ = "annotated_types"
async def coroutine(value): return False
async def stream(value): yield False
def generator(value): yield False
@types.coroutine
def marked(value): yield False
def plain(value): return False
class Later:
    async def __call__(self, value): return False
    async def method(self, value): return False
    @classmethod
    async def of_class(cls, value): return False
    @staticmethod
    async def of_none(value): return False
class Yields:
    def __call__(self, value): yield False
class Plain:
    def __call__(self, value): return False
    def method(self, value): return False
class Raises:
    def __getattr__(self, name): raise ValueError(name)
    def __call__(self, value): return False
@functools.wraps(coroutine)
def waited(value): return False
refused = {
    "async def, so calling it returns a coroutine": [
        coroutine, Later(), Later().method, Later.of_class, Later.of_none,
        functools.partial(coroutine), functools.partial(Later().method),
        functools.partial(Later()), functools.partial(functools.partial(coroutine)),
        Predicate(coroutine), Predicate(functools.partial(coroutine)), Not(coroutine),
        Not(functools.partial(Later())),
    ],
    "async def with a yield, so calling it returns an async generator": [stream, Predicate(stream)],
    "a def with a yield, so calling it returns a generator": [generator, marked, Yields()],
}
built = [
    plain, Plain(), Plain().method, functools.partial(plain), functools.partial(Plain()), waited,
    functools.lru_cache(plain), lambda value: coroutine(value), Raises(), str.isdigit, abs,
    "".__contains__, functools.partial(abs), Predicate(plain), Not(plain), Not(abs),
]
"#;
        let source = CString::new(source).expect("no interior nul");
        let module = PyModule::from_code(py, &source, c"answers_later.py", c"answers_later")
            .expect("the module compiles");
        let annotated = py
            .import("typing")
            .and_then(|typing| typing.getattr("Annotated"))
            .expect("typing.Annotated");
        let build = |marker: &Bound<'_, PyAny>| {
            let int = py.get_type::<pyo3::types::PyInt>();
            let annotation = annotated.get_item((int, marker)).expect("an annotation");
            build_schema(&annotation, &mut Pool::default(), &mut Vec::new())
        };
        let refused = module.getattr("refused").expect("defined");
        for (written, markers) in refused.cast::<PyDict>().expect("a dict") {
            for marker in markers.try_iter().expect("a list") {
                let marker = marker.expect("a marker");
                let error = build(&marker).expect_err("every value would pass");
                assert!(error.is_instance_of::<pyo3::exceptions::PyNotImplementedError>(py));
                assert!(
                    error
                        .to_string()
                        .contains(&format!(" is written as {written} and asks nothing")),
                    "{marker}: {error}"
                );
            }
        }
        let taken = module.getattr("built").expect("defined");
        for marker in taken.try_iter().expect("a list") {
            let marker = marker.expect("a marker");
            build(&marker).unwrap_or_else(|error| panic!("{marker} did not build: {error}"));
        }
    });
}

/// A typing form in `Annotated` metadata is not a predicate: every one is
/// callable, and calling one builds a value rather than answering whether the
/// value belongs. An `Annotated` alias carrying a marker this frontend reads is
/// refused, since it was written to narrow; any other typing form is ignored.
#[test]
fn a_typing_form_in_metadata_is_not_a_predicate() {
    Python::attach(|py| {
        let namespace = namespace(py).expect("the namespace builds");
        py.run(
            c"class TxForm:\n\
              \x20   def __call__(self, value): return value\n\
              TxForm.__module__ = 'typing_extensions'\n\
              class Call:\n\
              \x20   def __call__(self, value): return value\n\
              class DocInfo:\n\
              \x20   pass\n\
              DocInfo.__module__ = 'annotated_types'\n",
            Some(&namespace),
            None,
        )
        .expect("the stand-ins compile");
        let int = py.get_type::<pyo3::types::PyInt>().into_any();
        let validator = Bound::new(py, crate::complement(&int).expect("the complement builds"))
            .expect("it binds");
        namespace.set_item("v", validator).expect("bound");
        let built = |expression: &str| -> PyResult<String> {
            let annotation = py.eval(&CString::new(expression)?, Some(&namespace), None)?;
            let mut pool = Pool::default();
            let mut defs = Vec::new();
            let schema = build_schema(&annotation, &mut pool, &mut defs)?;
            render(py, &schema, pool.items(), &defs)
        };
        for (expression, wanted) in [
            // A `types.GenericAlias`, a form whose class is `typing`'s or
            // `typing_extensions`', and a union, which is not callable at all.
            ("typing.Annotated[str, list[int]]", "str"),
            ("typing.Annotated[int, int | str]", "int"),
            ("typing.Annotated[str, typing.List[int]]", "str"),
            ("typing.Annotated[int, typing.NewType('U', int)]", "int"),
            ("typing.Annotated[int, TxForm()]", "int"),
            // An alias carrying only what this frontend ignores: a string, a
            // class from elsewhere, the documentation marker, a typing form.
            ("typing.Annotated[int, typing.Annotated[int, 'doc']]", "int"),
            (
                "typing.Annotated[int, typing.Annotated[int, Tagged]]",
                "int",
            ),
            (
                "typing.Annotated[int, typing.Annotated[int, DocInfo()]]",
                "int",
            ),
            (
                "typing.Annotated[int, typing.Annotated[int, list[int]]]",
                "int",
            ),
            // Every other callable is still a predicate.
            (
                "typing.Annotated[int, abs]",
                "Annotated[int, Predicate(abs)]",
            ),
            (
                "typing.Annotated[int, Call()]",
                "Annotated[int, Predicate(...)]",
            ),
        ] {
            let got = built(expression).unwrap_or_else(|error| {
                panic!("{expression} did not build: {error}");
            });
            assert_eq!(got, wanted, "{expression}");
        }
        // An alias carrying a validator, a marker of the vocabulary, one
        // derived from it, a pattern, a marker class, or a predicate.
        for expression in [
            "typing.Annotated[int, typing.Annotated[int, v]]",
            "typing.Annotated[int, typing.Annotated[int, at.Ge(1)]]",
            "typing.Annotated[int, typing.Annotated[int, Floor(ge=3)]]",
            "typing.Annotated[str, typing.Annotated[str, re.compile('a')]]",
            "typing.Annotated[int, typing.Annotated[int, Timezone]]",
            "typing.Annotated[int, typing.Annotated[int, abs]]",
        ] {
            let error = match built(expression) {
                Err(error) => error.to_string(),
                Ok(schema) => panic!("{expression} built {schema} instead of refusing"),
            };
            assert!(
                error.contains("is an Annotated alias") && error.contains("annotates nothing"),
                "{expression}: {error}"
            );
        }
    });
}

/// Metadata that excludes no value is ignored wherever it is written: the
/// standard library's `deprecated`, whose class `warnings` defines from 3.13 and
/// `_py_warnings` from 3.14 and whose call raises for a value, and the
/// vocabulary's `Unit`, which names what a number is measured in, and its
/// documentation marker under the name annotated-types 0.8.0 gives it. Read as
/// narrowing, the first would be a predicate refusing every value and the second
/// a constraint refused for what it would admit; and a group yielding `Unit`
/// beside a bound is the bound. A vocabulary marker that does narrow is still
/// refused where this frontend does not check it.
#[test]
fn metadata_that_excludes_no_value_is_ignored() {
    Python::attach(|py| {
        let reads = |expression: &str, wanted: &str| {
            let got = built(py, expression).unwrap_or_else(|error| {
                panic!("{expression} did not build: {error}");
            });
            assert_eq!(got, wanted, "{expression}");
        };
        let bound = built(py, "typing.Annotated[int, at.Ge(0)]").expect("a bound builds");
        for (expression, wanted) in [
            ("typing.Annotated[int, deprecated('x')]", "int"),
            ("typing.Annotated[int, py_deprecated('x')]", "int"),
            (
                "typing.Annotated[int, typing.Annotated[int, deprecated('x')]]",
                "int",
            ),
            ("typing.Annotated[float, Unit('m')]", "float"),
            ("typing.Annotated[float, Unit]", "float"),
            (
                "typing.Annotated[float, typing.Annotated[float, Unit('m')]]",
                "float",
            ),
            (
                "typing.Annotated[int, grouped(Unit('m'), at.Ge(0))]",
                bound.as_str(),
            ),
            ("typing.Annotated[int, Unit('m'), at.Ge(0)]", bound.as_str()),
            ("typing.Annotated[int, Doc('a count')]", "int"),
        ] {
            reads(expression, wanted);
        }
        if Since(13).met(py) {
            reads("typing.Annotated[int, warnings.deprecated('x')]", "int");
        }
        let refusal = built(py, "typing.Annotated[int, Timezone()]")
            .expect_err("a marker that narrows is refused");
        assert!(refusal.to_string().contains("does not check"), "{refusal}");
    });
}

/// A callable that is no class is refused wherever a schema is read -- the top,
/// an element, a field, a type argument, a union member -- and a `Literal`
/// names it as the one object it is. The callables the dispatch refuses for
/// what they are keep that refusal inside a `Literal` too: a special form, a
/// class factory, and from 3.13 `Annotated` written bare.
#[test]
fn a_callable_is_no_schema_and_a_literal_names_it() {
    Python::attach(|py| {
        let refused = |expression: &str, wanted: &str| {
            let error = match built(py, expression) {
                Err(error) => error.to_string(),
                Ok(schema) => panic!("{expression} built {schema} instead of refusing"),
            };
            assert!(error.contains(wanted), "{expression} refused with {error}");
        };
        for expression in [
            "abs",
            "[abs]",
            "{'a': abs}",
            "list[abs]",
            "typing.Union[int, abs]",
            // An object of a class with a metaclass, which is no enumeration's.
            "__import__('abc').ABCMeta('Kind', (), {'__call__': lambda self: 0})()",
        ] {
            refused(expression, "a callable is not a schema");
        }
        assert_eq!(
            built(py, "typing.Literal[abs]").expect("a callable constant builds"),
            "Literal[<built-in function abs>]"
        );
        refused("typing.Literal[typing.ClassVar]", "typing construct");
        refused(
            "typing.Literal[typing.TypedDict]",
            "the base a class is declared from",
        );
        if Since(13).met(py) {
            refused("typing.Literal[typing.Annotated]", "annotates nothing");
        }
    });
}

/// A marker is refused wherever a schema is read: it narrows a base, and alone
/// it names no set. A `Literal` names it as the object it is.
///
/// THEORY: a-refinement-narrows-its-base
#[test]
fn a_marker_is_no_schema_and_a_literal_names_it() {
    Python::attach(|py| {
        let is_a_literal = |expression: &str| {
            let read = built(py, expression);
            assert!(
                read.as_ref().is_ok_and(|text| text.starts_with("Literal[")),
                "{expression} read as {read:?}"
            );
        };
        for marker in [
            "slotted.Ge(0)",
            "Unit('kg')",
            "Timezone()",
            "Len(1, 2)",
            "re.compile('a')",
            // Its class is from elsewhere and derives from one of the vocabulary.
            "Tagged()",
        ] {
            for expression in [
                marker.to_owned(),
                format!("[{marker}]"),
                format!("dict(a={marker})"),
                format!("list[{marker}]"),
                format!("tuple[int, {marker}]"),
            ] {
                let error = match built(py, &expression) {
                    Err(error) => error,
                    Ok(schema) => panic!("{expression} built {schema} instead of refusing"),
                };
                assert!(error.is_instance_of::<PyNotImplementedError>(py));
                let said = error.to_string();
                assert!(
                    said.contains("a marker is not a schema: write Annotated[T, m]"),
                    "{said}"
                );
            }
            is_a_literal(&format!("typing.Literal[{marker}]"));
        }
        // A constant of a class that is no marker's is a constant still, and so
        // is one of a class that `re` holds beside its pattern.
        is_a_literal("types.SimpleNamespace(ge=0)");
        is_a_literal("type('Match', (), {'__module__': 're'})()");
    });
}

/// A member of an enumeration is the constant it is, whatever its class derives
/// from: read as what it is an instance of, one over a list would be the list
/// literal, and one over a tuple or with a `__call__` a refusal.
#[test]
fn a_member_of_an_enumeration_is_the_constant_it_is() {
    Python::attach(|py| {
        for base in [
            "int",
            "str",
            "tuple",
            "list",
            "dict",
            "set",
            "frozenset",
            "type('Called', (), {'__call__': lambda self: 0, '__init__': lambda self, _: None})",
        ] {
            // `enum` spreads a tuple into the arguments of the base's constructor.
            let value = if matches!(base, "int" | "str") {
                "'1'"
            } else {
                "((),)"
            };
            let member = format!("enum.Enum('E', {{'A': {value}}}, type={base}).A");
            // `typing` spreads a lone argument that is a tuple, so a `Literal` is
            // asked of two.
            for (expression, wanted) in [
                (member.clone(), "Literal[<E.A"),
                (format!("[{member}]"), "list[Literal[<E.A"),
                (
                    format!("typing.Literal[1, {member}]"),
                    "Literal[1] | Literal[<E.A",
                ),
            ] {
                let read = built(py, &expression);
                assert!(
                    read.as_ref().is_ok_and(|text| text.starts_with(wanted)),
                    "{expression} read as {read:?}"
                );
            }
        }
    });
}

/// A typing form is refused where a constant or a type argument is read, and
/// so is a form that names no set at all: each would otherwise build quietly as
/// something else.
#[test]
fn a_typing_form_is_refused_where_a_constant_or_a_type_argument_is_read() {
    Python::attach(|py| {
        let refuses = |expression: &str, wanted: &str| {
            let error = match built(py, expression) {
                Err(error) => error.to_string(),
                Ok(schema) => panic!("{expression} built {schema} instead of refusing"),
            };
            assert!(error.contains(wanted), "{expression} refused with {error}");
        };
        for (expression, wanted) in [
            ("typing.Annotated", "annotates nothing"),
            ("dataclasses.InitVar[int]", "constructor parameter"),
            // A supertype is a type argument, where a string is a reference.
            ("typing.NewType('N', 'int')", "forward reference"),
            // A typing form is no constant, whichever reading would build it.
            ("typing.Literal[list[int]]", "rather than a constant"),
            ("typing.Literal[typing.Any]", "rather than a constant"),
            ("typing.Literal[typing.NoReturn]", "rather than a constant"),
            (
                "typing.Literal[typing.NewType('U', int)]",
                "rather than a constant",
            ),
            ("typing.Literal[typing.Never]", "rather than a constant"),
        ] {
            refuses(expression, wanted);
        }
        for (since, expression, wanted) in [
            (
                Since(12),
                "typing.Literal[typing.TypeAliasType('A', int)]",
                "rather than a constant",
            ),
            // An alias's value is a type argument, as a supertype is.
            (
                Since(12),
                "typing.TypeAliasType('A', 'int')",
                "forward reference",
            ),
            // And so is a string an alias substitutes, refused before `typing`
            // reads the text and raises `SyntaxError` at one that is no
            // expression.
            (
                Since(12),
                "typing.TypeAliasType('G', dict[str, (T := typing.TypeVar('T'))], \
                 type_params=(T,))['']",
                "'' is a forward reference",
            ),
        ] {
            if since.met(py) {
                refuses(expression, wanted);
            }
        }
        // A parameter the value does not use substitutes nothing.
        if Since(12).met(py) {
            assert_eq!(
                built(
                    py,
                    "typing.TypeAliasType('U', int, type_params=(typing.TypeVar('T'),))['x']"
                )
                .expect("an unused parameter's argument is never read"),
                "int"
            );
        }
    });
}

/// A bound or a step Python cannot apply is refused, and one it can builds.
///
/// A complex bound and a complex step name the empty set whatever the base:
/// `1 >= 1j` and `4 % 2j` raise. A `Decimal` step names it over a float, which
/// `%` refuses to mix with one, and divides an integer. A marker equal to a
/// real one says how a later equal spelling can arrive as it; the stand-in
/// markers here are unhashable, so `typing` caches none of them and no row
/// reaches another.
#[test]
fn a_bound_or_a_step_python_cannot_apply_is_refused() {
    Python::attach(|py| {
        let refused = |expression: &str| match built(py, expression) {
            Err(error) => error.to_string(),
            Ok(schema) => panic!("{expression} built {schema} instead of refusing"),
        };
        let decimal = |text: &str| format!("__import__('decimal').Decimal('{text}')");
        for (expression, wanted) in [
            (
                "typing.Annotated[int, at.Ge(1j)]".to_owned(),
                "orders no value against a complex one",
            ),
            (
                "typing.Annotated[object, at.Le(1j)]".to_owned(),
                "orders no value against a complex one",
            ),
            (
                "typing.Annotated[int, at.MultipleOf(2j)]".to_owned(),
                "no remainder against a complex number",
            ),
            (
                "typing.Annotated[object, at.MultipleOf(2j)]".to_owned(),
                "no remainder against a complex number",
            ),
            (
                format!("typing.Annotated[float, at.MultipleOf({})]", decimal("0.1")),
                "refuses to mix a float and a `Decimal`",
            ),
            // A base with no number keeps the refusal every step meets there.
            (
                format!("typing.Annotated[str, at.MultipleOf({})]", decimal("0.1")),
                "str values have no number for a divisor",
            ),
        ] {
            let error = refused(&expression);
            assert!(error.contains(wanted), "{expression} refused with {error}");
            assert!(
                !error.contains("caches"),
                "{expression} equals no real marker"
            );
        }
        for (expression, real) in [
            (
                "typing.Annotated[float, at.Ge(7.25 + 0j)]".to_owned(),
                "7.25",
            ),
            (
                "typing.Annotated[int, at.MultipleOf(3 + 0j)]".to_owned(),
                "3.0",
            ),
            (
                format!(
                    "typing.Annotated[float, at.MultipleOf({})]",
                    decimal("0.375")
                ),
                "0.375",
            ),
        ] {
            let error = refused(&expression);
            let note = format!("equals one written with {real}");
            assert!(error.contains(&note), "{expression} refused with {error}");
        }
        for expression in [
            format!("typing.Annotated[int, at.MultipleOf({})]", decimal("0.1")),
            format!(
                "typing.Annotated[int | float, at.MultipleOf({})]",
                decimal("0.1")
            ),
            format!("typing.Annotated[float, at.Ge({})]", decimal("0.1")),
            "typing.Annotated[float, at.MultipleOf(__import__('fractions').Fraction(1, 10))]"
                .to_owned(),
        ] {
            built(py, &expression).unwrap_or_else(|error| panic!("{expression}: {error}"));
        }
    });
}

/// A not-a-number bound or step is refused: a float's and a `Decimal`'s, quiet
/// or signaling, each admitting no value. The signaling one refuses the
/// conversion to a float, so `Decimal`'s own `is_nan` reads it, and a subclass
/// overriding that method is read the same way. A `Decimal` that is a number
/// builds.
#[test]
fn a_not_a_number_bound_or_step_is_refused() {
    Python::attach(|py| {
        let decimal = |text: &str| format!("__import__('decimal').Decimal('{text}')");
        let overriding = "type('Quiet', (__import__('decimal').Decimal,), \
                          {'is_nan': lambda self: False})('sNaN')";
        for (expression, wanted) in [
            (
                "typing.Annotated[int, at.Ge(float('nan'))]".to_owned(),
                "ge cannot be nan",
            ),
            (
                format!("typing.Annotated[int, at.Ge({})]", decimal("NaN")),
                "ge cannot be nan",
            ),
            (
                format!("typing.Annotated[int, at.Ge({})]", decimal("sNaN")),
                "ge cannot be nan",
            ),
            (
                format!("typing.Annotated[object, at.Le({})]", decimal("-sNaN")),
                "le cannot be nan",
            ),
            (
                format!("typing.Annotated[int, at.Le({overriding})]"),
                "le cannot be nan",
            ),
            (
                "typing.Annotated[int, at.MultipleOf(float('nan'))]".to_owned(),
                "MultipleOf(nan)",
            ),
            (
                format!("typing.Annotated[int, at.MultipleOf({})]", decimal("sNaN")),
                "MultipleOf(nan)",
            ),
            (
                format!("typing.Annotated[int, at.MultipleOf({overriding})]"),
                "MultipleOf(nan)",
            ),
        ] {
            match built(py, &expression) {
                Err(error) => {
                    let error = error.to_string();
                    assert!(error.contains(wanted), "{expression} refused with {error}");
                }
                Ok(schema) => panic!("{expression} built {schema} instead of refusing"),
            }
        }
        for expression in [
            format!("typing.Annotated[int, at.Ge({})]", decimal("2.5")),
            format!("typing.Annotated[int, at.MultipleOf({})]", decimal("0.5")),
        ] {
            built(py, &expression).unwrap_or_else(|error| panic!("{expression}: {error}"));
        }
    });
}

/// A length no value can have is refused inside a grouped marker as it is on its
/// own: `annotated_types` unpacks a `Len` whose minimum is below one to no lower
/// bound at all, so the minimum is read before the group unpacks.
#[test]
fn a_group_naming_no_length_is_refused_as_its_bound_is() {
    Python::attach(|py| {
        for expression in [
            "typing.Annotated[str, at.MinLen(-1)]",
            "typing.Annotated[str, at.Len(-1)]",
            "typing.Annotated[list[int], at.Len(-1, 2)]",
        ] {
            match built(py, expression) {
                Err(error) => assert!(
                    error.to_string().contains("a length a value can have"),
                    "{expression} refused with {error}"
                ),
                Ok(schema) => panic!("{expression} built {schema} instead of refusing"),
            }
        }
        for expression in [
            "typing.Annotated[str, at.Len(0, 2)]",
            "typing.Annotated[str, at.Len(2)]",
        ] {
            built(py, expression).unwrap_or_else(|error| panic!("{expression}: {error}"));
        }
    });
}

/// A length bound equal to a whole number is that length: `len` is an `int`, and
/// Python compares one with a `float`, a `Fraction` or a `Decimal` exactly. A
/// number with a fraction, a complex one, and an object of any other type --
/// however its `__int__` and `__eq__` answer -- name no length, and are refused,
/// and so is a length past `sys.maxsize`, [`LONGEST`], which no value has, as an
/// `int` and as the whole float equal to it; `sys.maxsize` itself builds.
#[test]
fn a_number_equal_to_a_whole_length_is_that_length() {
    Python::attach(|py| {
        for expression in [
            "typing.Annotated[str, at.MinLen(2.0)]",
            "typing.Annotated[str, at.MinLen(__import__('fractions').Fraction(4, 2))]",
            "typing.Annotated[str, at.MinLen(__import__('decimal').Decimal('2.0'))]",
        ] {
            let schema =
                built(py, expression).unwrap_or_else(|error| panic!("{expression}: {error}"));
            assert_eq!(schema, "Annotated[str, MinLen(2)]", "{expression}");
        }
        for expression in [
            "typing.Annotated[str, at.MinLen(2.5)]",
            "typing.Annotated[str, at.MinLen(float('nan'))]",
            "typing.Annotated[str, at.MinLen(complex(2, 0))]",
            "typing.Annotated[str, at.MinLen(type('Counted', (), {'__int__': lambda self: 2, \
             '__eq__': lambda self, other: other == 2, '__hash__': lambda self: 0})())]",
            "typing.Annotated[str, at.MinLen(type('EqualToAll', (float,), {'__eq__': \
             lambda self, other: True, '__hash__': float.__hash__})(2.5))]",
            "typing.Annotated[str, at.MinLen(type('Whole', (float,), {})(2.0))]",
            "typing.Annotated[str, at.MinLen(__import__('fractions').Fraction(5, 2))]",
            "typing.Annotated[str, at.MinLen(__import__('sys').maxsize + 1)]",
            "typing.Annotated[str, at.MinLen(float(__import__('sys').maxsize + 1))]",
        ] {
            match built(py, expression) {
                Err(error) => assert!(
                    error.to_string().contains("a length a value can have"),
                    "{expression} refused with {error}"
                ),
                Ok(schema) => panic!("{expression} built {schema} instead of refusing"),
            }
        }
        assert_eq!(
            built(
                py,
                "typing.Annotated[str, at.MinLen(__import__('sys').maxsize)]"
            )
            .expect("the longest length builds"),
            format!("Annotated[str, MinLen({LONGEST})]")
        );
    });
}

/// The forms the frontend refuses, and the message each refusal carries.
///
/// A refusal is a decision about the algebra -- a construct that names no
/// set does not silently become one -- so the message is asserted, not only
/// the failure: a mutant that swaps two refusals leaves both refusing.
#[test]
fn each_refusal_says_what_it_refuses() {
    Python::attach(|py| {
        let refuses = |expression: &str, wanted: &str| {
            let error = match built(py, expression) {
                Err(error) => error.to_string(),
                Ok(schema) => panic!("{expression} built {schema} instead of refusing"),
            };
            assert!(
                error.contains(wanted),
                "{expression} refused with {error}, which does not name {wanted}"
            );
        };
        for (expression, wanted) in [
            ("typing.TypeVar('T')", "TypeVar"),
            ("typing.TypedDict", "the base a class is declared from"),
            // The fallback names every subscripted form the dispatch reads.
            (
                "typing.Mapping[str, int]",
                "list, set, frozenset, dict, tuple",
            ),
            ("typing.NamedTuple", "the base a class is declared from"),
            ("typing.Protocol", "the base a protocol is declared from"),
            (
                "types.new_class('Box', (typing.Protocol[typing.TypeVar('T')],))",
                "generic Protocol",
            ),
            (
                "types.new_class('Shared', (typing.Protocol,), exec_body=lambda ns: \
                 ns.update(__annotations__={'count': typing.ClassVar[int]}))",
                "declared ClassVar or Final",
            ),
            ("list['Account']", "get_type_hints"),
            ("typing.Annotated[int, at.MinLen(1)]", "length"),
            ("[..., int]", "only as the last element"),
            ("typing.Annotated[int, Timezone()]", "does not check"),
            // A marker written without its parentheses: the class of one the
            // frontend reads, and the class of one it refuses. Both would widen
            // the schema to its base if they were ignored.
            ("typing.Annotated[int, slotted.Ge]", "write Ge(...)"),
            ("typing.Annotated[int, Timezone]", "write Timezone(...)"),
            ("typing.Annotated[str, re.Pattern]", "write Pattern(...)"),
            // A grouping that never bottoms out, and one nested past the bound:
            // following either to the end is a stack this library does not have.
            // A constraint put to a literal is put to the values of the kind
            // its constant belongs to. The bare-kind rows are refused already,
            // and a literal is a value *of* a kind, so the two spellings are
            // the same question: one row per kind a constant can have, because
            // each is a separate reading of the constant.
            (
                "typing.Annotated[typing.Literal[1], at.MinLen(1)]",
                "have no length",
            ),
            (
                "typing.Annotated[typing.Literal[True], at.MinLen(1)]",
                "have no length",
            ),
            (
                "typing.Annotated[typing.Literal[1.5], at.MinLen(1)]",
                "have no length",
            ),
            (
                "typing.Annotated[typing.Literal['a'], at.Ge(0)]",
                "have no order",
            ),
            (
                "typing.Annotated[typing.Literal[b'a'], at.Ge(0)]",
                "have no order",
            ),
            // A union of them is the same question asked of each member, which
            // is the fold the rewrite has to survive.
            (
                "typing.Annotated[typing.Literal[1, 2], at.MinLen(1)]",
                "have no length",
            ),
            // And a refinement of a refinement, which is the other fold: the
            // inner base is where the literal sits.
            (
                "typing.Annotated[typing.Annotated[typing.Literal[1], at.Ge(0)], at.MinLen(1)]",
                "have no length",
            ),
            // A name and the same name with a trailing `?` are one field
            // written twice, which asks the record to hold two disjoint types
            // under one key and to have it both required and absent.
            ("{'a': int, 'a?': str}", "declared twice"),
            ("typing.Annotated[int, nest(9)]", "nested too deeply"),
            ("typing.Annotated[int, endless()]", "nested too deeply"),
        ] {
            refuses(expression, wanted);
        }
        // An unpack of something that is not a tuple: the star binds element
        // types into a tuple, and a list has none to bind.
        refuses("tuple[*list[int]]", "only a tuple can be unpacked");
    });
}

/// The refusals of a form read as another set, each by what it spells: a
/// `...` after a splice and a star outside a tuple, a presence qualifier on a
/// dict literal's field, an alias naming an `Annotated` alias in metadata,
/// and a qualifier under `Annotated` where the spec and the runtime part.
///
/// Apart from the table above, which they would carry past the length a test
/// is held to, and gated by release where the form is: `TypeAliasType` and
/// `ReadOnly` each arrive in one.
#[test]
fn each_refusal_of_a_form_read_as_another_set_says_what_it_refuses() {
    Python::attach(|py| {
        let refuses = |expression: &str, wanted: &str| {
            let error = match built(py, expression) {
                Err(error) => error.to_string(),
                Ok(schema) => panic!("{expression} built {schema} instead of refusing"),
            };
            assert!(
                error.contains(wanted),
                "{expression} refused with {error}, which does not name {wanted}"
            );
        };
        // A `...` repeats the one element written before it in its own
        // tuple, which a splice is not, and a tail reached through a
        // splice is still a tail.
        refuses("tuple[*tuple[int, str], ...]", "are not one element");
        refuses("tuple[int, *tuple[()], ...]", "are not one element");
        refuses("tuple[int, *tuple[..., str]]", "cannot begin with one");
        refuses(
            "tuple[*tuple[int, *tuple[str, ...]], bool]",
            "nothing may follow the tail",
        );
        // An unpacked tuple anywhere but a tuple's arguments, in both
        // spellings: read as a type, the star is `tuple[int]`.
        for expression in [
            "[*tuple[int]][0]",
            "list[*tuple[int]]",
            "[*tuple[int]]",
            "list[typing.Unpack[tuple[int]]]",
        ] {
            refuses(expression, "unpacks into the arguments");
        }
        // A presence qualifier on a dict literal's field, through what
        // wraps it, where the key's `?` is the one marker.
        for expression in [
            "{'a': typing.NotRequired[int]}",
            "{'a?': typing.Required[int]}",
            "{'a': typing.Annotated[typing.NotRequired[int], 'm']}",
        ] {
            refuses(expression, "of a dict literal is a TypedDict qualifier");
        }
        if Since(13).met(py) {
            refuses(
                "{'a': typing.ReadOnly[typing.NotRequired[int]]}",
                "of a dict literal is a TypedDict qualifier",
            );
        }
        // An alias naming an `Annotated` alias is that alias under a name, in
        // metadata as the alias itself is: plain, chained, applied, and
        // written over an alias as its base.
        if Since(12).met(py) {
            for expression in [
                "typing.Annotated[int, typing.TypeAliasType('Pos', \
                 typing.Annotated[int, at.Ge(0)])]",
                "typing.Annotated[int, typing.TypeAliasType('Chain', \
                 typing.TypeAliasType('Pos', typing.Annotated[int, at.Ge(0)]))]",
                "typing.Annotated[int, (lambda t: typing.TypeAliasType('G', \
                 typing.Annotated[t, at.Ge(0)], type_params=(t,))[int])(typing.TypeVar('T'))]",
                "typing.Annotated[int, typing.Annotated[typing.TypeAliasType('Base', int), \
                 at.Ge(0)]]",
            ] {
                refuses(expression, "is an Annotated alias");
            }
        }
        // A qualifier under `Annotated` is still the qualifier: a protocol
        // member declared so, and a dataclass field the spec reads as a
        // class variable and `dataclasses` as a field.
        for qualifier in ["typing.ClassVar[int]", "typing.Final[int]"] {
            refuses(
                &format!(
                    "types.new_class('Shared', (typing.Protocol,), exec_body=lambda ns: \
                     ns.update(__annotations__={{'count': typing.Annotated[{qualifier}, 'm']}}))"
                ),
                "declared ClassVar or Final",
            );
        }
        refuses(
            "dataclasses.make_dataclass('Shared', [('a', typing.Annotated[typing.ClassVar[int], \
             at.Ge(0)], dataclasses.field(default=0))])",
            "a class variable to the typing spec and a field to dataclasses",
        );
    });
}

/// A record that names one field twice is refused at either size its names are
/// read by, compared in pairs and through a table, wherever the two stand; and
/// a record of as many distinct names is built.
#[test]
fn a_record_naming_a_field_twice_is_refused_at_every_width() {
    Python::attach(|py| {
        for width in 1..=12 {
            let names: Vec<String> = (0..width).map(|at| format!("'k{at}': int")).collect();
            let record = |last: &str| built(py, &format!("{{{}, {last}: str}}", names.join(", ")));
            assert!(
                record("'k?'").is_ok(),
                "{width} distinct names and one more"
            );
            for at in 0..width {
                let error = record(&format!("'k{at}?'")).expect_err("the name is held twice");
                let error = error.to_string();
                assert!(
                    error.contains(&format!("the key {:?} is declared twice", format!("k{at}"))),
                    "{width} names, the one at {at}: {error}"
                );
            }
        }
    });
}

/// Building asks a length bound for its `__index__`, and a refusal asks what it
/// refuses for its `__repr__`. An ordinary exception from either is the refusal
/// the bound or the object earns; a fatal signal is the interpreter unwinding,
/// and comes back out of the build in its place.
#[test]
fn a_fatal_signal_while_a_refusal_is_written_propagates() {
    Python::attach(|py| {
        for (expression, fatal) in [
            (
                "typing.Annotated[list, at.MinLen(loud.index(KeyboardInterrupt))]",
                true,
            ),
            (
                "typing.Annotated[list, at.MinLen(loud.index(ValueError))]",
                false,
            ),
            (
                "typing.Annotated[list, at.MinLen(loud.repr(KeyboardInterrupt))]",
                true,
            ),
            (
                "typing.Annotated[list, at.MinLen(loud.repr(ValueError))]",
                false,
            ),
            ("typing.Literal[loud.kind(KeyboardInterrupt)]", true),
            ("typing.Literal[loud.kind(ValueError)]", false),
        ] {
            let error = match built(py, expression) {
                Err(error) => error,
                Ok(schema) => panic!("{expression} built {schema} instead of refusing"),
            };
            assert_eq!(
                error.is_instance_of::<PyKeyboardInterrupt>(py),
                fatal,
                "{expression} raised {error}"
            );
            if !fatal && expression.contains("repr") {
                assert!(error.to_string().contains("<unrepresentable>"), "{error}");
            }
        }
    });
}

/// An alias that names itself is the fixpoint it writes, and one that does
/// not is the schema its value builds.
///
/// The `type` statement is 3.12 syntax, so the source is run rather than
/// written here, and the case is skipped where the interpreter this links
/// cannot parse it -- which is a skip rather than a silent pass because the
/// assertion below says which it was.
#[test]
fn a_self_naming_alias_ties_its_own_fixpoint() {
    Python::attach(|py| {
        if !Since(12).met(py) {
            return;
        }
        let namespace = PyDict::new(py);
        py.run(
            &CString::new(
                "type Json = int | list[Json]\n\
                 type Plain = int | str\n\
                 type Bad = int | Bad\n",
            )
            .expect("a source with no interior nul"),
            Some(&namespace),
            None,
        )
        .expect("the aliases define");
        let build = |name: &str| {
            let alias = namespace
                .get_item(name)
                .expect("the namespace answers")
                .expect("the alias is in it");
            let mut pool = Pool::default();
            let mut defs = Vec::new();
            build_schema(&alias, &mut pool, &mut defs).map(|schema| (schema, defs))
        };
        // The knot is tied: the alias becomes a definition and the body
        // names it.
        let (schema, defs) = build("Json").expect("a recursive alias builds");
        assert!(
            matches!(schema, Schema::Ref(_)),
            "{schema:?} is no fixpoint"
        );
        assert_eq!(defs.len(), 1, "one alias, one definition");
        // No knot, no definition: an ordinary alias is what its value builds.
        let (schema, defs) = build("Plain").expect("a plain alias builds");
        assert!(matches!(schema, Schema::Union(_)), "{schema:?}");
        assert!(defs.is_empty(), "nothing to define");
        // A self-reference outside a constructor denotes no set, and is
        // refused where it is written.
        let refusal = match build("Bad") {
            Err(refusal) => refusal.to_string(),
            Ok((schema, _)) => panic!("`type Bad = int | Bad` built {schema:?}"),
        };
        assert!(
            refusal.contains("not contractive"),
            "the refusal does not say why: {refusal}"
        );
    });
}

/// Define the aliases `source` writes and read each expression as a schema.
///
/// The `type` statement is 3.12 syntax, so the source is run rather than
/// written here, and the caller skips where the interpreter cannot parse it.
fn alias_reader<'py>(
    py: Python<'py>,
    source: &str,
) -> impl Fn(&str) -> PyResult<(Schema, Vec<Schema>)> + 'py {
    let namespace = PyDict::new(py);
    py.run(
        &CString::new(source).expect("a source with no interior nul"),
        Some(&namespace),
        None,
    )
    .expect("the aliases define");
    move |expression: &str| {
        let form = py.eval(&CString::new(expression)?, Some(&namespace), None)?;
        let mut pool = Pool::default();
        let mut defs = Vec::new();
        build_schema(&form, &mut pool, &mut defs).map(|schema| (schema, defs))
    }
}

/// A generic alias applied to its arguments is its body with them substituted.
///
/// Through the body's own parameter order, so a body naming its parameters in
/// another order than the alias declares them is not transposed; a body naming
/// a generic class bare is left the class it names; and the count the runtime
/// never checks is checked here, each refusal naming the alias.
#[test]
fn a_generic_alias_is_its_body_with_the_arguments_substituted() {
    Python::attach(|py| {
        if !Since(12).met(py) {
            return;
        }
        let read = alias_reader(
            py,
            "class Box[T]:\n\
             \x20   pass\n\
             type Pair[T] = tuple[T, T]\n\
             type Swap[T, U] = dict[U, T]\n\
             type Two[T, U] = dict[T, U]\n\
             type Boxes[T] = list[Box]\n\
             type Spread[*Ts] = tuple[*Ts]\n",
        );
        let schema = |expression: &str| read(expression).expect(expression).0;
        let refusal = |expression: &str| match read(expression) {
            Err(refusal) => refusal.to_string(),
            Ok((schema, _)) => panic!("{expression} built {schema:?}"),
        };
        assert_eq!(schema("Pair[int]"), schema("tuple[int, int]"));
        assert_eq!(schema("Swap[str, int]"), schema("dict[int, str]"));
        assert_eq!(schema("list[Pair[str]]"), schema("list[tuple[str, str]]"));
        // `Box` names a parameter of its own, which no argument here stands for.
        assert_eq!(schema("Boxes[int]"), schema("list[Box]"));
        assert!(
            refusal("Pair[int, str]")
                .ends_with("Pair takes 1 type argument, and Pair[int, str] gives it 2"),
            "{}",
            refusal("Pair[int, str]")
        );
        assert!(
            refusal("Two[int]").ends_with(
                "Two takes 2 type arguments, and Two[int] gives it 1: U has no default \
                 to stand in"
            ),
            "{}",
            refusal("Two[int]")
        );
        assert!(
            refusal("Pair").ends_with(
                "Pair is a generic alias, and its parameter T has no default: write \
                 Pair[...] with the type it stands for"
            ),
            "{}",
            refusal("Pair")
        );
        let spread = refusal("Spread[int]");
        assert!(spread.contains("Spread declares Ts"), "{spread}");
    });
}

/// A recursive generic alias ties one fixpoint per argument list it meets.
///
/// `Tree[int]` is a fresh object at each read, and the body it substitutes to
/// names an equal one, which is the back edge; an alias alternating its
/// arguments meets the first list again one unfolding on, and one applied to
/// an argument naming none of its parameters settles on that list. One whose
/// argument nests its own parameter meets a new list at every unfolding and is
/// refused before it is built.
#[test]
fn a_recursive_generic_alias_is_tied_by_its_arguments() {
    Python::attach(|py| {
        if !Since(12).met(py) {
            return;
        }
        let read = alias_reader(
            py,
            "type Tree[T] = T | list[Tree[T]]\n\
             type Swapping[T, U] = None | dict[T, Swapping[U, T]]\n\
             type Settles[T] = T | list[Settles[int]]\n\
             type Nest[T] = T | list[Nest[list[T]]]\n",
        );
        let (tree, defs) = read("Tree[int]").expect("a regular recursive alias builds");
        assert!(matches!(tree, Schema::Ref(_)), "{tree:?} is no fixpoint");
        assert_eq!(defs.len(), 1, "one argument list, one definition");
        assert_eq!(read("Tree[int]").expect("again").0, tree);
        let (swapping, defs) = read("Swapping[int, str]").expect("alternating builds");
        assert!(matches!(swapping, Schema::Ref(_)), "{swapping:?}");
        assert_eq!(defs.len(), 1, "{defs:?}");
        // An argument naming no parameter of the alias settles on one list a
        // step on, and is tied there.
        let (settles, defs) = read("Settles[str]").expect("a concrete argument builds");
        assert!(matches!(settles, Schema::Union(_)), "{settles:?}");
        assert_eq!(defs.len(), 1, "{defs:?}");
        let refusal = match read("Nest[int]") {
            Err(refusal) => refusal.to_string(),
            Ok((schema, _)) => panic!("Nest[int] built {schema:?}"),
        };
        assert!(
            refusal.contains("Nest applies itself to Nest[list[T]]"),
            "{refusal}"
        );
    });
}

/// A `TypedDict` qualifier given as a class's type argument, bare or under
/// `Annotated`, is refused: it qualifies an item where it is declared, and the
/// runtime keeps the key it reaches required. The type alone reads.
#[test]
fn a_qualifier_as_a_type_argument_is_refused() {
    Python::attach(|py| {
        let holds = |argument: &str| {
            format!(
                r#"(lambda ns: (exec("import typing\nT = typing.TypeVar('T')\nclass Holds(typing.TypedDict, typing.Generic[T]):\n    a: T\n", ns), ns['Holds'][{argument}])[1])({{}})"#
            )
        };
        assert_eq!(
            built(py, &holds("int")).expect("the type alone reads"),
            "{'a': int, str: anything}"
        );
        for qualified in [
            "typing.NotRequired[int]",
            "typing.Annotated[typing.NotRequired[int], 'note']",
        ] {
            let refused = built(py, &holds(qualified)).expect_err(qualified);
            assert!(
                refused.to_string().contains("is a TypedDict qualifier"),
                "{qualified}: {refused}"
            );
        }
    });
}

/// A class over a `TypeVarTuple` applied binds the parameter to a list of
/// types, which no field form here takes, and is refused; the class bare binds
/// nothing, and reads where no field names the parameter.
#[test]
fn a_class_binding_a_list_of_types_is_refused_applied() {
    Python::attach(|py| {
        let row = |applied: &str| {
            format!(
                r#"(lambda ns: (exec("import dataclasses, typing\nTs = typing.TypeVarTuple('Ts')\n@dataclasses.dataclass\nclass Row(typing.Generic[typing.Unpack[Ts]]):\n    a: int\n", ns), ns['Row']{applied})[1])({{}})"#
            )
        };
        assert_eq!(built(py, &row("")).expect("the bare class builds"), "Row");
        let refused = built(py, &row("[int, str]")).expect_err("the applied class is refused");
        assert!(
            refused.to_string().contains("stands for a list of types"),
            "{refused}"
        );
    });
}

/// A parameter missing an argument takes its default, which may name an
/// earlier parameter, and an alias whose every parameter has one reads bare.
#[test]
fn a_default_stands_in_for_a_missing_argument() {
    Python::attach(|py| {
        // `typing_extensions` gives a type variable a default on 3.12, where
        // the `type` statement has no syntax for one.
        if !Since(12).met(py) || py.import("typing_extensions").is_err() {
            return;
        }
        let read = alias_reader(
            py,
            "import typing, typing_extensions\n\
             T = typing_extensions.TypeVar('T', default=int)\n\
             U = typing_extensions.TypeVar('U', default=T)\n\
             Same = typing.TypeAliasType('Same', dict[T, U], type_params=(T, U))\n",
        );
        let schema = |expression: &str| read(expression).expect(expression).0;
        assert_eq!(schema("Same"), schema("dict[int, int]"));
        assert_eq!(schema("Same[str]"), schema("dict[str, str]"));
        assert_eq!(schema("Same[str, bytes]"), schema("dict[str, bytes]"));
    });
}

/// What a base's values can be asked, per constraint and per base.
///
/// The four `carries_*` predicates decide whether a marker narrows a base or
/// empties it, and the difference is a refusal at construction rather than a
/// schema that admits nothing. Asked directly: each is a table over the node
/// set, and a row through an annotation would exercise one cell of it.
#[test]
fn each_base_answers_the_constraints_its_values_can() {
    Python::attach(|py| {
        let seq = Schema::list(SeqShape::homogeneous(Schema::Int));
        let map = Schema::keyed_map(Vec::new(), vec![MapClause::top()]);
        // length: the shaped kinds have one, the scalars do not, and a class
        // does not say.
        for (base, answer) in [
            (Schema::Str, Carries::Yes),
            (Schema::Bytes, Carries::Yes),
            (seq.clone(), Carries::Yes),
            (Schema::set(Schema::Int), Carries::Yes),
            (Schema::frozen_set(Schema::Int), Carries::Yes),
            (map.clone(), Carries::Yes),
            (Schema::Int, Carries::No),
            (Schema::Bool, Carries::No),
            (Schema::Float, Carries::No),
            (Schema::NoneType, Carries::No),
            (Schema::ANY, Carries::Maybe),
        ] {
            assert!(carries_length(&base) == answer, "length of {base:?}");
        }
        // text for a pattern: `str` alone, and `bytes` explicitly not --
        // a pattern here is matched against text.
        for (base, answer) in [
            (Schema::Str, Carries::Yes),
            (Schema::Bytes, Carries::No),
            (Schema::Int, Carries::No),
            (seq.clone(), Carries::No),
            (map.clone(), Carries::No),
            (Schema::ANY, Carries::Maybe),
        ] {
            assert!(carries_pattern(&base) == answer, "pattern on {base:?}");
        }
        // a divisor: the numbers, `bool` among them since it subclasses int.
        for (base, answer) in [
            (Schema::Int, Carries::Yes),
            (Schema::Bool, Carries::Yes),
            (Schema::Float, Carries::Yes),
            (Schema::Str, Carries::No),
            (Schema::Bytes, Carries::No),
            (seq.clone(), Carries::No),
            (map.clone(), Carries::No),
            (Schema::ANY, Carries::Maybe),
        ] {
            assert!(
                carries_division(&base, StepGroup::Number) == answer,
                "divisor on {base:?}"
            );
        }
        // A `Decimal` step divides the integers and not the floats: Python
        // refuses `1.5 % Decimal("0.5")`.
        for (base, answer) in [
            (Schema::Int, Carries::Yes),
            (Schema::Bool, Carries::Yes),
            (Schema::Float, Carries::No),
            (Schema::ANY, Carries::Maybe),
        ] {
            assert!(
                carries_division(&base, StepGroup::Decimal) == answer,
                "a decimal step on {base:?}"
            );
        }
        // order: the operand's group has to be the base's, because Python
        // raises across the groups rather than ordering them. This is the one
        // check that reads *two* values, so the table is a product: every
        // orderable kind against an operand of its own group and against one of
        // another, and the two kinds that order against nothing.
        let five = 5i64.into_pyobject(py).expect("an int");
        let word = PyString::new(py, "a");
        let raw = PyBytes::new(py, b"a");
        let listed = PyList::new(py, [1i64]).expect("a list");
        let fixed = PyTuple::new(py, [1i64]).expect("a tuple");
        let members = PySet::new(py, [1i64]).expect("a set");
        let frozen = PyFrozenSet::new(py, [1i64]).expect("a frozen set");
        let tuple_seq = Schema::tuple(SeqShape::homogeneous(Schema::Int));
        let set = Schema::set(Schema::Int);
        let frozen_set = Schema::frozen_set(Schema::Int);
        for (base, operand, answer) in [
            // The numbers order with any number, `bool` among them.
            (Schema::Int, five.as_any(), Carries::Yes),
            (Schema::Float, five.as_any(), Carries::Yes),
            (Schema::Bool, five.as_any(), Carries::Yes),
            (Schema::Str, five.as_any(), Carries::No),
            (Schema::Bytes, five.as_any(), Carries::No),
            // Text with text, bytes with bytes, and neither with the other.
            (Schema::Str, word.as_any(), Carries::Yes),
            (Schema::Int, word.as_any(), Carries::No),
            (Schema::Bytes, raw.as_any(), Carries::Yes),
            (Schema::Str, raw.as_any(), Carries::No),
            (Schema::Bytes, word.as_any(), Carries::No),
            // A sequence orders against a sequence of its own container: a list
            // and a tuple are two kinds to Python's comparison as to this one.
            (seq.clone(), listed.as_any(), Carries::Yes),
            (seq.clone(), fixed.as_any(), Carries::No),
            (seq.clone(), five.as_any(), Carries::No),
            (tuple_seq.clone(), fixed.as_any(), Carries::Yes),
            (tuple_seq.clone(), listed.as_any(), Carries::No),
            // The two set kinds share one order, which is inclusion, so either
            // spelling of the operand answers for either base.
            (set.clone(), members.as_any(), Carries::Yes),
            (set.clone(), frozen.as_any(), Carries::Yes),
            (frozen_set.clone(), members.as_any(), Carries::Yes),
            (set.clone(), five.as_any(), Carries::No),
            // And the two that order against nothing at all: a dict has no
            // comparison, and `None` compares with no value including itself.
            (map.clone(), five.as_any(), Carries::No),
            (map.clone(), word.as_any(), Carries::No),
            (Schema::NoneType, five.as_any(), Carries::No),
            // A class says nothing: it may define the comparison itself.
            (Schema::ANY, five.as_any(), Carries::Maybe),
        ] {
            assert!(
                carries_order(&base, operand).expect("the group reads") == answer,
                "order of {base:?} against {operand}"
            );
        }
    });
}

/// A compound base answers for its parts, and the fold is a union's.
///
/// A member that can answer makes the constraint a narrowing of the union
/// rather than an emptying of it, which is why the fold is `or` and not
/// `and`. An intersection and a complement narrow a set this check does not
/// compute, so they stand aside; a refinement answers with its own base.
#[test]
fn a_compound_base_answers_for_its_parts() {
    let refined = Schema::Refine {
        base: Arc::new(Schema::Str),
        constraints: vec![Constraint::MinLen(1)].into(),
    };
    for (base, answer) in [
        (Schema::union([Schema::Str, Schema::Int]), Carries::Yes),
        (Schema::union([Schema::Int, Schema::Float]), Carries::No),
        (refined.clone(), Carries::Yes),
        (Schema::meet([Schema::Str, Schema::Int]), Carries::Maybe),
        (Schema::Str.complement(), Carries::Maybe),
    ] {
        assert!(carries_length(&base) == answer, "length of {base:?}");
    }
    // A plain base is not compound, and the fold says so by declining --
    // which is what sends the caller to the table above.
    assert!(carries_through(&Schema::Str, &carries_length).is_none());
}

/// A compiled pattern's flags are part of the pattern, and each is written
/// into it or refused by name.
///
/// Dropping one silently widens the set the marker was written for, so the
/// two directions are asserted together: the flags this engine spells arrive
/// inline, and the three it does not are refusals rather than approximations.
#[test]
fn a_patterns_flags_are_written_into_it_or_refused() {
    Python::attach(|py| {
        let re = py.import("re").expect("re imports");
        let compiled = |flags: &str| {
            let namespace = PyDict::new(py);
            namespace.set_item("re", &re).expect("a namespace holds it");
            py.eval(
                &CString::new(format!("re.compile('a', {flags})")).expect("no nul"),
                Some(&namespace),
                None,
            )
            .expect("the pattern compiles")
        };
        for (flags, inline) in [
            ("re.I", "(?i)"),
            ("re.M", "(?m)"),
            ("re.S", "(?s)"),
            ("re.X", "(?x)"),
            // Two flags are one group, in the order the engine spells them.
            ("re.I | re.M", "(?im)"),
        ] {
            let marker = compiled(flags);
            let probes = Probes::of(&marker).expect("the marker reads");
            let pattern = with_inline_flags(&marker, &probes, "a".to_owned())
                .unwrap_or_else(|error| panic!("{flags} refused: {error}"));
            assert!(
                pattern.contains(inline),
                "{flags} gave {pattern}, which does not carry {inline}"
            );
        }
        // The three refused flags are asked of a marker carrying the bit
        // rather than of a compiled pattern: `re` will not compile `re.L`
        // against a `str` at all, and the frontend reads `.flags` off
        // whatever carries it.
        let namespace = PyDict::new(py);
        namespace
            .set_item("types", py.import("types").expect("types imports"))
            .expect("a namespace holds it");
        let marked = |bit: u32| {
            py.eval(
                &CString::new(format!("types.SimpleNamespace(flags={bit})")).expect("no nul"),
                Some(&namespace),
                None,
            )
            .expect("the marker builds")
        };
        for (bit, name) in [(256u32, "re.ASCII"), (4, "re.LOCALE"), (128, "re.DEBUG")] {
            let carrier = marked(bit);
            let probes = Probes::of(&carrier).expect("the marker reads");
            let refusal = match with_inline_flags(&carrier, &probes, "a".to_owned()) {
                Err(refusal) => refusal.to_string(),
                Ok(pattern) => panic!("{name} was written into {pattern}"),
            };
            assert!(
                refusal.contains(name),
                "{name} refused without naming itself: {refusal}"
            );
        }
        // A marker with no flags at all is the pattern it carries.
        let bare = PyString::new(py, "a");
        assert_eq!(
            with_inline_flags(
                &bare,
                &Probes::of(&bare).expect("a str reads"),
                "a".to_owned()
            )
            .expect("no flags to read"),
            "a"
        );
    });
}

/// A constant pools by value where the type is exact, and by identity
/// everywhere else.
///
/// The two float cases are the ones a reader has to be told: a `nan` is
/// equal to nothing, so pooling two by value would make one constant of two
/// values that share no membership; and `-0.0` and `0.0` are equal, so their
/// keys must agree or one literal would build two nodes.
#[test]
fn a_constant_pools_by_value_only_where_equality_is_pythons() {
    Python::attach(|py| {
        let mut pool = Pool::default();
        let eval = |source: &str| {
            py.eval(&CString::new(source).expect("no nul"), None, None)
                .expect("the expression evaluates")
        };
        // Equal values, two objects: one slot.
        let first = pool
            .intern_const(&eval("1000000"))
            .expect("the constant is read");
        let again = pool
            .intern_const(&eval("10 ** 6"))
            .expect("the constant is read");
        assert_eq!(first, again, "two spellings of one int");
        // As are two of an `int` past the key's 64 bits.
        let wide = pool
            .intern_const(&eval("2 ** 63"))
            .expect("the constant is read");
        let wide_again = pool
            .intern_const(&eval("9223372036854775808"))
            .expect("the constant is read");
        assert_eq!(wide, wide_again, "two spellings of a wide int");
        assert_ne!(
            wide,
            pool.intern_const(&eval("2 ** 63 + 1"))
                .expect("the constant is read"),
            "and not of another"
        );
        // The signed zeros are one constant, because they are one value.
        let zero = pool
            .intern_const(&eval("0.0"))
            .expect("the constant is read");
        let minus = pool
            .intern_const(&eval("-0.0"))
            .expect("the constant is read");
        assert_eq!(zero, minus, "0.0 == -0.0");
        // Two nans are two slots: nothing is equal to a nan, so nothing is
        // pooled with one.
        let nan = pool
            .intern_const(&eval("float('nan')"))
            .expect("the constant is read");
        let other = pool
            .intern_const(&eval("float('nan')"))
            .expect("the constant is read");
        assert_ne!(nan, other, "a nan is not equal to a nan");
        // A `bool` is not the `int` it equals, because a literal is typed.
        let one = pool.intern_const(&eval("1")).expect("the constant is read");
        let true_ = pool
            .intern_const(&eval("True"))
            .expect("the constant is read");
        assert_ne!(one, true_, "Literal[1] is not Literal[True]");
    });
}

/// An exact `Fraction` or `Decimal` pools by its `repr`: its type, its value, and a
/// `Decimal`'s exponent, which `%` reads and `==` does not. Two equal ones built apart
/// are one slot; `Decimal("1.0")` and `Decimal("1.00")` are two; and a `nan`, a
/// signaling one whose `==` raises, and a subclass, whose `==` is its own, keep their
/// addresses.
#[test]
fn an_exact_rational_pools_by_its_repr() {
    Python::attach(|py| {
        let module = PyModule::from_code(
            py,
            c"from decimal import Decimal\n\
              from fractions import Fraction\n\
              class Dec(Decimal):\n\
              \x20   pass\n",
            c"rationals.py",
            c"rationals",
        )
        .expect("the module compiles");
        let names = module.dict();
        let eval = |source: &str| {
            py.eval(&CString::new(source).expect("no nul"), Some(&names), None)
                .expect("the expression evaluates")
        };
        let mut pool = Pool::default();
        let mut slot = |source: &str| {
            pool.intern_const(&eval(source))
                .expect("the constant is read")
        };
        assert_eq!(
            slot("Decimal('1.5')"),
            slot("Decimal('1.5')"),
            "one Decimal built twice"
        );
        assert_eq!(
            slot("Fraction(5, 2)"),
            slot("Fraction(10, 4)"),
            "one Fraction spelled twice"
        );
        assert_ne!(
            slot("Decimal('1.0')"),
            slot("Decimal('1.00')"),
            "two exponents"
        );
        assert_ne!(
            slot("Decimal('NaN')"),
            slot("Decimal('NaN')"),
            "a nan equals nothing"
        );
        assert_ne!(
            slot("Decimal('sNaN')"),
            slot("Decimal('sNaN')"),
            "a signaling nan's == raises"
        );
        assert_ne!(
            slot("Dec('2')"),
            slot("Dec('2')"),
            "a subclass keeps its address"
        );
        assert_ne!(slot("Fraction(5, 2)"), slot("Decimal('2.5')"), "two types");
    });
}

/// An exact builtin scalar is read as its constant before the dispatch, and
/// only an exact one: a subclass -- an `IntEnum` member, a `str` subclass -- a
/// container and `None` are left to the arms that read them, and a validator
/// is composed rather than read as a constant.
#[test]
fn an_exact_builtin_scalar_is_its_own_constant() {
    Python::attach(|py| {
        let module = PyModule::from_code(
            py,
            c"import enum\n\
              class Color(enum.IntEnum):\n\
              \x20   RED = 1\n\
              class Text(str):\n\
              \x20   pass\n\
              SCALARS = [7, 2 ** 70, 'x', True, 1.5, float('nan'), b'y']\n\
              OTHERS = [None, Color.RED, Text('x'), [1], (1,), {'a': 1}, int]\n",
            c"scalars.py",
            c"scalars",
        )
        .expect("the module compiles");
        let listed = |name: &str| {
            module
                .getattr(name)
                .and_then(|list| list.try_iter()?.collect::<PyResult<Vec<_>>>())
                .expect("a list")
        };
        let mut pool = Pool::default();
        for scalar in listed("SCALARS") {
            let read = builtin_constant(&scalar, &mut pool).expect("the constant is read");
            assert!(
                matches!(read, Some(Schema::Literal(_))),
                "{scalar} is its own constant, not {read:?}"
            );
        }
        for other in listed("OTHERS") {
            assert!(
                builtin_constant(&other, &mut pool)
                    .expect("the constant is read")
                    .is_none(),
                "{other} takes the walk"
            );
        }
    });
}

/// A pool asked to make room for constants has it before the first arrives.
#[test]
fn a_pool_makes_room_for_what_it_is_told_is_coming() {
    Python::attach(|py| {
        let mut pool = Pool::default();
        pool.reserve(py, COMPARED).expect("no key is read");
        assert!(pool.items.capacity() >= COMPARED);
        assert_eq!((pool.index.capacity(), pool.keyed), (0, false));

        let held = PyString::new(py, "held").into_any();
        pool.intern(&held).expect("the constant is read");
        pool.reserve(py, 100).expect("the keys are read");
        assert!(pool.items.capacity() >= 100);
        assert!(pool.index.capacity() >= 100);
        assert!(pool.keyed, "more than a few are looked up by key");
        assert_eq!(pool.intern(&held).expect("the constant is read"), 0);
    });
}

/// Rows of `(group, constant)`: two are one constant where they are of one group, and a
/// row of no group is a constant no other object is.
const CONSTANTS_IN_GROUPS: &CStr = cr#"
import datetime as dt, decimal, fractions, ipaddress, pathlib, sys, types, uuid

class Zone(dt.tzinfo):
    def refuses(self, *_): raise KeyboardInterrupt
    utcoffset = __eq__ = __hash__ = __repr__ = refuses

class Same:
    def __eq__(self, other): return True
    def __hash__(self): return 0
    def answers(self, value): return True

class Not:
    def __init__(self, func): self.func = func
    def __call__(self, value): return not self.func(value)

class Lookalike(Not): pass
Lookalike.__name__ = "Not"

vocabulary = types.ModuleType("annotated_types")
vocabulary.Not = Not
OWN, OTHER, HELD, ALIKE, WORDS = Zone(), Zone(), Same(), Same(), {"a"}
D, F = decimal.Decimal, fractions.Fraction

def rows():
    noon = dt.datetime(2024, 1, 1, 12)
    UTC, EAST = dt.timezone.utc, dt.timezone(dt.timedelta(hours=1))
    wide = int("1" + "0" * 30)
    half = dt.time(1, 30)
    alone = [[1], {1}, {"a": 1}, bytearray(b"a"), Same(), ([1],), frozenset([Same()]),
             float("nan"), D("nan"), D("snan"), complex("nan"), (D("nan"),),
             lambda value: True, Not(Same()), Lookalike(repr), (WORDS.__contains__,)]
    values = [None, True, False, 0, 1, 2**62, 2**63, wide, -wide, "a", "1", "", b"a", b"",
              "a" + chr(0xD800), "'a'", 0.0, 1.0, 1.5, (0.0,), (-0.0,), (1,), (1.0,), (True,),
              ((1,),), (), frozenset(), frozenset([1, "a"]), frozenset([1.0, "a"]),
              frozenset([0, 8]), complex(0.0, 0.0), complex(0.0, -0.0), range(0), range(3, 3), range(0, 3, 2),
              D(2), D("2.0"), D(0), D("-0"), D("inf"), F(1, 2), F(2),
              dt.date(2024, 1, 1), noon, noon.replace(hour=13), noon.replace(fold=1), noon.replace(tzinfo=UTC),
              noon.replace(tzinfo=EAST), noon.replace(hour=13, tzinfo=EAST),
              noon.replace(tzinfo=OWN), noon.replace(tzinfo=OWN, fold=1), noon.replace(tzinfo=OTHER),
              half, half.replace(fold=1), half.replace(tzinfo=UTC), half.replace(tzinfo=OWN),
              dt.timedelta(hours=1), uuid.UUID(int=1), uuid.UUID(int=2),
              ipaddress.IPv4Address(1), ipaddress.IPv6Address(1),
              ipaddress.IPv6Address("fe80::1%1"), ipaddress.IPv6Address("fe80::1%2"),
              ipaddress.IPv4Network("10.0.0.0/8"), ipaddress.IPv6Interface("fe80::1/64"),
              pathlib.PurePosixPath("a"), pathlib.PureWindowsPath("a"), pathlib.PureWindowsPath("A"),
              int, str, Same, len, HELD, HELD.answers, ALIKE.answers, WORDS.__contains__, WORDS.isdisjoint,
              (5).__lt__ if sys.implementation.name == "cpython" else 5,
              Not(repr), Not(len), Not(HELD.answers), Not(Not(repr)), (HELD.answers,)]
    return ([(at, value) for at, value in enumerate(values)]
            + [(values.index(0.0, 15), -0.0), (values.index(frozenset([0, 8])), frozenset([8, 0]))]
            + [(None, value) for value in alone])
"#;

/// The slot, the comparison and the digest name the same constants.
///
/// Every row of [`CONSTANTS_IN_GROUPS`] is built twice: a value of another type, of
/// another text or in another zone is of its own group.
// THEORY: equal-validators-denote-one-set
#[test]
fn a_slot_a_comparison_and_a_digest_name_the_same_constants() {
    Python::attach(|py| {
        let module = PyModule::from_code(
            py,
            CONSTANTS_IN_GROUPS,
            c"constants_in_groups.py",
            c"constants_in_groups",
        )
        .expect("the module compiles");
        let modules = py
            .import("sys")
            .and_then(|sys| sys.getattr("modules"))
            .expect("the modules");
        let kept = modules.get_item("annotated_types").ok();
        let held = module.getattr("vocabulary").expect("the vocabulary");
        modules
            .set_item("annotated_types", held)
            .expect("the vocabulary is bound");
        let rows = || -> Vec<(Option<usize>, Bound<'_, PyAny>)> {
            let rows = module.getattr("rows").and_then(|rows| rows.call0());
            rows.and_then(|rows| rows.extract()).expect("the rows")
        };
        let digest = |constant: &Bound<'_, PyAny>| {
            let mut hasher = std::collections::hash_map::DefaultHasher::new();
            hash_constant(constant, &mut hasher).expect("the constant is read");
            hasher.finish()
        };
        let (ones, others) = (rows(), rows());
        for (group, one) in &ones {
            for (other_group, other) in &others {
                let one_constant = group.is_some() && group == other_group;
                let same = same_constant(one, other).expect("the constants are read");
                assert_eq!(same, one_constant, "{group:?} and {other_group:?}");
                let mut pool = Pool::default();
                let slots = [one, other].map(|each| pool.intern(each).expect("it is read"));
                assert_eq!(
                    slots[0] == slots[1],
                    one_constant,
                    "{group:?}, {other_group:?}"
                );
                // Two constants share a digest only where Python calls them equal.
                let alike = digest(one) == digest(other);
                assert!(alike || !one_constant, "{group:?} and {other_group:?}");
                if alike && !one_constant {
                    let equal = one.eq(other).unwrap_or(false);
                    assert!(equal, "{group:?} and {other_group:?} share a digest");
                }
            }
            assert!(same_constant(one, one).expect("the constant is read"));
            assert_eq!(digest(one), digest(one), "{group:?}");
        }
        match kept {
            Some(kept) => modules.set_item("annotated_types", kept),
            None => modules.del_item("annotated_types"),
        }
        .expect("the vocabulary is let go");
    });
}

/// Two values their `==` tells apart are compared and digested without a text of
/// either, and a `-0.0` is pooled as the `0.0` it is one constant with.
#[test]
fn a_comparison_writes_no_text_where_equality_reads_the_value() {
    Python::attach(|py| {
        let module = PyModule::from_code(
            py,
            c"
from fractions import Fraction
from ipaddress import IPv4Interface

def refuses(self): raise KeyboardInterrupt

# A class written in Python, which takes another `__repr__`, and one no other
# test prints, since each runs on a thread of this process.
def refuse(): IPv4Interface.__repr__ = refuses
def restore(): del IPv4Interface.__repr__
def one(): return IPv4Interface('10.0.0.1/8')
def half(): return Fraction(1, 2)

class Raises:
    def __init__(self, signal): self.signal = signal
    def __pow__(self, other, modulus=None): raise self.signal
",
            c"no_text_is_written.py",
            c"no_text_is_written",
        )
        .expect("the module compiles");
        let call = |name: &str| {
            let made = module.getattr(name).and_then(|made| made.call0());
            made.expect("the function answers")
        };
        call("refuse");
        let (left, right) = (call("one"), call("one"));
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        let (same, digested) = (
            same_constant(&left, &right),
            hash_constant(&left, &mut hasher),
        );
        call("restore");
        assert!(same.expect("no text is written"));
        digested.expect("no text is written");

        // A signal the hash of a value raises is the digest's.
        for (signal, propagates) in [("KeyboardInterrupt", true), ("ValueError", false)] {
            let half = call("half");
            let signal = py.import("builtins").and_then(|all| all.getattr(signal));
            half.setattr(
                "_denominator",
                module
                    .getattr("Raises")
                    .unwrap()
                    .call1((signal.unwrap(),))
                    .unwrap(),
            )
            .expect("a Fraction written in Python holds its parts");
            let digested = hash_constant(&half, &mut hasher);
            assert_eq!(digested.is_err(), propagates, "{digested:?}");
        }

        let mut pool = Pool::default();
        let zero = PyFloat::new(py, -0.0).into_any();
        pool.intern(&zero).expect("the constant is read");
        let held = pool.items()[0].bind(py).repr().expect("a float prints");
        assert_eq!(held.to_string(), "0.0");
    });
}

/// A tuple nested past the bound is keyed by its address, and read no deeper: two of
/// them are two constants, where two at the bound are one.
#[test]
fn a_tuple_nested_past_the_bound_is_keyed_by_address() {
    Python::attach(|py| {
        let nested = |deep: usize| {
            let empty = PyTuple::empty(py).into_any();
            (1..deep).fold(empty, |held, _| {
                PyTuple::new(py, [held]).expect("a tuple").into_any()
            })
        };
        let one =
            |deep| same_constant(&nested(deep), &nested(deep)).expect("the constants are read");
        let bound = MAX_CONSTANT_DEPTH;
        assert_eq!(
            (one(bound), one(bound + 2), one(20_000)),
            (true, false, false)
        );
    });
}

/// A seeded pool carries the constants it was given, and yields them back.
#[test]
fn a_seeded_pool_holds_what_it_was_seeded_with() {
    Python::attach(|py| {
        let held = vec![PyString::new(py, "x").into_any().unbind()];
        let mut pool = Pool::seeded(held);
        assert_eq!(pool.items().len(), 1, "the seed is in the pool");
        // A constant equal to the seed joins its slot rather than taking a
        // new one, which is what seeding is for when two validators merge.
        assert_eq!(
            pool.intern_const(&PyString::new(py, "x").into_any())
                .expect("the constant is read"),
            ConstIx::new(0),
            "an equal constant joins the seeded slot"
        );
        assert_eq!(pool.into_items().len(), 1);
    });
}

/// A pool seeded by a validator's shared keys pools every constant into the
/// slot a pool seeded by rebuilding them does: one key the seed holds in two
/// slots, the later winning it; constants equal to a seeded one; constants new
/// to both; and every kind a key reads -- `str`, `bytes`, `int`, `bool`,
/// `float` with its signed zero, and a class by its address. A validator whose
/// keys a relation has read is pooled through them into the same slots as one
/// read fresh.
#[test]
fn a_pool_seeded_by_shared_keys_pools_as_one_seeded_by_rebuilding() {
    Python::attach(|py| {
        let eval = |source: &str| {
            py.eval(&CString::new(source).expect("no nul"), None, None)
                .expect("the expression evaluates")
                .unbind()
        };
        let seed: Vec<Py<PyAny>> = ["'x'", "b'y'", "1", "True", "0.0", "int", "'x'"]
            .iter()
            .map(|source| eval(source))
            .collect();
        let asked: Vec<Py<PyAny>> = [
            "'x'", "b'y'", "1", "True", "-0.0", "int", "'z'", "2", "False", "b'y'", "'z'",
        ]
        .iter()
        .map(|source| eval(source))
        .collect();
        let copy = |items: &[Py<PyAny>]| items.iter().map(|o| o.clone_ref(py)).collect::<Vec<_>>();
        let slots = |mut pool: Pool| {
            let found: Vec<usize> = asked
                .iter()
                .map(|obj| pool.intern(obj.bind(py)).expect("the constant is read"))
                .collect();
            (found, pool.items().len())
        };
        let rebuilt = slots(Pool::seeded(copy(&seed)));
        let shared = slots(Pool::seeded_by(
            copy(&seed),
            Arc::new(PoolKeys::of(py, &seed).expect("the constants are read")),
        ));
        assert_eq!(
            shared, rebuilt,
            "the shared keys pool as the rebuilt ones do"
        );
        assert_eq!(
            rebuilt.0.first(),
            Some(&6),
            "the later of two slots wins the key"
        );

        let schema = Schema::union((0..seed.len()).map(|at| Schema::Literal(ConstIx::new(at))));
        let validator =
            Bound::new(py, Validator::new(schema, copy(&seed), Vec::new())).expect("a validator");
        let pooled = || {
            let mut pool = Pool::seeded(copy(&asked));
            let schema = build_schema(validator.as_any(), &mut pool, &mut Vec::new())
                .expect("a validator builds");
            let items: Vec<usize> = pool.items().iter().map(|o| o.as_ptr() as usize).collect();
            (schema, items)
        };
        let fresh = pooled();
        assert!(validator.get().keys.get(py).is_none(), "nothing read yet");
        validator.get().pool_keys(py).expect("the keys are read");
        assert!(
            validator.get().keys.get(py).is_some(),
            "read once, and kept"
        );
        assert_eq!(pooled(), fresh, "the kept keys pool as the fresh ones do");
    });
}

/// A pool whose keys are not read pools each constant into the slot a pool that holds
/// them does, whatever the number it starts from: a few are compared one by one and
/// more by their keys, and an answer that told the two apart would make a schema by
/// the size of its pool. The constants are of every kind a key reads, equal ones as
/// objects apart, and each rotation of them brings another first.
#[test]
fn a_pool_that_reads_no_key_pools_as_one_that_holds_them() {
    Python::attach(|py| {
        let read = PyModule::from_code(
            py,
            c"import decimal, datetime\n\
              def check(value): return True\n\
              WORDS = {'a'}\n\
              def constants():\n\
              \x20   return ['x' * 40, b'y' * 40, 1, True, 1.0, -0.0, 0.0, 0, float('nan'), 2**70,\n\
              \x20           None, int, check, WORDS.__contains__, WORDS.isdisjoint, (1, 'x' * 40),\n\
              \x20           frozenset({1, 2}), decimal.Decimal('1.0'), decimal.Decimal('1.00'),\n\
              \x20           datetime.date(2020, 1, 1), '\\ud800', [1]]\n",
            c"few_constants.py",
            c"few_constants",
        )
        .expect("the module runs");
        let constants = || -> Vec<Py<PyAny>> {
            read.getattr("constants")
                .and_then(|made| made.call0())
                .and_then(|made| made.extract())
                .expect("the constants are made")
        };
        let copy = |items: &[Py<PyAny>]| items.iter().map(|o| o.clone_ref(py)).collect::<Vec<_>>();
        let slots = |mut pool: Pool, asked: &[Py<PyAny>]| {
            let found: Vec<usize> = asked
                .iter()
                .map(|obj| pool.intern(obj.bind(py)).expect("the constant is read"))
                .collect();
            assert!(pool.keyed, "past a few, the keys are read once and kept");
            let shown: Vec<String> = pool
                .items()
                .iter()
                .map(|o| o.bind(py).repr().expect("it is shown").to_string())
                .collect();
            (found, shown)
        };
        let (seed, asked) = (constants(), constants());
        for turn in 0..seed.len() {
            let (mut seed, mut asked) = (copy(&seed), copy(&asked));
            seed.rotate_left(turn);
            asked.rotate_left(turn / 2);
            asked.extend(copy(&asked));
            for held in 0..=10 {
                let seed = seed.get(..held).expect("more constants than ten");
                let keys = PoolKeys::of(py, seed).expect("the constants are read");
                assert_eq!(
                    slots(Pool::seeded(copy(seed)), &asked),
                    slots(Pool::seeded_by(copy(seed), Arc::new(keys)), &asked),
                    "{held} constants from the {turn}th"
                );
            }
        }
    });
}

/// A marker is asked for no bound where its type carries a callable alone, as
/// `annotated_types.Predicate` does, and for each one its type or its own dictionary
/// may carry otherwise.
#[test]
fn a_marker_of_a_callable_alone_is_asked_for_no_bound() {
    Python::attach(|py| {
        let read = PyModule::from_code(
            py,
            c"class Base:\n\
              \x20   __slots__ = ()\n\
              class Predicate(Base):\n\
              \x20   __slots__ = ('func',)\n\
              \x20   def __init__(self, func): self.func = func\n\
              class Ge(Base):\n\
              \x20   __slots__ = ('ge',)\n\
              \x20   def __init__(self, ge): self.ge = ge\n\
              class Not:\n\
              \x20   def __init__(self, func): self.func = func\n\
              \x20   def __call__(self, value): return not self.func(value)\n\
              for named in (Base, Predicate, Ge, Not):\n\
              \x20   named.__module__ = 'annotated_types'\n\
              CALLS = [Predicate(bool), Predicate(len)]\n\
              BOUNDS = [Ge(0), Not(bool), bool]\n",
            c"markers_alone.py",
            c"markers_alone",
        )
        .expect("the module runs");
        for (name, alone) in [("CALLS", true), ("BOUNDS", false)] {
            let markers = read.getattr(name).expect("the markers are made");
            for marker in markers.try_iter().expect("a list") {
                let marker = marker.expect("a marker");
                let probes = Probes::of(&marker).expect("the marker reads");
                assert_eq!(probes.calls_alone(), alone, "{marker}");
            }
        }
    });
}

/// A class applied to more arguments than it declares parameters is refused:
/// `tuple`'s own subscription makes `Point[str]` for a named tuple declaring
/// none, which no field of it has a place for.
#[test]
fn a_class_applied_past_its_parameters_is_refused() {
    Python::attach(|py| {
        let module = PyModule::from_code(
            py,
            c"import typing\n\
              class Point(typing.NamedTuple):\n\
              \x20   x: int\n\
              APPLIED = Point[str]\n",
            c"applied_past.py",
            c"applied_past",
        )
        .expect("the module runs");
        let applied = module.getattr("APPLIED").expect("the alias");
        let mut pool = Pool::default();
        let refused = build_schema(&applied, &mut pool, &mut Vec::new())
            .expect_err("an argument no parameter takes");
        assert!(
            refused
                .to_string()
                .contains("takes no type argument, and is applied to 1"),
            "{refused}"
        );
        let bare = module.getattr("Point").expect("the class");
        assert!(build_schema(&bare, &mut Pool::default(), &mut Vec::new()).is_ok());
    });
}

/// A key schema narrowed past a language of `str` keys is refused, at any depth a
/// connective can hide the narrowing, and one a language reads builds.
#[test]
fn a_key_narrowed_past_words_is_found_under_every_connective() {
    let refined = |base: Schema, constraint: Constraint| Schema::Refine {
        base: Arc::new(base),
        constraints: vec![constraint].into(),
    };
    for narrowing in [
        refined(Schema::Int, Constraint::Ge(OperandIx::new(0))),
        refined(Schema::Str, Constraint::Ge(OperandIx::new(0))),
        refined(Schema::Str, Constraint::Predicate(PredIx::new(0))),
        refined(Schema::Bytes, Constraint::MinLen(1)),
        refined(
            refined(Schema::Int, Constraint::Ge(OperandIx::new(0))),
            Constraint::MinLen(1),
        ),
    ] {
        for schema in [
            narrowing.clone(),
            Schema::union([Schema::Int, narrowing.clone()]),
            // Met with a member holding the kind it narrows, which no member
            // reads away.
            Schema::meet([
                Schema::union([Schema::Str, Schema::Int, Schema::Bytes]),
                narrowing.clone(),
            ]),
            narrowing.clone().complement(),
            Schema::union([Schema::Int, narrowing.clone().complement()]),
        ] {
            assert!(
                narrows_past_words(&schema, &[], &mut Vec::new()),
                "{schema:?} narrows past words"
            );
        }
        // A reference reads as its definition, a reference met again on the way
        // adding nothing, so a recursion whose arm narrows is found through it.
        let defs = [
            Schema::union([
                narrowing.clone(),
                Schema::Seq {
                    container: SeqKind::Tuple,
                    shape: SeqShape::homogeneous(Schema::Ref(DefIx::new(0))),
                },
            ]),
            Schema::union([Schema::Str, Schema::Ref(DefIx::new(0))]),
        ];
        for schema in [
            Schema::Ref(DefIx::new(0)),
            Schema::Ref(DefIx::new(1)),
            Schema::union([Schema::Int, Schema::Ref(DefIx::new(1))]),
        ] {
            assert!(
                narrows_past_words(&schema, &defs, &mut Vec::new()),
                "{schema:?} narrows past words through {defs:?}"
            );
        }
    }
    // A cycle of references with no narrowing on it ends, and narrows nothing.
    let cycle = [Schema::union([Schema::Str, Schema::Ref(DefIx::new(0))])];
    assert!(!narrows_past_words(
        &Schema::Ref(DefIx::new(0)),
        &cycle,
        &mut Vec::new()
    ));
    let pattern = refined(Schema::Str, Constraint::Regex("a".to_owned()));
    // A plain key type and a refinement carrying no constraint narrow nothing, and
    // what a language reads keys as it is, whichever connective holds it.
    for schema in [
        Schema::Str,
        Schema::union([Schema::Str, Schema::Int]),
        Schema::Refine {
            base: Arc::new(Schema::Str),
            constraints: Vec::new().into(),
        },
        Schema::Refine {
            base: Arc::new(Schema::Int),
            constraints: Vec::new().into(),
        },
        refined(Schema::Str, Constraint::MinLen(1)),
        refined(Schema::Str, Constraint::MaxLen(1)),
        pattern.clone(),
        refined(pattern.clone(), Constraint::MinLen(1)),
        Schema::union([Schema::Int, pattern.clone()]),
        Schema::meet([Schema::Str, pattern.clone()]),
        Schema::Ref(DefIx::new(0)),
        pattern.clone().complement(),
        // A length over every value met with `str` is a key of the words it
        // leaves, and so is its complement; a length over `bytes` met with
        // `str` is a key of no word at all.
        Schema::meet([
            Schema::Str,
            refined(Schema::ANYTHING, Constraint::MinLen(2)),
        ]),
        Schema::meet([
            Schema::Str,
            refined(Schema::ANYTHING, Constraint::MaxLen(1)).complement(),
        ]),
        Schema::meet([Schema::Str, refined(Schema::Bytes, Constraint::MinLen(1))]),
    ] {
        assert!(
            !narrows_past_words(&schema, std::slice::from_ref(&pattern), &mut Vec::new()),
            "{schema:?} keys as it is"
        );
    }
}

/// A stand-in for numpy, as much of it as the frontend reads: the embedded interpreter
/// starts on the base prefix, where numpy may not be installed.
const NUMPY_STAND_IN: &str = "import types\n\
    class generic:\n\
    \x20   def __class_getitem__(cls, args):\n\
    \x20       return types.GenericAlias(cls, args)\n\
    class ndarray(generic): pass\n\
    class float64: kind, itemsize = 'f', 8\n\
    class str_: kind, itemsize = 'U', 0\n\
    class floating: pass\n\
    class dtype(generic):\n\
    \x20   def __init__(self, scalar):\n\
    \x20       if scalar not in (float64, str_):\n\
    \x20           raise TypeError(scalar)\n\
    \x20       self.type, self.kind, self.itemsize = scalar, scalar.kind, scalar.itemsize\n\
    class elsewhere(generic): pass\n";

/// Run `read` with the stand-in loaded as `numpy`, and take it out again.
fn with_numpy<T>(py: Python<'_>, read: impl FnOnce(Python<'_>) -> T) -> PyResult<T> {
    let names = PyDict::new(py);
    py.run(&CString::new(NUMPY_STAND_IN)?, Some(&names), None)?;
    let module = py
        .import("types")?
        .getattr("ModuleType")?
        .call1(("numpy",))?;
    module
        .getattr("__dict__")?
        .call_method1("update", (&names,))?;
    let modules = super::loaded_modules(py)?;
    modules.set_item("numpy", &module)?;
    let answer = read(py);
    modules.del_item("numpy")?;
    Ok(answer)
}

/// What `built` answers for an annotation naming the stand-in.
fn built_with_numpy(py: Python<'_>, expression: &str) -> PyResult<String> {
    let annotation = py.eval(
        &CString::new(format!(
            "__import__('sys').modules['numpy'] and ({expression})"
        ))?,
        Some(&numpy_globals(py)?),
        None,
    )?;
    let mut pool = Pool::default();
    let mut defs = Vec::new();
    let schema = build_schema(&annotation, &mut pool, &mut defs)?;
    render(py, &schema, pool.items(), &defs)
}

/// The names an annotation over the stand-in reads.
fn numpy_globals(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
    let globals = namespace(py)?;
    globals.set_item("numpy", super::loaded_modules(py)?.get_item("numpy")?)?;
    Ok(globals)
}

/// One test, since the stand-in sits in `sys.modules` while it runs and the tests of
/// this file share a process.
#[test]
fn numpy_generic_is_read_with_numpy_loaded_and_only_then() {
    numpy_generic_reads_as_the_class_met_with_a_record();
    numpy_generic_refuses_what_names_no_array();
    a_class_named_for_numpys_is_not_numpys();
}

/// numpy's generic is the class met with a record of what its two arguments ask, and
/// an argument that asks nothing adds nothing.
fn numpy_generic_reads_as_the_class_met_with_a_record() {
    Python::attach(|py| {
        with_numpy(py, |py| {
            let read = |expression: &str| built_with_numpy(py, expression).unwrap();
            assert_eq!(
                read("numpy.ndarray[tuple[int, int], numpy.dtype[numpy.float64]]"),
                "intersection(ndarray, object(dtype=object(itemsize=Literal[8], \
                 kind=Literal['f']), shape=tuple[int, int]))"
            );
            // A scalar of no fixed width is its kind alone.
            assert_eq!(
                read("numpy.ndarray[typing.Any, numpy.dtype[numpy.str_]]"),
                "intersection(ndarray, object(dtype=object(kind=Literal['U'])))"
            );
            assert_eq!(
                read("numpy.ndarray[tuple[int], typing.Any]"),
                "intersection(ndarray, object(shape=tuple[int]))"
            );
            assert_eq!(read("numpy.ndarray[typing.Any, typing.Any]"), "ndarray");
            assert_eq!(
                read("numpy.ndarray[typing.Any, numpy.dtype[typing.Any]]"),
                "ndarray"
            );
            // A union of shapes holds tuples and nothing else.
            assert_eq!(
                read("numpy.ndarray[tuple[int] | tuple[int, int], typing.Any]"),
                "intersection(ndarray, object(shape=tuple[int, int] | tuple[int]))"
            );
        })
        .unwrap();
    });
}

/// What names no array is refused by what it fails, rather than built empty or read
/// as the class alone.
fn numpy_generic_refuses_what_names_no_array() {
    Python::attach(|py| {
        with_numpy(py, |py| {
            for (expression, says) in [
                ("numpy.ndarray[int, typing.Any]", "is no shape"),
                ("numpy.ndarray[int | tuple[int], typing.Any]", "is no shape"),
                ("numpy.ndarray[typing.Any, int]", "is no dtype"),
                ("numpy.ndarray[typing.Any, list[int]]", "is no dtype"),
                (
                    "numpy.ndarray[typing.Any, numpy.elsewhere[int]]",
                    "is no dtype",
                ),
                (
                    "numpy.ndarray[typing.Any, numpy.dtype[numpy.floating]]",
                    "no one scalar",
                ),
                ("numpy.ndarray[int]", "needs a shape and a dtype"),
                ("numpy.ndarray[int, int, int]", "needs a shape and a dtype"),
                ("numpy.elsewhere[int]", "unsupported typing form"),
            ] {
                let refused = built_with_numpy(py, expression).expect_err(expression);
                assert!(
                    refused.to_string().contains(says),
                    "{expression}: {refused}"
                );
            }
        })
        .unwrap();
    });
}

/// A class of that name in another module is no such class, and with no numpy loaded
/// nothing is read as one, which imports nothing to find out.
fn a_class_named_for_numpys_is_not_numpys() {
    Python::attach(|py| {
        let names = PyDict::new(py);
        py.run(&CString::new(NUMPY_STAND_IN).unwrap(), Some(&names), None)
            .unwrap();
        let mut pool = Pool::default();
        let mut defs = Vec::new();
        let form = py
            .eval(c"ndarray[tuple[int], float64]", Some(&names), None)
            .unwrap();
        let refused = with_numpy(py, |_| {
            build_schema(&form, &mut pool, &mut defs).expect_err("another module's class")
        })
        .unwrap();
        assert!(refused.to_string().contains("unsupported typing form"));
        let refused = build_schema(&form, &mut pool, &mut defs).expect_err("no numpy");
        assert!(refused.to_string().contains("unsupported typing form"));
    });
}

/// The frontend descends one level past the construction bound and no
/// further, so the schema *at* the bound builds and the one past it is
/// refused by name.
#[test]
fn the_build_descends_one_level_past_the_construction_bound() {
    Python::attach(|py| {
        let nested = |depth: usize| {
            let mut annotation = "int".to_owned();
            for _ in 0..depth {
                annotation = format!("list[{annotation}]");
            }
            annotation
        };
        // The boundary itself, from both sides: a chain reaching the bound
        // builds, and one level more is refused by name. Asserting the pair
        // is what pins the *number* -- either side alone holds only that
        // the guard exists somewhere.
        // Written from the *published* bound rather than from the
        // frontend's own, so the two are held apart: a change to either
        // constant alone moves this boundary and fails here.
        let deepest = crate::validator::MAX_SCHEMA_DEPTH;
        built(py, &nested(deepest)).expect("a chain at the bound builds");
        let refusal = match built(py, &nested(deepest + 1)) {
            Err(refusal) => refusal.to_string(),
            Ok(schema) => panic!("one level past the bound built {schema}"),
        };
        assert!(
            refusal.contains("too deep"),
            "the refusal does not name the depth: {refusal}"
        );
        // And the counter comes back down: a refusal leaves the depth where
        // it found it, so the next build starts from nought rather than
        // from wherever the last one stopped.
        built(py, &nested(deepest)).expect("the guard unwound");
    });
}

/// A build begun from the API is a build of its own: begun while another
/// build stands deep, as one does while it evaluates an annotation that
/// constructs a validator, it counts from nought, and it hands the thread back
/// the counts it found.
#[test]
fn a_build_begun_inside_a_build_counts_from_nought_and_gives_the_counts_back() {
    Python::attach(|py| {
        let namespace = namespace(py).expect("the corpus namespace");
        let mut chain = "int".to_owned();
        for _ in 0..crate::validator::MAX_SCHEMA_DEPTH {
            chain = format!("list[{chain}]");
        }
        let chain = CString::new(chain).expect("an annotation holds no NUL");
        let annotation = py
            .eval(&chain, Some(&namespace), None)
            .expect("the chain evaluates");
        let standing = (100, 7, 11);
        BUILD.with(|build| {
            build.depth.set(standing.0);
            build.descents.set(standing.1);
            build.held.set(standing.2);
        });
        let mut pool = Pool::default();
        let mut defs = Vec::new();
        let inner = build_root(&annotation, &mut pool, &mut defs);
        let after = BUILD.with(|build| (build.depth.get(), build.descents.get(), build.held.get()));
        BUILD.with(|build| {
            build.depth.set(0);
            build.descents.set(0);
            build.held.set(0);
        });
        assert!(
            inner.is_ok(),
            "a chain at the bound, begun inside a build, was refused: {inner:?}"
        );
        assert_eq!(after, standing, "the build kept the thread's counts");
    });
}

/// A class reached again while its own fields are built, with no alias opened
/// in between, is refused where it is reached; reached inside an alias opened
/// since, the alias ties the cycle and the class builds.
///
/// The module imports `typing` first: `dataclasses` reads it off `sys.modules`,
/// where another thread's import of it may stand half made.
#[test]
fn a_class_reached_again_is_refused_unless_an_alias_opened_since_ties_it() {
    Python::attach(|py| {
        let module = PyModule::from_code(
            py,
            c"from __future__ import annotations\n\
              import dataclasses, typing\n\
              @dataclasses.dataclass\n\
              class Node:\n\
              \x20   nxt: Node | None = None\n",
            c"reached_again.py",
            c"reached_again",
        )
        .expect("the module runs");
        let node = module.getattr("Node").expect("the class");
        let mut pool = Pool::default();
        let refused = build_schema(&node, &mut pool, &mut Vec::new())
            .expect_err("a class naming itself with no alias between");
        assert!(refused.is_instance_of::<PyNotImplementedError>(py));
        assert!(refused.to_string().contains("reached again"), "{refused}");
        if !Since(12).met(py) {
            return;
        }
        let tied = "(lambda ns: (exec('import dataclasses\\n\
                    type Rest = Linked | None\\n\
                    @dataclasses.dataclass\\n\
                    class Linked:\\n\
                    \x20   nxt: Rest', ns), ns['Linked'])[1])({})";
        assert!(built(py, tied).is_ok(), "the alias ties the cycle");
    });
}

/// A bound or a step of exactly `int`, `float` or `bool` is placed in the
/// `numbers` registers without asking an ABC, whose question is a Python
/// function called once a bound; a bound or a step of any other type is asked,
/// once a register. The count is of this thread's questions, so a test running
/// beside it asks nothing it reads.
#[test]
fn a_builtin_number_bound_is_placed_without_asking_the_abc() {
    Python::attach(|py| {
        let module = PyModule::from_code(
            py,
            c"import abc, decimal, numbers, threading\n\
              asked = []\n\
              armed = [None]\n\
              _original = abc.ABCMeta.__instancecheck__\n\
              REGISTERS = (numbers.Number, numbers.Complex, numbers.Real)\n\
              def _counting(cls, instance):\n\
              \x20   if cls in REGISTERS and armed[0] == threading.get_ident():\n\
              \x20       asked.append(f'{cls.__name__}:{type(instance).__name__}')\n\
              \x20   return _original(cls, instance)\n\
              abc.ABCMeta.__instancecheck__ = _counting\n\
              class Ge:\n\
              \x20   def __init__(self, ge):\n\
              \x20       self.ge = ge\n\
              Ge.__module__ = 'annotated_types'\n\
              class MultipleOf:\n\
              \x20   def __init__(self, multiple_of):\n\
              \x20       self.multiple_of = multiple_of\n\
              MultipleOf.__module__ = 'annotated_types'\n\
              def arm():\n\
              \x20   asked.clear()\n\
              \x20   armed[0] = threading.get_ident()\n\
              def disarm():\n\
              \x20   armed[0] = None\n\
              \x20   return list(asked)\n\
              BOUNDS = [Ge(0), Ge(1.5), Ge(True), Ge(decimal.Decimal(2))]\n\
              STEPS = [MultipleOf(3), MultipleOf(0.5), MultipleOf(decimal.Decimal(2))]\n",
            c"numbers_asked.py",
            c"numbers_asked",
        )
        .expect("the module compiles");
        let annotated = py
            .import("typing")
            .and_then(|typing| typing.getattr("Annotated"))
            .expect("typing has Annotated");
        let markers = module
            .getattr("BOUNDS")
            .and_then(|bounds| bounds.add(module.getattr("STEPS")?))
            .expect("the markers are defined");
        let decimal_bound = vec!["Complex:Decimal".to_owned(), "Number:Decimal".to_owned()];
        let decimal_step = vec!["Number:Decimal".to_owned(), "Complex:Decimal".to_owned()];
        for (marker, wanted) in markers.try_iter().expect("a list").zip([
            vec![],
            vec![],
            vec![],
            decimal_bound,
            vec![],
            vec![],
            decimal_step,
        ]) {
            let marker = marker.expect("a marker");
            let spelling = annotated
                .get_item((py.get_type::<PyInt>(), &marker))
                .expect("the annotation builds");
            module
                .getattr("arm")
                .and_then(|arm| arm.call0())
                .expect("armed");
            let built = build_schema(&spelling, &mut Pool::default(), &mut Vec::new());
            let asked: Vec<String> = module
                .getattr("disarm")
                .and_then(|disarm| disarm.call0())
                .and_then(|asked| asked.extract())
                .expect("disarmed");
            built.expect("a bound or a step over an int builds");
            assert_eq!(asked, wanted, "the ABCs asked of {marker:?}");
        }
    });
}

/// A dataclass declares the attributes `dataclasses.fields` returns, in its
/// order, however its fields were declared: a class variable and an init-only
/// parameter are no attribute of an instance, a field kept out of `__init__` is
/// one, and a subclass declares its bases' fields first. A table that is not
/// exactly a `dict` is left to the call, and reads the same.
#[test]
fn a_dataclass_declares_what_fields_returns() {
    Python::attach(|py| {
        let module = PyModule::from_code(
            py,
            c"import dataclasses\n\
              from typing import ClassVar\n\
              @dataclasses.dataclass\n\
              class Plain:\n\
              \x20   a: int\n\
              \x20   b: str = ''\n\
              @dataclasses.dataclass\n\
              class Mixed:\n\
              \x20   a: int\n\
              \x20   shared: ClassVar[int] = 0\n\
              \x20   seed: dataclasses.InitVar[int] = 0\n\
              \x20   later: int = dataclasses.field(init=False, default=1)\n\
              @dataclasses.dataclass\n\
              class Derived(Mixed):\n\
              \x20   c: bytes = b''\n\
              @dataclasses.dataclass(frozen=True, slots=True)\n\
              class Slotted:\n\
              \x20   x: float\n\
              class Table(dict):\n\
              \x20   pass\n\
              @dataclasses.dataclass\n\
              class Rebound:\n\
              \x20   a: int\n\
              \x20   seed: dataclasses.InitVar[int] = 0\n\
              Rebound.__dataclass_fields__ = Table(Rebound.__dataclass_fields__)\n\
              def names(cls):\n\
              \x20   return [f.name for f in dataclasses.fields(cls)]\n",
            c"declared.py",
            c"declared",
        )
        .expect("the module compiles");
        for (class, wanted) in [
            ("Plain", vec!["a", "b"]),
            ("Mixed", vec!["a", "later"]),
            ("Derived", vec!["a", "later", "c"]),
            ("Slotted", vec!["x"]),
            ("Rebound", vec!["a"]),
        ] {
            let ty = module.getattr(class).expect("the class is defined");
            let ty = ty.cast::<PyType>().expect("a class");
            let declared: Vec<String> = declared_fields(ty)
                .expect("a dataclass declares its fields")
                .iter()
                .map(|name| name.extract().expect("a name is text"))
                .collect();
            let called: Vec<String> = module
                .getattr("names")
                .and_then(|names| names.call1((ty,)))
                .and_then(|names| names.extract())
                .expect("the call answers");
            assert_eq!(declared, wanted, "{class}");
            assert_eq!(declared, called, "{class} reads as the call does");
        }
    });
}

/// A dataclass field declared `Annotated[Final[T], m]` holds `Annotated[T, m]`.
///
/// `Annotated` wraps a qualifier without changing what it says, so the field
/// is the final one `Final[Annotated[T, m]]` declares, and the record reads
/// the metadata on the type the qualifier wraps.
#[test]
fn a_final_field_under_annotated_holds_the_annotated_type() {
    Python::attach(|py| {
        let namespace = namespace(py).expect("the corpus namespace builds");
        for spelling in [
            "typing.Annotated[typing.Final[int], at.Ge(0)]",
            "typing.Annotated[typing.Final[int], at.Ge(0), at.Le(9)]",
            "typing.Final[typing.Annotated[int, at.Ge(0)]]",
        ] {
            let source = format!(
                "dataclasses.make_dataclass('Wrapped', [('a', {spelling}, \
                 dataclasses.field(default=0))])"
            );
            let class = py
                .eval(
                    &CString::new(source).expect("no interior nul"),
                    Some(&namespace),
                    None,
                )
                .expect("the class is made");
            let mut pool = Pool::default();
            let mut defs = Vec::new();
            let schema = build_schema(&class, &mut pool, &mut defs)
                .unwrap_or_else(|refusal| panic!("{spelling} was refused: {refusal}"));
            let Schema::Intersection(members) = &schema else {
                panic!("{spelling} built no meet of a class and a record");
            };
            let Some(Schema::AttrRecord { fields }) = members
                .iter()
                .find(|member| matches!(member, Schema::AttrRecord { .. }))
            else {
                panic!("{spelling} built no record");
            };
            let field =
                render(py, &fields[0].schema, pool.items(), &defs).expect("the field renders");
            let wanted = if spelling.contains("Le(9)") {
                "Annotated[int, Ge(0), Le(9)]"
            } else {
                "Annotated[int, Ge(0)]"
            };
            assert_eq!(field, wanted, "{spelling}");
        }
    });
}

/// A class is a dataclass exactly where `dataclasses.is_dataclass` says so.
///
/// The frontend asks the attribute that function reads rather than calling
/// it, so the two are held together over the classes that could part them: a
/// dataclass and a subclass that inherits its table undecorated, a class
/// carrying a table by hand, a class whose metaclass answers every attribute,
/// and the classes the dispatch meets beside them -- a plain class, a named
/// tuple, a `TypedDict`, an enum and a builtin. A metaclass whose attribute
/// lookup raises raises through both.
#[test]
fn a_class_is_a_dataclass_where_is_dataclass_says_so() {
    Python::attach(|py| {
        let module = PyModule::from_code(
            py,
            c"import dataclasses, enum, typing\n\
              @dataclasses.dataclass\n\
              class Plain:\n\
              \x20   a: int\n\
              class Inherited(Plain):\n\
              \x20   b: int = 0\n\
              class ByHand:\n\
              \x20   __dataclass_fields__ = {}\n\
              class Answering(type):\n\
              \x20   def __getattr__(cls, name):\n\
              \x20       return name\n\
              class Answered(metaclass=Answering):\n\
              \x20   pass\n\
              class Raising(type):\n\
              \x20   def __getattr__(cls, name):\n\
              \x20       raise RuntimeError(name)\n\
              class Raised(metaclass=Raising):\n\
              \x20   pass\n\
              class Bare:\n\
              \x20   a: int\n\
              Pair = typing.NamedTuple('Pair', [('a', int), ('b', str)])\n\
              class Keys(typing.TypedDict):\n\
              \x20   a: int\n\
              class Color(enum.Enum):\n\
              \x20   RED = 1\n\
              builtin = int\n",
            c"is_dataclass_corpus.py",
            c"is_dataclass_corpus",
        )
        .expect("the corpus compiles");
        let called = py
            .import("dataclasses")
            .and_then(|dataclasses| dataclasses.getattr("is_dataclass"))
            .expect("the stdlib has the call");
        for class in [
            "Plain",
            "Inherited",
            "ByHand",
            "Answered",
            "Raised",
            "Bare",
            "Pair",
            "Keys",
            "Color",
            "builtin",
        ] {
            let ty = module.getattr(class).expect("the class is defined");
            let ty = ty.cast::<PyType>().expect("a class");
            let asked = is_dataclass(ty).map_err(|error| error.to_string());
            let answered = called
                .call1((ty,))
                .and_then(|answer| answer.is_truthy())
                .map_err(|error| error.to_string());
            assert_eq!(asked, answered, "{class}");
        }
        let plain = module.getattr("Plain").expect("defined");
        assert_eq!(
            is_dataclass(plain.cast::<PyType>().expect("a class")).ok(),
            Some(true),
            "the corpus holds a dataclass the reading answers yes for"
        );
    });
}

/// A class whose fields are declared builds the record beside the class,
/// and one whose are not is the class alone.
///
/// Asserted on the schema rather than on its render, because the render
/// prints a class by name either way: a dataclass read as a bare
/// `isinstance` and one read as a record of fields print the same string
/// and denote different sets.
#[test]
fn a_declared_field_becomes_an_attribute_beside_the_class() {
    Python::attach(|py| {
        let namespace = namespace(py).expect("the corpus namespace builds");
        py.run(
            &CString::new(
                "import dataclasses, typing\n\
                 @dataclasses.dataclass\n\
                 class Point:\n\
                 \x20   x: int\n\
                 class Pair(typing.NamedTuple):\n\
                 \x20   left: int\n\
                 \x20   right: str\n\
                 class Bare(tuple):\n\
                 \x20   pass\n\
                 @dataclasses.dataclass\n\
                 class Boxed(tuple):\n\
                 \x20   x: int\n\
                 class Wider(Pair):\n\
                 \x20   _fields = ('left', 'right', 'more')\n\
                 class Narrower(Pair):\n\
                 \x20   _fields = ('left',)\n\
                 class Mixin:\n\
                 \x20   pass\n\
                 class Mixed(Mixin, tuple):\n\
                 \x20   _fields = ('a',)\n",
            )
            .expect("a source with no interior nul"),
            Some(&namespace),
            None,
        )
        .expect("the corpus classes define");
        let build = |name: &str| {
            let annotation = namespace
                .get_item(name)
                .expect("the namespace answers")
                .expect("the class is in it");
            let mut pool = Pool::default();
            let mut defs = Vec::new();
            build_schema(&annotation, &mut pool, &mut defs)
        };
        let fields = |name: &str| match build(name) {
            Ok(Schema::Intersection(members)) => members
                .iter()
                .find_map(|member| match member {
                    Schema::AttrRecord { fields } => Some(
                        fields
                            .iter()
                            .map(|field| field.name.to_string())
                            .collect::<Vec<_>>(),
                    ),
                    _ => None,
                })
                .unwrap_or_default(),
            _ => Vec::new(),
        };
        // The positions a class lays out, where it lays any out.
        let positions = |name: &str| match build(name) {
            Ok(Schema::Intersection(members)) => members
                .iter()
                .find_map(|member| match member {
                    Schema::Seq { shape, .. } => Some(shape.prefix.to_vec()),
                    _ => None,
                })
                .unwrap_or_default(),
            _ => Vec::new(),
        };
        // A dataclass carries its fields as attributes. A named tuple lays the
        // same fields out as *positions* -- its instances are tuples, and the
        // two readings would describe the same values twice -- so it carries
        // them there and not beside them.
        assert_eq!(fields("Point"), vec!["x".to_owned()]);
        assert!(
            fields("Pair").is_empty(),
            "a named tuple's fields are its positions"
        );
        assert_eq!(positions("Pair"), vec![Schema::Int, Schema::Str]);
        // A subclass writing `_fields` adds no position and takes none away: the
        // class directly above `tuple` stores them. A mixin in that place declares
        // nothing, and the class answers for itself.
        assert_eq!(positions("Wider"), vec![Schema::Int, Schema::Str]);
        assert_eq!(positions("Narrower"), vec![Schema::Int, Schema::Str]);
        assert_eq!(positions("Mixed"), vec![Schema::ANYTHING]);
        assert!(
            positions("Point").is_empty(),
            "a dataclass lays out no positions"
        );
        assert!(fields("Bare").is_empty(), "a tuple subclass declares none");
        // Deriving from `tuple` is not laying out a tuple. A dataclass that
        // does carries fields the class never puts at a position -- its
        // instances are tuples of whatever they were built from -- so it keeps
        // its attribute record and lays out nothing. The two conditions that
        // separate it from a named tuple are both needed, and each alone admits
        // this class.
        assert_eq!(fields("Boxed"), vec!["x".to_owned()]);
        assert!(
            positions("Boxed").is_empty(),
            "deriving from tuple is not laying one out"
        );
        assert!(
            matches!(build("Bare"), Ok(Schema::Instance(_))),
            "a class with no declared field is the isinstance atom"
        );
    });
}

/// The protocols the two rows below read, defined in the corpus namespace.
///
/// `Sized` and `Quiet` differ in the decorator alone, `Inherits` takes the
/// decorator's mark from a base, and `Members` declares one member of each
/// kind [`ProtocolMember`] tells apart, over a protocol base.
fn protocols(py: Python<'_>) -> Bound<'_, PyDict> {
    let namespace = namespace(py).expect("the corpus namespace builds");
    py.run(
        &CString::new(
            "import typing\n\
             @typing.runtime_checkable\n\
             class Sized(typing.Protocol):\n\
             \x20   def __len__(self) -> int: ...\n\
             class Quiet(typing.Protocol):\n\
             \x20   def __len__(self) -> int: ...\n\
             class Inherits(Sized, typing.Protocol):\n\
             \x20   def __bool__(self) -> bool: ...\n\
             import functools\n\
             @typing.runtime_checkable\n\
             class Members(Sized, typing.Protocol):\n\
             \x20   data: int\n\
             \x20   defaulted: str = 'a'\n\
             \x20   value = 0\n\
             \x20   @property\n\
             \x20   def computed(self) -> bytes: ...\n\
             \x20   @property\n\
             \x20   def unhinted(self): ...\n\
             \x20   @functools.cached_property\n\
             \x20   def cached(self) -> float: ...\n\
             \x20   def run(self) -> None: ...\n",
        )
        .expect("a source with no interior nul"),
        Some(&namespace),
        None,
    )
    .expect("the corpus protocols define");
    namespace
}

/// A protocol is the record of the members it declares, decorated or not.
///
/// The decorator is what lets `isinstance` answer, and nothing here asks
/// `isinstance`, so the same declaration is the same record with it, without
/// it, and with its mark inherited from a base.
#[test]
fn a_protocol_is_the_record_of_its_members_whatever_its_decorator() {
    Python::attach(|py| {
        let namespace = protocols(py);
        let rendered = |name: &str| {
            let annotation = namespace
                .get_item(name)
                .expect("the namespace answers")
                .expect("the class is in it");
            let mut pool = Pool::default();
            let mut defs = Vec::new();
            let schema = build_schema(&annotation, &mut pool, &mut defs)
                .unwrap_or_else(|refusal| panic!("{name} was refused: {refusal}"));
            render(py, &schema, pool.items(), &defs).expect("the record renders")
        };
        assert_eq!(rendered("Sized"), "object(__len__=Callable)");
        assert_eq!(rendered("Quiet"), rendered("Sized"));
        assert_eq!(
            rendered("Inherits"),
            "object(__bool__=Callable, __len__=Callable)"
        );
        assert_eq!(
            rendered("Members"),
            "object(__len__=Callable, cached=float, computed=bytes, data=int, \
             defaulted=str, run=Callable, unhinted=anything, value=anything)"
        );
    });
}

/// Each member is classified as `typing` lists and calls it.
///
/// From 3.12 `typing` caches a protocol's members as `__protocol_attrs__`, and
/// `@runtime_checkable` caches the ones whose class attribute is not callable
/// as `__non_callable_proto_members__`. The classifier reads the first and
/// derives its own split, so the two caches are the second opinion: the names
/// are the same, and the methods are exactly the members `typing` calls
/// callable. A member that is annotated and holds a callable on the class would
/// part the two, and none of these does.
#[test]
fn each_protocol_member_is_classified_as_typing_lists_it() {
    Python::attach(|py| {
        let cached = Since(12).met(py);
        if !cached {
            return;
        }
        let namespace = protocols(py);
        for name in ["Sized", "Inherits", "Members"] {
            let class = namespace
                .get_item(name)
                .expect("the namespace answers")
                .expect("the class is in it")
                .cast_into::<PyType>()
                .expect("a protocol is a class");
            let members = protocol_members(&class).expect("the members classify");
            let names: Vec<String> = members.iter().map(|(name, _)| name.to_string()).collect();
            let mut listed: Vec<String> = class
                .getattr("__protocol_attrs__")
                .expect("3.12 caches the members")
                .try_iter()
                .expect("a set iterates")
                .map(|name| name.expect("a name").to_string())
                .collect();
            listed.sort();
            assert_eq!(names, listed, "{name}'s members");
            let not_callable: Vec<String> = match class
                .getattr_opt("__non_callable_proto_members__")
                .expect("an optional attribute")
            {
                Some(cached) => cached
                    .try_iter()
                    .expect("a set iterates")
                    .map(|name| name.expect("a name").to_string())
                    .collect(),
                None => continue,
            };
            for (member, kind) in &members {
                let callable = !not_callable.contains(&member.to_string());
                assert_eq!(
                    matches!(kind, ProtocolMember::Method),
                    callable,
                    "{name}.{member} is classified against typing's callable split"
                );
            }
        }
    });
}

/// A predicate renders by its `__qualname__` where every dotted part is an
/// identifier, a name a session holding it reads back as the callable, and as
/// `Predicate(...)` where no name does: a lambda, a function defined inside
/// another, a name set to other text.
#[test]
fn a_predicate_renders_by_a_name_that_reads_back() {
    Python::attach(|py| {
        let namespace = namespace(py).expect("the corpus namespace builds");
        py.run(
            c"def is_slug(value):\n\x20   return True\n\
              class Rules:\n\x20   @staticmethod\n\x20   def check(value):\n\x20       return True\n\
              def factory():\n\x20   def inner(value):\n\x20       return True\n\x20   return inner\n\
              renamed = lambda value: True\n\
              renamed.__qualname__ = 'div(3, 1)'\n",
            Some(&namespace),
            None,
        )
        .expect("the callables define");
        for (expression, wanted) in [
            (
                "typing.Annotated[str, at.Predicate(is_slug)]",
                "Annotated[str, Predicate(is_slug)]",
            ),
            (
                "typing.Annotated[str, at.Predicate(Rules.check)]",
                "Annotated[str, Predicate(Rules.check)]",
            ),
            (
                "typing.Annotated[str, at.Predicate(factory())]",
                "Annotated[str, Predicate(...)]",
            ),
            (
                "typing.Annotated[str, at.Predicate(renamed)]",
                "Annotated[str, Predicate(...)]",
            ),
            (
                "typing.Annotated[str, at.Predicate(lambda value: True)]",
                "Annotated[str, Predicate(...)]",
            ),
        ] {
            let annotation = py
                .eval(
                    &CString::new(expression).expect("an expression with no interior nul"),
                    Some(&namespace),
                    None,
                )
                .unwrap_or_else(|error| panic!("{expression} did not evaluate: {error}"));
            let mut pool = Pool::default();
            let mut defs = Vec::new();
            let schema = build_schema(&annotation, &mut pool, &mut defs)
                .unwrap_or_else(|error| panic!("{expression} did not build: {error}"));
            assert_eq!(
                render(py, &schema, pool.items(), &defs).expect("it renders"),
                wanted,
                "{expression}"
            );
        }
    });
}

/// A compiled validator in `Annotated` metadata narrows by its set: the schema is
/// the meet of the refined base and the validator's set, written on its own,
/// beside a bound, or yielded by a grouped marker.
#[test]
fn a_validator_in_the_metadata_is_met_with_the_base() {
    Python::attach(|py| {
        let namespace = namespace(py).expect("the corpus namespace builds");
        let text = py
            .get_type::<Validator>()
            .call1((py.get_type::<pyo3::types::PyString>(),))
            .expect("Validator(str) builds");
        namespace
            .set_item("text", text)
            .expect("the namespace takes the validator");
        for (expression, wanted) in [
            ("typing.Annotated[int, text]", "intersection(int, str)"),
            (
                "typing.Annotated[int, at.Ge(0), text]",
                "intersection(str, Annotated[int, Ge(0)])",
            ),
            (
                "typing.Annotated[int, grouped(text)]",
                "intersection(int, str)",
            ),
        ] {
            let annotation = py
                .eval(
                    &CString::new(expression).expect("an expression with no interior nul"),
                    Some(&namespace),
                    None,
                )
                .unwrap_or_else(|error| panic!("{expression} did not evaluate: {error}"));
            let mut pool = Pool::default();
            let mut defs = Vec::new();
            let schema = build_schema(&annotation, &mut pool, &mut defs)
                .unwrap_or_else(|error| panic!("{expression} did not build: {error}"));
            assert_eq!(
                render(py, &schema, pool.items(), &defs).expect("it renders"),
                wanted,
                "{expression}"
            );
        }
        // A validator is no constant: in a `Literal` it is refused, where the
        // schema reading would have built the set it checks.
        let literal = py
            .eval(c"typing.Literal[text]", Some(&namespace), None)
            .expect("the literal evaluates");
        assert!(
            build_schema(&literal, &mut Pool::default(), &mut Vec::new())
                .is_err_and(|err| err.to_string().contains("rather than a constant")),
            "a validator in a Literal is refused"
        );
    });
}

/// `Validator[int]` is an annotation for a static checker, and a schema is refused
/// it by name: the subscript is a `types.GenericAlias` whose origin is the class,
/// which the dispatch reads as a parametrized form it does not know.
#[test]
fn a_subscripted_validator_is_an_annotation_and_not_a_schema() {
    Python::attach(|py| {
        let class = py.get_type::<Validator>();
        let alias = class
            .get_item(py.get_type::<pyo3::types::PyInt>())
            .expect("the class subscripts");
        assert!(
            alias
                .getattr("__origin__")
                .expect("the alias has an origin")
                .is(&class),
            "the subscript is an alias of the class itself"
        );
        let mut pool = Pool::default();
        let mut defs = Vec::new();
        let refusal = match build_schema(&alias, &mut pool, &mut defs) {
            Err(refusal) => refusal.to_string(),
            Ok(schema) => panic!("Validator[int] built {schema:?}"),
        };
        assert!(
            refusal.contains("is the annotation a static checker reads"),
            "the refusal does not say what the alias is: {refusal}"
        );
    });
}

/// A type parameter's default written as a string is a forward reference, and
/// a field that is the parameter alone refuses it as the same string written as
/// the argument is, rather than reading it as the literal of its text.
#[test]
fn a_default_written_as_a_string_is_refused_as_a_forward_reference() {
    Python::attach(|py| {
        if !Since(13).met(py) {
            return;
        }
        let namespace = namespace(py).expect("the corpus namespace builds");
        py.run(
            c"import typing\n\
              W = typing.TypeVar('W', default='int')\n\
              class ByDefault(typing.TypedDict, typing.Generic[W]):\n\
              \x20   a: W\n",
            Some(&namespace),
            None,
        )
        .expect("the corpus class defines");
        let class = namespace
            .get_item("ByDefault")
            .expect("the namespace answers")
            .expect("the class is in it");
        let refusal = match build_schema(&class, &mut Pool::default(), &mut Vec::new()) {
            Err(refusal) => refusal.to_string(),
            Ok(schema) => panic!("ByDefault built {schema:?}"),
        };
        assert!(
            refusal.contains("'int' is a forward reference"),
            "{refusal}"
        );
    });
}

/// A form is substituted a level down for each form it stands in, so one whose parts are past
/// the bound is refused where the substitution begins that deep.
#[test]
fn a_substitution_counts_the_forms_it_stands_in() {
    Python::attach(|py| {
        let variable = py
            .eval(c"__import__('typing').TypeVar('T')", None, None)
            .expect("a type variable");
        let parameters = PyTuple::new(py, [&variable]).expect("a tuple");
        let list = py.get_type::<pyo3::types::PyList>();
        let one = list.get_item(&variable).expect("a list form");
        let two = list.get_item(&one).expect("a list form");
        let int = py.get_type::<pyo3::types::PyInt>().into_any();
        let at = |form, depth| substituted(form, &parameters, std::slice::from_ref(&int), depth);
        assert!(
            at(&one, MAX_BUILD_DEPTH)
                .expect("one form")
                .eq(list.get_item(&int).expect("a list form"))
                .expect("==")
        );
        assert!(at(&two, MAX_BUILD_DEPTH - 1).is_ok());
        assert!(at(&two, MAX_BUILD_DEPTH).is_err());
    });
}

/// A step at the bound is taken, and the next one refused.
#[test]
fn a_step_past_the_depth_an_annotation_may_nest_is_refused() {
    assert!(within_the_depth(1).is_ok() && within_the_depth(MAX_BUILD_DEPTH).is_ok());
    for depth in [MAX_BUILD_DEPTH + 1, 2 * MAX_BUILD_DEPTH] {
        assert!(within_the_depth(depth).is_err(), "{depth}");
    }
}

/// A dict literal's field wrapped past the wrappers its qualifier reading reads
/// is refused as nesting too deep, never built with the qualifier under them
/// dropped; one layer short of the bound, the qualifier is read and refused.
#[test]
fn a_qualifier_past_the_wrappers_read_is_refused_by_depth() {
    Python::attach(|py| {
        if !Since(13).met(py) {
            return;
        }
        let wrapped = |depth: usize| {
            format!(
                "{{'a': {}typing.NotRequired[int]{}}}",
                "typing.ReadOnly[".repeat(depth),
                "]".repeat(depth)
            )
        };
        let refusal = |depth: usize| match built(py, &wrapped(depth)) {
            Err(refusal) => refusal.to_string(),
            Ok(schema) => panic!("{depth} layers built {schema}"),
        };
        assert!(refusal(7).contains("TypedDict qualifier"), "{}", refusal(7));
        assert!(refusal(8).contains("nesting is too deep"), "{}", refusal(8));
    });
}

/// A `TypedDict` qualifier is refused where a class takes it as a parameter's
/// default, as where it takes it as an argument, and `Required` or
/// `NotRequired` as `extra_items`, which PEP 728 calls an error.
#[test]
fn a_qualifier_as_a_default_or_as_extra_items_is_refused() {
    Python::attach(|py| {
        let namespace = namespace(py).expect("the corpus namespace builds");
        let mut source = String::from(
            "import typing\n\
             class Extra(typing.TypedDict):\n\
             \x20   a: int\n\
             Extra.__extra_items__ = typing.NotRequired[int]\n",
        );
        let mut refused = vec![("Extra", "is a presence qualifier")];
        if Since(13).met(py) {
            source.push_str(
                "X = typing.TypeVar('X', default=typing.NotRequired[int])\n\
                 class HoldsByDefault(typing.TypedDict, typing.Generic[X]):\n\
                 \x20   a: X\n",
            );
            refused.push(("HoldsByDefault", "as the default of X"));
        }
        py.run(
            &CString::new(source).expect("a source with no interior nul"),
            Some(&namespace),
            None,
        )
        .expect("the corpus classes define");
        for (name, wanted) in refused {
            let class = namespace
                .get_item(name)
                .expect("the namespace answers")
                .expect("the class is in it");
            let refusal = match build_schema(&class, &mut Pool::default(), &mut Vec::new()) {
                Err(refusal) => refusal.to_string(),
                Ok(schema) => panic!("{name} built {schema:?}"),
            };
            assert!(refusal.contains(wanted), "{name}: {refusal}");
        }
    });
}

/// A `TypedDict` says which keys it admits beyond the ones it declares, and
/// the two ways it says so are read.
#[test]
fn a_typed_dict_says_which_other_keys_it_admits() {
    Python::attach(|py| {
        let namespace = namespace(py).expect("the corpus namespace builds");
        py.run(
            &CString::new(
                "import typing\n\
                 class Open(typing.TypedDict):\n\
                 \x20   name: str\n\
                 class Closed(typing.TypedDict):\n\
                 \x20   name: str\n\
                 Closed.__closed__ = True\n\
                 class Extra(typing.TypedDict):\n\
                 \x20   name: str\n\
                 Extra.__extra_items__ = int\n\
                 class Worded(typing.TypedDict):\n\
                 \x20   name: str\n\
                 Worded.__extra_items__ = 'int | None'\n",
            )
            .expect("a source with no interior nul"),
            Some(&namespace),
            None,
        )
        .expect("the corpus classes define");
        for (name, wanted) in [
            // Open is the spec's default, and open over the string keys:
            // a `TypedDict` relates to `Mapping[str, object]` and nothing
            // wider.
            ("Open", "{'name': str, str: anything}"),
            // `closed=True` (PEP 728) leaves the declared keys alone.
            ("Closed", "{'name': str}"),
            // `extra_items` types the rest rather than admitting anything.
            ("Extra", "{'name': str, str: int}"),
            // A string there is the type expression it spells, resolved as
            // the class's own annotations are, never the literal of its text.
            ("Worded", "{'name': str, str: None | int}"),
        ] {
            let annotation = namespace
                .get_item(name)
                .expect("the namespace answers")
                .expect("the class is in it");
            let mut pool = Pool::default();
            let mut defs = Vec::new();
            let schema = build_schema(&annotation, &mut pool, &mut defs)
                .unwrap_or_else(|error| panic!("{name} did not build: {error}"));
            assert_eq!(
                render(py, &schema, pool.items(), &defs).expect("it renders"),
                wanted,
                "{name}"
            );
        }
    });
}

/// "No `extra_items` given" is written with the sentinel of the implementation
/// that built the class, and read against that one: `typing` and
/// `typing_extensions` carry two different objects before 3.15. Where the
/// implementation has a sentinel, `None` is a type the author gave; where it
/// has none, `None` is how it said nothing.
#[test]
fn a_typed_dict_is_read_against_the_sentinel_its_own_implementation_wrote() {
    Python::attach(|py| {
        let namespace = namespace(py).expect("the corpus namespace builds");
        py.run(
            &CString::new(
                "import sys, types\n\
                 with_sentinel = types.ModuleType('corpus_with_no_extra_items')\n\
                 with_sentinel.NoExtraItems = object()\n\
                 before_sentinel = types.ModuleType('corpus_before_no_extra_items')\n\
                 for module in (with_sentinel, before_sentinel):\n\
                 \x20   sys.modules[module.__name__] = module\n\
                 class Meta(type):\n\
                 \x20   pass\n\
                 Meta.__module__ = with_sentinel.__name__\n\
                 class OlderMeta(type):\n\
                 \x20   pass\n\
                 OlderMeta.__module__ = before_sentinel.__name__\n\
                 def record(meta, extra):\n\
                 \x20   class Record(metaclass=meta):\n\
                 \x20       __required_keys__ = frozenset({'name'})\n\
                 \x20       __extra_items__ = extra\n\
                 \x20       name: str\n\
                 \x20   return Record\n\
                 Unsaid = record(Meta, with_sentinel.NoExtraItems)\n\
                 NoneValued = record(Meta, None)\n\
                 OlderUnsaid = record(OlderMeta, None)\n\
                 OlderTyped = record(OlderMeta, int)\n",
            )
            .expect("a source with no interior nul"),
            Some(&namespace),
            None,
        )
        .expect("the corpus classes define");
        for (name, wanted) in [
            // The sentinel its own implementation wrote: the open default.
            ("Unsaid", "{'name': str, str: anything}"),
            // `extra_items=None` where a sentinel exists: extra values are None.
            ("NoneValued", "{'name': str, str: None}"),
            // An implementation older than the sentinel said nothing with None.
            ("OlderUnsaid", "{'name': str, str: anything}"),
            ("OlderTyped", "{'name': str, str: int}"),
        ] {
            let annotation = namespace
                .get_item(name)
                .expect("the namespace answers")
                .expect("the class is in it");
            let mut pool = Pool::default();
            let mut defs = Vec::new();
            let schema = build_schema(&annotation, &mut pool, &mut defs)
                .unwrap_or_else(|error| panic!("{name} did not build: {error}"));
            assert_eq!(
                render(py, &schema, pool.items(), &defs).expect("it renders"),
                wanted,
                "{name}"
            );
        }
    });
}

/// A `TypedDict` that says nothing about the keys it does not name says what
/// its nearest base says, depth first through `__orig_bases__`; one that says
/// `closed=False` itself is open whatever its base says.
#[test]
fn a_typed_dict_inherits_the_tail_its_base_states() {
    Python::attach(|py| {
        let namespace = namespace(py).expect("the corpus namespace builds");
        py.run(
            c"import sys, types\n\
              module = types.ModuleType('corpus_inherited_tail')\n\
              module.NoExtraItems = object()\n\
              sys.modules[module.__name__] = module\n\
              class Meta(type):\n\
              \x20   pass\n\
              Meta.__module__ = module.__name__\n\
              def record(name, bases, closed, extra, keys):\n\
              \x20   cls = Meta(name, (), {\n\
              \x20       '__required_keys__': frozenset(keys),\n\
              \x20       '__closed__': closed,\n\
              \x20       '__extra_items__': extra,\n\
              \x20       '__annotations__': {key: int for key in sorted(keys)},\n\
              \x20   })\n\
              \x20   cls.__orig_bases__ = bases\n\
              \x20   return cls\n\
              unsaid = module.NoExtraItems\n\
              Shut = record('Shut', (), True, unsaid, {'a'})\n\
              Typed = record('Typed', (), None, str, {'a'})\n\
              Child = record('Child', (Shut,), None, unsaid, {'a', 'b'})\n\
              Grandchild = record('Grandchild', (Child,), None, unsaid, {'a', 'b'})\n\
              TypedChild = record('TypedChild', (object, Typed), None, unsaid, {'a', 'b'})\n\
              Reopened = record('Reopened', (Shut,), False, unsaid, {'a'})\n",
            Some(&namespace),
            None,
        )
        .expect("the classes build");
        for (name, wanted) in [
            ("Child", "{'a': int, 'b': int}"),
            ("Grandchild", "{'a': int, 'b': int}"),
            ("TypedChild", "{'a': int, 'b': int, str: str}"),
            ("Reopened", "{'a': int, str: anything}"),
        ] {
            let annotation = namespace
                .get_item(name)
                .expect("the namespace answers")
                .expect("the class is in it");
            let mut pool = Pool::default();
            let mut defs = Vec::new();
            let schema = build_schema(&annotation, &mut pool, &mut defs)
                .unwrap_or_else(|error| panic!("{name} did not build: {error}"));
            assert_eq!(
                render(py, &schema, pool.items(), &defs).expect("it renders"),
                wanted,
                "{name}"
            );
        }
    });
}

/// Two modules that bind `Id` and `Later` apart, the second deriving its
/// `TypedDict`s from the first's.
///
/// `base` writes the merged annotations and the bases a runtime from 3.12
/// records, so a row reads alike on 3.11, whose `typing` records none for a
/// class with no generic base.
const DECLARED_ELSEWHERE: &str = r#"
import sys, types, typing

def module(name, source):
    made = types.ModuleType(name)
    sys.modules[name] = made
    exec(compile(source, name, 'exec', dont_inherit=True), made.__dict__)
    return made

HEAD = '''
import typing
from typing import Annotated, Generic, Literal, NotRequired, Optional, TypedDict, TypeVar
T = TypeVar('T')
'''

rows = module('corpus_rows', HEAD + '''
Id = int

class Row(TypedDict):
    id: 'Id'
    ids: list['Id']
    maybe: Annotated[list['Id'], 'meta']
    word: Literal['Id']
    n: None

class Box(TypedDict, Generic[T]):
    item: T
    items: 'list[T]'
    id: 'Id'

class IntBox(Box[int]):
    own: 'Id'

class Extra(TypedDict):
    a: int
Extra.__extra_items__ = list['Later']

class Bag(TypedDict, Generic[T]):
    a: int
Bag.__extra_items__ = T

class IntBag(Bag[int]):
    pass

Later = bytes

if __import__('sys').version_info >= (3, 12):
    exec("class Own[T](TypedDict):\\n    id: 'T'\\n    ids: list['T']")
''')

users = module('corpus_users', HEAD + '''
import corpus_rows as rows
Id = str
Later = str

def based(cls, *bases):
    cls.__orig_bases__ = bases
    return cls

User = based(type(rows.Row)('User', (rows.Row,), {'__annotations__': {'name': 'Id'}, '__module__': __name__}), rows.Row)
Again = based(type(rows.Row)('Again', (User,), {'__annotations__': {'id': 'Id', 'ids': list['Id']}, '__module__': __name__}), User)

class Named(rows.Box[list[T]], Generic[T]):
    name: T
    word: 'Id'

Below = based(type(rows.Row)('Below', (rows.IntBox,), {'__annotations__': {'word': 'Id'}, '__module__': __name__}), rows.IntBox)
More = based(type(rows.Row)('More', (rows.Extra,), {'__annotations__': {'b': 'Later'}, '__module__': __name__}), rows.Extra)
Other = TypedDict('Other', {'id': 'Id', 'only': 'Id'})
Two = based(type(rows.Row)('Two', (rows.IntBox, Other), {'__annotations__': {}, '__module__': __name__}), rows.IntBox, Other)
Round = based(type(rows.Row)('Round', (Other,), {'__annotations__': {}, '__module__': __name__}))
Round.__orig_bases__ = (Round,)
Refs = TypedDict('Refs', {
    'here': 'Id',
    'there': typing.ForwardRef('Id', module='corpus_rows'),
    'nowhere': typing.ForwardRef('Id', module='corpus_unloaded'),
    'texts': 'list[Id]',
    'borrowed': typing.ForwardRef('list[Id]', module='corpus_rows'),
})
Refs.__extra_items__ = typing.ForwardRef('Later', module='corpus_rows')

if __import__('sys').version_info >= (3, 12):
    exec("class Lent[T](rows.Own[int]):\\n    name: 'T'")
''')
"#;

/// A name in a `TypedDict`'s annotation is what it means where the class that
/// declares the field is written: a name of that class's module, or one of its
/// type parameters, bound to what the class deriving from it gives.
#[test]
fn an_inherited_field_is_read_where_its_class_is_written() {
    Python::attach(|py| {
        let namespace = PyDict::new(py);
        let source = CString::new(DECLARED_ELSEWHERE).expect("no interior nul");
        py.run(&source, Some(&namespace), None)
            .expect("the two modules run");
        let mut rows = vec![
            (
                "users.User",
                "{'id': int, 'ids': list[int], 'maybe': list[int], 'n': None, 'name': str, \
                 'word': Literal['Id'], str: anything}",
            ),
            // An override is the class's own, whole and inside a form.
            (
                "users.Again",
                "{'id': str, 'ids': list[str], 'maybe': list[int], 'n': None, 'name': str, \
                 'word': Literal['Id'], str: anything}",
            ),
            // `T` is two parameters: `Box`'s is `list[int]` and `Named`'s `int`.
            (
                "users.Named[int]",
                "{'id': int, 'item': list[int], 'items': list[list[int]], 'name': int, \
                 'word': str, str: anything}",
            ),
            (
                "users.Below",
                "{'id': int, 'item': int, 'items': list[int], 'own': int, 'word': str, \
                 str: anything}",
            ),
            // The extra keys' type is written in the class that gives it.
            ("rows.Extra", "{'a': int, str: list[bytes]}"),
            ("users.More", "{'a': int, 'b': str, str: list[bytes]}"),
            ("rows.Bag[str]", "{'a': int, str: str}"),
            ("rows.IntBag", "{'a': int, str: int}"),
            // A class said to derive from itself ends where it began.
            ("users.Round", "{'id': str, 'only': str, str: anything}"),
            // The last base that has a name gives it, whatever the first says.
            (
                "users.Two",
                "{'id': str, 'item': int, 'items': list[int], 'only': str, 'own': int, \
                 str: anything}",
            ),
            // A reference that names a loaded module is read in it, and apart from the
            // texts of the class that hold it.
            (
                "users.Refs",
                "{'borrowed': list[int], 'here': str, 'nowhere': str, 'texts': list[str], \
                 'there': int, str: bytes}",
            ),
        ];
        if Since(12).met(py) {
            // `class Own[T]` lends its `T` to its own body and no other.
            rows.push((
                "users.Lent[str]",
                "{'id': int, 'ids': list[int], 'name': str, str: anything}",
            ));
        }
        for (name, wanted) in rows {
            let class = py
                .eval(
                    &CString::new(name).expect("no interior nul"),
                    Some(&namespace),
                    None,
                )
                .expect("the class is there");
            let (mut pool, mut defs) = (Pool::default(), Vec::new());
            let schema = build_schema(&class, &mut pool, &mut defs)
                .unwrap_or_else(|error| panic!("{name} did not build: {error}"));
            assert_eq!(
                render(py, &schema, pool.items(), &defs).expect("it renders"),
                wanted,
                "{name}"
            );
        }
        // The parameter nothing binds is refused in the item that names it.
        let bag = py
            .eval(c"rows.Bag", Some(&namespace), None)
            .expect("the class is there");
        let refusal = build_schema(&bag, &mut Pool::default(), &mut Vec::new())
            .expect_err("a class written bare names no one type")
            .to_string();
        assert!(
            refusal.contains("and its extra_items is declared with it"),
            "{refusal}"
        );
    });
}

/// A class's own annotations are the ones its `__annotate__` is closed over,
/// where the runtime makes one, and else the ones no base holds.
///
/// `Said` says it writes `id` again; `Unsaid` holds the base's object, and
/// `Other` an object of its own.
#[test]
fn a_class_writes_the_annotations_the_runtime_says_it_does() {
    Python::attach(|py| {
        let namespace = PyDict::new(py);
        let source = CString::new(format!(
            "{DECLARED_ELSEWHERE}\n{}",
            r"
class Meta(type):
    pass

def record(name, held, annotate=None):
    made = Meta(name, (), {'__required_keys__': frozenset(held), '__annotations__': held})
    made.__module__ = users.__name__
    made.__orig_bases__ = (rows.Row,)
    made.__annotate__ = annotate or (lambda format: held)
    return made

def closed_over(own_checked_annotations, other):
    return lambda format: (other, own_checked_annotations) and held

row = rows.Row.__annotations__
held = {'ids': row['ids']}
Said = record('Said', held, closed_over(dict(held), {}))
Says = record('Says', {'ids': list['Id']}, closed_over({}, dict(held)))
Unsaid = record('Unsaid', held)
Other = record('Other', {'ids': list['Id'] | None})
"
        ))
        .expect("no interior nul");
        py.run(&source, Some(&namespace), None)
            .expect("the classes are made");
        for (name, wanted) in [
            ("Said", "{'ids': list[str], str: anything}"),
            ("Says", "{'ids': list[int], str: anything}"),
            ("Unsaid", "{'ids': list[int], str: anything}"),
            ("Other", "{'ids': None | list[str], str: anything}"),
        ] {
            let class = namespace
                .get_item(name)
                .expect("the namespace answers")
                .expect("the class is in it");
            let (mut pool, mut defs) = (Pool::default(), Vec::new());
            let schema = build_schema(&class, &mut pool, &mut defs)
                .unwrap_or_else(|error| panic!("{name} did not build: {error}"));
            assert_eq!(
                render(py, &schema, pool.items(), &defs).expect("it renders"),
                wanted,
                "{name}"
            );
        }
    });
}

/// A generic class written bare is itself with its own defaults, whatever
/// parameters the class or the alias naming it binds: a module's classes share
/// one `TypeVar`, and each has it for its own.
#[test]
fn a_class_written_bare_takes_no_argument_of_the_class_that_names_it() {
    Python::attach(|py| {
        let namespace = namespace(py).expect("the corpus namespace builds");
        py.run(
            c"import typing\n\
              T = typing.TypeVar('T')\n\
              class Box(typing.TypedDict, typing.Generic[T]):\n\
              \x20   a: T\n\
              class Holds(typing.TypedDict, typing.Generic[T]):\n\
              \x20   x: Box\n\
              class Applies(typing.TypedDict, typing.Generic[T]):\n\
              \x20   x: Box[T]\n",
            Some(&namespace),
            None,
        )
        .expect("the corpus classes define");
        let read = |expression: &str| {
            let class = py
                .eval(
                    &CString::new(expression).expect("no interior nul"),
                    Some(&namespace),
                    None,
                )
                .expect("the class is there");
            let (mut pool, mut defs) = (Pool::default(), Vec::new());
            build_schema(&class, &mut pool, &mut defs)
                .map(|schema| render(py, &schema, pool.items(), &defs).expect("it renders"))
                .map_err(|refusal| refusal.to_string())
        };
        assert_eq!(
            read("Applies[int]").as_deref(),
            Ok("{'x': {'a': int, str: anything}, str: anything}")
        );
        let refusal = read("Holds[int]").expect_err("a bare generic class names no one type");
        assert!(refusal.contains("Box is generic in T"), "{refusal}");
        // Unapplied, it is still `Box` that lacks its argument; and an argument
        // naming a variable is one, though nothing says what it stands for.
        for (expression, unsaid) in [("Holds", "Holds is"), ("Applies[list[T]]", "Applies is")] {
            let refusal = read(expression).expect_err("a type variable names no one type");
            assert!(!refusal.contains(unsaid), "{expression}: {refusal}");
        }
        if Since(13).met(py) {
            py.run(
                c"D = typing.TypeVar('D', default=str)\n\
                  class Plain(typing.TypedDict, typing.Generic[D]):\n\
                  \x20   a: D\n\
                  class Defaults(typing.TypedDict, typing.Generic[D]):\n\
                  \x20   x: Plain\n\
                  Alias = typing.TypeAliasType('Alias', Plain, type_params=(D,))\n",
                Some(&namespace),
                None,
            )
            .expect("the defaults define");
            assert_eq!(
                read("Defaults[int]").as_deref(),
                Ok("{'x': {'a': str, str: anything}, str: anything}")
            );
            assert_eq!(
                read("Alias[int]").as_deref(),
                Ok("{'a': str, str: anything}")
            );
        }
    });
}

/// A class is read through its declared fields, and what it declares is not
/// every annotation on it.
#[test]
fn a_class_is_read_through_what_it_declares() {
    Python::attach(|py| {
        let namespace = namespace(py).expect("the corpus namespace builds");
        py.run(
            &CString::new(
                "import dataclasses, typing\n\
                 @dataclasses.dataclass\n\
                 class Point:\n\
                 \x20   x: int\n\
                 \x20   tag: typing.ClassVar[str] = 'p'\n\
                 class Row(typing.TypedDict):\n\
                 \x20   name: str\n\
                 \x20   note: typing.NotRequired[int]\n",
            )
            .expect("a source with no interior nul"),
            Some(&namespace),
            None,
        )
        .expect("the corpus classes define");
        for (name, wanted) in [
            // The `ClassVar` annotates the class rather than an instance, so
            // it is not a field of the record the instances hold.
            ("Point", "Point"),
            // A `TypedDict` is a record, open as the typing spec defines
            // one, and `NotRequired` marks the key rather than its type.
            ("Row", "{'name': str, 'note?': int, str: anything}"),
        ] {
            let annotation = namespace
                .get_item(name)
                .expect("the namespace answers")
                .expect("the class is in it");
            let mut pool = Pool::default();
            let mut defs = Vec::new();
            let schema = build_schema(&annotation, &mut pool, &mut defs)
                .unwrap_or_else(|error| panic!("{name} did not build: {error}"));
            assert_eq!(
                render(py, &schema, pool.items(), &defs).expect("it renders"),
                wanted,
                "{name}"
            );
        }
    });
}
/// A qualifier states required-ness only from the outside of the hint.
///
/// `qualified_required` walks a hint outward-in, unwrapping the qualifiers that
/// carry no answer of their own -- `ReadOnly[NotRequired[T]]` is legal -- and
/// stopping at anything else. The stop is what this pins. A form that is *not*
/// a field qualifier ends the search whatever it wraps, so `list[Required[int]]`
/// says nothing about its key: the `Required` inside it qualifies the list's
/// element position, where required-ness has no meaning, and reading it as the
/// field's would make a key required because of the shape of its value.
///
/// Written against the walk rather than through a `TypedDict`, because the
/// distinction is one step of the walk and a class would reach it only if the
/// spec allowed the spelling. The unqualified rows are the other direction: a
/// hint that never reaches a qualifier answers `None` by running out, not by
/// stopping early, and a search that stopped at the wrong sign would swap them.
#[test]
fn a_qualifier_states_required_ness_only_from_the_outside() {
    Python::attach(|py| {
        let namespace = namespace(py).expect("the namespace builds");
        let answer = |expression: &str| {
            let hint = py
                .eval(
                    &CString::new(expression).expect("no interior nul"),
                    Some(&namespace),
                    None,
                )
                .unwrap_or_else(|error| panic!("{expression} does not evaluate: {error}"));
            qualified_required(&hint).expect("the walk answers").0
        };
        for (expression, wanted) in [
            // Not stated: nothing here is a field qualifier.
            ("int", None),
            ("list[int]", None),
            ("typing.Annotated[int, 1]", None),
            // Stated, and read.
            ("typing.Required[int]", Some(true)),
            ("typing.NotRequired[int]", Some(false)),
            // Stated behind a qualifier that carries no answer of its own.
            ("typing.Required[typing.Annotated[int, 1]]", Some(true)),
            // The one the walk must not read through: `list` is not a field
            // qualifier, so the search ends at it and never sees the
            // `Required` it holds.
            ("list[typing.Required[int]]", None),
            // `Annotated` carries no answer of its own either, and what it
            // annotates may be the qualifier.
            ("typing.Annotated[typing.NotRequired[int], 1]", Some(false)),
            ("typing.Annotated[typing.Required[int], 1]", Some(true)),
            ("dict[str, typing.NotRequired[int]]", None),
            // A qualifier nested in itself says once what it says twice.
            ("typing.Required[typing.Required[int]]", Some(true)),
            ("typing.NotRequired[typing.NotRequired[int]]", Some(false)),
        ] {
            assert_eq!(answer(expression), wanted, "{expression}");
        }
        // And the walk reads on below the first that answers, so the opposite
        // one under it is found, through an `Annotated` between, and refused.
        for expression in [
            "typing.Required[typing.NotRequired[int]]",
            "typing.NotRequired[typing.Required[int]]",
            "typing.Required[typing.Annotated[typing.NotRequired[int], 1]]",
        ] {
            let hint = py
                .eval(
                    &CString::new(expression).expect("no interior nul"),
                    Some(&namespace),
                    None,
                )
                .expect(expression);
            assert!(qualified_required(&hint).is_err(), "{expression}");
        }
    });
}

/// A form `typing_extensions` spells with an object of its own reads as its
/// `typing` spelling does: an alias its aliased type, `ReadOnly` the type it
/// qualifies, and `Unpack` a tuple's tail. The forms every supported release
/// spells in `typing` are `typing`'s own objects there -- `Any` the top,
/// `Never` the bottom, a presence qualifier the type it qualifies, and `Self` a
/// construct to refuse.
///
/// The module is the installed one where there is one. The corpora run on an
/// interpreter's own standard library, so where there is none a stand-in
/// carries the spellings the frontend asks for, under the module's name, for as
/// long as the row builds.
#[test]
fn a_typing_extensions_form_reads_as_its_typing_spelling() {
    Python::attach(|py| {
        let namespace = namespace(py).expect("the corpus namespace builds");
        py.run(
            c"import sys, types\n\
              try:\n\
              \x20   import typing_extensions as extensions\n\
              \x20   stand_in = False\n\
              except ImportError:\n\
              \x20   extensions = types.ModuleType('typing_extensions')\n\
              \x20   class _SpecialForm:\n\
              \x20       pass\n\
              \x20   class TypeAliasType:\n\
              \x20       def __init__(self, name, value):\n\
              \x20           self.__name__ = name\n\
              \x20           self.__value__ = value\n\
              \x20           self.__type_params__ = ()\n\
              \x20   for name in ('Any', 'Never', 'Self', 'Required', 'NotRequired'):\n\
              \x20       setattr(extensions, name, getattr(typing, name))\n\
              \x20   for name in ('ReadOnly', 'Unpack'):\n\
              \x20       setattr(extensions, name, _SpecialForm())\n\
              \x20   extensions._SpecialForm = _SpecialForm\n\
              \x20   extensions.TypeAliasType = TypeAliasType\n\
              \x20   sys.modules['typing_extensions'] = extensions\n\
              \x20   stand_in = True\n\
              def qualified(form, *args):\n\
              \x20   return typing._GenericAlias(form, args)\n",
            Some(&namespace),
            None,
        )
        .expect("the module or its stand-in is in place");
        let schema_of = |expression: &str| -> PyResult<Schema> {
            let form = py.eval(&CString::new(expression)?, Some(&namespace), None)?;
            build_schema(&form, &mut Pool::default(), &mut Vec::new())
        };
        let read = |expression: &str| schema_of(expression).expect(expression);
        assert_eq!(read("extensions.Any"), Schema::ANY);
        assert_eq!(read("extensions.Never"), Schema::Nothing);
        let ints = Schema::list(SeqShape::homogeneous(Schema::Int));
        assert_eq!(read("extensions.TypeAliasType('Ints', list[int])"), ints);
        for qualifier in ["Required", "NotRequired", "ReadOnly"] {
            assert_eq!(
                read(&format!("qualified(extensions.{qualifier}, int)")),
                Schema::Int,
                "{qualifier}"
            );
        }
        // And the two that say whether the key is required say it, alone and
        // behind the qualifier that says nothing.
        for (expression, wanted) in [
            ("qualified(extensions.Required, int)", Some(true)),
            ("qualified(extensions.NotRequired, int)", Some(false)),
            (
                "qualified(extensions.ReadOnly, qualified(extensions.NotRequired, int))",
                Some(false),
            ),
        ] {
            let hint = py
                .eval(
                    &CString::new(expression).expect("no interior nul"),
                    Some(&namespace),
                    None,
                )
                .expect(expression);
            assert_eq!(
                qualified_required(&hint).expect(expression).0,
                wanted,
                "{expression}"
            );
        }
        assert_eq!(
            read("tuple[int, qualified(extensions.Unpack, tuple[str, ...])]"),
            Schema::tuple(SeqShape::prefix_tail([Schema::Int], Schema::Str)),
        );
        // An element whose origin is a form, or a class, is no `Unpack`: it is
        // read as an element, and only the tail is spliced.
        assert_eq!(
            read(
                "tuple[typing.Literal[1], list[int], qualified(extensions.Unpack, tuple[str, ...])]"
            ),
            Schema::tuple(SeqShape::prefix_tail(
                [read("typing.Literal[1]"), ints.clone()],
                Schema::Str
            )),
        );
        assert!(
            schema_of("extensions.Self")
                .is_err_and(|err| err.is_instance_of::<PyNotImplementedError>(py)),
            "Self is a construct, not a value"
        );
        // The top and the bottom are forms in a `Literal`, as in `typing`.
        for form in ["Any", "Never"] {
            let refused = schema_of(&format!("typing.Literal[extensions.{form}]"));
            assert!(
                refused.is_err_and(|err| err.to_string().contains("a constant")),
                "{form}"
            );
        }
        py.run(
            c"if stand_in:\n    del sys.modules['typing_extensions']\n",
            Some(&namespace),
            None,
        )
        .expect("the stand-in is gone");
    });
}

/// A generic alias written bare and unpacked into a tuple is refused for the
/// parameter it leaves without a default, as one written bare outside a
/// tuple is: its value names a type variable no argument binds.
#[test]
fn a_bare_generic_alias_unpacked_names_its_unbound_parameter() {
    Python::attach(|py| {
        if !Since(12).met(py) {
            return;
        }
        let unpacked = "(lambda ns: (exec('type Tail[T] = tuple[T, ...]', ns), \
                        tuple[int, typing.Unpack[ns['Tail']]])[1])({})";
        let refused = built(py, unpacked).expect_err("the parameter has no default");
        assert!(refused.to_string().contains("has no default"), "{refused}");
    });
}

/// A presence qualifier under an `Annotated` stays under it. A field is built
/// from the hint below the qualifiers at its top alone, so the alias keeps the
/// marker it carries, and a qualifier at the top is taken off above one.
#[test]
fn a_qualifier_under_an_annotated_keeps_its_marker() {
    Python::attach(|py| {
        let record = built(
            py,
            "typing.TypedDict('Row', {'a': typing.Annotated[typing.NotRequired[int], at.Ge(0)], \
             'b': typing.NotRequired[typing.Annotated[int, at.Ge(1)]]})",
        )
        .expect("the record builds");
        assert!(record.contains("'a?': Annotated[int, Ge(0)]"), "{record}");
        assert!(record.contains("'b?': Annotated[int, Ge(1)]"), "{record}");
    });
}

/// A field is built from the hint below the qualifiers at its top, each of
/// which holds one argument. A qualifier holding two is handed on whole, for the
/// builder to refuse rather than read as its first, and an `Annotated` is
/// handed on with what it annotates.
///
/// Written against the walk, because the builder reads a qualifier as the type
/// it wraps: a record reads the same set from either hint, and only the hint
/// handed on tells them apart.
#[test]
fn a_field_is_built_from_the_hint_below_its_top_qualifiers() {
    Python::attach(|py| {
        let namespace = namespace(py).expect("the namespace builds");
        let eval = |expression: &str| {
            py.eval(
                &CString::new(expression).expect("no interior nul"),
                Some(&namespace),
                None,
            )
            .unwrap_or_else(|error| panic!("{expression} does not evaluate: {error}"))
        };
        let two = "typing._GenericAlias(typing.NotRequired, (int, str))";
        for (expression, wanted) in [
            ("int", "int"),
            ("typing.NotRequired[int]", "int"),
            ("typing.Required[typing.Required[int]]", "int"),
            (
                "typing.NotRequired[typing.Annotated[int, 1]]",
                "typing.Annotated[int, 1]",
            ),
            (
                "typing.Annotated[typing.NotRequired[int], 1]",
                "typing.Annotated[typing.NotRequired[int], 1]",
            ),
            (two, two),
        ] {
            let below = qualified_required(&eval(expression)).expect(expression).1;
            assert!(
                below.eq(eval(wanted)).expect("the hints compare"),
                "{expression}: {below}"
            );
        }
    });
}

/// An optional attribute reads what `getattr_opt` reads, on every kind of
/// object a build asks one of: a class that has the name, one that lacks it,
/// one holding `None` there, a class whose metaclass answers every name, one
/// whose metaclass refuses every name with `AttributeError` and one whose
/// metaclass raises something else, and an object that is no class.
///
/// On 3.12 a class is asked through the builtin `getattr` with a sentinel, so
/// what the two readings share is the whole of the claim: the same object,
/// the same absence, the same error.
#[test]
fn an_optional_attribute_reads_what_getattr_opt_reads() {
    Python::attach(|py| {
        let module = PyModule::from_code(
            py,
            c"class Has:\n\
              \x20   name = 1\n\
              class Lacks:\n\
              \x20   pass\n\
              class HoldsNone:\n\
              \x20   name = None\n\
              class Answers(type):\n\
              \x20   def __getattr__(cls, name):\n\
              \x20       return name\n\
              class AnswersAll(metaclass=Answers):\n\
              \x20   pass\n\
              class Refuses(type):\n\
              \x20   def __getattr__(cls, name):\n\
              \x20       raise AttributeError(name)\n\
              class RefusesAll(metaclass=Refuses):\n\
              \x20   pass\n\
              class Raises(type):\n\
              \x20   def __getattr__(cls, name):\n\
              \x20       raise ValueError(name)\n\
              class RaisesAll(metaclass=Raises):\n\
              \x20   pass\n\
              instance = Has()\n",
            c"optional.py",
            c"optional",
        )
        .expect("the module compiles");
        let name = intern!(py, "name");
        for object in [
            "Has",
            "Lacks",
            "HoldsNone",
            "AnswersAll",
            "RefusesAll",
            "RaisesAll",
            "instance",
        ] {
            let held = module.getattr(object).expect("the object");
            match (optional_attribute(&held, name), held.getattr_opt(name)) {
                (Ok(ours), Ok(theirs)) => assert_eq!(
                    ours.as_ref().map(Bound::as_ptr),
                    theirs.as_ref().map(Bound::as_ptr),
                    "{object} reads one attribute"
                ),
                (Err(ours), Err(theirs)) => assert!(
                    ours.get_type(py).is(theirs.get_type(py)),
                    "{object} raises one error"
                ),
                (ours, theirs) => panic!("{object} reads {ours:?} against {theirs:?}"),
            }
        }
    });
}

/// A module the release lacks reads as missing, and any other error importing
/// one is the caller's: the special forms are read once a process, and a
/// signal folded into a missing module would be kept as one.
#[test]
fn a_module_that_raises_on_import_is_raised_rather_than_missing() {
    Python::attach(|py| {
        assert!(
            optional_module(py, "valgebra_no_such_module")
                .expect("a missing module is no error")
                .is_none()
        );
        let finder = PyModule::from_code(
            py,
            c"class Raising:\n\
              \x20   def find_spec(self, name, path=None, target=None):\n\
              \x20       if name == 'valgebra_raising_module':\n\
              \x20           raise RuntimeError('raised')\n\
              \x20       return None\n\
              raising = Raising()\n",
            c"raising_finder.py",
            c"raising_finder",
        )
        .expect("the module compiles")
        .getattr("raising")
        .expect("the finder");
        let meta_path = py
            .import("sys")
            .and_then(|sys| sys.getattr("meta_path"))
            .expect("sys.meta_path");
        // Last: a module no other finder holds reaches it, and a lookup another
        // test runs meanwhile meets the finders ahead of it where they stand.
        // One put first shifts the list under that lookup's loop as it leaves,
        // and the loop steps past `itertools`'s own finder.
        meta_path
            .call_method1("append", (&finder,))
            .expect("the finder goes last");
        let raised = optional_module(py, "valgebra_raising_module");
        meta_path
            .call_method1("remove", (&finder,))
            .expect("the finder leaves");
        let raised = raised.expect_err("an error that is not ImportError is raised");
        assert!(raised.is_instance_of::<pyo3::exceptions::PyRuntimeError>(py));
    });
}

rusty_fork_test! {
    /// `typing.Unpack` splices a tuple's tail in a process that never loaded
    /// `typing_extensions`, where only `typing`'s spelling can answer.
    ///
    /// `is_unpack_origin` asks `typing`'s form or the module's, and the module
    /// is held once it is found loaded (`extensions` in `build.rs`), so in a
    /// process where an earlier test imported it either half answers. This row
    /// runs in a process of its own, which nothing has imported it into.
    #[test]
    fn typing_unpack_reads_where_typing_extensions_was_never_loaded() {
        Python::attach(|py| {
            let loaded = py
                .import("sys")
                .and_then(|sys| sys.getattr("modules"))
                .and_then(|modules| modules.contains("typing_extensions"))
                .expect("sys.modules answers");
            assert!(!loaded, "nothing in this process imported typing_extensions");
            let form = py
                .eval(
                    c"tuple[int, __import__('typing').Unpack[tuple[str, ...]]]",
                    None,
                    None,
                )
                .expect("the form evaluates");
            assert_eq!(
                build_schema(&form, &mut Pool::default(), &mut Vec::new())
                    .expect("the form builds"),
                Schema::tuple(SeqShape::prefix_tail([Schema::Int], Schema::Str)),
            );
        });
    }
}

/// Two keys of a dict display that build one key schema are refused, as two
/// keys that are one field name are, and two keys of two schemas build two
/// clauses.
#[test]
fn a_key_schema_written_twice_is_refused() {
    Python::attach(|py| {
        let refused = built(py, "{int: str, typing.NewType('U', int): bytes}")
            .expect_err("two keys build one key schema");
        assert!(
            refused.to_string().contains("build one key schema"),
            "{refused}"
        );
        assert!(built(py, "{int: str, str: bytes}").is_ok());
    });
}

/// A class's name stands for its atom beside a declaration only where the name
/// builds that pair. A dataclass and a named tuple print as their names, and so
/// does `instance_of(C)` met with the very record `C` declares; a class met with
/// a shape or a record it does not declare prints whole, since its name alone
/// reads back as more than the meet admits. A generic class applied prints
/// whole too: its name is refused where a field needs the argument.
#[test]
fn a_class_names_only_the_pair_its_name_builds() {
    Python::attach(|py| {
        let module = PyModule::from_code(
            py,
            c"import dataclasses, typing\n\
              T = typing.TypeVar('T')\n\
              @dataclasses.dataclass\n\
              class Point:\n\
              \x20   x: int\n\
              @dataclasses.dataclass\n\
              class Box(typing.Generic[T]):\n\
              \x20   x: T\n\
              IntBox = Box[int]\n\
              class Pair(typing.NamedTuple):\n\
              \x20   a: int\n\
              class Plain:\n\
              \x20   pass\n",
            c"render_pairs.py",
            c"render_pairs",
        )
        .expect("the classes define");
        let mut pool = Pool::default();
        let mut defs = Vec::new();
        let mut build = |name: &str| {
            let annotation = module.getattr(name).expect("the class is defined");
            build_schema(&annotation, &mut pool, &mut defs).expect("the class builds")
        };
        let (point, pair, plain, int_box) = (
            build("Point"),
            build("Pair"),
            build("Plain"),
            build("IntBox"),
        );
        let (point_class, point_record) = point.object_class().expect("a dataclass is a pair");
        let (pair_class, _) = pair.object_class().expect("a named tuple is a pair");
        let named_str = Schema::attr_record(vec![valgebra_core::Attribute {
            name: "x".into(),
            schema: Schema::Str,
        }]);
        for (schema, wanted) in [
            (point.clone(), "Point"),
            (pair.clone(), "Pair"),
            (
                Schema::meet([Schema::Instance(point_class), point_record.clone()]),
                "Point",
            ),
            (
                Schema::meet([plain.clone(), point_record.clone()]),
                "intersection(Plain, object(x=int))",
            ),
            (
                Schema::meet([plain, Schema::list(SeqShape::homogeneous(Schema::Int))]),
                "intersection(list[int], Plain)",
            ),
            (
                Schema::meet([Schema::Instance(point_class), named_str]),
                "intersection(instance_of(Point), object(x=str))",
            ),
            (
                Schema::meet([
                    Schema::Instance(pair_class),
                    Schema::tuple(SeqShape::fixed([Schema::Bool])),
                ]),
                "intersection(tuple[bool], instance_of(Pair))",
            ),
            (int_box, "intersection(instance_of(Box), object(x=int))"),
        ] {
            assert_eq!(
                render(py, &schema, pool.items(), &defs).expect("it renders"),
                wanted
            );
        }
    });
}

/// The marker cache keeps the types it reads up to its bound and no further:
/// a program building a marker class per call grows it to
/// [`MAX_MARKER_TYPES`] and stops there, each type past it read afresh.
#[test]
fn the_marker_cache_stops_at_its_bound() {
    Python::attach(|py| {
        let make = py.get_type::<pyo3::types::PyType>();
        for at in 0..=MAX_MARKER_TYPES {
            let class = make
                .call1((
                    format!("Marker{at}"),
                    pyo3::types::PyTuple::empty(py),
                    pyo3::types::PyDict::new(py),
                ))
                .unwrap();
            Probes::of(&class.call0().unwrap()).unwrap();
        }
        let held = CARRIED.get(py).expect("read").bind(py).len();
        assert_eq!(held, MAX_MARKER_TYPES);
    });
}
