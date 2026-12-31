use std::ffi::CString;

use pyo3::types::PyDict;
use valgebra_core::{DefIx, Field, Openness};

use super::*;
use crate::build::Pool;

/// Read `expressions` into schemas over one pool. Branches joined by ` or ` are a union,
/// which two dict literals have no operator for.
fn built(py: Python<'_>, expressions: &[&str]) -> (Vec<Schema>, Vec<Py<PyAny>>) {
    let namespace = PyDict::new(py);
    for module in ["typing", "types", "re", "decimal"] {
        namespace
            .set_item(module, py.import(module).unwrap())
            .unwrap();
    }
    // A double for the constraint vocabulary, whose module is what a constraint is read
    // off; the embedded interpreter may not have it. Two classes, one `type` made and one
    // whose metaclass answers `isinstance` itself.
    py.run(
        c"class marker(types.SimpleNamespace): pass
marker.__module__ = 'annotated_types'
class Plain: pass
class Asks(type):
    def __instancecheck__(cls, value): return True
class Hooked(metaclass=Asks): pass
def of(base, **kept): return typing.Annotated[base, *(marker(**{k: v}) for k, v in kept.items())]
Any = typing.Any
Literal = typing.Literal
",
        Some(&namespace),
        None,
    )
    .unwrap();
    let mut pool = Pool::default();
    let mut definitions = Vec::new();
    let schemas = expressions
        .iter()
        .map(|expression| {
            let branches: Vec<Schema> = expression
                .split(" or ")
                .map(|branch| {
                    let annotation = py
                        .eval(&CString::new(branch).unwrap(), Some(&namespace), None)
                        .unwrap_or_else(|error| panic!("{branch} does not evaluate: {error}"));
                    crate::build::build_schema(&annotation, &mut pool, &mut definitions)
                        .unwrap_or_else(|error| panic!("{branch} does not build: {error}"))
                })
                .collect();
            Schema::union(branches)
        })
        .collect();
    (schemas, pool.into_items())
}

/// The value found of `subject` outside `supertype`, each walk agreeing, as it reads.
fn read(
    py: Python<'_>,
    subject: &Schema,
    supertype: &Schema,
    literals: &[Py<PyAny>],
    definitions: &[Schema],
) -> Option<String> {
    let oracle = PoolRelations::new(py, literals, definitions);
    let value = a_value_outside(py, &oracle, subject, supertype, literals, definitions).unwrap()?;
    let shown = value.repr().unwrap().to_string();
    assert!(
        oracle.finds_outside(subject, supertype, &value),
        "{shown} is no value of the difference"
    );
    Some(shown)
}

/// [`read`] over two annotations.
fn outside(py: Python<'_>, subject: &str, supertype: &str) -> Option<String> {
    let (schemas, literals) = built(py, &[subject, supertype]);
    read(py, &schemas[0], &schemas[1], &literals, &[])
}

/// Every row is a pair and the value found, which both walks put in the difference.
fn holds(rows: &[(&str, &str, Option<&str>)]) {
    Python::attach(|py| {
        for (subject, supertype, value) in rows {
            assert_eq!(
                outside(py, subject, supertype).as_deref(),
                *value,
                "{subject} outside {supertype}"
            );
        }
    });
}

/// A reading says of each goal whether it was read, on the side it was read on and for the
/// constraint it was read of, whatever else was read and in whatever order.
#[test]
fn a_reading_tells_the_goals_it_has_read() {
    let schema = Schema::Int;
    let goal = |(number, side)| Goal {
        number,
        schema: &schema,
        side,
    };
    let every: Vec<_> = [0, 1, 31, 32, 33, 64, 300]
        .into_iter()
        .flat_map(|number| {
            [
                Side::Inside,
                Side::Outside,
                Side::Breaks(0),
                Side::Breaks(1),
            ]
            .map(|side| (number, side))
        })
        .collect();
    for order in [every.clone(), every.iter().rev().copied().collect()] {
        let mut read = Goals::default();
        for (at, one) in order.iter().enumerate() {
            read.push(goal(*one));
            for (place, other) in order.iter().enumerate() {
                let held = read.contains(&goal(*other));
                assert_eq!(held, place <= at, "{} beside {}", other.0, one.0);
            }
        }
        let listed: Vec<_> = read.listed.iter().map(Goal::key).collect();
        assert!(listed == order, "the goals are kept in the order read");
        let bits: u32 = read.held.iter().map(|word| word.count_ones()).sum();
        assert_eq!(
            (read.held.len(), bits),
            (300 / 32 + 1, 2 * 7),
            "a word holds both sides of thirty-two schemas"
        );
    }
}

// THEORY: semantic-subtyping
/// A scalar is found of each kind the supertype lacks, and at or beside what the
/// supertype's constants, bounds, steps, lengths and patterns name.
#[test]
fn a_scalar_is_found_beside_what_the_goals_name() {
    holds(&[
        ("int", "str", Some("0")),
        ("int | None", "int", Some("None")),
        ("int", "bool", Some("0")),
        ("bool", "int", None),
        ("bool", "Literal[False]", Some("True")),
        ("bytes", "Literal[b'']", Some("b'a'")),
        ("str", "Literal['', 'a', '0', '\\n', 'bb']", Some("'bba'")),
        ("Literal[3, 'x']", "int", Some("'x'")),
        ("Literal[3]", "int", None),
        ("int", "Literal[0, 1, -1, 2]", Some("-2")),
        ("int", "of(int, ge=0)", Some("-1")),
        ("of(int, ge=7)", "of(int, gt=7)", Some("7")),
        ("of(int, gt=7, lt=10)", "Literal[8]", Some("9")),
        (
            "of(int, ge=10**20)",
            "of(int, ge=10**20 + 1)",
            Some("100000000000000000000"),
        ),
        ("of(int, ge=0.5)", "of(int, ge=2)", Some("1")),
        ("of(float, ge=1.0)", "of(float, gt=1.0)", Some("1.0")),
        ("float", "of(float, le=float('inf'))", Some("nan")),
        (
            "of(float, gt=1.0)",
            "of(float, ge=1.5)",
            Some("1.0000000000000002"),
        ),
        (
            "of(str, max_length=5)",
            "of(str, max_length=4)",
            Some("'aaaaa'"),
        ),
        (
            "of(str, min_length=2)",
            "of(str, min_length=3)",
            Some("'aa'"),
        ),
        (
            "typing.Annotated[str, re.compile('^(?:circle|abcdef|x)$')]",
            "typing.Annotated[str, re.compile('^(?:abcdef|circle)$')]",
            Some("'x'"),
        ),
        (
            "typing.Annotated[str, re.compile('[a-z]+'), re.compile('ab|cd|e'), re.compile('cd|ab|e|f')]",
            "Literal['ab', 'cd']",
            Some("'e'"),
        ),
        (
            "typing.Annotated[str, re.compile('ab|cd')]",
            "typing.Annotated[str, re.compile('cd|ab|e')]",
            None,
        ),
        (
            "typing.Annotated[str, re.compile('[b-d]+[0-9]')]",
            "of(str, max_length=1)",
            Some("'b0'"),
        ),
    ]);
}

/// Where no text written for one goal alone is on the side of each, a shortest one is read
/// of them all at once: one of two patterns that is in neither of two others, one no
/// length leaves to the short words, and one past the constants left out.
#[test]
fn a_text_is_read_of_every_goal_at_once() {
    let letters = "typing.Annotated[str, re.compile('[a-z]+')]";
    let but = |patterns: &str| format!("typing.Annotated[str, re.compile('{patterns}')]");
    holds(&[
        (letters, &but("[a-z]{1,3}"), Some("'aaaa'")),
        (letters, &but("[a-m]+|[n-z]+"), Some("'an'")),
        (
            letters,
            &format!("{} or {}", but("[a-m]+"), but("[n-z]+")),
            Some("'an'"),
        ),
        (
            "typing.Annotated[str, re.compile('[a-z]+'), re.compile('.*[0-9a]b')]",
            "None",
            Some("'ab'"),
        ),
        (
            "typing.Annotated[str, re.compile('[a-c]{2}')]",
            "Literal['aa', 'ab']",
            Some("'ac'"),
        ),
        (letters, &but("[a-z]+[a-z]*"), None),
    ]);
}

/// Where no table is built the texts are the ones the patterns write: every word of a list,
/// the longest among them, and a guess at a text of a pattern past the build's limit.
#[test]
fn a_text_is_found_where_no_table_is_built() {
    let listing = |numbers: std::ops::Range<u32>| {
        let each: Vec<String> = numbers.map(|number| format!("w{number:07x}y")).collect();
        let words = each.join("|");
        format!("typing.Annotated[str, re.compile('^(?:{words})$')]")
    };
    holds(&[
        (&listing(0..3000), &listing(0..2999), Some("'w0000bb7y'")),
        (&listing(0..2999), &listing(0..3000), None),
        (
            r"typing.Annotated[str, re.compile(r'(?:\w{3,4})+')]",
            "None",
            Some("'000'"),
        ),
        (
            "typing.Annotated[str, re.compile('^(?:000|aaaaa)$')]",
            r"typing.Annotated[str, re.compile(r'(?:\w{3,4})+')]",
            Some("'aaaaa'"),
        ),
    ]);
}

/// A number held to several steps is a multiple of them all, and half a step stands
/// outside a wider one.
#[test]
fn a_number_is_found_of_every_step_at_once() {
    holds(&[
        (
            "of(of(int, multiple_of=64), multiple_of=81)",
            "of(int, multiple_of=10368)",
            Some("5184"),
        ),
        (
            "of(int, multiple_of=6, ge=20)",
            "of(int, multiple_of=4)",
            Some("30"),
        ),
        (
            "of(float, multiple_of=0.5)",
            "of(float, multiple_of=1.0)",
            Some("0.5"),
        ),
        ("of(int, multiple_of=4)", "of(int, multiple_of=2)", None),
    ]);
    assert_eq!(common_multiple(4, 6), Some(12));
    assert_eq!(common_multiple(1, 9), Some(9));
    assert_eq!(common_multiple(4, -6), Some(12));
    assert_eq!(common_multiple(i128::MAX, 2), None);
}

/// A text is grown to a length at either end, so a pattern ending otherwise than it
/// repeats is met.
#[test]
fn a_text_is_grown_to_a_length_at_either_end() {
    holds(&[
        (
            "typing.Annotated[str, re.compile('a+0'), marker(min_length=4)]",
            "Literal['b']",
            Some("'aaa0'"),
        ),
        (
            "typing.Annotated[str, re.compile('0a+'), marker(min_length=4)]",
            "Literal['b']",
            Some("'0aaa'"),
        ),
    ]);
}

/// The steps bound the letters a search writes: one text of any length they pay for is
/// found, and a longer one is not written and spends none of them, so another part is still
/// broken instead. Two fields, since the parts are weighed in one order or the other.
#[test]
fn a_text_is_as_long_as_the_steps_pay_for() {
    let most = (DIFFERENCE_STEPS - 64) * LETTERS_A_STEP;
    let past = DIFFERENCE_STEPS * LETTERS_A_STEP;
    Python::attach(|py| {
        let of_length = |length: usize| {
            let subject = format!("of(str, min_length={length})");
            outside(py, &subject, "Literal['b']").map(|text| text.len() - 2)
        };
        assert_eq!(of_length(most), Some(most));
        assert_eq!(of_length(past), None);
        for (long, short) in [("a", "b"), ("b", "a")] {
            let subject = format!("{{'{long}': str, '{short}': int}}");
            let supertype = format!("{{'{long}': of(str, max_length={past}), '{short}': str}}");
            let found = outside(py, &subject, &supertype);
            assert!(found.is_some(), "{subject} outside {supertype}");
        }
    });
}

/// A field a short text is a value of writes none to the length it names.
#[test]
fn a_text_is_grown_only_where_no_short_one_is_a_value() {
    Python::attach(|py| {
        let spent = |subject: &str| {
            let (schemas, literals) = built(py, &[subject, "Literal['b']"]);
            let oracle = PoolRelations::new(py, &literals, &[]);
            let search = Search::new(py, &oracle, &literals, &[], DIFFERENCE_STEPS);
            let goals = vec![search.outside(&schemas[1]), search.inside(&schemas[0])];
            assert!(search.met(goals, DIFFERENCE_DEPTH).unwrap().is_some());
            DIFFERENCE_STEPS - search.left.get()
        };
        assert_eq!(
            spent("of(str, max_length=30_000)"),
            spent("of(str, max_length=3)")
        );
        let (long, short) = (
            spent("of(str, min_length=30_000)"),
            spent("of(str, min_length=3)"),
        );
        assert_eq!(long - short, 30_000 / LETTERS_A_STEP);
    });
}

/// A text is grown after its last letter, then before its first where the two differ, each
/// for its letters and the asking, and a length the steps left do not pay for spends none:
/// 128 letters are three steps. Asked of the growing alone, since the text read of all the
/// goals at once answers for it.
#[test]
fn a_text_is_grown_at_each_end_once() {
    Python::attach(|py| {
        let grown = |subject: &str, text: &str, left: usize| {
            let (schemas, literals) = built(py, &[subject]);
            let oracle = PoolRelations::new(py, &literals, &[]);
            let search = Search::new(py, &oracle, &literals, &[], left);
            let goals = [search.inside(&schemas[0])];
            let found = search.grown(&goals, &[], &[String::new(), text.to_owned()]);
            let found = found.map(|value| value.extract::<String>().unwrap());
            (found, left - search.left.get())
        };
        let ending = |pattern: &str| {
            format!("typing.Annotated[str, re.compile('{pattern}'), marker(min_length=128)]")
        };
        let run = "a".repeat(127);
        let (after, before) = (format!("0{run}"), format!("{run}0"));
        assert_eq!(grown(&ending("0a+"), "0a", 64), (Some(after), 4));
        assert_eq!(grown(&ending("a+0"), "a0", 64), (Some(before), 8));
        assert_eq!(grown(&ending("b+"), "a", 64), (None, 4));
        assert_eq!(grown(&ending("a+"), "a", 5), (Some("a".repeat(128)), 4));
        assert_eq!(grown(&ending("a+"), "a", 3), (None, 0));
    });
}

/// The lengths a text is grown to are the bounds its goals keep and the first past each it
/// may break, each once, the shortest first, and none a goal it has to meet refuses.
#[test]
fn a_length_is_named_once_and_inside_the_ones_kept() {
    Python::attach(|py| {
        let named = |inside: &[&str], outside: &[&str]| {
            let (schemas, literals) = built(py, &[inside, outside].concat());
            let oracle = PoolRelations::new(py, &literals, &[]);
            let search = Search::new(py, &oracle, &literals, &[], DIFFERENCE_STEPS);
            let (held, missed) = schemas.split_at(inside.len());
            let held = held.iter().map(|schema| search.inside(schema));
            let missed = missed.iter().map(|schema| search.outside(schema));
            named_lengths(&held.chain(missed).collect::<Vec<_>>())
        };
        let up_to = |length: usize| format!("of(str, max_length={length})");
        let from = |length: usize| format!("of(str, min_length={length})");
        assert_eq!(named(&["str"], &["int"]), [] as [usize; 0]);
        assert_eq!(named(&[&up_to(9)], &[&up_to(8)]), [9]);
        assert_eq!(named(&[&up_to(9)], &[&up_to(5), &up_to(2)]), [3, 6, 9]);
        assert_eq!(named(&[&up_to(9)], &[&up_to(9)]), [9]);
        assert_eq!(named(&[&from(4)], &[&up_to(2), &from(7)]), [4, 6]);
        assert_eq!(named(&["str"], &[&from(0)]), [] as [usize; 0]);
    });
}

// THEORY: semantic-subtyping
/// A sequence or a set is found with one part outside, or of a size the supertype
/// refuses, and one part may fall outside several sequences.
#[test]
fn a_collection_is_found_by_one_part_or_by_its_size() {
    holds(&[
        ("list[int]", "tuple[int, ...]", Some("[]")),
        ("list[int | str]", "list[int]", Some("['']")),
        ("list[int]", "list[int]", None),
        ("tuple[int, str]", "tuple[int, int]", Some("(0, '')")),
        ("tuple[int, str]", "tuple[str, str]", Some("(0, '')")),
        ("tuple[int, str]", "tuple[int, str]", None),
        ("tuple[int, ...]", "tuple[int]", Some("()")),
        (
            "of(tuple[int, ...], min_length=1)",
            "tuple[int]",
            Some("(0, 0)"),
        ),
        (
            "of(list[int], max_length=3)",
            "of(list[int], max_length=2)",
            Some("[0, 0, 0]"),
        ),
        (
            "of(list[int], min_length=1)",
            "of(list[int], min_length=2)",
            Some("[0]"),
        ),
        (
            "of(list[int], min_length=2)",
            "of(list[int], min_length=2, max_length=3)",
            Some("[0, 0, 0, 0]"),
        ),
        (
            "tuple[int, ...]",
            "tuple[()] | tuple[int] | tuple[int, int, int] | tuple[int, int, int, int]",
            Some("(0, 0)"),
        ),
        (
            "list[int | str | None]",
            "list[int] | list[str]",
            Some("[None]"),
        ),
        ("list[int | str]", "list[int] | list[str]", Some("[0, '']")),
        ("set[int | str]", "set[int]", Some("{''}")),
        ("frozenset[int]", "set[int]", Some("frozenset()")),
        ("of(set[int], min_length=1)", "set[str]", Some("{0}")),
        ("of(set[int], min_length=2)", "set[str]", Some("{0, 1}")),
        (
            "of(set[int | str], max_length=1)",
            "set[int] | set[str]",
            None,
        ),
        ("set[int]", "set[int]", None),
        // The element outside is a list, which no set holds.
        ("set[list[int]]", "set[list[str]]", None),
    ]);
}

// THEORY: semantic-subtyping
/// A set a bound names is a value outside: the least of the sets holding it, and the
/// greatest of its own subsets. It is built of the kind asked, and one whose elements the
/// subject refuses gives way to a set built of its parts.
#[test]
fn a_set_a_bound_names_is_tried_as_the_value() {
    holds(&[
        ("of(set[int], ge={2})", "of(set[int], ge={1})", Some("{2}")),
        ("of(set[int], le={2})", "of(set[int], le={1})", Some("{2}")),
        (
            "of(frozenset[int], ge={2})",
            "of(frozenset[int], ge=frozenset({1}))",
            Some("frozenset({2})"),
        ),
        ("of(set[int], ge={1})", "of(set[int], gt={1})", Some("{1}")),
        (
            "of(set[str], le={1})",
            "of(set[str], min_length=1)",
            Some("set()"),
        ),
    ]);
}

// THEORY: semantic-subtyping
/// A dict is found by a key left out, an entry the record refuses, or its size; a key one
/// record needs left out is not given back as an entry another refuses.
#[test]
fn a_dict_is_found_by_a_key_or_an_entry() {
    holds(&[
        ("dict[str, int]", "{'a': int, str: int}", Some("{}")),
        (
            "{'a': int, str: int}",
            "{'a': str, str: int}",
            Some("{'a': 0}"),
        ),
        (
            "{'a': int, str: int}",
            "{'a': int}",
            Some("{'_0': 0, 'a': 0}"),
        ),
        (
            "{'_0': int, str: int}",
            "{'_0': int}",
            Some("{'_1': 0, '_0': 0}"),
        ),
        (
            "{'a': int, 'b?': str}",
            "{'a': int}",
            Some("{'b': '', 'a': 0}"),
        ),
        ("{'a': int}", "{'a': int, 'b?': str}", None),
        ("dict[int, int]", "dict[str, int]", Some("{0: 0}")),
        (
            "dict[int | str, int]",
            "{int: str, str: int}",
            Some("{0: 0}"),
        ),
        (
            "of(dict[str, int], min_length=2)",
            "dict[str, str]",
            Some("{'_0': 0, '_1': 0}"),
        ),
        (
            "{'a?': int, 'b?': int}",
            "{'a': int, 'b?': int} or {'a?': int, 'b': int}",
            Some("{}"),
        ),
        (
            "{'t': Literal['x', 'y'], 'v': int | str}",
            "{'t': Literal['x'], 'v': int} or {'t': Literal['y'], 'v': str}",
            Some("{'t': 'x', 'v': ''}"),
        ),
    ]);
    // Python 3.11's `Annotated` reads its base's `__module__`, which a record literal
    // does not carry, so a refined record is written from 3.12 on.
    if Python::attach(|py| py.version_info() >= (3, 12)) {
        holds(&[
            (
                "of({'a?': int, 'b?': int}, min_length=2)",
                "dict[str, str]",
                Some("{'a': 0, 'b': 0}"),
            ),
            ("of({'a': int}, min_length=2)", "dict[str, str]", None),
            // A list is no key of a dict.
            ("of(dict[list[int], int], min_length=1)", "None", None),
            (
                "of({'a': int, 'b': int}, max_length=1)",
                "dict[str, str]",
                None,
            ),
            (
                "of({'a?': int, 'b?': int}, min_length=1)",
                "{'a': int, 'b?': int} or {'a?': str, 'b?': int}",
                None,
            ),
        ]);
    }
}

// THEORY: semantic-subtyping
/// A dict and a set are filled to the least they hold with others of the keys and the
/// elements they take, each found apart from the ones held: words of a pattern, numbers,
/// and the words a pattern lists until none is left. A tuple is built once, so a second one
/// is not found, and `1` and `1.0` are one element.
#[test]
fn a_container_is_filled_with_parts_of_its_own() {
    let word = "typing.Annotated[str, re.compile('^[a-z]{2}$')]";
    let either = "typing.Annotated[str, re.compile('^(?:x|y)$')]";
    let filled = |shape: &str, least: usize, value: Option<&str>| {
        let subject = format!("of({shape}, min_length={least})");
        holds(&[(&subject, "None", value)]);
    };
    for (key, least, value) in [
        (word, 1, Some("{'aa': 0}")),
        (word, 3, Some("{'aa': 0, 'ab': 0, 'ac': 0}")),
        (either, 2, Some("{'x': 0, 'y': 0}")),
        (either, 3, None),
        ("int", 3, Some("{0: 0, 1: 0, -1: 0}")),
        ("float", 2, Some("{0.5: 0, 0.0: 0}")),
        // Past the numbers beside zero, the ones beside a number held.
        ("int", 6, Some("{0: 0, 1: 0, -1: 0, 2: 0, -2: 0, 3: 0}")),
        (
            "float",
            7,
            Some("{0.5: 0, 0.0: 0, 1.0: 0, -1.0: 0, 5e-324: 0, -5e-324: 0, 0.5000000000000001: 0}"),
        ),
        ("bytes", 3, Some("{b'': 0, b'a': 0, b'aa': 0}")),
        ("bool | None", 3, Some("{None: 0, False: 0, True: 0}")),
        ("bool", 3, None),
        ("tuple[int]", 1, Some("{(0,): 0}")),
        ("tuple[int]", 2, None),
    ] {
        filled(&format!("dict[{key}, int]"), least, value);
    }
    for (element, least, value) in [
        ("int", 3, Some("{0, 1, -1}")),
        ("Literal[1, 2, 3]", 1, Some("{1}")),
        ("Literal[1] | Literal[1.0]", 2, None),
        ("tuple[int]", 2, None),
    ] {
        filled(&format!("set[{element}]"), least, value);
    }
    // One element outside each set missed, and others beside them; one element outside
    // both is one of the two a set of two holds.
    holds(&[
        (
            "of(set[int | str], min_length=3)",
            "set[int] | set[str]",
            Some("{0, '', 1}"),
        ),
        (
            "of(set[Literal[1, 2, 3]], min_length=2)",
            "set[Literal[2]] | set[Literal[3]]",
            Some("{1, 2}"),
        ),
    ]);
}

// THEORY: semantic-subtyping
/// A container is filled within the steps. A value found apart from the ones held costs a
/// step for each of them, so a set of a few hundred words ends the search. One that comes
/// back equal to a value held, as a tuple does, ends the filling, and so does a key with no
/// value.
#[test]
fn a_container_is_filled_within_the_steps() {
    Python::attach(|py| {
        let spent = |shapes: &[&str]| {
            let (schemas, literals) = built(py, shapes);
            let subject = Schema::Intersection(schemas.into());
            let found = read(py, &subject, &Schema::NoneType, &literals, &[]);
            let spent = steps(py, &subject, &Schema::NoneType, &literals, &[]);
            (found.is_some(), spent)
        };
        let of_a_length = |length| spent(&[&format!("of(set[str], min_length={length})")]);
        let (few, many) = (of_a_length(64), of_a_length(256));
        assert!(few.0 && !many.0, "{few:?} {many:?}");
        assert_eq!(many.1, DIFFERENCE_STEPS);
        for (shapes, most) in [
            (&["of(dict[tuple[int], int], min_length=2)"][..], 15),
            (&["of(set[tuple[int]], min_length=2)"], 14),
            (&["of(dict[int, int], min_length=1)", "dict[int, str]"], 12),
        ] {
            let (found, spent) = spent(shapes);
            assert!(!found && spent <= most, "{shapes:?} spends {spent}");
        }
    });
}

// THEORY: semantic-subtyping
/// A key a dict is filled with is one every map held takes, under a value all of them hold
/// there, and none of the names the record leaves out.
#[test]
fn a_dict_is_filled_with_keys_every_map_takes() {
    Python::attach(|py| {
        let expressions = [
            "dict[typing.Annotated[str, re.compile('^[ab]{1,2}$')], int | str]",
            "{'a?': bytes, str: int}",
            "of(dict, min_length=2)",
            "None",
        ];
        let (schemas, literals) = built(py, &expressions);
        let both = Schema::Intersection(schemas[..3].to_vec().into());
        assert_eq!(
            read(py, &both, &schemas[3], &literals, &[]).as_deref(),
            Some("{'aa': 0, 'ab': 0}")
        );
    });
    let letters = "typing.Annotated[str, re.compile('^[abc]$')]";
    let subject = format!("of(dict[{letters}, int], min_length=2)");
    holds(&[(&subject, "{'a': int, str: int}", Some("{'b': 0, 'c': 0}"))]);
}

// THEORY: semantic-subtyping
/// A key is found that a clause of every map held takes and one clause of the record missed
/// does not, under a value any of the clauses that take it allows; `1` and `1.0` are one
/// key of a dict and two of a clause.
#[test]
fn a_key_is_found_where_the_clauses_part() {
    holds(&[
        ("{str: int}", "{Literal['b']: str, str: int}", None),
        // Of the keys a clause takes: one no clause of the record missed takes, one that
        // only the wider of two clauses takes, and one that only the last takes.
        (
            "{int | bytes | None: int}",
            "{int: int, None: int}",
            Some("{b'': 0}"),
        ),
        (
            "{int | None: Any}",
            "{int | None: int, None: Any}",
            Some("{0: None}"),
        ),
        (
            "{int | None | bytes: Any}",
            "{int: Any, None: Any, bytes: int}",
            Some("{b'': None}"),
        ),
        // Either of two clauses that take the key allows the value.
        (
            "{Literal[1.0]: int, Literal[1.0, 2.0]: Any}",
            "{float: int}",
            Some("{1.0: None}"),
        ),
        // `2` and `2.0` are found apart, and no dict holds both.
        (
            "{Literal[2]: int, Literal[2.0]: str}",
            "{int | float: int}",
            Some("{2.0: ''}"),
        ),
        (
            "{Literal[2]: str, Literal[2.0]: int}",
            "{int | float: int}",
            Some("{2: ''}"),
        ),
        (
            "{Literal[2]: int, Literal[2.0]: int}",
            "{int: int} or {float: int}",
            None,
        ),
        (
            "{int: int, float: int}",
            "{int: int} or {float: int}",
            Some("{0: 0, 0.5: 0}"),
        ),
        (
            "{int | str: int}",
            "{int: int} or {str: int}",
            Some("{0: 0, '_0': 0}"),
        ),
    ]);
    Python::attach(|py| {
        let (schemas, literals) = built(
            py,
            &[
                "{Literal[1, 2]: int | str}",
                "{Literal[2, 3]: int | str}",
                "{Literal[2]: int}",
            ],
        );
        let both = Schema::Intersection(schemas[..2].to_vec().into());
        assert_eq!(
            read(py, &both, &schemas[2], &literals, &[]).as_deref(),
            Some("{2: ''}")
        );
        // The second clause of one map is read beside the one clause of another.
        let (schemas, literals) = built(
            py,
            &[
                "{Literal[1.0]: Any}",
                "{Literal[1.0]: int, Literal[1.0, 2.0]: Any}",
                "{Literal[1.0]: int}",
            ],
        );
        let both = Schema::Intersection(schemas[..2].to_vec().into());
        assert_eq!(
            read(py, &both, &schemas[2], &literals, &[]).as_deref(),
            Some("{1.0: None}")
        );
        // One key refused by two records falls outside both.
        let (schemas, literals) = built(
            py,
            &["{'a': int | str | bytes}", "{'a': int}", "{'a': str}"],
        );
        let either = Schema::Union(schemas[1..].to_vec().into());
        assert_eq!(
            read(py, &schemas[0], &either, &literals, &[]).as_deref(),
            Some("{'a': b''}")
        );
        // A dict no map is held of takes any key.
        let others =
            "None | int | float | str | bytes | list | tuple | set | frozenset or {str: int}";
        let (schemas, literals) = built(py, &[others]);
        assert_eq!(
            read(py, &Schema::ANYTHING, &schemas[0], &literals, &[]).as_deref(),
            Some("{'_0': None}")
        );
    });
}

/// No instance of a class is built, so a subject's other branch is taken; a class the
/// supertype names refuses what is no instance of it, and one whose metaclass answers
/// `isinstance` is read by that answer.
#[test]
fn a_class_is_never_built_and_is_read_by_its_own_answer() {
    holds(&[
        ("Plain", "int", None),
        ("Plain | int", "Plain", Some("0")),
        ("int", "Hooked", None),
        ("list[int]", "Hooked", None),
        ("list[int]", "Plain", Some("[]")),
        (
            "{'a?': Plain, 'b': int}",
            "{'a?': Plain, 'b': str}",
            Some("{'b': 0}"),
        ),
    ]);
}

fn tuple(items: Vec<Schema>) -> Schema {
    Schema::Seq {
        container: SeqKind::Tuple,
        shape: SeqShape {
            prefix: items.into(),
            tail: None,
        },
    }
}

/// `inner` inside `levels` tuples of one item.
fn nested(levels: usize, inner: Schema) -> Schema {
    (0..levels).fold(inner, |inner, _| tuple(vec![inner]))
}

/// The steps spent on finding a value of `subject` outside `supertype`, one way or the other.
fn steps(
    py: Python<'_>,
    subject: &Schema,
    supertype: &Schema,
    literals: &[Py<PyAny>],
    definitions: &[Schema],
) -> usize {
    let oracle = PoolRelations::new(py, literals, definitions);
    let search = Search::new(py, &oracle, literals, definitions, DIFFERENCE_STEPS);
    let goals = vec![search.outside(supertype), search.inside(subject)];
    search.met(goals, DIFFERENCE_DEPTH).unwrap();
    DIFFERENCE_STEPS - search.left.get()
}

/// `None`, or a record holding a chain under `'next'`.
fn chain() -> Schema {
    let next = Field {
        name: "next".into(),
        schema: Schema::Ref(DefIx::new(0)),
        required: true,
    };
    let link = Schema::record(vec![next], valgebra_core::Openness::Closed);
    Schema::Union(vec![Schema::NoneType, link].into())
}

/// A definition is read through its body, as deep as the value asks: a chain's value is
/// found outside a chain one link shorter, and the goals met again inside a value being
/// built of them are not built of again.
#[test]
fn a_definition_is_read_as_deep_as_the_value_asks() {
    Python::attach(|py| {
        let definitions = [chain()];
        let root = Schema::Ref(DefIx::new(0));
        let linked = |inner: Schema| {
            let next = Field {
                name: "next".into(),
                schema: inner,
                required: true,
            };
            Schema::record(vec![next], valgebra_core::Openness::Closed)
        };
        let found =
            |subject: &Schema, supertype: &Schema| read(py, subject, supertype, &[], &definitions);
        assert_eq!(found(&root, &root), None);
        let mut short = Schema::NoneType;
        let mut value = "{'next': None}".to_owned();
        for _ in 0..6 {
            short = Schema::Union(vec![Schema::NoneType, linked(short)].into());
            value = format!("{{'next': {value}}}");
            assert_eq!(found(&root, &short).as_deref(), Some(&*value));
        }
    });
}

/// A set of goals that failed only because it met one still being built above it is asked
/// again once that one is, and one that failed at a depth is asked again at a greater.
#[test]
fn a_failure_is_kept_only_for_what_it_was_asked_of() {
    Python::attach(|py| {
        let of = |name: &str, schema: Schema| {
            let field = Field {
                name: name.into(),
                schema,
                required: true,
            };
            Schema::record(vec![field], valgebra_core::Openness::Closed)
        };
        let named = |at: usize| Schema::Ref(DefIx::new(at));
        // The first definition tries the second, which asks the third, which asks the first.
        let definitions = [
            Schema::Union(vec![of("second", named(1)), of("none", Schema::NoneType)].into()),
            of("third", named(2)),
            of("first", named(0)),
        ];
        let both = tuple(vec![named(0), tuple(vec![tuple(vec![named(1)])])]);
        assert_eq!(
            read(py, &both, &Schema::Int, &[], &definitions).as_deref(),
            Some("({'none': None}, (({'third': {'first': {'none': None}}},),))")
        );
        let inner = nested(3, Schema::Int);
        let either = Schema::Union(
            vec![
                nested(DIFFERENCE_DEPTH - 2, inner.clone()),
                nested(1, inner),
            ]
            .into(),
        );
        assert_eq!(
            read(py, &either, &Schema::Int, &[], &[]).as_deref(),
            Some("((((0,),),),)")
        );
    });
}

/// The steps each search spends, none above the figure beside it: a goal read twice, a
/// choice met already and a way no kind is left for cost no more than the look that finds
/// them so.
#[test]
fn a_search_spends_no_more_than_its_choices_ask() {
    let tagged = |names: &[&str]| {
        let each = names.iter().map(|name| {
            format!("{{'a': {{'x': int, 'y': int}}, 't': Literal['{name}'], str: Any}}")
        });
        each.collect::<Vec<_>>().join(" or ")
    };
    let rows = [
        (tagged(&["p", "q", "r", "s"]), tagged(&["p", "q", "r"]), 53),
        (
            "int | str | None | bytes".into(),
            "int | str | None".into(),
            15,
        ),
        (
            "of(int, ge=3) | list[int]".into(),
            "of(int, ge=3) | list[str]".into(),
            16,
        ),
        (
            "of(list[int] | dict[str, int], min_length=2)".into(),
            "list[int | str] | dict[str, str]".into(),
            47,
        ),
    ];
    Python::attach(|py| {
        let mut figures = Vec::new();
        for (subject, supertype, most) in &rows {
            let (schemas, literals) = built(py, &[subject, supertype]);
            let spent = steps(py, &schemas[0], &schemas[1], &literals, &[]);
            figures.push((spent, *most));
        }
        let definitions = [chain()];
        let longer = tuple(vec![Schema::Ref(DefIx::new(0)), Schema::Int]);
        let shorter = tuple(vec![Schema::Ref(DefIx::new(0)), Schema::Str]);
        figures.push((steps(py, &longer, &shorter, &[], &definitions), 26));
        // A choice one of whose ways is met already, one whose other ways are of no kind
        // left, and a goal met twice ask nothing more.
        let list = |item: Schema| Schema::list(SeqShape::homogeneous(item));
        let either = Schema::Union(vec![list(Schema::Int), list(Schema::Str)].into());
        let longer = |base: &Schema| Schema::refine(base.clone(), vec![Constraint::MinLen(1)]);
        let met = |members: Vec<Schema>| Schema::Intersection(members.into());
        let of_a_kind = |kind: Schema| {
            Schema::Union(vec![longer(&Schema::Str), list(Schema::Int), kind].into())
        };
        for (subject, most) in [
            (met(vec![list(Schema::Str), either.clone()]), 9),
            (met(vec![Schema::Int, of_a_kind(Schema::Bool)]), 12),
            (met(vec![longer(&either), either.clone()]), 19),
        ] {
            figures.push((steps(py, &subject, &Schema::NoneType, &[], &[]), most));
        }
        // Three maps of two clauses each share two keys' worth of clauses, not eight.
        let of_two = "{int: Any, bytes: Any}";
        for (maps, most) in [
            (
                [of_two, "{int: int, bytes: Any}", "{int: Any, bytes: int}"],
                38,
            ),
            (
                [
                    of_two,
                    "{int | None: Any, bytes: Any}",
                    "{int: int, bytes | None: int}",
                ],
                126,
            ),
        ] {
            let (schemas, literals) =
                built(py, &[maps[0], maps[1], maps[2], "{int: int, bytes: int}"]);
            let held = met(schemas[..3].to_vec());
            figures.push((steps(py, &held, &schemas[3], &literals, &[]), most));
        }
        for (spent, most) in &figures {
            assert!(spent <= most, "{figures:?}");
        }
    });
}

/// A value is built through [`DIFFERENCE_DEPTH`] containers and no more.
#[test]
fn a_value_nests_no_deeper_than_the_bound() {
    Python::attach(|py| {
        let found = |levels: usize| {
            let (subject, supertype) = (nested(levels, Schema::Int), nested(levels, Schema::Str));
            read(py, &subject, &supertype, &[], &[])
        };
        assert!(found(DIFFERENCE_DEPTH).is_some());
        assert_eq!(found(DIFFERENCE_DEPTH + 1), None);
    });
}

/// A search spends its steps and no more: a list longer than the steps left is not built,
/// and one that fits is.
#[test]
fn a_search_ends_when_its_steps_are_spent() {
    Python::attach(|py| {
        let of_length = |length: usize| {
            let subject = format!("of(list[int], min_length={length})");
            outside(py, &subject, "list[str]").is_some()
        };
        assert!(of_length(DIFFERENCE_STEPS / 4));
        assert!(!of_length(DIFFERENCE_STEPS));
        let (schemas, literals) = built(py, &["{'a': int, 'b': int}", "{'a': int, 'b': str}"]);
        let oracle = PoolRelations::new(py, &literals, &[]);
        let asked = |steps: usize| {
            let search = Search::new(py, &oracle, &literals, &[], steps);
            let goals = vec![search.outside(&schemas[1]), search.inside(&schemas[0])];
            let found = search.met(goals, DIFFERENCE_DEPTH).unwrap().is_some();
            (found, search.left.get())
        };
        let (found, left) = asked(DIFFERENCE_STEPS);
        let spent = DIFFERENCE_STEPS - left;
        assert!(found && spent < 64, "{spent} steps for two fields");
        assert!(asked(spent + 1).0);
        assert_eq!(asked(spent), (false, 0), "the last step is not taken");
        for steps in 0..spent / 2 {
            assert_eq!(asked(steps), (false, 0), "{steps} steps");
        }
    });
}

/// Equal schemas are one goal however far apart they are written, so a part on both sides
/// leaves no value at the step that meets it, whatever its size.
#[test]
fn a_part_on_both_sides_leaves_no_value_at_once() {
    Python::attach(|py| {
        let wide: Vec<String> = (0..200).map(|at| format!("'f{at}': int | str")).collect();
        let record = format!("{{{}}}", wide.join(", "));
        let (schemas, literals) = built(
            py,
            &[&format!("{record} or int"), &format!("{record} or None")],
        );
        let oracle = PoolRelations::new(py, &literals, &[]);
        let search = Search::new(py, &oracle, &literals, &[], DIFFERENCE_STEPS);
        let goals = vec![search.outside(&schemas[1]), search.inside(&schemas[0])];
        let value = search.met(goals, DIFFERENCE_DEPTH).unwrap().unwrap();
        assert_eq!(value.repr().unwrap().to_string(), "0");
        assert!(DIFFERENCE_STEPS - search.left.get() < 32);
    });
}

// THEORY: semantic-subtyping
/// Records told apart by a constant are read down to the ones two unions of them share in a
/// few steps a record, wherever the shared one stands: the constants of one union are named
/// before the shared one's and the other's before both, so the order of the pool puts it
/// last in each. A pair at a time the two hundred cost forty thousand.
#[test]
fn the_records_two_unions_share_are_found_in_a_look_at_each() {
    Python::attach(|py| {
        let of = |tags: std::ops::Range<i32>, value: &str| {
            let each = tags.map(|tag| format!("{{'t': Literal[{tag}], 'v': {value}}}"));
            each.collect::<Vec<_>>().join(" or ")
        };
        let shared = "{'t': Literal[0], 'v': int}";
        let left = format!("{} or {shared}", of(1..200, "str"));
        let right = format!("{} or {shared}", of(-199..0, "int"));
        let named = format!("{} or {}", of(1..200, "str"), of(-199..0, "int"));
        let (schemas, literals) = built(py, &[&named, &left, &right]);
        let meet = Schema::Intersection(schemas[1..].to_vec().into());
        let found = read(py, &meet, &Schema::Nothing, &literals, &[]);
        assert_eq!(found.as_deref(), Some("{'t': 0, 'v': 0}"));
        let spent = steps(py, &meet, &Schema::Nothing, &literals, &[]);
        assert!(spent < 6 * 200, "{spent} steps");
    });
}

// THEORY: semantic-subtyping
/// A key is pinned by a required field alone, to the constants every record of a meet, a
/// refinement or a definition leaves it, constants met with their type among them, and a
/// choice pins the keys each way of it does.
#[test]
fn a_key_is_pinned_to_the_constants_every_record_leaves_it() {
    Python::attach(|py| {
        let (schemas, literals) = built(
            py,
            &[
                "Literal['a', 'b', 'c']",
                "{'t': Literal['b', 'a'], 'u?': Literal['a'], 'v': int}",
                "Literal['c', 'b']",
                "int",
                "Literal['c']",
            ],
        );
        let field = |name: &str, schema: Schema| Field {
            name: name.into(),
            schema,
            required: true,
        };
        let typed = Schema::Intersection(vec![Schema::Str, schemas[2].clone()].into());
        let typed = Schema::record(
            vec![field("t", typed), field("s", schemas[4].clone())],
            Openness::Closed,
        );
        let definitions = [schemas[1].clone()];
        let oracle = PoolRelations::new(py, &literals, &definitions);
        let search = Search::new(py, &oracle, &literals, &definitions, DIFFERENCE_STEPS);
        let named = Schema::Ref(DefIx::new(0));
        let longer = Schema::refine(typed, vec![Constraint::MinLen(1)]);
        let meet = Schema::Intersection(vec![named.clone(), longer.clone()].into());
        let pins = |schema| -> Vec<(String, Vec<usize>)> {
            let pins = search.pins(&search.inside(schema));
            let shown = pins.iter().map(|(key, at)| ((*key).into(), at.to_vec()));
            shown.collect()
        };
        assert_eq!(pins(&named), [("t".into(), vec![0, 1])]);
        let both = [("s".into(), vec![2]), ("t".into(), vec![1, 2])];
        assert_eq!(pins(&longer), both);
        let both = [("s".into(), vec![2]), ("t".into(), vec![1])];
        assert_eq!(pins(&meet), both);
        assert_eq!(pins(&schemas[3]), []);
        assert!(search.pins(&search.outside(&named)).is_empty());
        let way = |schema| search.way(vec![search.inside(schema)]);
        let each = pinned_by_each(&[way(&named), way(&longer)]);
        assert_eq!(each, [("t", Rc::from([0, 1, 2]))]);
        assert_eq!(pinned_by_each(&[way(&named), way(&schemas[3])]), []);
        assert!(admits(&each, &way(&named).pins));
        assert!(!admits(&[("t", Rc::from([2]))], &way(&named).pins));
        assert!(admits(&[("s", Rc::from([0]))], &way(&named).pins));
    });
}

// THEORY: semantic-subtyping
/// A goal every value of the kinds left meets is dropped with the choice it is a way of, so
/// a string is found outside two hundred sets of numbers for a few steps each, whatever
/// order the choices stand in.
#[test]
fn a_goal_the_kinds_left_settle_asks_nothing() {
    Python::attach(|py| {
        let numbers: Vec<String> = (0..200)
            .map(|at| format!("of(int, ge={at}, le={at}) | of(float, ge={at}, le={at})"))
            .collect();
        let mut named = vec![
            "int | float",
            "typing.Annotated[str, re.compile('^b')]",
            "str",
        ];
        named.extend(numbers.iter().map(String::as_str));
        let (schemas, literals) = built(py, &named);
        let [whole, pattern, text, numbers @ ..] = schemas.as_slice() else {
            unreachable!("three schemas stand before the numbers");
        };
        let less = |set: &Schema, beside: &Schema| {
            let both = Schema::Intersection(vec![set.clone(), beside.clone()].into());
            Schema::Complement(both.into())
        };
        let mut members = vec![text.clone()];
        members.extend(numbers.iter().map(|set| less(set, whole)));
        members.push(less(pattern, text));
        let meet = Schema::Intersection(members.into());
        let found = read(py, &meet, &Schema::Nothing, &literals, &[]);
        assert_eq!(found.as_deref(), Some("''"));
        let spent = steps(py, &meet, &Schema::Nothing, &literals, &[]);
        assert!(spent < 8 * 200, "{spent} steps");
    });
}

/// Whether a way of a turn fits the turns and ways taken before it.
type Fits<'t> = &'t dyn Fn(&[(usize, usize)], usize, usize) -> bool;

/// A turn's ways are tried in order and given back, and a turn with no way that fits is
/// put first, so one that can never be taken is refused without every way of the turns
/// before it.
#[test]
fn a_turn_that_cannot_be_taken_is_refused_first() {
    Python::attach(|py| {
        let mut tried = 0;
        let mut turns = |turns: usize, ways: usize, fits: Fits<'_>| {
            tried = 0;
            let value = in_turn(
                Vec::new(),
                turns,
                |draft: &Vec<(usize, usize)>, turn, way| {
                    tried += 1;
                    if way == ways {
                        return Ok(Turn::Over);
                    }
                    if !fits(draft, turn, way) {
                        return Ok(Turn::Failed);
                    }
                    let mut draft = draft.clone();
                    draft.push((turn, way));
                    Ok(Turn::Taken(draft))
                },
                |draft| Ok(Some(PyList::new(py, draft)?.into_any())),
            );
            (value.unwrap().map(|value| value.to_string()), tried)
        };
        let (value, _) = turns(2, 3, &|_, _, way| way == 2);
        assert_eq!(value.as_deref(), Some("[(0, 2), (1, 2)]"));
        assert_eq!(turns(1, 4, &|_, _, _| false), (None, 5));
        // The last of eight turns has no way at all: four ways to the seventh power are
        // not tried before it.
        let (value, tried) = turns(8, 4, &|_, turn, _| turn != 7);
        assert_eq!(value, None);
        assert!(tried < 32, "{tried} ways tried");
        // The last turn fits only beside the first on its last way.
        let (value, _) = turns(3, 4, &|draft, turn, way| match turn {
            2 => way == 1 && draft.iter().all(|(turn, way)| *turn != 0 || *way == 3),
            0 => way == 3 || draft.iter().all(|(turn, _)| *turn != 2),
            _ => true,
        });
        assert_eq!(value.as_deref(), Some("[(2, 1), (0, 3), (1, 0)]"));
    });
}

/// A value outside a refinement is found at or beside what the refinement names, a
/// bound, a step or a length, and a set is built of one part where it has to hold one
/// and of none it cannot hash.
#[test]
fn a_value_is_found_beside_what_a_refinement_it_misses_names() {
    let longest = format!("'{}'", "a".repeat(101));
    holds(&[
        ("int", "of(int, ge=-5, le=5)", Some("6")),
        (
            "of(float, multiple_of=0.25)",
            "of(float, ge=0)",
            Some("-0.25"),
        ),
        (
            "of(float, multiple_of=0.25)",
            "of(float, lt=1.3)",
            Some("1.5"),
        ),
        (
            "of(str, min_length=1)",
            "of(str, max_length=100)",
            Some(&longest),
        ),
        ("of(set[int], min_length=1)", "None", Some("{0}")),
        ("of(set[list[int]], min_length=1)", "None", None),
    ]);
}

/// A complement is read as what it leaves out, in the kinds it leaves and in the
/// value it has to miss.
#[test]
fn a_complement_is_read_as_the_set_it_leaves_out() {
    Python::attach(|py| {
        let (schemas, literals) = built(py, &["Literal['']", "int | None"]);
        let not = |schema: &Schema| Schema::Complement(std::sync::Arc::new(schema.clone()));
        let found =
            |subject: &Schema, supertype: &Schema| read(py, subject, supertype, &literals, &[]);
        assert_eq!(
            found(&not(&schemas[0]), &schemas[1]).as_deref(),
            Some("'a'")
        );
        assert_eq!(
            found(&not(&Schema::Int), &Schema::NoneType).as_deref(),
            Some("''")
        );
    });
}

/// The steps each search pays, exactly: a way taken pays for the goals and choices it
/// holds, a text grown for its length, a breach of a record and a set's parts for
/// themselves, and a reading meeting a class ends there.
#[test]
fn a_search_pays_a_step_for_each_part_it_reads() {
    Python::attach(|py| {
        let tagged = |names: &[&str]| {
            let each = names.iter().map(|name| {
                format!("{{'a': {{'x': int, 'y': int}}, 't': Literal['{name}'], str: Any}}")
            });
            each.collect::<Vec<_>>().join(" or ")
        };
        let rows = [
            (
                "of(str, min_length=1)".into(),
                "of(str, max_length=100)".into(),
                10,
            ),
            (
                "of(str, max_length=10)".into(),
                "of(str, min_length=5)".into(),
                4,
            ),
            ("of(set[int], min_length=1)".into(), "None".into(), 6),
            (
                "int | str | None | bytes".into(),
                "int | str | None".into(),
                14,
            ),
            (tagged(&["p", "q"]), tagged(&["p"]), 25),
            // Two patterns kept, one missed and a constant are read for one text.
            (
                "typing.Annotated[str, re.compile('[a-c]+'), re.compile('[a-z]{2}')]".into(),
                "typing.Annotated[str, re.compile('a[a-z]|[a-z]a')] or Literal['bb']".into(),
                18,
            ),
        ];
        let mut figures = Vec::new();
        for (subject, supertype, spent) in &rows {
            let (schemas, literals) = built(py, &[subject, supertype]);
            let paid = steps(py, &schemas[0], &schemas[1], &literals, &[]);
            figures.push((subject.clone(), paid, *spent));
        }
        let (schemas, literals) = built(py, &["Plain"]);
        let list = |item: Schema| Schema::list(SeqShape::homogeneous(item));
        let either = Schema::Union(vec![list(Schema::Int), list(Schema::Str)].into());
        let meet = Schema::Intersection(vec![schemas[0].clone(), either].into());
        let paid = steps(py, &meet, &Schema::NoneType, &literals, &[]);
        figures.push(("a class met with a union".into(), paid, 4));
        // Two choices no kind settles, so a way of one is taken beside the other.
        let (words, literals) = built(py, &["Literal['a']", "Literal['b']", "Literal['c']"]);
        let either = |first: usize, second: usize| {
            Schema::Union(vec![words[first].clone(), words[second].clone()].into())
        };
        let meet = Schema::Intersection(vec![either(0, 1), either(2, 0)].into());
        let paid = steps(py, &meet, &Schema::NoneType, &literals, &[]);
        figures.push(("two choices of constants".into(), paid, 21));
        for (subject, paid, spent) in &figures {
            assert_eq!(paid, spent, "{subject}: {figures:?}");
        }
    });
}

/// A dict held to a size is filled past its required keys by the optional ones, and an
/// optional key no value is found for is left out rather than refusing the dict.
#[test]
fn an_optional_key_with_no_value_is_left_out() {
    Python::attach(|py| {
        let (schemas, literals) = built(py, &["Plain"]);
        let field = |name: &str, schema: Schema, required| Field {
            name: name.into(),
            schema,
            required,
        };
        let fields = vec![
            field("a", Schema::Int, true),
            field("b", schemas[0].clone(), false),
        ];
        let open = Schema::record(fields, valgebra_core::Openness::Open);
        let longer = Schema::refine(open, vec![Constraint::MinLen(2)]);
        assert_eq!(
            read(py, &longer, &Schema::NoneType, &literals, &[]).as_deref(),
            Some("{'a': 0, '_0': None}")
        );
    });
}

/// Bounds of each operator, of an `int` and of a `float`, whole and between two, past
/// each width, and of a type no number says exactly; constants of each builtin type; and
/// what no range says.
const READ: [&str; 36] = [
    "of(int, ge=3)",
    "of(int, gt=3)",
    "of(int, gt=2.5)",
    "of(int, le=2.5)",
    "of(int, lt=2.5)",
    "of(int, lt=2.0)",
    "of(float, ge=2.5, le=6)",
    "of(float, gt=2.5, lt=6)",
    "of(int | float, ge=-1.5, lt=4)",
    "of(Any, ge=1, le=2)",
    "of(int, ge=5, le=-5)",
    "of(int | float, ge=True)",
    "of(int, gt=2**127 - 1)",
    "of(int, lt=-2**127)",
    "of(int | float, le=2**60 + 1)",
    "of(int | float, ge=2**2000)",
    "of(int | float, lt=float('inf'))",
    "of(int | float, ge=float('-inf'))",
    "of(int | float, ge=decimal.Decimal('2.5'))",
    "of(int, multiple_of=2)",
    "of(int | float, ge=0, multiple_of=2)",
    "of(bool, ge=1)",
    "of(str, min_length=1)",
    "Literal[3]",
    "Literal[-1]",
    "Literal[2**200]",
    "Literal[True]",
    "Literal[4.0]",
    "Literal[-0.0]",
    "Literal[float('nan')]",
    "Literal['a']",
    "Literal[b'a']",
    "Literal[None]",
    "Literal[decimal.ROUND_UP]",
    "int",
    "float",
];

/// Ranges apart, meeting at an end, reaching into each other and one inside another.
const RANGES: [&str; 10] = [
    "of(int | float, ge=1, le=3)",
    "of(int | float, ge=2, le=5)",
    "of(int | float, ge=5, le=6)",
    "of(int | float, ge=-2, le=8)",
    "of(int | float, gt=8, lt=9)",
    "of(int | float, ge=4, le=-4)",
    "Literal[float('nan')]",
    "Literal[3]",
    "Literal[4.0]",
    "Literal[-3.5]",
];

/// Numbers of one type, each beside the object that holds it.
type Held<'py, T> = [(T, Bound<'py, PyAny>)];

// THEORY: numbers-are-one-sorted-list
/// What a set of goals leaves of the numbers of a kind, read of the goals once, is what the
/// goals leave asked one at a time: each number is looked up, and asked of the goals the
/// reading left, and lands where the walk of every goal puts it.
#[test]
fn a_number_is_left_where_each_goal_leaves_it() {
    fn held<'s, 'py, T: numbers::Number>(
        search: &Search<'s, 'py, '_>,
        goals: &[Goal<'s>],
        values: &Held<'py, T>,
    ) {
        let read = Numbers::of(search, goals);
        for (value, object) in values {
            let left =
                read.leave(*value) && read.unread.iter().all(|goal| search.is_met(goal, object));
            let each = goals.iter().all(|goal| search.is_met(goal, object));
            let goals: Vec<_> = goals
                .iter()
                .map(|goal| (goal.schema, matches!(goal.side, Side::Inside)))
                .collect();
            assert_eq!(left, each, "{object} of {goals:?}");
        }
    }
    fn ask<'s, 'py>(
        search: &Search<'s, 'py, '_>,
        goals: &[Goal<'s>],
        (ints, floats): (&Held<'py, i128>, &Held<'py, f64>),
    ) {
        held(search, goals, ints);
        held(search, goals, floats);
    }
    Python::attach(|py| {
        let (schemas, literals) = built(py, &[&READ[..], &RANGES[..]].concat());
        let oracle = PoolRelations::new(py, &literals, &[]);
        let search = Search::new(py, &oracle, &literals, &[], usize::MAX);
        let whole = [i128::MIN, -(1 << 60), 1 << 53, (1 << 60) + 1, i128::MAX];
        let ints: Vec<_> = (-7..11)
            .chain(whole)
            .map(|value| (value, value.into_pyobject(py).unwrap().into_any()))
            .collect();
        let ends = [
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            -0.0,
            1e300,
            5e-324,
        ];
        let floats: Vec<_> = (-14..22)
            .map(|half| f64::from(half) / 2.0)
            .flat_map(|value| [value, value.next_up(), value.next_down()])
            .chain(ends)
            .map(|value| (value, PyFloat::new(py, value).into_any()))
            .collect();
        let values = (&ints[..], &floats[..]);
        let goal = |schema, side| Goal {
            number: search.numbered(schema),
            schema,
            side,
        };
        for schema in &schemas {
            for side in [Side::Inside, Side::Outside] {
                ask(&search, &[goal(schema, side)], values);
            }
        }
        let ranges = &schemas[READ.len()..];
        for chosen in 0_u32..1 << ranges.len() {
            let some = || {
                let each = ranges.iter().enumerate();
                each.filter(|(at, _)| chosen >> at & 1 == 1)
                    .map(|(_, schema)| schema)
            };
            let outside: Vec<_> = some().map(|schema| goal(schema, Side::Outside)).collect();
            ask(&search, &outside, values);
            // Two kept and the rest left out, in the order written and in the other.
            let sides = |at| if at < 2 { Side::Inside } else { Side::Outside };
            let mixed: Vec<_> = some()
                .enumerate()
                .map(|(at, schema)| goal(schema, sides(at)))
                .collect();
            ask(&search, &mixed, values);
            let back: Vec<_> = mixed.iter().rev().copied().collect();
            ask(&search, &back, values);
        }
    });
}

// THEORY: numbers-are-one-sorted-list
/// Which goals are read of the goals, and which are left to be asked of each candidate: a
/// constant of a builtin type left out, and a range over the kind whose ends a number of it
/// says exactly, on either side. One left costs a walk a candidate and moves no answer.
#[test]
fn a_goal_a_range_says_is_read_once() {
    let both = (true, true);
    let neither = (false, false);
    // What each says, whether it is read of the integers and whether of the floats, left out
    // and then kept to.
    let rows = [
        ("Literal[3]", both, neither),
        ("Literal[2**200]", both, neither),
        ("Literal[2.5]", both, neither),
        ("Literal[float('nan')]", both, neither),
        ("Literal[True]", both, neither),
        ("Literal['a']", both, neither),
        ("Literal[b'a']", both, neither),
        ("None", neither, neither),
        ("Literal[re.I]", neither, neither),
        ("of(int, ge=3)", (true, false), (true, false)),
        ("of(int, gt=3)", (true, false), (true, false)),
        ("of(int, le=3)", (true, false), (true, false)),
        ("of(int, lt=3)", (true, false), (true, false)),
        ("of(float, ge=3)", (false, true), (false, true)),
        ("of(int | float, ge=3)", both, both),
        ("of(Any, ge=3)", both, both),
        ("of(str, min_length=3)", neither, neither),
        ("of(int | float, multiple_of=3)", neither, neither),
        ("of(int | float, gt=2.0**53, lt=2**53)", both, both),
        ("of(int | float, gt=2.0**54)", (false, true), (false, true)),
        ("of(int | float, gt=2**54)", (true, false), (true, false)),
        (
            "of(int | float, lt=float('inf'))",
            (false, true),
            (false, true),
        ),
        ("of(int | float, ge=decimal.Decimal(3))", neither, neither),
        ("int", neither, neither),
    ];
    Python::attach(|py| {
        let written: Vec<&str> = rows.iter().map(|(schema, ..)| *schema).collect();
        let (schemas, literals) = built(py, &written);
        let oracle = PoolRelations::new(py, &literals, &[]);
        let search = Search::new(py, &oracle, &literals, &[], usize::MAX);
        for (schema, (written, left_out, kept)) in schemas.iter().zip(rows) {
            for (side, wanted) in [(Side::Outside, left_out), (Side::Inside, kept)] {
                let goal = Goal {
                    number: search.numbered(schema),
                    schema,
                    side,
                };
                let read = (
                    Numbers::<i128>::of(&search, &[goal]).unread.is_empty(),
                    Numbers::<f64>::of(&search, &[goal]).unread.is_empty(),
                );
                let inside = matches!(side, Side::Inside);
                assert_eq!(read, wanted, "{written}, inside: {inside}");
            }
        }
    });
}

// THEORY: numbers-are-one-sorted-list
/// The numbers a list holds are looked up and not walked: beside the range they fill, none
/// of them is paid for, however many they are.
#[test]
fn the_numbers_a_list_leaves_out_are_not_walked() {
    Python::attach(|py| {
        let spent = |numbers: usize| {
            let range = format!("of(int, ge=0, lt={numbers})");
            let list = format!("typing.Literal[tuple(range({numbers}))]");
            let (schemas, literals) = built(py, &[&range, &list]);
            let oracle = PoolRelations::new(py, &literals, &[]);
            let search = Search::new(py, &oracle, &literals, &[], usize::MAX);
            let goals: Vec<_> = match &schemas[1] {
                Schema::Union(members) => members
                    .iter()
                    .map(|member| (member, Side::Outside))
                    .chain([(&schemas[0], Side::Inside)])
                    .map(|(schema, side)| Goal {
                        number: search.numbered(schema),
                        schema,
                        side,
                    })
                    .collect(),
                other => panic!("{other:?} is no list"),
            };
            let before = search.left.get();
            assert!(search.scalar(&goals, Kinds::INT, &[]).unwrap().is_none());
            before - search.left.get()
        };
        assert_eq!((spent(4), spent(300)), (0, 0));
    });
}

/// Each integer is tried once, the nearest zero first and of two as near the positive one.
#[test]
fn an_integer_is_tried_once_from_zero_out() {
    Python::attach(|py| {
        let (schemas, literals) = built(py, &["Literal[3, 4, -3]"]);
        let oracle = PoolRelations::new(py, &literals, &[]);
        let search = Search::new(py, &oracle, &literals, &[], usize::MAX);
        let Schema::Union(members) = &schemas[0] else {
            panic!("a list of constants");
        };
        let goals: Vec<_> = members
            .iter()
            .map(|schema| Goal {
                number: search.numbered(schema),
                schema,
                side: Side::Outside,
            })
            .collect();
        let tried = search.ints(&goals, &[]);
        let nearest = |value: &i128| (value.unsigned_abs(), *value < 0);
        assert!(
            tried.is_sorted_by(|one, next| nearest(one) < nearest(next)),
            "{tried:?}"
        );
        for value in [0, 2, 3, 4, 5, -2, -3, -4] {
            assert!(tried.contains(&value), "{value} of {tried:?}");
        }
    });
}
