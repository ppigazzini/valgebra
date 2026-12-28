use std::cell::Cell;
use std::sync::Arc;

use pyo3::types::PyList;
use valgebra_core::{
    ClassIx, ConstIx, DefIx, Field, Openness, OperandIx, PredIx, SeqShape, Spelling,
};

use super::*;
use crate::validator::read_by_values;

fn pool(py: Python<'_>, code: &str) -> Vec<Py<PyAny>> {
    py.eval(&std::ffi::CString::new(code).unwrap(), None, None)
        .unwrap()
        .cast_into::<PyList>()
        .unwrap()
        .iter()
        .map(Bound::unbind)
        .collect()
}

fn reprs(py: Python<'_>, values: Option<Vec<Bound<'_, PyAny>>>) -> Option<Vec<String>> {
    let _ = py;
    values.map(|values| {
        values
            .iter()
            .map(|value| value.repr().unwrap().to_string())
            .collect()
    })
}

fn literal(at: usize) -> Schema {
    Schema::Literal(ConstIx::new(at))
}

/// A subject of constants is enumerated as the Python values it holds: each
/// constant that is its whole set, both zeros for a float zero, and the
/// products a fixed sequence, a sequence of an exact length and a closed record
/// make of them.
#[test]
fn a_subject_of_constants_is_its_values() {
    Python::attach(|py| {
        let literals = pool(py, "[1, 0.0, __import__('decimal').Decimal(1), 'a', 2.5]");
        let read = |schema: &Schema| reprs(py, values_of(py, schema, &literals).unwrap());
        assert_eq!(read(&literal(0)), Some(vec!["1".to_owned()]));
        assert_eq!(
            read(&literal(1)),
            Some(vec!["0.0".to_owned(), "-0.0".to_owned()])
        );
        assert_eq!(read(&literal(4)), Some(vec!["2.5".to_owned()]));
        assert_eq!(read(&literal(2)), None, "a Decimal is no whole set");
        assert_eq!(
            read(&Schema::Bool),
            Some(vec!["False".to_owned(), "True".to_owned()])
        );
        assert_eq!(read(&Schema::NoneType), Some(vec!["None".to_owned()]));
        assert_eq!(read(&Schema::Nothing), Some(vec![]));
        assert_eq!(read(&Schema::Int), None);
        let either = Schema::Union(vec![literal(0), literal(3)].into());
        assert_eq!(read(&either), Some(vec!["1".to_owned(), "'a'".to_owned()]));
        let pair = Schema::list(SeqShape::fixed([literal(0), either.clone()]));
        assert_eq!(
            read(&pair),
            Some(vec!["[1, 1]".to_owned(), "[1, 'a']".to_owned()])
        );
        let couple = Schema::tuple(SeqShape::fixed([literal(3), literal(0)]));
        assert_eq!(read(&couple), Some(vec!["('a', 1)".to_owned()]));
        let any_list = Schema::list(SeqShape::homogeneous(Schema::Anything(Spelling::Any)));
        let exactly = |n| {
            Schema::refine(
                any_list.clone(),
                vec![Constraint::MinLen(n), Constraint::MaxLen(n)],
            )
        };
        let two_of = Schema::Intersection(
            vec![Schema::list(SeqShape::homogeneous(literal(0))), exactly(2)].into(),
        );
        assert_eq!(read(&two_of), Some(vec!["[1, 1]".to_owned()]));
        let reversed = Schema::Intersection(
            vec![
                exactly(1),
                Schema::list(SeqShape::homogeneous(either.clone())),
            ]
            .into(),
        );
        assert_eq!(
            read(&reversed),
            Some(vec!["[1]".to_owned(), "['a']".to_owned()])
        );
        let loose = Schema::refine(
            any_list.clone(),
            vec![Constraint::MinLen(1), Constraint::MaxLen(2)],
        );
        let ranged = Schema::Intersection(
            vec![Schema::list(SeqShape::homogeneous(literal(0))), loose].into(),
        );
        assert_eq!(read(&ranged), None, "a length range is no one length");
        let tuples = Schema::Intersection(
            vec![Schema::tuple(SeqShape::homogeneous(literal(0))), exactly(1)].into(),
        );
        assert_eq!(read(&tuples), None, "two containers");
        let record = Schema::record(
            vec![
                Field {
                    name: "a".into(),
                    schema: literal(0),
                    required: true,
                },
                Field {
                    name: "b".into(),
                    schema: literal(3),
                    required: false,
                },
            ],
            valgebra_core::Openness::Closed,
        );
        assert_eq!(
            read(&record),
            Some(vec!["{'a': 1}".to_owned(), "{'a': 1, 'b': 'a'}".to_owned()])
        );
    });
}

/// Past [`FINITE_VALUES`] a subject is left to the deciders, however it grows:
/// by a union, a fixed sequence or a record.
#[test]
fn a_subject_past_the_bound_is_not_enumerated() {
    Python::attach(|py| {
        let literals = pool(py, &format!("list(range({}))", FINITE_VALUES + 1));
        let read = |schema: &Schema| {
            values_of(py, schema, &literals)
                .unwrap()
                .map(|values| values.len())
        };
        let all = Schema::Union((0..=FINITE_VALUES).map(literal).collect::<Vec<_>>().into());
        let most = Schema::Union((0..FINITE_VALUES).map(literal).collect::<Vec<_>>().into());
        assert_eq!(read(&most), Some(FINITE_VALUES));
        assert_eq!(read(&all), None);
        let eight = Schema::Union((0..8).map(literal).collect::<Vec<_>>().into());
        let two = Schema::list(SeqShape::fixed([eight.clone(), eight.clone()]));
        assert_eq!(read(&two), Some(64));
        let three = Schema::list(SeqShape::fixed([
            eight.clone(),
            eight.clone(),
            eight.clone(),
        ]));
        assert_eq!(read(&three), None);
        let field = |name: &str| Field {
            name: name.into(),
            schema: eight.clone(),
            required: false,
        };
        let record = Schema::record(
            vec![field("a"), field("b")],
            valgebra_core::Openness::Closed,
        );
        assert_eq!(read(&record), None, "nine by nine is past the bound");
        let at_the_bound = Schema::record(
            vec![Field {
                name: "a".into(),
                schema: most,
                required: true,
            }],
            valgebra_core::Openness::Closed,
        );
        assert_eq!(read(&at_the_bound), Some(FINITE_VALUES));
    });
}

/// Past [`FINITE_PARTS`] parts in one value -- items of an exact length or
/// of a fixed sequence, or fields of a record -- a subject is left to the
/// deciders before anything is built: a length near `isize::MAX` allocates
/// nothing, where building its positions would abort the process.
#[test]
fn a_value_past_the_bound_on_its_parts_is_not_built() {
    Python::attach(|py| {
        let literals = pool(py, "[1]");
        let count = |schema: &Schema| {
            values_of(py, schema, &literals)
                .unwrap()
                .map(|values| values.len())
        };
        let any_list = Schema::list(SeqShape::homogeneous(Schema::Anything(Spelling::Any)));
        let of_length = |n| {
            Schema::Intersection(
                vec![
                    Schema::list(SeqShape::homogeneous(literal(0))),
                    Schema::refine(
                        any_list.clone(),
                        vec![Constraint::MinLen(n), Constraint::MaxLen(n)],
                    ),
                ]
                .into(),
            )
        };
        assert_eq!(count(&of_length(FINITE_PARTS)), Some(1));
        assert_eq!(count(&of_length(FINITE_PARTS + 1)), None);
        // The bound is sixty-four values of sixty-four items: a constant of
        // 4,096 items is read, as a JSON array of that length is.
        assert_eq!(count(&of_length(4096)), Some(1));
        assert_eq!(count(&of_length(usize::MAX / 2)), None);
        let fixed = |n| Schema::tuple(SeqShape::fixed(vec![literal(0); n]));
        assert_eq!(count(&fixed(FINITE_PARTS)), Some(1));
        assert_eq!(count(&fixed(FINITE_PARTS + 1)), None);
        let record = |n: usize| {
            Schema::record(
                (0..n)
                    .map(|at| Field {
                        name: format!("f{at}").into(),
                        schema: literal(0),
                        required: true,
                    })
                    .collect(),
                valgebra_core::Openness::Closed,
            )
        };
        assert_eq!(count(&record(FINITE_PARTS)), Some(1));
        assert_eq!(count(&record(FINITE_PARTS + 1)), None);
        // A field with no value: an optional one is absent from the one dict,
        // and a required one leaves the record none.
        let of_nothing = |required| {
            Schema::record(
                vec![Field {
                    name: "a".into(),
                    schema: Schema::Nothing,
                    required,
                }],
                valgebra_core::Openness::Closed,
            )
        };
        assert_eq!(count(&of_nothing(false)), Some(1));
        assert_eq!(count(&of_nothing(true)), Some(0));
    });
}

/// A supertype's walk reads every atom as a proof would only with no
/// predicate, class or attribute in it and no constant but a whole set, through
/// every definition a reference reaches.
#[test]
fn a_supertype_with_code_of_its_own_is_not_walked() {
    Python::attach(|py| {
        let literals = pool(
            py,
            "[1, __import__('decimal').Decimal(1), 0.5, True, type('Own', (), {'__ge__': lambda s, o: True})()]",
        );
        let alike = |schema: &Schema, defs: &[Schema]| {
            let oracle = PoolRelations::new(py, &literals, defs);
            walked_alike(py, &oracle, schema, &literals, defs)
        };
        let plain = Schema::Union(vec![Schema::Int, Schema::Str, literal(0)].into());
        assert!(alike(&plain, &[]));
        let predicate = Schema::refine(Schema::Int, vec![Constraint::Predicate(PredIx::new(0))]);
        assert!(!alike(
            &Schema::Union(vec![Schema::Str, predicate.clone()].into()),
            &[]
        ));
        let bounded = Schema::refine(Schema::Int, vec![Constraint::MinLen(0)]);
        assert!(alike(&bounded, &[]));
        // A bound is walked alike where its operand is an exact `int`, `bool`
        // or `float`, or the standard library's `Fraction` or `Decimal`; a class
        // of the program's own compares by code a second call may answer anew.
        let from_one = Schema::refine(Schema::Int, vec![Constraint::Ge(OperandIx::new(0))]);
        assert!(alike(&from_one, &[]));
        let from_a_half = Schema::refine(Schema::Float, vec![Constraint::Ge(OperandIx::new(2))]);
        assert!(alike(&from_a_half, &[]), "a float bound");
        let from_true = Schema::refine(Schema::Int, vec![Constraint::Ge(OperandIx::new(3))]);
        assert!(alike(&from_true, &[]), "a bool bound");
        let from_a_decimal = Schema::refine(Schema::Int, vec![Constraint::Ge(OperandIx::new(1))]);
        assert!(alike(&from_a_decimal, &[]), "a Decimal bound");
        let by_a_decimal =
            Schema::refine(Schema::Int, vec![Constraint::MultipleOf(OperandIx::new(1))]);
        assert!(alike(&by_a_decimal, &[]), "a Decimal step");
        let from_its_own = Schema::refine(Schema::Int, vec![Constraint::Ge(OperandIx::new(4))]);
        assert!(
            !alike(&from_its_own, &[]),
            "a bound of a class of the program's own"
        );
        assert!(!alike(&Schema::Instance(ClassIx::new(0)), &[]));
        assert!(!alike(&literal(1), &[]), "a Decimal constant");
        let reference = Schema::Ref(DefIx::new(0));
        let recursive = Schema::Union(
            vec![
                Schema::Int,
                Schema::list(SeqShape::homogeneous(reference.clone())),
            ]
            .into(),
        );
        assert!(alike(&reference, &[recursive]));
        let hidden =
            Schema::Union(vec![Schema::Int, Schema::list(SeqShape::homogeneous(predicate))].into());
        assert!(!alike(&reference, &[hidden]));
        assert!(
            !alike(&Schema::Ref(DefIx::new(1)), &[Schema::Int]),
            "a dangling reference"
        );
        let map = Schema::keyed_map(
            vec![],
            vec![valgebra_core::MapClause {
                key: Schema::Str,
                value: Schema::Complement(Arc::new(literal(1))),
            }],
        );
        assert!(!alike(&map, &[]), "inside a clause's value");
    });
}

// THEORY: semantic-subtyping
/// A container built of its own type stands for its shape beside every atom but a class,
/// and a constant in the key of a clause, wherever a supertype holds one; a value of no
/// container stands for its shape beside those too.
#[test]
fn a_container_stands_for_its_shape_where_no_type_is_read() {
    Python::attach(|py| {
        let class = || Schema::Instance(ClassIx::new(2));
        let clause = |key: Schema, value: Schema| {
            Schema::keyed_map(vec![], vec![valgebra_core::MapClause { key, value }])
        };
        let list_of = |item: Schema| Schema::list(SeqShape::homogeneous(item));
        let field = |schema: Schema| {
            Schema::keyed_map(
                vec![Field {
                    name: "a".into(),
                    schema,
                    required: true,
                }],
                vec![],
            )
        };
        let values = |code: &str| -> Vec<Bound<'_, PyAny>> {
            pool(py, code)
                .into_iter()
                .map(|one| one.into_bound(py))
                .collect()
        };
        let containers = ["[(None,)]", "[[None]]", "[{'a': None}]", "[1, ()]"].map(values);
        let scalars = values("[1, 'a', None, 0.5]");
        let reference = || Schema::Ref(DefIx::new(0));
        let refined = Schema::Refine {
            base: Arc::new(list_of(class())),
            constraints: vec![Constraint::MinLen(1)].into(),
        };
        let reads_a_type: [(Schema, Vec<Schema>); 11] = [
            (class(), vec![]),
            (Schema::Complement(Arc::new(class())), vec![]),
            (list_of(class()), vec![]),
            (refined, vec![]),
            (field(class()), vec![]),
            (clause(Schema::Str, class()), vec![]),
            (clause(literal(1), Schema::Int), vec![]),
            (
                clause(Schema::Complement(Arc::new(literal(1))), Schema::Int),
                vec![],
            ),
            (list_of(reference()), vec![class()]),
            (clause(reference(), Schema::Int), vec![literal(1)]),
            // The definition is read as a value first and as a key after it.
            (
                Schema::Union(vec![clause(reference(), Schema::Int), reference()].into()),
                vec![literal(1)],
            ),
        ];
        for (supertype, definitions) in &reads_a_type {
            for built in &containers {
                assert!(
                    !stand_for_their_shapes(built, supertype, definitions),
                    "{built:?} below {supertype:?}"
                );
            }
            assert!(
                stand_for_their_shapes(&scalars, supertype, definitions),
                "no container below {supertype:?}"
            );
        }
        let at_least_one = Schema::refine(Schema::Int, vec![Constraint::Ge(OperandIx::new(0))]);
        let recursive = Schema::Union(vec![Schema::NoneType, list_of(reference())].into());
        let reads_none: [(Schema, Vec<Schema>); 6] = [
            (list_of(literal(1)), vec![]),
            (field(literal(1)), vec![]),
            (clause(Schema::Str, literal(1)), vec![]),
            (clause(Schema::Str, at_least_one), vec![]),
            (reference(), vec![recursive]),
            (reference(), vec![literal(1)]),
        ];
        for (supertype, definitions) in &reads_none {
            for built in &containers {
                assert!(
                    stand_for_their_shapes(built, supertype, definitions),
                    "{built:?} below {supertype:?}"
                );
            }
        }
    });
}

// THEORY: an-opaque-part-has-two-bounds
/// A schema is bounded by its atoms whose answer is a fact about a value: a constant past
/// the whole sets, a bound of a class of the program's own, a class that denotes a set and an
/// attribute stand, and a predicate, a class that answers for itself and a definition
/// holding one are cut to the side's bound.
#[test]
fn a_schema_is_bounded_by_the_atoms_that_are_facts() {
    Python::attach(|py| {
        let literals = pool(
            py,
            "[__import__('decimal').Decimal(1), type('Own', (), {'__ge__': lambda s, o: True})(), type('Plain', (), {}), type('Asks', (type,), {'__instancecheck__': lambda c, v: True})('Hooked', (), {})]",
        );
        let rule = Constraint::Predicate(PredIx::new(0));
        let ruled = Schema::refine(Schema::Str, vec![rule]);
        let lists_of = |item: Schema| Schema::list(SeqShape::homogeneous(item));
        let either = |leaf: Schema| Schema::union([leaf, lists_of(Schema::Ref(DefIx::new(0)))]);
        let attribute = |schema: Schema| {
            Schema::attr_record(vec![valgebra_core::Attribute {
                name: "a".into(),
                schema,
            }])
        };
        let defs = [
            either(literal(0)),
            either(ruled.clone()),
            Schema::Ref(DefIx::new(1)),
            attribute(ruled.clone()),
        ];
        let oracle = PoolRelations::new(py, &literals, &defs);
        let bounds = |schema: &Schema| {
            [Polarity::Narrow, Polarity::Widen]
                .map(|side| bounded_by_facts(&oracle, schema, side, &defs))
        };
        let class = |at: usize| Schema::Instance(ClassIx::new(at));
        for fact in [
            literal(0),
            Schema::refine(Schema::Int, vec![Constraint::Ge(OperandIx::new(1))]),
            class(2),
            attribute(Schema::Int),
            Schema::Ref(DefIx::new(0)),
        ] {
            assert_eq!(bounds(&fact), [fact.clone(), fact.clone()]);
        }
        for opaque in [
            class(3),
            Schema::Ref(DefIx::new(1)),
            Schema::Ref(DefIx::new(2)),
            Schema::Ref(DefIx::new(3)),
            Schema::Ref(DefIx::new(4)),
            Schema::SelfRef(0),
        ] {
            assert_eq!(
                bounds(&opaque),
                [Schema::Nothing, Schema::ANYTHING],
                "{opaque:?}"
            );
        }
        assert_eq!(bounds(&ruled), [Schema::Nothing, Schema::Str]);
        assert_eq!(
            bounds(&attribute(ruled.clone())),
            [attribute(Schema::Nothing), attribute(Schema::Str)]
        );
        assert_eq!(
            bounds(&Schema::union([literal(0), ruled])),
            [literal(0), Schema::union([literal(0), Schema::Str])]
        );
    });
}

/// Two constants, a list, an enumeration, a class, a float zero, the class of `...`, a class
/// no value is an instance of by its metaclass's code, and five predicates: one taking `1`
/// and `None`, one taking every value, one that raises, one telling the zeros apart, and one
/// taking every other value it is asked of, and then the class of `NotImplemented`.
const RULES: &str = "[1, 'a', [1], __import__('enum').Enum('Shade', 'DARK LIGHT'), type('Plain', (), {}), 0.0, type(...),
    type('Asks', (type,), {'__instancecheck__': lambda c, v: False})('Hooked', (), {}),
    lambda value: value == 1 or value is None, lambda value: True, lambda value: value.missing,
    lambda value: str(value) == '0.0', lambda value, asked=[]: asked.append(value) or len(asked) % 2 == 1,
    type(NotImplemented)]";

/// The code of [`RULES`].
const HOOKED: usize = 7;
const SOME: usize = 8;
const EVERY: usize = 9;
const RAISES: usize = 10;
const ONE_ZERO: usize = 11;
const IN_TURN: usize = 12;

/// Where the pool holds `code`.
fn pooled(code: Code) -> usize {
    match code {
        Code::Predicate(at) => at.get(),
        Code::Class(at) => at.get(),
    }
}

/// The class at `at`.
fn class(at: usize) -> Schema {
    Schema::Instance(ClassIx::new(at))
}

/// `base` refined by each predicate at `rules`.
fn of_all(rules: &[usize], base: Schema) -> Schema {
    let rules = rules
        .iter()
        .map(|&at| Constraint::Predicate(PredIx::new(at)));
    Schema::refine(base, rules.collect())
}

/// The bounds of the code of `pair`, over the constants of [`RULES`].
fn bounds_in(pair: [&Schema; 2], defs: &[Schema]) -> Vec<(usize, [Schema; 2])> {
    Python::attach(|py| {
        let literals = pool(py, RULES);
        let oracle = PoolRelations::new(py, &literals, defs);
        let (bounds, _) = bounds_of_code(py, &oracle, pair, &literals, defs);
        let mut read: Vec<(usize, [Schema; 2])> = bounds
            .into_iter()
            .map(|(code, bounds)| (pooled(code), bounds))
            .collect();
        read.sort();
        read
    })
}

/// The bounds of the code of `ruled` beside `other`, on either side of the pair.
fn bounds_beside(ruled: &Schema, other: &Schema) -> Vec<(usize, [Schema; 2])> {
    let [below, above] = [[ruled, other], [other, ruled]].map(|pair| bounds_in(pair, &[]));
    assert_eq!(below, above, "either side: {ruled:?}, {other:?}");
    below
}

/// The bounds of code that takes the constant `set`, and of code that refuses it.
fn takes(set: &Schema) -> [Schema; 2] {
    [set.clone(), Schema::ANYTHING]
}

fn refuses(set: &Schema) -> [Schema; 2] {
    [Schema::Nothing, set.clone().complement()]
}

// THEORY: a-predicate-is-a-variable
/// A predicate takes any set between two bounds: the constants a decider may ask it of and
/// it takes, and every value but the ones it refuses. A constant outside every refinement
/// holding it says nothing, and one in reach whose set holds another object, or a text of a
/// pattern, leaves the predicate out.
#[test]
fn a_predicate_is_bounded_by_the_constants_it_is_asked_of() {
    let [one, text, a_list, zero] = [0, 1, 2, 5].map(literal);
    let pattern = Schema::refine(Schema::Str, vec![Constraint::Regex("a|b".into())]);
    let any = || [Schema::Nothing, Schema::ANYTHING];
    for (base, other, bounds) in [
        (Schema::Str, Schema::Int, Some(any())),
        (Schema::Str, one.clone(), Some(any())),
        (Schema::Str, Schema::NoneType, Some(any())),
        (Schema::ANYTHING, Schema::Int, Some(any())),
        (Schema::Str, text.clone(), Some(refuses(&text))),
        (text.clone(), Schema::Int, Some(refuses(&text))),
        (Schema::Int, one.clone(), Some(takes(&one))),
        (
            Schema::NoneType,
            Schema::Int,
            Some(takes(&Schema::NoneType)),
        ),
        (Schema::Float, zero.clone(), Some(refuses(&zero))),
        (
            Schema::ANYTHING,
            Schema::union([one.clone(), text.clone()]),
            Some([one.clone(), text.clone().complement()]),
        ),
        (Schema::Str.complement(), text.clone(), Some(any())),
        (list_of(Schema::Int), one.clone(), Some(any())),
        (list_of(Schema::Int), a_list, None),
        (Schema::Str, pattern.clone(), None),
        (Schema::Int, pattern, Some(any())),
        (class(3), Schema::Int, None),
        (Schema::Str, class(3), Some(any())),
        (class(4), Schema::Int, Some(any())),
        (Schema::ANYTHING, class(4), Some(any())),
        (class(6), Schema::Int, None),
        (Schema::Str, class(6), Some(any())),
        (class(13), Schema::Int, None),
        (
            list_of(Schema::Str),
            Schema::list(SeqShape::fixed([text.clone()])),
            Some(any()),
        ),
    ] {
        let read = bounds_beside(&of_all(&[SOME], base.clone()), &other);
        let bounds: Vec<_> = bounds.map(|bounds| (SOME, bounds)).into_iter().collect();
        assert_eq!(read, bounds, "{base:?}, {other:?}");
    }
    assert_eq!(bounds_beside(&Schema::Str, &one), [], "no predicate");
}

// THEORY: a-predicate-is-a-variable
/// A class that answers `isinstance` itself is a predicate over every value, asked of every
/// constant beside it, and one that does not is no code.
#[test]
fn a_class_that_answers_for_itself_is_bounded_as_a_predicate_is() {
    let [one, text, a_list] = [0, 1, 2].map(literal);
    let [hooked, plain] = [HOOKED, 4].map(class);
    let any = [Schema::Nothing, Schema::ANYTHING];
    assert_eq!(
        bounds_beside(&hooked, &Schema::Int),
        [(HOOKED, any.clone())]
    );
    assert_eq!(
        bounds_beside(&list_of(hooked.clone()), &plain),
        [(HOOKED, any)]
    );
    assert_eq!(bounds_beside(&hooked, &one), [(HOOKED, refuses(&one))]);
    let constants = Schema::union([one, text]);
    assert_eq!(
        bounds_beside(&hooked, &constants),
        [(HOOKED, refuses(&constants))]
    );
    let pattern = Schema::refine(Schema::Str, vec![Constraint::Regex("a|b".into())]);
    for other in [a_list, pattern, class(3)] {
        assert_eq!(bounds_beside(&hooked, &other), [], "{other:?}");
    }
    assert_eq!(bounds_beside(&plain, &Schema::Int), []);
    let defs = [Schema::union([
        hooked.clone(),
        list_of(Schema::Ref(DefIx::new(0))),
    ])];
    assert_eq!(bounds_in([&hooked, &Schema::Ref(DefIx::new(0))], &defs), []);
}

// THEORY: a-predicate-is-a-variable
/// Beside a predicate, `bool` and an enumeration of identities are written as the union of
/// their constants on both sides and under a complement, a constant the pool holds taking its
/// slot, and `...`'s type as its one. A pair with none of them, or whose every atom a walk
/// reads as a proof does, is asked nothing, and so is one whose finite sets list too many.
#[test]
fn a_pair_is_written_by_the_constants_of_its_finite_sets() {
    Python::attach(|py| {
        let literals = pool(
            py,
            &format!(
                "[lambda value: True, True, (e := __import__('enum').Enum)('Hue', 'RED TEAL'), \
                 *(e('Many', [f'M{{n}}' for n in range({FINITE_VALUES} + past)]) for past in (0, 1)), \
                 type(...), type('Plain', (), {{}})]"
            ),
        );
        let oracle = PoolRelations::new(py, &literals, &[]);
        let ruled = Schema::refine(
            Schema::ANYTHING,
            vec![Constraint::Predicate(PredIx::new(0))],
        );
        let [hue, most, past, dots, plain] = [2, 3, 4, 5, 6].map(class);
        let written = |below: &Schema, above: &Schema| {
            let mut asked = None;
            let ask = |pair: [&Schema; 2], pool: &[Py<PyAny>]| {
                let added = &pool[literals.len()..];
                let added = added
                    .iter()
                    .map(|one| one.bind(py).repr().unwrap().to_string());
                asked = Some((pair.map(Schema::clone), added.collect::<Vec<_>>()));
                Ok(Relation::Unknown)
            };
            let read =
                read_by_the_constants_of(py, &oracle, [below, above], &literals, &[], ask).unwrap();
            assert_eq!(read.is_some(), asked.is_some());
            asked
        };
        // `False` is new to the pool, at slot 7, and `True` stands at 1.
        let truths = Schema::union([literal(7), literal(1)]);
        let falsehood = || vec!["False".to_owned()];
        assert_eq!(
            written(&list_of(Schema::Bool), &ruled),
            Some(([list_of(truths.clone()), ruled.clone()], falsehood()))
        );
        let without = |set: &Schema| Schema::meet([ruled.clone(), set.clone().complement()]);
        assert_eq!(
            written(&ruled, &without(&Schema::Bool)),
            Some(([ruled.clone(), without(&truths)], falsehood()))
        );
        let hues = Schema::union([literal(7), literal(8)]);
        let (_, added) = written(&hue, &ruled).unwrap();
        assert!(added[0].starts_with("<Hue.RED") && added[1].starts_with("<Hue.TEAL"));
        assert_eq!(written(&hue, &ruled).unwrap().0, [hues, ruled.clone()]);
        let dotted = Some(([literal(7), ruled.clone()], vec!["Ellipsis".to_owned()]));
        assert_eq!(written(&dots, &ruled), dotted);
        assert_eq!(written(&most, &ruled).unwrap().1.len(), FINITE_VALUES);
        for (below, above) in [
            (Schema::Int, &ruled),
            (plain, &ruled),
            (past, &ruled),
            (Schema::Bool, &Schema::Int),
            (hue, &Schema::Bool),
        ] {
            assert_eq!(written(&below, above), None, "{below:?} below {above:?}");
        }
    });
}

// THEORY: a-predicate-is-a-variable
/// A predicate is left out where its answers at a constant are no set of values: where it
/// raises, where it tells two values of one set apart or two calls apart, and where a
/// refusal may be another's. A definition's constants are named as the pair's are, and its
/// predicates left out.
#[test]
fn a_predicate_whose_answers_are_no_set_is_left_out() {
    let [one, text, zero] = [0, 1, 5].map(literal);
    let any = [Schema::Nothing, Schema::ANYTHING];
    assert_eq!(bounds_beside(&of_all(&[RAISES], Schema::Int), &one), []);
    assert_eq!(
        bounds_beside(&of_all(&[RAISES], Schema::Int), &text),
        [(RAISES, any.clone())]
    );
    assert_eq!(
        bounds_beside(&of_all(&[ONE_ZERO], Schema::Float), &zero),
        []
    );
    let ruled = of_all(&[IN_TURN], Schema::Int);
    let twice = Schema::union([ruled.clone(), list_of(ruled)]);
    assert_eq!(bounds_beside(&twice, &one), []);

    // Two predicates take what their refinement takes, and which of two refuses, or
    // whether the base's code does, is not read.
    let both = |base: Schema| of_all(&[SOME, EVERY], base);
    assert_eq!(
        bounds_beside(&both(Schema::Int), &one),
        [(SOME, takes(&one)), (EVERY, takes(&one))]
    );
    assert_eq!(bounds_beside(&both(Schema::Str), &text), []);
    let of_a_class = of_all(&[EVERY], class(HOOKED));
    assert_eq!(bounds_beside(&of_a_class, &one), [(HOOKED, refuses(&one))]);
    let under = Schema::union([of_all(&[SOME], Schema::Str), Schema::Int]);
    let nested = of_all(&[EVERY], under);
    assert_eq!(bounds_beside(&nested, &text), [(SOME, refuses(&text))]);

    // A predicate is one wherever it stands, and is left out where one place leaves it out.
    let places = Schema::union([
        of_all(&[SOME], Schema::Str),
        list_of(of_all(&[SOME], Schema::Int)),
    ]);
    assert_eq!(
        bounds_beside(&places, &Schema::Float),
        [(SOME, any.clone())]
    );
    assert_eq!(bounds_beside(&places, &one), [(SOME, takes(&one))]);
    let raised = Schema::union([
        of_all(&[RAISES], Schema::Int),
        of_all(&[EVERY], Schema::Int),
    ]);
    assert_eq!(bounds_beside(&raised, &one), [(EVERY, takes(&one))]);

    // A definition's constants are named as the pair's are, and its predicates left out.
    let ruled = of_all(&[SOME], Schema::Str);
    let defs = [
        Schema::union([text.clone(), list_of(Schema::Ref(DefIx::new(0)))]),
        Schema::union([ruled.clone(), list_of(Schema::Ref(DefIx::new(1)))]),
    ];
    let beside = |at: usize| bounds_in([&ruled, &Schema::Ref(DefIx::new(at))], &defs[..=at]);
    assert_eq!(beside(0), [(SOME, refuses(&text))]);
    assert_eq!(beside(1), []);
}

/// A predicate is asked of [`FINITE_VALUES`] constants and of none past them, where a
/// constant in reach leaves it out.
#[test]
fn a_predicate_is_asked_of_so_many_constants() {
    Python::attach(|py| {
        let literals = pool(
            py,
            "[*range(65), lambda value, asked=[]: asked.append(value) or True, 'a']",
        );
        let oracle = PoolRelations::new(py, &literals, &[]);
        let asked = |count: usize, base: Schema| {
            let rule = literals[65].bind(py);
            let calls = rule.getattr("__defaults__").unwrap().get_item(0).unwrap();
            calls.call_method0("clear").unwrap();
            let constants = Schema::union((0..count).map(literal));
            let pair = [&ruled_by(65, base), &constants];
            let (bounds, _) = bounds_of_code(py, &oracle, pair, &literals, &[]);
            let takes = bounds
                .get(&Code::Predicate(PredIx::new(65)))
                .map(|[least, _]| *least == constants);
            (takes, calls.len().unwrap())
        };
        assert_eq!(
            asked(FINITE_VALUES, Schema::Int),
            (Some(true), FINITE_VALUES)
        );
        assert_eq!(asked(FINITE_VALUES + 1, Schema::Int), (None, 0));
        assert_eq!(asked(FINITE_VALUES + 1, Schema::Str), (Some(false), 0));
    });
}

/// A subject with a part no bound closes holds infinitely many values, and is
/// left to the deciders: a record open to more keys, a sequence of any length
/// past its prefix, and one met with an exact length whose items are not all
/// one schema.
#[test]
fn a_subject_with_an_unbounded_part_is_not_enumerated() {
    Python::attach(|py| {
        let literals = pool(py, "[1, 'a']");
        let read = |schema: &Schema| reprs(py, values_of(py, schema, &literals).unwrap());
        let open = Schema::keyed_map(
            vec![Field {
                name: "a".into(),
                schema: literal(0),
                required: true,
            }],
            vec![valgebra_core::MapClause {
                key: Schema::Str,
                value: Schema::Int,
            }],
        );
        assert_eq!(read(&open), None, "a record open to more keys");
        let longer = Schema::list(SeqShape::prefix_tail([literal(0)], literal(1)));
        assert_eq!(
            read(&longer),
            None,
            "a sequence of any length past its prefix"
        );
        let any_list = Schema::list(SeqShape::homogeneous(Schema::Anything(Spelling::Any)));
        let two = Schema::refine(any_list, vec![Constraint::MinLen(2), Constraint::MaxLen(2)]);
        let mixed = Schema::Intersection(vec![longer, two].into());
        assert_eq!(read(&mixed), None, "a prefix is no one item schema");
    });
}

/// The walk check reads every node a supertype holds: a class inside a set's
/// element or under a refinement's base is code a second call may answer
/// differently.
#[test]
fn a_class_inside_a_set_or_a_refinement_is_found() {
    Python::attach(|py| {
        let literals = pool(py, "[1]");
        let oracle = PoolRelations::new(py, &literals, &[]);
        let alike = |schema: &Schema| walked_alike(py, &oracle, schema, &literals, &[]);
        let class = Schema::Instance(ClassIx::new(0));
        assert!(alike(&Schema::set(Schema::Int)));
        assert!(
            !alike(&Schema::set(class.clone())),
            "inside a set's element"
        );
        let of_classes = Schema::list(SeqShape::homogeneous(class));
        let refined = Schema::Refine {
            base: Arc::new(of_classes),
            constraints: vec![Constraint::MinLen(1)].into(),
        };
        assert!(!alike(&refined), "under a refinement's base");
    });
    // A class whose instances are a set is read as the set it denotes, and one whose
    // metaclass answers `isinstance` itself is not.
    Python::attach(|py| {
        let literals = pool(
            py,
            "[type('Plain', (), {}), type('Asks', (type,), {'__instancecheck__': lambda c, v: True})('Hooked', (), {})]",
        );
        let oracle = PoolRelations::new(py, &literals, &[]);
        let alike = |at: usize| {
            let class = Schema::Instance(ClassIx::new(at));
            walked_alike(py, &oracle, &Schema::set(class), &literals, &[])
        };
        assert!(alike(0), "a class that denotes a set");
        assert!(!alike(1), "a class that answers for itself");
    });
}

/// `base` refined by the predicate at `at`.
fn ruled_by(at: usize, base: Schema) -> Schema {
    let rule = Constraint::Predicate(valgebra_core::PredIx::new(at));
    Schema::refine(base, vec![rule])
}

/// `list[item]`.
fn list_of(item: Schema) -> Schema {
    Schema::list(SeqShape::homogeneous(item))
}

/// The constants of [`terms_under_rules`], its two predicates, and its class that answers
/// `isinstance` itself.
const THREE_RULES: &str =
    "[1, 'a', 'b', lambda value: value == 1 or value == 'a' or value is None, lambda value: False,
    type('Asks', (type,), {'__instancecheck__': lambda c, v: v == 1})('Hooked', (), {})]";

/// What `pair` is answered at the bounds of its predicates.
fn at_the_bounds(
    py: Python<'_>,
    oracle: &PoolRelations<'_, '_>,
    literals: &[Py<PyAny>],
    pair: [&Schema; 2],
) -> Option<Relation> {
    let by_values =
        |below: &Schema, above: &Schema| read_by_values(py, oracle, below, above, literals, &[]);
    read_at_the_bounds_of_its_code(py, oracle, pair, literals, &[], by_values).unwrap()
}

/// Constants, patterns, classes and containers, each beside its refinement by the predicate
/// at `3`, the list of one and the complement of one, and lists of lists by it and by the
/// one at `4`, alone, in a union and in a meet with the other's complement.
fn terms_under_rules() -> Vec<Schema> {
    let constant = |at: usize| Schema::Literal(ConstIx::new(at));
    let ruled = |base: Schema| ruled_by(3, base);
    let lists_by = |at: usize| list_of(ruled_by(at, list_of(Schema::Int)));
    let words = Schema::refine(Schema::Str, vec![Constraint::Regex("a|b".into())]);
    let of_two = Schema::union([constant(1), constant(2)]);
    let plain = [
        Schema::Int,
        Schema::Str,
        Schema::NoneType,
        Schema::ANYTHING,
        constant(0),
        constant(1),
        of_two.clone(),
        words.clone(),
        list_of(Schema::Str),
    ];
    let mut terms: Vec<Schema> = plain.to_vec();
    terms.extend(plain.iter().cloned().map(ruled));
    terms.extend(plain.iter().map(|base| list_of(ruled(base.clone()))));
    terms.extend(plain.iter().map(|base| ruled(base.clone()).complement()));
    terms.push(Schema::meet([of_two, ruled(words)]));
    terms.extend([3, 4].map(lists_by));
    terms.extend([3, 4].map(|at| Schema::union([lists_by(at), Schema::Int])));
    terms.push(Schema::meet([lists_by(3), lists_by(4).complement()]));
    let hooked = class(5);
    terms.extend([
        hooked.clone(),
        hooked.clone().complement(),
        ruled(hooked.clone()),
    ]);
    terms.extend([list_of(hooked.clone()), list_of(hooked.complement())]);
    terms
}

/// A pair left open at the least its code makes its difference is asked nothing at the most:
/// a name no definition holds is a set no reading knows, so the integers are left open below
/// it, whatever the predicate beside it takes.
#[test]
fn a_pair_open_at_the_least_is_not_asked_at_the_most() {
    Python::attach(|py| {
        let literals = pool(py, THREE_RULES);
        let oracle = PoolRelations::new(py, &literals, &[]);
        let unknown = Schema::Ref(DefIx::new(9));
        let supertype = Schema::union([unknown, ruled_by(3, Schema::Str)]);
        let asked = Cell::new(0);
        let read = read_at_the_bounds_of_its_code(
            py,
            &oracle,
            [&Schema::Int, &supertype],
            &literals,
            &[],
            |_, _| {
                asked.set(asked.get() + 1);
                Ok(Relation::Unknown)
            },
        );
        assert_eq!((read.unwrap(), asked.get()), (None, 1));
    });
}

/// Code that stands twice in a pair is said to, which is where a place may be one both sides
/// hold, whether a constant beside it is asked of it or none is.
#[test]
fn code_that_stands_twice_is_said_to_beside_a_constant_and_beside_none() {
    Python::attach(|py| {
        let literals = pool(py, THREE_RULES);
        let oracle = PoolRelations::new(py, &literals, &[]);
        let ruled = ruled_by(3, Schema::Int);
        let constant = Schema::Literal(ConstIx::new(1));
        let or_the_constant = |schema: Schema| Schema::union([schema, constant.clone()]);
        let thrice = Schema::tuple(SeqShape::fixed([ruled.clone(), ruled.clone()]));
        for (pair, twice) in [
            ([ruled.clone(), Schema::Int], false),
            ([ruled.clone(), list_of(ruled.clone())], true),
            ([ruled.clone(), or_the_constant(Schema::Int)], false),
            (
                [ruled.clone(), or_the_constant(list_of(ruled.clone()))],
                true,
            ),
            ([list_of(ruled.clone()), or_the_constant(thrice)], true),
        ] {
            let sides = [&pair[0], &pair[1]];
            let (bounds, repeats) = bounds_of_code(py, &oracle, sides, &literals, &[]);
            assert_eq!((bounds.len(), repeats), (1, twice), "{pair:?}");
        }
    });
}

// THEORY: a-predicate-is-a-variable
/// The answer a pair is given at the bounds of its predicates stands under each assignment
/// of sets to them, one outside the complements of its sides and one inside, over every pair
/// of [`terms_under_rules`]: one read as an inclusion is refuted under none, one refuted is
/// proved under none, and one left undecided there is one two assignments part, which no
/// reading of the rules decides. One whose predicate a reading asks of a text is left to it.
#[test]
fn an_answer_at_the_bounds_of_its_predicates_stands_under_every_assignment() {
    Python::attach(|py| {
        let literals = pool(py, THREE_RULES);
        let oracle = PoolRelations::new(py, &literals, &[]);
        let at_the_bounds =
            |left: &Schema, right: &Schema| at_the_bounds(py, &oracle, &literals, [left, right]);
        let related =
            |left: &Schema, right: &Schema| left.subtype_relation_under(right, &oracle, &[]);
        // One bit says whether code takes the most it may, on one side of a complement.
        let under = |assignment: usize, [left, right]: [&Schema; 2]| {
            let (bounds, _) = bounds_of_code(py, &oracle, [left, right], &literals, &[]);
            let given = |atom: Atom<'_>, inside: bool| {
                let code = Code::of(atom)?;
                let place = 2 * (pooled(code) - 3) + usize::from(inside);
                Some(bounds.get(&code)?[assignment >> place & 1].clone())
            };
            let [left, right] =
                [left, right].map(|side| side.assigned(&given).unwrap_or_else(|| side.clone()));
            related(&left, &right)
        };
        let terms = terms_under_rules();
        let mut read = [0; 3];
        for left in &terms {
            for right in &terms {
                let Some(answer) = at_the_bounds(left, right) else {
                    continue;
                };
                let answers: Vec<Relation> = (0..64)
                    .map(|assignment| under(assignment, [left, right]))
                    .collect();
                let of = |one: Relation| answers.contains(&one);
                let (stands, at) = match answer {
                    Relation::Holds => (!of(Relation::Fails), 0),
                    Relation::Fails => (!of(Relation::Holds), 1),
                    Relation::Unknown => (of(Relation::Holds) && of(Relation::Fails), 2),
                };
                assert!(stands, "{left:?} <= {right:?}: {answer:?}, and {answers:?}");
                read[at] += 1;
                let as_it_stands = related(left, right);
                assert!(
                    as_it_stands == answer || as_it_stands == Relation::Unknown,
                    "{left:?} <= {right:?}: {answer:?}, and {as_it_stands:?} as it stands"
                );
            }
        }
        assert!(read.iter().all(|&pairs| pairs > 50), "{read:?} pairs read");
    });
}

// THEORY: a-predicate-is-a-variable
/// A pair is undecided at once where two assignments of its predicates part it, and decided
/// where the bounds of its difference do. A predicate answers apart in a set and in the set's
/// complement, and a place both sides of the pair hold is one set.
#[test]
fn a_pair_is_read_at_the_bounds_of_each_place_its_predicates_stand_in() {
    Python::attach(|py| {
        let literals = pool(py, THREE_RULES);
        let oracle = PoolRelations::new(py, &literals, &[]);
        let constant = |at: usize| Schema::Literal(ConstIx::new(at));
        let ruled = |base: Schema| ruled_by(3, base);
        let lists_by = |at: usize| list_of(ruled_by(at, list_of(Schema::Int)));
        let words = Schema::refine(Schema::Str, vec![Constraint::Regex("a|b".into())]);
        let of_two = Schema::union([constant(1), constant(2)]);
        let ruled_words = Schema::meet([of_two, ruled(words.clone())]);
        let text = ruled(list_of(Schema::Str));
        let texts_or_ruled = Schema::union([list_of(Schema::Str), list_of(ruled(Schema::Str))]);
        let outside = ruled(Schema::Str).complement();
        let rest = Schema::meet([Schema::Str, outside.clone()]);
        let pair_of = |first, second| Schema::tuple(SeqShape::fixed([first, second]));
        let both_ways = pair_of(ruled(Schema::Str), rest.clone());
        let halves = Schema::union([ruled(Schema::Str), rest]);
        let int_or_ruled = Schema::union([Schema::Int, ruled(Schema::Str)]);
        let with_a_number = |other: Schema| Schema::union([ruled_by(4, Schema::Int), other]);
        let hooked = class(5);
        let either = Schema::union([hooked.clone(), hooked.clone().complement()]);
        for (left, right, answer) in [
            (&ruled(Schema::Str), Schema::Int, Some(Relation::Unknown)),
            (&Schema::Str, ruled(Schema::Str), Some(Relation::Unknown)),
            (&lists_by(3), lists_by(4), Some(Relation::Unknown)),
            // Standing both ways, it leaves the texts where it takes none, and nothing where all.
            (
                &texts_or_ruled,
                list_of(ruled(Schema::Str)),
                Some(Relation::Unknown),
            ),
            (&ruled(Schema::Str), Schema::Str, Some(Relation::Holds)),
            (&Schema::Int, ruled(Schema::Str), Some(Relation::Fails)),
            // Its answers in a set and in the set's complement are two.
            (&Schema::Str, halves, Some(Relation::Unknown)),
            // So they are of the two places of one side, where the other holds neither.
            (
                &both_ways,
                pair_of(Schema::Str, Schema::Int),
                Some(Relation::Unknown),
            ),
            // A place both sides hold is one set, and the assignments giving it two bound the
            // pair, whether they decide it or not.
            (&text, text.clone(), None),
            (&outside, outside.clone(), None),
            (
                &ruled(Schema::Int),
                int_or_ruled.clone(),
                Some(Relation::Holds),
            ),
            (&int_or_ruled, ruled(Schema::Str), Some(Relation::Fails)),
            (&Schema::Str, Schema::Int, None),
            // A class that answers `isinstance` itself is read as a predicate is.
            (&hooked, Schema::Str, Some(Relation::Unknown)),
            (&hooked, hooked.clone(), None),
            (&Schema::ANYTHING, either, Some(Relation::Unknown)),
            (&hooked, Schema::union([hooked.clone(), Schema::Int]), None),
            // One answer of its code proves no pair, which is left to a decider that asks for it.
            (&constant(0), hooked.clone(), None),
            // It refutes one a value is outside of: a text it takes, and in a pair the number it
            // refuses, which no set beside it names.
            (&ruled(constant(1)), Schema::Int, Some(Relation::Fails)),
            (
                &pair_of(constant(0), Schema::Int),
                pair_of(constant(0), ruled_by(4, Schema::Int)),
                Some(Relation::Fails),
            ),
            (
                &pair_of(constant(0), Schema::Str),
                pair_of(constant(0), ruled_by(4, Schema::Str)),
                Some(Relation::Unknown),
            ),
            // The value is outside with a place both sides hold at two bounds, not at one set.
            (
                &Schema::union([Schema::Str, ruled(Schema::Int)]),
                ruled(Schema::union([Schema::Str, Schema::Int])),
                Some(Relation::Unknown),
            ),
            (&ruled(constant(2)), Schema::Int, None),
            (&with_a_number(ruled(constant(2))), Schema::Int, None),
            (
                &with_a_number(constant(1)),
                int_or_ruled.clone(),
                Some(Relation::Holds),
            ),
            (
                &with_a_number(constant(2)),
                ruled(Schema::Str),
                Some(Relation::Fails),
            ),
            (
                &ruled(Schema::Str),
                Schema::union([constant(1), Schema::Int]),
                Some(Relation::Unknown),
            ),
            // Asked of a text.
            (&words, ruled(Schema::Str), None),
            (&ruled_words, constant(1), None),
        ] {
            let read = at_the_bounds(py, &oracle, &literals, [left, &right]);
            assert_eq!(read, answer, "{left:?} <= {right:?}");
        }
        for (left, right) in [(&words, ruled(Schema::Str)), (&ruled_words, constant(1))] {
            assert_ne!(
                left.subtype_relation_under(&right, &oracle, &[]),
                Relation::Unknown,
                "{left:?} <= {right:?}"
            );
        }
    });
}

// THEORY: a-predicate-is-a-variable
/// A pair that holds where its predicate takes nothing, and that only a reading past the
/// rules decides where it takes every value, is decided at its bounds: undecided for a
/// record of a `datetime` and an integer under three rules, which holds a value, the search
/// for one building no instance and the rules leaving it open, and proved for the lists of
/// integers and instances below the ones of integers and the rest of them, where a class
/// that denotes a set stands on both sides. The set alone holds
/// no predicate to read it at.
#[test]
fn a_pair_open_to_the_rules_at_its_bounds_is_read_past_them_there() {
    Python::attach(|py| {
        let code = c"[__import__('datetime').datetime, lambda value: False]";
        let literals: Vec<Py<PyAny>> = py.eval(code, None, None).unwrap().extract().unwrap();
        let oracle = PoolRelations::new(py, &literals, &[]);
        let record = |fields: &[(&str, Schema)], openness| {
            let fields = fields.iter().map(|(name, schema)| Field {
                name: (*name).into(),
                schema: schema.clone(),
                required: true,
            });
            Schema::record(fields.collect(), openness)
        };
        let closed = |name| record(&[(name, Schema::Int)], Openness::Closed);
        let empty = record(&[], Openness::Closed);
        let not_empty = empty.clone().complement();
        let made = class(0);
        let set = Schema::meet([
            record(
                &[("at", made.clone()), ("gone", Schema::Int)],
                Openness::Closed,
            ),
            Schema::union([not_empty.clone(), closed("yellow")]),
            Schema::union([not_empty.clone(), closed("green")]),
            Schema::union([
                Schema::meet([empty, closed("tasks")]),
                Schema::meet([not_empty, record(&[("gone", Schema::Bool)], Openness::Open)]),
            ]),
        ]);
        let is_open = |left: &Schema, right: &Schema| {
            let by_the_rules = left.subtype_relation_beside(right, &oracle, &[], || {
                let read = read_by_values(py, &oracle, left, right, &literals, &[]);
                assert_eq!(read.unwrap(), Relation::Unknown);
                Some(Relation::Unknown)
            });
            by_the_rules == Relation::Unknown
        };
        assert!(is_open(&set, &Schema::Nothing));
        let at_the_bounds =
            |left: &Schema, right: &Schema| at_the_bounds(py, &oracle, &literals, [left, right]);
        let under_the_rule = |schema: &Schema| ruled_by(1, schema.clone());
        assert_eq!(
            at_the_bounds(&under_the_rule(&set), &Schema::Nothing),
            Some(Relation::Unknown)
        );
        let lists = list_of(Schema::union([Schema::Int, made]));
        let ints = list_of(Schema::Int);
        let split = Schema::union([
            ints.clone(),
            Schema::meet([lists.clone(), ints.complement()]),
        ]);
        assert!(is_open(&lists, &split));
        assert_eq!(
            at_the_bounds(&under_the_rule(&lists), &split),
            Some(Relation::Holds)
        );
        let or_ruled_texts = Schema::union([split.clone(), under_the_rule(&Schema::Str)]);
        assert_eq!(
            at_the_bounds(&under_the_rule(&lists), &or_ruled_texts),
            Some(Relation::Holds)
        );
        assert_eq!(at_the_bounds(&set, &Schema::Nothing), None);
        // Open where the predicate takes nothing too, a pair is left to its own readings.
        let or_ruled_text = Schema::union([lists, under_the_rule(&Schema::Str)]);
        let or_text = Schema::union([split, Schema::Str]);
        assert_eq!(at_the_bounds(&or_ruled_text, &or_text), None);
    });
}

// THEORY: a-predicate-is-a-variable
/// A set holding a predicate, less itself, is undecided at its bounds, and so it is below
/// the texts: what it leaves out is a set there, on the other side of the relation. A
/// predicate given no assignment, beside a pattern whose texts its base holds, is no set and
/// moves across nothing: the integers of the predicate at `3` or the texts of the one at `4`
/// or the values outside two words, less themselves, are left to the pair's own readings.
#[test]
fn a_set_less_itself_is_undecided_at_its_bounds() {
    Python::attach(|py| {
        let literals = pool(py, "[1, 2, 'a', lambda value: True, lambda value: True]");
        let oracle = PoolRelations::new(py, &literals, &[]);
        let less_itself =
            |schema: &Schema| Schema::meet([schema.clone(), schema.clone().complement()]);
        let of_length =
            |most: usize| Schema::refine(list_of(Schema::ANYTHING), vec![Constraint::MaxLen(most)]);
        let ruled_lists = ruled_by(3, list_of(Schema::ANYTHING));
        let unique = Schema::meet([
            list_of(Schema::Str),
            of_length(400),
            Schema::union([of_length(1), ruled_lists]),
        ]);
        let difference = less_itself(&unique);
        for above in [Schema::Nothing, Schema::Str] {
            assert_eq!(
                at_the_bounds(py, &oracle, &literals, [&difference, &above]),
                Some(Relation::Unknown),
                "{above:?}"
            );
        }
        let words = Schema::refine(Schema::Str, vec![Constraint::Regex("a|b".into())]);
        let beside_words = Schema::union([
            words.complement(),
            ruled_by(3, Schema::Int),
            ruled_by(4, Schema::Str),
        ]);
        let difference = less_itself(&beside_words);
        let read = at_the_bounds(py, &oracle, &literals, [&difference, &Schema::Nothing]);
        assert_ne!(read, Some(Relation::Holds));
    });
}

// THEORY: a-predicate-is-a-variable
/// A pair read at its bounds is read by values once at each, and not again for its answer to
/// stand: neither where no constant is asked of its predicate, so the bounds are the pair the
/// answer stands on, nor where one is, so that pair is the one asked.
#[test]
fn a_pair_is_asked_again_only_where_its_answer_stands_on_another() {
    Python::attach(|py| {
        let literals = pool(
            py,
            "[__import__('datetime').datetime, lambda value: False, 'a']",
        );
        let oracle = PoolRelations::new(py, &literals, &[]);
        let ints = list_of(Schema::Int);
        let lists = list_of(Schema::union([Schema::Int, class(0)]));
        let rest = Schema::meet([lists.clone(), ints.clone().complement()]);
        for (left, right, answer, readings) in [
            (lists, Schema::union([ints, rest]), Some(Relation::Holds), 1),
            (Schema::Literal(ConstIx::new(2)), Schema::Int, None, 0),
        ] {
            let read = Cell::new(0);
            let by_values = |below: &Schema, above: &Schema| {
                read.set(read.get() + 1);
                read_by_values(py, &oracle, below, above, &literals, &[])
            };
            let pair = [&ruled_by(1, left), &right];
            let at_its_bounds =
                read_at_the_bounds_of_its_code(py, &oracle, pair, &literals, &[], by_values);
            assert_eq!(at_its_bounds.unwrap(), answer, "{pair:?}");
            assert_eq!(read.get(), readings, "{pair:?}");
        }
    });
}
