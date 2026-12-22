use std::sync::Arc;

use pyo3::types::PyList;
use valgebra_core::{ConstIx, DefIx, Field, OperandIx, PredIx, SeqShape, Spelling};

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
        assert!(!alike(
            &Schema::Instance(valgebra_core::ClassIx::new(0)),
            &[]
        ));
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
        let class = |at: usize| Schema::Instance(valgebra_core::ClassIx::new(at));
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

// THEORY: a-predicate-is-a-variable
/// A predicate is opaque where no decider asks it of a value: where its refinement takes no
/// constant the pair names, no member of an enumeration, no `None`, and no text beside a
/// pattern, and where no definition holds it.
#[test]
fn a_predicate_is_opaque_where_no_reading_asks_it() {
    Python::attach(|py| {
        let literals = pool(
            py,
            "[1, 'a', [1], __import__('enum').Enum('Shade', 'DARK LIGHT'), type('Plain', (), {})]",
        );
        let rule = |at: usize| Constraint::Predicate(PredIx::new(at));
        let ruled = |base: Schema| Schema::refine(base, vec![rule(0)]);
        let lists_of = |item: Schema| Schema::list(SeqShape::homogeneous(item));
        let class = |at: usize| Schema::Instance(valgebra_core::ClassIx::new(at));
        let pattern = Schema::refine(Schema::Str, vec![Constraint::Regex("a|b".into())]);
        let defs = [
            Schema::union([literal(1), lists_of(Schema::Ref(DefIx::new(0)))]),
            Schema::union([ruled(Schema::Str), lists_of(Schema::Ref(DefIx::new(1)))]),
        ];
        let read = |pair: [&Schema; 2], defs: &[Schema]| {
            let oracle = PoolRelations::new(py, &literals, defs);
            let mut read: Vec<usize> = opaque_predicates(py, &oracle, pair, &literals, defs)
                .into_iter()
                .map(PredIx::get)
                .collect();
            read.sort_unstable();
            read
        };
        let is_opaque = |ruled: &Schema, other: &Schema| {
            let answers = [[ruled, other], [other, ruled]].map(|pair| read(pair, &[]) == [0]);
            assert_eq!(answers[0], answers[1], "either side: {ruled:?}, {other:?}");
            answers[0]
        };
        for (base, other, opaque) in [
            (Schema::Str, Schema::Int, true),
            (Schema::Str, literal(0), true),
            (Schema::Str, literal(1), false),
            (lists_of(Schema::Int), literal(1), true),
            (lists_of(Schema::Int), literal(2), false),
            (Schema::Str, pattern.clone(), false),
            (Schema::Int, pattern.clone(), true),
            (Schema::NoneType, Schema::Int, false),
            (Schema::ANYTHING, Schema::Int, false),
            (class(3), Schema::Int, false),
            (Schema::Str, class(3), true),
            (class(4), Schema::Int, true),
            (Schema::Str.complement(), literal(1), false),
            (
                lists_of(Schema::Str),
                Schema::list(SeqShape::fixed([literal(1)])),
                true,
            ),
        ] {
            assert_eq!(
                is_opaque(&ruled(base.clone()), &other),
                opaque,
                "{base:?}, {other:?}"
            );
        }
        assert!(
            read([&Schema::Str, &Schema::Int], &[]).is_empty(),
            "no predicate"
        );
        // One predicate is one variable, asked of a value where any place of it is.
        let places = Schema::union([ruled(Schema::Str), lists_of(ruled(Schema::Int))]);
        assert!(is_opaque(&places, &Schema::Float));
        assert!(!is_opaque(&places, &literal(0)));
        let other = Schema::refine(Schema::Int, vec![rule(1)]);
        assert_eq!(read([&ruled(Schema::Str), &other], &[]), [0, 1]);
        let pair = [&ruled(Schema::Str), &Schema::union([other, literal(0)])];
        assert_eq!(read(pair, &[]), [0]);
        // A definition's constants are named as the pair's are, and its predicates left out.
        let text = ruled(Schema::Str);
        let none: [usize; 0] = [];
        assert_eq!(read([&text, &Schema::Ref(DefIx::new(0))], &defs[..1]), none);
        assert_eq!(read([&text, &Schema::Ref(DefIx::new(1))], &defs), none);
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
        let class = Schema::Instance(valgebra_core::ClassIx::new(0));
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
            let class = Schema::Instance(valgebra_core::ClassIx::new(at));
            walked_alike(py, &oracle, &Schema::set(class), &literals, &[])
        };
        assert!(alike(0), "a class that denotes a set");
        assert!(!alike(1), "a class that answers for itself");
    });
}

// THEORY: a-predicate-is-a-variable
/// A pair that turns on its predicates is one no reading of the rules decides, over every
/// pair of a table of constants, patterns, classes and containers and their refinements by
/// a predicate. One whose predicate a reading asks of a constant or a text is left to it.
#[test]
fn a_pair_that_turns_on_its_predicates_is_one_no_decider_answers() {
    Python::attach(|py| {
        let code = c"[1, 'a', 'b', lambda value: value == 1 or value == 'a' or value is None]";
        let literals: Vec<Py<PyAny>> = py.eval(code, None, None).unwrap().extract().unwrap();
        let oracle = PoolRelations::new(py, &literals, &[]);
        let constant = |at: usize| Schema::Literal(ConstIx::new(at));
        let ruled = |base: Schema| {
            let rule = Constraint::Predicate(valgebra_core::PredIx::new(3));
            Schema::refine(base, vec![rule])
        };
        let list_of = |item: Schema| Schema::list(SeqShape::homogeneous(item));
        let turns = |left: &Schema, right: &Schema| {
            let by_values = |below: &Schema, above: &Schema| {
                read_by_values(py, &oracle, below, above, &literals, &[])
            };
            turns_on_its_predicates(py, &oracle, [left, right], &literals, &[], by_values).unwrap()
        };
        let decided = |left: &Schema, right: &Schema| {
            left.subtype_relation_under(right, &oracle, &[]) != Relation::Unknown
        };
        let words = Schema::refine(Schema::Str, vec![Constraint::Regex("a|b".into())]);
        let plain = [
            Schema::Int,
            Schema::Str,
            Schema::NoneType,
            Schema::ANYTHING,
            constant(0),
            constant(1),
            Schema::union([constant(1), constant(2)]),
            words.clone(),
            list_of(Schema::Str),
        ];
        let mut terms: Vec<Schema> = plain.to_vec();
        terms.extend(plain.iter().cloned().map(ruled));
        terms.extend(plain.iter().map(|base| list_of(ruled(base.clone()))));
        terms.extend(plain.iter().map(|base| ruled(base.clone()).complement()));
        let of_two = Schema::union([constant(1), constant(2)]);
        let ruled_words = Schema::meet([of_two, ruled(words.clone())]);
        terms.push(ruled_words.clone());
        let mut turned = 0;
        for left in &terms {
            for right in &terms {
                if turns(left, right) {
                    turned += 1;
                    assert!(!decided(left, right), "{left:?} <= {right:?}");
                }
            }
        }
        assert!(turned > 50, "{turned} pairs turn");

        assert!(
            turns(&ruled(Schema::Str), &Schema::Int),
            "`str` where it takes every value"
        );
        assert!(
            turns(&Schema::Str, &ruled(Schema::Str)),
            "`str` where it takes none"
        );
        assert!(!turns(&ruled(Schema::Str), &Schema::Str), "held by both");
        assert!(!turns(&Schema::Int, &ruled(Schema::Str)), "refuted by both");
        assert!(!turns(&Schema::Str, &Schema::Int), "no predicate");
        for (left, right) in [(&words, ruled(Schema::Str)), (&ruled_words, constant(1))] {
            assert!(!turns(left, &right), "asked of a text or a constant");
            assert!(decided(left, &right), "{left:?} <= {right:?}");
        }
    });
}
