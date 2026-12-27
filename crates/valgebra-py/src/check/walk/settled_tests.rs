//! What admits the values of a container with no walk, read once for the container
//! ([`Settled`](super::scalar::Settled)), and a union left to one branch: which reading each
//! takes, and that it answers as the walk of the same values one by one.

use std::sync::Arc;

use pyo3::types::{PyDict, PyModule};
use valgebra_core::{
    Attribute, ConstIx, Constraint, Field, MapClause, Openness, OperandIx, SeqShape,
};

use super::record::{Decided, str_keyed_dict_read};
use super::taken::{Reading, counted};
use super::*;
use crate::check::index::ValidatorIndex;
use crate::check::{WalkState, build_index};

/// The classes and constants the schemas here index: `Asked` answers for an instance by code
/// that counts its runs, `Fatal` by code that raises a signal, and `P` and `Q` by `type`'s.
const HELD: &std::ffi::CStr = c"class Made(type):\n\
\x20   calls = 0\n\
\x20   def __instancecheck__(cls, value):\n\
\x20       Made.calls += 1\n\
\x20       return value == 7\n\
class Raises(type):\n\
\x20   def __instancecheck__(cls, value): raise KeyboardInterrupt\n\
class Asked(metaclass=Made): pass\n\
class Fatal(metaclass=Raises): pass\n\
class P: pass\n\
class Q: pass\n\
class S(P): pass\n\
class Hidden:\n\
\x20   @property\n\
\x20   def __class__(self): raise KeyboardInterrupt\n\
def refuses(value): return False\n\
def raises(value): raise KeyError(value)\n\
POOL = [Asked, Fatal, P, Q, 'a', 'b', 5, 9, refuses, raises]\n\
VALUES = [None, 'a', 'b', 'c', P(), Q(), S(), Asked(), 7, 0, -1, 1.5, 2 ** 70, True, b'a']\n";

/// The module [`HELD`] makes and the pool the schemas index.
fn held<'py>(py: Python<'py>, name: &std::ffi::CStr) -> (Bound<'py, PyModule>, Vec<Py<PyAny>>) {
    let module = PyModule::from_code(py, HELD, name, name).expect("the module compiles");
    let pool = module.getattr("POOL").and_then(|pool| pool.extract());
    (module, pool.expect("a pool"))
}

/// `source` evaluated over what `module` holds.
fn evaluated<'py>(module: &Bound<'py, PyModule>, source: &str) -> Bound<'py, PyAny> {
    let source = std::ffi::CString::new(source).expect("no nul");
    let value = module.py().eval(&source, Some(&module.dict()), None);
    value.expect("the value evaluates")
}

fn class(at: usize) -> Schema {
    Schema::Instance(ClassIx::new(at))
}

fn union(members: &[Schema]) -> Schema {
    Schema::Union(members.to_vec().into())
}

fn refined(base: Schema, bound: Constraint) -> Schema {
    Schema::Refine {
        base: Arc::new(base),
        constraints: vec![bound].into(),
    }
}

/// `{"id": int}`.
fn record() -> Schema {
    let id = Field {
        name: "id".into(),
        schema: Schema::Int,
        required: true,
    };
    Schema::record(vec![id], Openness::Closed)
}

fn mapping(value: Schema) -> Schema {
    let key = Schema::Str;
    Schema::keyed_map(Vec::new(), vec![MapClause { key, value }])
}

/// The element schemas whose values a test tells, each beside three it admits: a table of
/// literals, a class, a class or `None`, a union of classes and a scalar kind, a kind under
/// bounds, and a meet of one.
fn told() -> [(Schema, &'static str); 6] {
    let literal = |at: usize| Schema::Literal(ConstIx::new(at));
    let least = Constraint::Ge(OperandIx::new(6));
    let most = Constraint::Lt(OperandIx::new(7));
    let meet = vec![
        refined(Schema::Int, least.clone()),
        refined(Schema::Int, most),
    ];
    [
        (union(&[literal(4), literal(5)]), "'a', 'b', 'a'"),
        (class(2), "P(), P(), P()"),
        (union(&[Schema::NoneType, class(2)]), "P(), None, P()"),
        (union(&[Schema::Str, class(2), class(3)]), "P(), 'c', Q()"),
        (refined(Schema::Int, least), "5, 6, 11"),
        (Schema::Intersection(meet.into()), "5, 6, 8"),
    ]
}

/// What one walk of `value` leaves: its answer, the stop and the signal it recorded, the
/// code and the location of each violation, and how often `Asked` was asked.
fn left(
    (schema, index, pool): (&Schema, &ValidatorIndex, &[Py<PyAny>]),
    value: &Bound<'_, PyAny>,
    (depth, mode): (usize, WalkMode),
) -> (bool, String, bool, Vec<(String, String)>, i64) {
    let py = value.py();
    let asked = pool[0].bind(py).get_type();
    let calls = || -> i64 {
        asked
            .getattr("calls")
            .and_then(|n| n.extract())
            .expect("a count")
    };
    let state = WalkState::new();
    state.depth.set(depth);
    let ctx = Ctx {
        pool,
        defs: &[],
        index,
        state: &state,
        mode,
    };
    let (before, mut out) = (calls(), Vec::new());
    let admits = member(
        schema,
        &Value::Py(value),
        &mut Frame::new(&mut Vec::new(), &mut out, ctx),
    );
    assert_eq!(state.depth.get(), depth, "a walk gives back its levels");
    (
        admits,
        format!("{:?}", state.signals.stopped.get()),
        state.take_fatal().is_some(),
        out.iter()
            .map(|v| (v.code.to_string(), format!("{:?}", v.path)))
            .collect(),
        calls() - before,
    )
}

/// How often one walk of `value` from its root takes `reading`, beside its answer.
fn takes(
    reading: Reading,
    (schema, pool): (&Schema, &[Py<PyAny>]),
    value: &Bound<'_, PyAny>,
    mode: WalkMode,
) -> (bool, usize) {
    let index = build_index(value.py(), schema, &[], pool);
    counted(reading, || left((schema, &index, pool), value, (0, mode)).0)
}

/// A set, a frozenset, a tuple of any length and a mapping of `str` keys read what admits
/// their values once, and a list does of a union of classes, in a walk that explains too. A
/// value it does not tell is walked and refuses the container.
#[test]
fn a_container_reads_what_admits_its_values_once() {
    Python::attach(|py| {
        let (module, pool) = held(py, c"settled_once");
        for (element, admitted) in told() {
            let is_of_classes = matches!(&element, Schema::Union(members)
                if matches!(members.last(), Some(Schema::Instance(_))));
            // A mapping reads the bounds of a kind by a scan of their own.
            let is_bounds = matches!(element, Schema::Refine { .. } | Schema::Intersection(_));
            let mapped = usize::from(!is_bounds);
            let shape = SeqShape::homogeneous(element.clone());
            for (container, open, close, reads) in [
                (Schema::set(element.clone()), "{", "}", 1),
                (Schema::frozen_set(element.clone()), "frozenset([", "])", 1),
                (Schema::tuple(shape.clone()), "(", ",)", 1),
                (Schema::list(shape), "[", "]", usize::from(is_of_classes)),
                (
                    mapping(element.clone()),
                    "dict(zip('kmno', [",
                    "]))",
                    mapped,
                ),
            ] {
                for (more, admits) in [("", true), (", b'x'", false)] {
                    let source = format!("{open}{admitted}{more}{close}");
                    let value = evaluated(&module, &source);
                    for mode in [WalkMode::Fast, WalkMode::Explain] {
                        assert_eq!(
                            takes(Reading::SettledOnce, (&container, &pool), &value, mode),
                            (admits, reads),
                            "{container:?} at {source} in {mode:?}"
                        );
                        if admits {
                            let values = reads * value.len().expect("a length");
                            assert_eq!(
                                takes(Reading::SettledValue, (&container, &pool), &value, mode),
                                (true, values),
                                "the values told of {container:?} at {source} in {mode:?}"
                            );
                        }
                    }
                }
            }
        }
    });
}

/// A set is the one container that asks the test of a union of scalar kinds alone. A union of
/// a class and a record is asked for a test and has none, and a container of records, of
/// tuples or of a record beside `None` is not asked. Neither is a tuple of one value, a
/// mapping of two, or a tuple whose first value has a set of its own.
#[test]
fn a_container_asks_what_admits_its_values_only_where_a_test_may() {
    Python::attach(|py| {
        let (module, pool) = held(py, c"settled_asked");
        let scalars = union(&[Schema::Int, Schema::Str]);
        let mixed = union(&[record(), class(2)]);
        for (element, source, times) in [
            (scalars, "{1, 'c', 2}", [1, 1, 3]),
            (mixed, "{P(), P()}", [1, 0, 0]),
        ] {
            let set = Schema::set(element);
            let value = evaluated(&module, source);
            let readings = [
                Reading::SettledUnion,
                Reading::SettledOnce,
                Reading::SettledValue,
            ];
            for (reading, times) in readings.into_iter().zip(times) {
                let taken = takes(reading, (&set, &pool), &value, WalkMode::Fast);
                assert_eq!(taken, (true, times), "{reading:?} of {source}");
            }
        }
        for (container, few, enough) in [
            (
                Schema::tuple(SeqShape::homogeneous(class(2))),
                "(P(),)",
                "(P(), P())",
            ),
            (
                mapping(class(2)),
                "{'a': P(), 'b': P()}",
                "{'a': P(), 'b': P(), 'c': P()}",
            ),
        ] {
            for (source, times) in [(few, 0), (enough, 1)] {
                let value = evaluated(&module, source);
                let walk = (&container, &pool[..]);
                let taken = takes(Reading::SettledAsked, walk, &value, WalkMode::Fast);
                assert_eq!(taken, (true, times), "{source}");
            }
        }
        let headed = Schema::tuple(SeqShape {
            prefix: SeqShape::fixed([Schema::Str]).prefix,
            ..SeqShape::homogeneous(class(2))
        });
        for (source, admits) in [("('a', P(), P())", true), ("(P(), P(), P())", false)] {
            let value = evaluated(&module, source);
            for mode in [WalkMode::Fast, WalkMode::Explain] {
                let taken = takes(Reading::SettledAsked, (&headed, &pool), &value, mode);
                assert_eq!(taken, (admits, 0), "{source} in {mode:?}");
            }
        }
        let pair = Schema::tuple(SeqShape::fixed([Schema::Int, Schema::Str]));
        let beside = union(&[Schema::NoneType, record()]);
        for (element, value) in [
            (&pair, "(1, 'a')"),
            (&record(), "{'id': 1}"),
            (&beside, "None"),
        ] {
            let shape = SeqShape::homogeneous(element.clone());
            let mut containers = vec![
                (Schema::tuple(shape.clone()), format!("({value}, {value})")),
                (Schema::list(shape), format!("[{value}, {value}]")),
                (
                    mapping(element.clone()),
                    format!("{{'a': {value}, 'b': {value}, 'c': {value}}}"),
                ),
            ];
            if value != "{'id': 1}" {
                containers.push((Schema::set(element.clone()), format!("{{{value}}}")));
            }
            for (container, source) in containers {
                let value = evaluated(&module, &source);
                for reading in [
                    Reading::SettledOnce,
                    Reading::SettledUnion,
                    Reading::SettledAsked,
                ] {
                    for mode in [WalkMode::Fast, WalkMode::Explain] {
                        let taken = takes(reading, (&container, &pool), &value, mode);
                        assert_eq!(taken, (true, 0), "{reading:?} of {source} in {mode:?}");
                    }
                }
            }
        }
    });
}

/// A container whose values a test tells answers as the walk of a tuple of the same values,
/// each in a place of its own: the verdict, the stop, the signal, the violations and how
/// often a class's own code ran, for each value, for those the element admits and for all of
/// them, from starts near the depth bound, in every mode. A class whose code answers for an
/// instance is asked before the branches past it, as the walk asks it.
#[test]
fn a_container_of_told_values_answers_as_the_walk_of_each() {
    Python::attach(|py| {
        let (module, pool) = held(py, c"settled_walked");
        let values: Vec<Bound<'_, PyAny>> = module
            .getattr("VALUES")
            .and_then(|values| values.extract())
            .expect("values");
        let code = [
            union(&[Schema::Int, Schema::Str]),
            class(0),
            union(&[Schema::NoneType, class(0)]),
            union(&[class(0), class(2)]),
            union(&[class(2), class(0)]),
            union(&[class(0), class(2), class(3)]),
        ];
        let modes = [
            WalkMode::Fast,
            WalkMode::Explain,
            WalkMode::ExplainFailFast,
            WalkMode::Settle,
        ];
        for element in told().into_iter().map(|(element, _)| element).chain(code) {
            let shape = SeqShape::homogeneous(element.clone());
            let one_by_one = Schema::tuple(SeqShape {
                prefix: SeqShape::fixed([element.clone()]).prefix,
                ..shape.clone()
            });
            let walked = build_index(py, &one_by_one, &[], &pool);
            let schemas = [
                (Schema::tuple(shape.clone()), "tuple"),
                (Schema::list(shape), "list"),
                (Schema::set(element.clone()), "set"),
                (Schema::frozen_set(element.clone()), "frozenset"),
                (mapping(element.clone()), "dict"),
            ]
            .map(|(schema, kind)| {
                let index = build_index(py, &schema, &[], &pool);
                (schema, index, kind)
            });
            let alone = build_index(py, &element, &[], &pool);
            let admitted: Vec<&Bound<'_, PyAny>> = values
                .iter()
                .filter(|value| left((&element, &alone, &pool), value, (0, WalkMode::Fast)).0)
                .collect();
            let mut cases: Vec<Vec<&Bound<'_, PyAny>>> = values.iter().map(|v| vec![v]).collect();
            cases.extend([admitted, values.iter().collect()]);
            for case in &cases {
                let tuple = PyTuple::new(py, case).expect("a tuple").into_any();
                for (schema, index, kind) in &schemas {
                    let make = if *kind == "dict" {
                        "lambda values: {f'k{at}': value for at, value in enumerate(values)}"
                    } else {
                        kind
                    };
                    let value = evaluated(&module, make)
                        .call1((&tuple,))
                        .expect("a container");
                    for depth in std::iter::once(0).chain(MAX_WALK_DEPTH - 6..=MAX_WALK_DEPTH) {
                        for mode in modes {
                            let start = (depth, mode);
                            let read = left((schema, index, &pool), &value, start);
                            let want = left((&one_by_one, &walked, &pool), &tuple, start);
                            let at = format!("{kind} of {element:?} at {case:?} from {start:?}");
                            assert_eq!((read.0, read.2), (want.0, want.2), "{at}");
                            // A set and a mapping have an order and locations of their own.
                            if matches!(*kind, "tuple" | "list") {
                                assert_eq!(read, want, "{at}");
                            } else if want.0 {
                                assert_eq!((&read.1, read.4), (&want.1, want.4), "{at}");
                            } else if mode == WalkMode::Explain && *kind != "dict" {
                                assert_eq!(read.3.len(), want.3.len(), "{at}");
                            }
                        }
                    }
                }
            }
        }
    });
}

/// A union's class admits an instance it made by its type where the class's own level is
/// free, and refuses with every other branch once a signal is recorded.
#[test]
fn a_union_tells_an_instance_of_its_class_where_the_walk_would() {
    Python::attach(|py| {
        let (module, pool) = held(py, c"settled_branch");
        let made = evaluated(&module, "P()");
        let optional = union(&[Schema::NoneType, class(2)]);
        let index = build_index(py, &optional, &[], &pool);
        for (depth, admits) in [
            (0, true),
            (MAX_WALK_DEPTH - 2, true),
            (MAX_WALK_DEPTH - 1, false),
        ] {
            let read = left((&optional, &index, &pool), &made, (depth, WalkMode::Fast));
            let stop = if admits { "None" } else { "Some(" };
            assert!(
                read.0 == admits && read.1.starts_with(stop),
                "from {depth}: {read:?}"
            );
        }
        for (source, told) in [("P()", (true, 1)), ("None", (true, 0)), ("1", (false, 0))] {
            let value = evaluated(&module, source);
            let taken = takes(
                Reading::ClassTold,
                (&optional, &pool),
                &value,
                WalkMode::Fast,
            );
            assert_eq!(taken, told, "{source}");
        }
        let raising = union(&[class(1), class(2)]);
        let index = build_index(py, &raising, &[], &pool);
        let read = left((&raising, &index, &pool), &made, (0, WalkMode::Fast));
        assert_eq!((read.0, read.2), (false, true));
    });
}

/// A mapping keeps for a union how many entries it admitted before the one that refused it,
/// which is never inside a field, whether a test tells its values or a walk does.
#[test]
fn a_mapping_of_told_values_keeps_how_far_it_was_admitted() {
    Python::attach(|py| {
        let (module, pool) = held(py, c"settled_kept");
        let lists = Schema::list(SeqShape::homogeneous(Schema::Int));
        for (value, good) in [(class(2), "P()"), (lists, "[1]")] {
            let schema = mapping(value);
            let Schema::KeyedMap { defaults, .. } = &schema else {
                unreachable!("a mapping")
            };
            let index = build_index(py, &schema, &[], &pool);
            for (source, want) in [
                ("{}".to_owned(), (true, (0, false))),
                (format!("{{'a': {good}, 'b': {good}}}"), (true, (2, false))),
                (
                    format!("{{'a': {good}, 'b': {good}, 'c': 1}}"),
                    (false, (2, false)),
                ),
                (
                    format!("{{'a': {good}, 1: {good}, 'c': 1}}"),
                    (false, (1, false)),
                ),
            ] {
                let dict = evaluated(&module, &source)
                    .cast_into::<PyDict>()
                    .expect("a dict");
                for mode in [WalkMode::Fast, WalkMode::Explain] {
                    let state = WalkState::new();
                    let ctx = Ctx {
                        pool: &pool,
                        defs: &[],
                        index: &index,
                        state: &state,
                        mode,
                    };
                    let (mut path, mut out) = (Vec::new(), Vec::new());
                    let mut decided = Decided::default();
                    let mut frame = Frame::new(&mut path, &mut out, ctx);
                    let read = str_keyed_dict_read(defaults, &dict, &mut frame, Some(&mut decided));
                    let kept = (read, decided.progress());
                    assert_eq!(kept, (Some(want.0), want.1), "{source} in {mode:?}");
                    assert!(out.is_empty(), "the deciding pass writes no violation");
                }
                let walk = (&schema, &pool[..]);
                let (_, times) = takes(Reading::StrKeyedMap, walk, &dict, WalkMode::Explain);
                assert_eq!(times, 1, "{source}");
            }
        }
    });
}

/// The branch a union is left with answers for the union where its failure is the one the
/// union reports: any for a value that is no dict, but one failing where the union stands,
/// and for a dict the one record a union without a meet holds. A union of more members than
/// a report asks leaves some unasked. A signal raised while the branches are asked is
/// reported by nobody.
#[test]
fn a_branch_left_alone_answers_where_its_failure_is_the_unions() {
    Python::attach(|py| {
        let (module, pool) = held(py, c"settled_alone");
        let ints = Schema::list(SeqShape::homogeneous(Schema::Int));
        let met = Schema::Intersection(vec![class(2), record()].into());
        let texts = Schema::list(SeqShape::homogeneous(Schema::Str));
        let wide = || {
            let mut members = vec![Schema::NoneType; CLOSEST_BRANCH_PROBE_LIMIT + 1];
            members[0] = ints.clone();
            members[CLOSEST_BRANCH_PROBE_LIMIT] = texts.clone();
            union(&members)
        };
        let open = mapping(ints.clone());
        for (schema, source, admits, alone) in [
            (union(&[ints.clone(), Schema::NoneType]), "[1]", true, 1),
            (union(&[ints.clone(), Schema::NoneType]), "['a']", false, 1),
            (union(&[Schema::NoneType, class(0)]), "7", true, 0),
            (union(&[Schema::NoneType, class(0)]), "8", false, 0),
            (union(&[Schema::NoneType, record()]), "{'id': 1}", true, 1),
            (
                union(&[Schema::NoneType, record()]),
                "{'id': 'a'}",
                false,
                1,
            ),
            (union(&[record(), met]), "{'id': 'a'}", false, 0),
            (union(&[ints.clone(), open]), "{'a': ['x']}", false, 1),
            (wide(), "[1]", true, 0),
            (wide(), "['a']", true, 0),
            (wide(), "[1.5]", false, 0),
        ] {
            let value = evaluated(&module, source);
            let taken = takes(
                Reading::LoneBranch,
                (&schema, &pool),
                &value,
                WalkMode::Explain,
            );
            assert_eq!(taken, (admits, alone), "{source} in {schema:?}");
        }
        // A failure where the union stands is the union's to name, but a walk that stopped.
        let ruled = |at: usize| refined(ints.clone(), Constraint::Predicate(PredIx::new(at)));
        for (at, code) in [(8, "union_error"), (9, "predicate_error")] {
            let schema = union(&[Schema::NoneType, ruled(at)]);
            let index = build_index(py, &schema, &[], &pool);
            let value = evaluated(&module, "[1]");
            let read = left((&schema, &index, &pool), &value, (0, WalkMode::Explain));
            let codes: Vec<&str> = read.3.iter().map(|(code, _)| code.as_str()).collect();
            assert_eq!((read.0, codes), (false, vec![code]));
            let taken = takes(
                Reading::LoneBranch,
                (&schema, &pool),
                &value,
                WalkMode::Explain,
            );
            assert_eq!(taken, (false, 1), "{code}");
        }
        let hidden = evaluated(&module, "Hidden()");
        let named = Schema::attr_record(vec![Attribute {
            name: "x".into(),
            schema: Schema::Int,
        }]);
        let asked = union(&[named, class(2)]);
        let index = build_index(py, &asked, &[], &pool);
        let read = left((&asked, &index, &pool), &hidden, (0, WalkMode::Explain));
        assert_eq!((read.0, read.2, read.3), (false, true, Vec::new()));
    });
}
