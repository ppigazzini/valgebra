//! The readings chosen for their cost, each held to the values it is chosen
//! for. Every one answers as the reading beside it does, which the walk's
//! corpus holds, so what these read is the note each leaves
//! ([`taken`](super::taken)): a value sent to the other reading keeps every
//! answer and fails here.

use std::sync::Arc;

use jiter::JsonValue;
use pyo3::types::{PyDict, PyInt, PyModule};
use valgebra_core::{
    Attribute, ConstIx, Constraint, Field, MapClause, Openness, OperandIx, SeqShape,
};

use super::record::{RecordReading, SMALL_OBJECT, keyed_map_matches_json};
use super::scalar::parsed_bounds_hold;
use super::sequence::SNAPSHOT_BAND;
use super::taken::{Reading, counted};
use super::*;
use crate::check::index::{ListPlan, ValidatorIndex};
use crate::check::{WalkState, build_index};

/// How many times one walk of `value` in `mode` took `reading`, and its answer.
fn taken(
    reading: Reading,
    (schema, defs, pool): (&Schema, &[Schema], &[Py<PyAny>]),
    index: &ValidatorIndex,
    value: &Bound<'_, PyAny>,
    mode: WalkMode,
) -> (bool, usize) {
    let state = WalkState::new();
    let ctx = Ctx {
        pool,
        defs,
        index,
        state: &state,
        mode,
    };
    counted(reading, || {
        member(
            schema,
            &Value::Py(value),
            &mut Frame::new(&mut Vec::new(), &mut Vec::new(), ctx),
        )
    })
}

/// A module of the caller's naming, holding `source`.
fn module<'py>(py: Python<'py>, name: &str, source: &str) -> Bound<'py, PyModule> {
    PyModule::from_code(
        py,
        &std::ffi::CString::new(source).expect("no nul"),
        &std::ffi::CString::new(format!("{name}.py")).expect("no nul"),
        &std::ffi::CString::new(name).expect("no nul"),
    )
    .expect("the module compiles")
}

/// `source` evaluated, in `module` where there is one.
fn evaluated<'py>(
    py: Python<'py>,
    module: Option<&Bound<'py, PyModule>>,
    source: &str,
) -> Bound<'py, PyAny> {
    py.eval(
        &std::ffi::CString::new(source).expect("no nul"),
        module.map(PyModuleMethods::dict).as_ref(),
        None,
    )
    .expect("the value evaluates")
}

/// The values `schema` refuses.
fn not(schema: Schema) -> Schema {
    Schema::Complement(Arc::new(schema))
}

/// A list is read through a snapshot exactly where its length lies in the band
/// the interpreter this is built against compiles, both ends included: by the
/// loop over a scalar kind, by the reader of a class's instances, and by the
/// explaining reader, at each end of the band and one past it.
#[test]
fn a_list_is_snapshotted_from_one_end_of_the_band_to_the_other() {
    Python::attach(|py| {
        let module = module(py, "snapshotted_lists", "class P:\n    pass\n");
        let pool = vec![evaluated(py, Some(&module), "P").unbind()];
        let ints = Schema::list(SeqShape::homogeneous(Schema::Int));
        let points = Schema::list(SeqShape::homogeneous(Schema::Instance(ClassIx::new(0))));
        let (least, most) = SNAPSHOT_BAND;
        let lengths = [
            least.checked_sub(1),
            Some(least),
            Some(most),
            most.checked_add(1),
        ];
        for len in lengths.into_iter().flatten() {
            let snapshotted = usize::from((least..=most).contains(&len));
            let make = |element: &str| {
                evaluated(
                    py,
                    Some(&module),
                    &format!("[{element} for _ in range({len})]"),
                )
            };
            for (schema, list, modes) in [
                (&ints, make("1"), &[WalkMode::Fast, WalkMode::Explain][..]),
                (&points, make("P()"), &[WalkMode::Fast][..]),
            ] {
                let index = build_index(py, schema, &[], &pool);
                for &mode in modes {
                    let walk = (schema, &[][..], &pool[..]);
                    let read = taken(Reading::Snapshot, walk, &index, &list, mode);
                    assert_eq!(
                        read,
                        (true, snapshotted),
                        "{schema:?} of {len} in {mode:?}, the band {least}..={most}"
                    );
                }
            }
        }
    });
}

/// A mapping of `str` keys to `int` values is read by the loop over those two
/// type tests, which the instruction gate's mapping shape measures, admitted
/// or refused; a mapping of other kinds by the loop over any two.
#[test]
fn a_mapping_of_str_to_int_takes_the_loop_written_for_it() {
    Python::attach(|py| {
        let mapping = |key, value| Schema::mapping(MapClause { key, value });
        for (schema, source, admitted, written) in [
            (
                mapping(Schema::Str, Schema::Int),
                "{'a': 1, 'b': 2}",
                true,
                1,
            ),
            (
                mapping(Schema::Str, Schema::Int),
                "{'a': 1, 'b': 'x'}",
                false,
                1,
            ),
            (mapping(Schema::Str, Schema::Float), "{'a': 1.5}", true, 0),
            (mapping(Schema::Int, Schema::Int), "{1: 2}", true, 0),
        ] {
            let index = build_index(py, &schema, &[], &[]);
            let value = evaluated(py, None, source);
            assert!(value.is_instance_of::<PyDict>());
            let walk = (&schema, &[][..], &[][..]);
            assert_eq!(
                taken(Reading::StrIntMap, walk, &index, &value, WalkMode::Fast),
                (admitted, written),
                "{schema:?} at {source}"
            );
        }
    });
}

/// A mapping of `str` keys to `str` values is read by the loop over those two
/// type tests, which the instruction gate's text mapping shape measures,
/// admitted or refused at a value or a key; a mapping of other kinds, the
/// `str` key to `int` value among them, by another loop.
#[test]
fn a_mapping_of_str_to_str_takes_the_loop_written_for_it() {
    Python::attach(|py| {
        let mapping = |key, value| Schema::mapping(MapClause { key, value });
        for (schema, source, admitted, written) in [
            (
                mapping(Schema::Str, Schema::Str),
                "{'a': 'x', 'b': 'y'}",
                true,
                1,
            ),
            (
                mapping(Schema::Str, Schema::Str),
                "{'a': 'x', 'b': 1}",
                false,
                1,
            ),
            (mapping(Schema::Str, Schema::Str), "{1: 'x'}", false, 1),
            (mapping(Schema::Str, Schema::Int), "{'a': 1}", true, 0),
            (mapping(Schema::Int, Schema::Str), "{1: 'x'}", true, 0),
            (mapping(Schema::Str, Schema::Bytes), "{'a': b'x'}", true, 0),
        ] {
            let index = build_index(py, &schema, &[], &[]);
            let value = evaluated(py, None, source);
            assert!(value.is_instance_of::<PyDict>());
            let walk = (&schema, &[][..], &[][..]);
            assert_eq!(
                taken(Reading::StrStrMap, walk, &index, &value, WalkMode::Fast),
                (admitted, written),
                "{schema:?} at {source}"
            );
        }
    });
}

/// A mapping whose `str` keys a pattern narrows, holding scalar values, is
/// read with the program found once for the dict, which the instruction gate's
/// narrowed key shape measures, admitted or refused; a walk that explains, a
/// key read by two patterns and a value that is no scalar take the scan.
#[test]
fn a_mapping_of_patterned_keys_takes_the_reading_written_for_it() {
    Python::attach(|py| {
        let narrowed = |constraints: Vec<Constraint>| Schema::Refine {
            base: Arc::new(Schema::Str),
            constraints: constraints.into(),
        };
        let pattern = |text: &str| Constraint::Regex(text.into());
        let mapping = |key, value| Schema::mapping(MapClause { key, value });
        let of_ints = Schema::list(SeqShape::homogeneous(Schema::Int));
        let open = |rest: Schema| {
            let mut clauses = opened(narrowed(vec![pattern("k.*")]), Schema::Int);
            clauses[1].value = rest;
            Schema::keyed_map(Vec::new(), clauses.to_vec())
        };
        for (schema, source, mode, admitted, written) in [
            (
                open(Schema::ANYTHING),
                "{'k1': 1, 'x': 'y', 2: 3}",
                WalkMode::Fast,
                true,
                1,
            ),
            (
                open(Schema::ANYTHING),
                "{'x': 'y', 'k1': 'z'}",
                WalkMode::Fast,
                false,
                1,
            ),
            (open(Schema::Str), "{'x': 'y'}", WalkMode::Fast, true, 0),
            (
                mapping(narrowed(vec![pattern("k.*")]), Schema::Int),
                "{'k1': 1, 'k2': 2}",
                WalkMode::Fast,
                true,
                1,
            ),
            (
                mapping(narrowed(vec![pattern("k.*")]), Schema::Int),
                "{'k1': 1, 'x': 2}",
                WalkMode::Fast,
                false,
                1,
            ),
            (
                mapping(narrowed(vec![pattern("k.*")]), Schema::Int),
                "{'k1': 1, 'k2': 2}",
                WalkMode::Explain,
                true,
                0,
            ),
            (
                mapping(narrowed(vec![pattern("k.*"), pattern(".*1")]), Schema::Int),
                "{'k1': 1}",
                WalkMode::Fast,
                true,
                0,
            ),
            (
                mapping(narrowed(vec![pattern("k.*")]), of_ints),
                "{'k1': [1]}",
                WalkMode::Fast,
                true,
                0,
            ),
        ] {
            let index = build_index(py, &schema, &[], &[]);
            let value = evaluated(py, None, source);
            assert!(value.is_instance_of::<PyDict>());
            let walk = (&schema, &[][..], &[][..]);
            assert_eq!(
                taken(Reading::NarrowedKeyMap, walk, &index, &value, mode),
                (admitted, written),
                "{schema:?} at {source} in {mode:?}"
            );
        }
    });
}

/// A parsed object is read through its record's plan, except by a record
/// whose clause reads keys and declares no more fields than a small object
/// holds, which searches the object for each field instead.
#[test]
fn a_record_reading_its_keys_searches_a_small_parsed_object() {
    Python::attach(|py| {
        let reads_keys = vec![MapClause {
            key: Schema::Str,
            value: Schema::Str,
        }];
        for (width, defaults, planned) in [
            (1, reads_keys.clone(), 0),
            (SMALL_OBJECT, reads_keys.clone(), 0),
            (SMALL_OBJECT + 1, reads_keys, 1),
            (1, Vec::new(), 1),
        ] {
            let fields = (0..width)
                .map(|at| Field {
                    name: format!("f{at}").into(),
                    schema: Schema::Int,
                    required: at == 0,
                })
                .collect();
            let schema = Schema::keyed_map(fields, defaults);
            let Schema::KeyedMap { fields, defaults } = &schema else {
                unreachable!("a keyed map")
            };
            let index = build_index(py, &schema, &[], &[]);
            let state = WalkState::new();
            let ctx = Ctx {
                pool: &[],
                defs: &[],
                index: &index,
                state: &state,
                mode: WalkMode::Fast,
            };
            let reading = RecordReading::of(fields, defaults, &ctx);
            let object = [("f0".into(), JsonValue::Int(1))];
            assert_eq!(
                counted(Reading::PlannedRecord, || {
                    keyed_map_matches_json(&reading, py, &object, ctx)
                }),
                (true, planned),
                "{width} fields beside {} clauses",
                defaults.len()
            );
        }
    });
}

/// A parsed object's entries, as jiter holds them.
type Entries<'a> = Vec<(std::borrow::Cow<'a, str>, JsonValue<'a>)>;

/// A parsed object's keys are found among a record's names by comparing them in
/// turn where the record is at most `SMALL_OBJECT` wide and through the plan's
/// map where it is wider, and among a small record's names where its clause
/// reads the keys left over; each finds a key as the others do: a key the
/// length of a name and not it, a key a name begins, and a repeated key's last
/// value.
#[test]
fn a_small_record_finds_a_parsed_key_among_its_names() {
    Python::attach(|py| {
        let reads_keys = vec![MapClause {
            key: Schema::Str,
            value: Schema::Str,
        }];
        for (width, defaults, scanned) in [
            (1, Vec::new(), 1),
            (SMALL_OBJECT, Vec::new(), 1),
            (SMALL_OBJECT + 1, Vec::new(), 0),
            (2, reads_keys.clone(), 0),
            (SMALL_OBJECT + 1, reads_keys, 0),
        ] {
            let fields = (0..width)
                .map(|at| Field {
                    name: format!("f{at}").into(),
                    schema: Schema::Int,
                    required: at == 0,
                })
                .collect();
            let schema = Schema::keyed_map(fields, defaults);
            let Schema::KeyedMap { fields, defaults } = &schema else {
                unreachable!("a keyed map")
            };
            let index = build_index(py, &schema, &[], &[]);
            let state = WalkState::new();
            let ctx = Ctx {
                pool: &[],
                defs: &[],
                index: &index,
                state: &state,
                mode: WalkMode::Fast,
            };
            let reading = RecordReading::of(fields, defaults, &ctx);
            let reads = !defaults.is_empty();
            let last = format!("f{}", width - 1);
            let word = || JsonValue::Str("s".into());
            let cases: [(Entries<'_>, bool); 7] = [
                (
                    vec![
                        (last.clone().into(), JsonValue::Int(2)),
                        ("f0".into(), JsonValue::Int(1)),
                    ],
                    true,
                ),
                (
                    vec![
                        ("f0".into(), JsonValue::Int(1)),
                        ("g0".into(), JsonValue::Int(1)),
                    ],
                    false,
                ),
                (
                    vec![("f0".into(), JsonValue::Int(1)), ("g0".into(), word())],
                    reads,
                ),
                (
                    vec![("f0".into(), JsonValue::Int(1)), ("f".into(), word())],
                    reads,
                ),
                (
                    vec![("f0".into(), word()), ("f0".into(), JsonValue::Int(1))],
                    true,
                ),
                (
                    vec![("f0".into(), JsonValue::Int(1)), ("f0".into(), word())],
                    false,
                ),
                (vec![(last.clone().into(), JsonValue::Int(2))], width == 1),
            ];
            for (object, admits) in cases {
                assert_eq!(
                    counted(Reading::NamesScanned, || {
                        keyed_map_matches_json(&reading, py, &object, ctx)
                    }),
                    (admits, scanned),
                    "{object:?} against {width} fields beside {} clauses",
                    defaults.len()
                );
            }
        }
    });
}

/// A mapping of `clauses`, and the same set with a clause for no key beside
/// them, which no reading of an open mapping takes: the scan reads that one, over
/// an index holding no reading ([`scanned_index`]).
fn read_and_scanned(fields: &[Field], clauses: &[MapClause]) -> (Schema, Schema) {
    let mut turned = clauses.to_vec();
    turned.push(MapClause {
        key: Schema::Nothing,
        value: Schema::ANYTHING,
    });
    (
        Schema::keyed_map(fields.to_vec(), clauses.to_vec()),
        Schema::keyed_map(fields.to_vec(), turned),
    )
}

/// The index of a schema the scan is to read: one that holds no reading, a clause
/// answered by the others' answers among them.
fn scanned_index(
    py: Python<'_>,
    (schema, defs, pool): (&Schema, &[Schema], &[Py<PyAny>]),
) -> ValidatorIndex {
    let mut index = build_index(py, schema, defs, pool);
    index.forget_readings();
    index
}

/// The clauses of an open mapping: `key` to `value`, and any other key to
/// anything.
fn opened(key: Schema, value: Schema) -> [MapClause; 2] {
    let rest = MapClause {
        key: not(key.clone()),
        value: Schema::ANYTHING,
    };
    [MapClause { key, value }, rest]
}

/// What one walk leaves: its answer, the stop it recorded and the violations it
/// reported, and apart from them what a union's deciding pass keeps of the
/// mapping.
fn walk_left(
    (schema, defs, pool): (&Schema, &[Schema], &[Py<PyAny>]),
    index: &ValidatorIndex,
    value: &Value<'_, '_>,
    (depth, mode, fatal): (usize, WalkMode, bool),
) -> [String; 2] {
    let state = WalkState::new();
    state.depth.set(depth);
    state.signals.fatal_seen.set(fatal);
    let ctx = Ctx {
        pool,
        defs,
        index,
        state: &state,
        mode,
    };
    let (mut path, mut out) = (Vec::new(), Vec::new());
    let mut frame = Frame::new(&mut path, &mut out, ctx);
    let held = member(schema, value, &mut frame);
    let stopped = state.signals.stopped.take();
    let Schema::KeyedMap { fields, defaults } = schema else {
        unreachable!("a mapping")
    };
    let mut decided = super::record::Decided::default();
    if !mode.explains() {
        super::record::keyed_map_matches(fields, defaults, value, &mut frame, Some(&mut decided));
    }
    [
        format!("{held} {stopped:?} {out:?}"),
        format!("{:?}", decided.progress()),
    ]
}

/// The dict each `key: value` makes, the empty one and `more`, each beside its
/// source, over what `module` defines.
fn dicts_of<'py>(
    module: &Bound<'py, PyModule>,
    keys: &[&str],
    values: &[&str],
    more: &[&str],
) -> Vec<(String, Bound<'py, PyAny>)> {
    let of_one = keys.iter().flat_map(|key| {
        values
            .iter()
            .map(move |value| format!("{{{key}: {value}}}"))
    });
    std::iter::once("{}".to_owned())
        .chain(of_one)
        .chain(more.iter().map(|&source| source.to_owned()))
        .map(|source| {
            let dict = evaluated(module.py(), Some(module), &source);
            (source, dict)
        })
        .collect()
}

/// The values an open mapping is tried with, and the definitions they reach: a
/// scalar, the top, the bottom, a union a leaf reads, a tree, a list and a record.
fn opened_values() -> ([Schema; 7], [Schema; 1]) {
    let itself = || Schema::Ref(DefIx::new(0));
    let keyed = MapClause {
        key: Schema::Str,
        value: itself(),
    };
    let tree = Schema::Union(
        vec![
            Schema::Int,
            Schema::Str,
            Schema::list(SeqShape::homogeneous(itself())),
            Schema::keyed_map(Vec::new(), vec![keyed]),
        ]
        .into(),
    );
    let id = Field {
        name: "id".into(),
        schema: Schema::Int,
        required: true,
    };
    let of = [
        Schema::Int,
        Schema::ANYTHING,
        Schema::Nothing,
        Schema::Union(vec![Schema::Int, not(Schema::Str)].into()),
        itself(),
        Schema::list(SeqShape::homogeneous(Schema::Int)),
        Schema::keyed_map(vec![id], Vec::new()),
    ];
    (of, [tree])
}

/// The clauses beside the rest that [`a_key_is_asked_once_of_each_clause_beside_the_rest`]
/// asks, over a pool of two words and a predicate, and the definition they reach.
fn asked_clauses() -> (Vec<Vec<(Schema, Schema)>>, [Schema; 1]) {
    let literal = |at: usize| Schema::Literal(ConstIx::new(at));
    let matching =
        |pattern: &str| Schema::refine(Schema::Str, vec![Constraint::Regex(pattern.to_owned())]);
    let bounded = Schema::refine(
        Schema::Str,
        vec![Constraint::Regex(".*1".to_owned()), Constraint::MinLen(3)],
    );
    let short = Schema::refine(Schema::Str, vec![Constraint::Predicate(PredIx::new(2))]);
    let itself = || Schema::Ref(DefIx::new(0));
    let lists = || Schema::list(SeqShape::homogeneous(itself()));
    let words = || Schema::union([literal(0), literal(1)]);
    let rows = vec![
        vec![(words(), Schema::Int)],
        vec![(matching("k.*"), lists())],
        vec![(matching("k.*"), Schema::Int)],
        vec![(bounded, Schema::Str)],
        vec![
            (matching("k.*"), Schema::Int),
            (matching("x.*"), Schema::Str),
        ],
        vec![
            (matching("k.*"), Schema::Int),
            (matching(".*1"), Schema::Str),
        ],
        vec![(Schema::Int, Schema::Str), (Schema::Str, Schema::Int)],
        vec![(short.clone(), Schema::Int)],
        vec![(short, itself()), (words(), lists())],
        vec![(not(Schema::Str), Schema::Int)],
    ];
    (rows, [Schema::Union(vec![Schema::Int, lists()].into())])
}

/// A module holding a `str` subclass and `short`, a predicate that admits a key of
/// one character, raises on one key and interrupts on another, and counts its
/// calls; and the pool [`asked_clauses`] reads. Python keeps one module a name, so
/// each test names its own: a free-threaded interpreter runs them at once.
fn asked_module<'py>(py: Python<'py>, name: &str) -> (Bound<'py, PyModule>, Vec<Py<PyAny>>) {
    let module = module(
        py,
        name,
        "class S(str): pass\n\
         calls = []\n\
         def short(key):\n\
         \x20   calls.append(key)\n\
         \x20   if key == 'raise': raise ValueError(key)\n\
         \x20   if key == 'stop': raise KeyboardInterrupt\n\
         \x20   return len(key) < 2\n",
    );
    let pool = ["'a'", "'k1'", "short"]
        .iter()
        .map(|source| evaluated(py, Some(&module), source).unbind())
        .collect();
    (module, pool)
}

/// How often `short` was called since it was last asked, in an [`asked_module`].
fn calls(module: &Bound<'_, PyModule>) -> usize {
    evaluated(module.py(), Some(module), "(len(calls), calls.clear())[0]")
        .extract()
        .expect("a count")
}

/// An open mapping, `{K: V, complement(K): anything}`, is read by one test a key
/// for each scalar kind `K`, and leaves what the scan of its clauses in turn
/// leaves: the answer, the stop, the report and the entries it admitted. The
/// values are a scalar, the top and the bottom, a union a leaf reads, a tree, a
/// list and a record; the keys and the values of the dicts are of every kind,
/// a subclass of `str` and a lone surrogate among the keys. One level under the
/// bound, at it, and after a fatal signal the clauses are asked in turn, as they
/// are where the complement's value is a schema, a key asked once there too.
// THEORY: a-key-is-asked-once
#[test]
fn an_open_mapping_reads_as_its_clauses_in_turn() {
    Python::attach(|py| {
        let module = module(
            py,
            "open_mapping",
            "class S(str): pass\nclass I(int): pass\n",
        );
        let keys = [
            "'a'",
            "S('b')",
            "'\\ud800'",
            "1",
            "I(2)",
            "True",
            "1.5",
            "None",
            "b'x'",
            "(1,)",
        ];
        let values = [
            "1",
            "True",
            "'x'",
            "None",
            "1.5",
            "[1]",
            "['x', []]",
            "{'a': [1]}",
            "{1: 1}",
            "{'id': 1}",
            "I(3)",
        ];
        let more = [
            "{'a': 1, 2: 'x', 'b': 'y', 3: 4}",
            "{2: 'x', 'a': [1], (): 0, 'b': [[2]]}",
        ];
        let dicts = dicts_of(&module, &keys, &values, &more);
        let (of, defs) = opened_values();
        let kinds = [
            Schema::NoneType,
            Schema::Bool,
            Schema::Int,
            Schema::Float,
            Schema::Str,
            Schema::Bytes,
        ];
        let edge = MAX_WALK_DEPTH - 4;
        let past = [
            Schema::ANYTHING,
            Schema::list(SeqShape::homogeneous(Schema::Int)),
        ];
        for ((kind, value), rest) in kinds
            .iter()
            .flat_map(|kind| of.iter().map(move |value| (kind, value)))
            .flat_map(|pair| past.iter().map(move |rest| (pair, rest)))
        {
            let mut clauses = opened(kind.clone(), value.clone());
            clauses[1].value = rest.clone();
            let open = usize::from(matches!(rest, Schema::Anything(_)));
            let (map, turned) = read_and_scanned(&[], &clauses);
            let index = build_index(py, &map, &defs, &[]);
            let turned_index = scanned_index(py, (&turned, &defs, &[]));
            for (source, dict) in &dicts {
                for place in [
                    (0, WalkMode::Fast, false),
                    (0, WalkMode::Settle, false),
                    (0, WalkMode::Fast, true),
                    (edge, WalkMode::Fast, false),
                    (edge + 1, WalkMode::Fast, false),
                    (edge + 2, WalkMode::Settle, false),
                    (edge + 3, WalkMode::Fast, false),
                    (edge + 4, WalkMode::Fast, false),
                ] {
                    let value = Value::Py(dict);
                    let (left, read) = counted(Reading::OpenedMap, || {
                        walk_left((&map, &defs, &[]), &index, &value, place)
                    });
                    assert_eq!(
                        left,
                        walk_left((&turned, &defs, &[]), &turned_index, &value, place),
                        "{source} against {map:?} at {place:?}"
                    );
                    // The walk of the mapping, and the pass a union makes of it,
                    // which stands a level higher.
                    let (depth, _, fatal) = place;
                    let free = usize::from(!fatal && depth + 3 <= MAX_WALK_DEPTH)
                        + usize::from(!fatal && depth + 2 <= MAX_WALK_DEPTH);
                    assert_eq!(read, free * open, "{source} against {map:?} at {place:?}");
                }
            }
        }
    });
}

/// A parsed object's keys are strings, so an open mapping, and any other whose
/// one clause holds every string beside clauses holding none, reads each entry by
/// that clause's value, at every width: its answer is the scan's, a repeated
/// key's among them. Two clauses that hold every string, and one that holds some,
/// are asked in turn, as every clause is one level under the bound.
// THEORY: a-key-is-asked-once
#[test]
fn a_parsed_object_reads_the_one_clause_its_keys_reach() {
    Python::attach(|py| {
        let clause = |key: Schema, value: Schema| MapClause { key, value };
        let lists = || Schema::list(SeqShape::homogeneous(Schema::Int));
        let pattern = Schema::refine(Schema::Str, vec![Constraint::Regex("k.*".to_owned())]);
        let [ints, rest] = opened(Schema::Str, Schema::Int);
        let shapes = [
            opened(Schema::Str, Schema::Int).to_vec(),
            opened(Schema::Str, lists()).to_vec(),
            opened(Schema::Int, Schema::Int).to_vec(),
            vec![
                clause(Schema::Int, Schema::Str),
                clause(Schema::Str, Schema::Int),
            ],
            vec![
                clause(Schema::Bytes, Schema::ANYTHING),
                clause(Schema::Int, Schema::ANYTHING),
            ],
            vec![ints.clone(), clause(Schema::ANYTHING, lists())],
            vec![ints, rest, clause(pattern, lists())],
            vec![
                clause(not(Schema::Int), Schema::Int),
                clause(Schema::Int, lists()),
            ],
        ];
        let id = Field {
            name: "id".into(),
            schema: Schema::Int,
            required: false,
        };
        let entries = |count: usize, value: &str| {
            (0..count)
                .map(|at| format!(r#""k{at}": {value}"#))
                .collect::<Vec<_>>()
                .join(", ")
        };
        let mut texts = vec!["{}".to_owned(), r#"{"id": "x"}"#.to_owned()];
        for count in [2, SMALL_OBJECT, SMALL_OBJECT + 1] {
            for (value, last) in [("1", "1"), ("[1]", "[1]"), ("1", r#""x""#), (r#""x""#, "1")] {
                texts.push(format!(
                    r#"{{"id": 1, "k0": {value}, {}, "k0": {last}}}"#,
                    entries(count - 1, "1").replacen("\"k0\": 1", "\"z\": 1", 1)
                ));
                texts.push(format!("{{{}}}", entries(count, value)));
            }
        }
        for clauses in &shapes {
            for fields in [&[][..], std::slice::from_ref(&id)] {
                let (map, turned) = read_and_scanned(fields, clauses);
                let index = build_index(py, &map, &[], &[]);
                let turned_index = scanned_index(py, (&turned, &[], &[]));
                for text in &texts {
                    let parsed = JsonValue::parse(text.as_bytes(), false).expect("the JSON parses");
                    let loaded =
                        evaluated(py, None, &format!("__import__('json').loads({text:?})"));
                    for place in (MAX_WALK_DEPTH - 4..=MAX_WALK_DEPTH).flat_map(|depth| {
                        [
                            (depth, WalkMode::Fast, false),
                            (depth, WalkMode::Settle, true),
                        ]
                    }) {
                        let left =
                            |schema: &Schema, index: &ValidatorIndex, value: &Value<'_, '_>| {
                                // How many entries it admitted is kept of a dict alone.
                                let [left, _] = walk_left((schema, &[], &[]), index, value, place);
                                left
                            };
                        let read = left(&map, &index, &Value::Json(py, &parsed));
                        let at = format!("{text} against {map:?} at {place:?}");
                        assert_eq!(
                            read,
                            left(&turned, &turned_index, &Value::Json(py, &parsed)),
                            "{at}"
                        );
                        assert_eq!(read, left(&map, &index, &Value::Py(&loaded)), "{at}");
                    }
                }
            }
        }
    });
}

/// A map whose last clause gives every key the others name none of to any value
/// asks each other key schema once, and leaves what the clauses asked in turn
/// leave: over literals, patterns that share a key and patterns that share none,
/// scalar kinds, a predicate that admits, refuses, raises and interrupts, and
/// values that enter a definition; for a mapping and a record; in each mode, and
/// at every depth up to the bound, where it may answer what the clauses in turn
/// stop at, with the answer they give where there is room. No key schema is asked
/// more often than the clauses in turn ask it.
// THEORY: a-key-is-asked-once
#[test]
fn a_key_is_asked_once_of_each_clause_beside_the_rest() {
    Python::attach(|py| {
        let (module, pool) = asked_module(py, "asked_of_each_clause");
        let (rows, defs) = asked_clauses();
        let keys = [
            "'a'",
            "'k1'",
            "'x1'",
            "'id'",
            "'zz'",
            "'raise'",
            "'stop'",
            "1",
            "(1,)",
            "S('k1')",
            "'\\ud800'",
        ];
        let values = ["1", "'x'", "[1]", "[[2], 's']"];
        let mixed = ["{'zz': 0, 'k1': 1, 2: 's', 'a': 'x'}"];
        let dicts = dicts_of(&module, &keys, &values, &mixed);
        let id = Field {
            name: "id".into(),
            schema: Schema::Int,
            required: false,
        };
        let mut decided = 0;
        let past = [Schema::ANYTHING, Schema::Str];
        for (row, rest) in rows
            .iter()
            .flat_map(|row| past.iter().map(move |rest| (row, rest)))
        {
            let mut clauses: Vec<MapClause> = row
                .iter()
                .cloned()
                .map(|(key, value)| MapClause { key, value })
                .collect();
            clauses.push(MapClause {
                key: not(Schema::union(row.iter().map(|(key, _)| key.clone()))),
                value: rest.clone(),
            });
            for fields in [&[][..], std::slice::from_ref(&id)] {
                let map = Schema::keyed_map(fields.to_vec(), clauses.clone());
                let Schema::KeyedMap { defaults, .. } = &map else {
                    unreachable!("a mapping")
                };
                let index = build_index(py, &map, &defs, &pool);
                assert!(index.rest_clause(defaults).is_some(), "{map:?}");
                let scanned = scanned_index(py, (&map, &defs, &pool));
                assert!(scanned.rest_clause(defaults).is_none(), "{map:?}");
                for (source, dict) in &dicts {
                    let value = Value::Py(dict);
                    for place in [WalkMode::Fast, WalkMode::Settle, WalkMode::Explain]
                        .map(|mode| (0, mode, false))
                        .into_iter()
                        .chain((MAX_WALK_DEPTH - 6..=MAX_WALK_DEPTH).flat_map(|depth| {
                            [WalkMode::Fast, WalkMode::Settle].map(|mode| (depth, mode, false))
                        }))
                        .chain([(0, WalkMode::Fast, true)])
                    {
                        // A walk a signal interrupts has no answer, and at the
                        // bound the clauses in turn stop before they are asked
                        // for one.
                        if place.0 > 0 && source.contains("stop") {
                            continue;
                        }
                        let left = walk_left((&map, &defs, &pool), &index, &value, place);
                        let asked = calls(&module);
                        let turned = walk_left((&map, &defs, &pool), &scanned, &value, place);
                        if left == turned {
                            let turned_asked = calls(&module);
                            assert!(
                                asked <= turned_asked || !left[0].contains(" None "),
                                "{source} against {map:?} at {place:?}"
                            );
                        } else {
                            let (_, mode, signaled) = place;
                            let roomy = walk_left(
                                (&map, &defs, &pool),
                                &scanned,
                                &value,
                                (0, mode, signaled),
                            );
                            calls(&module);
                            assert!(turned[0].contains("recursion_limit"), "{source} {map:?}");
                            for ((found, turned), settled) in left.iter().zip(&turned).zip(&roomy) {
                                // Two walks that stop may meet another stop first.
                                let both = found.contains("Some(") && turned.contains("Some(");
                                let alike = found[..4] == turned[..4];
                                assert!(
                                    found == turned || found == settled || both && alike,
                                    "{source} against {map:?} at {place:?}: {found}, {turned}"
                                );
                            }
                            decided += 1;
                        }
                    }
                }
            }
        }
        assert!(decided > 0);
    });
}

/// A predicate on a mapping's keys is called once a key, one inside the set and
/// one outside it, where the clauses asked in turn call it twice for the key they
/// find outside.
#[test]
fn a_predicate_on_a_key_is_called_once() {
    Python::attach(|py| {
        let (module, pool) = asked_module(py, "asked_and_counted");
        let short = Schema::refine(Schema::Str, vec![Constraint::Predicate(PredIx::new(2))]);
        let map = Schema::keyed_map(Vec::new(), opened(short, Schema::Int).to_vec());
        let index = build_index(py, &map, &[], &pool);
        let dict = evaluated(py, None, "{'a': 1, 'zz': 'x', 'b': 2, 3: 4}");
        let state = WalkState::new();
        let ctx = Ctx {
            pool: &pool,
            defs: &[],
            index: &index,
            state: &state,
            mode: WalkMode::Fast,
        };
        let mut unwritten = Unwritten::default();
        assert!(member(&map, &Value::Py(&dict), &mut unwritten.frame(ctx)));
        assert_eq!(calls(&module), 3);
    });
}

/// A stop recorded before a key is asked is still recorded after it, whatever the
/// key answers, and one a key's walk meets is recorded where there was none.
// THEORY: a-key-is-asked-once
#[test]
fn a_key_asked_once_keeps_the_stop_recorded_before_it() {
    Python::attach(|py| {
        let (module, pool) = asked_module(py, "asked_past_a_stop");
        let short = Schema::refine(Schema::Str, vec![Constraint::Predicate(PredIx::new(2))]);
        let map = Schema::keyed_map(Vec::new(), opened(short, Schema::Int).to_vec());
        let index = build_index(py, &map, &[], &pool);
        let earlier = Some(MUTATED_DURING_VALIDATION);
        for (source, before, after) in [
            ("{'a': 1, 'zz': 2}", None, None),
            ("{'a': 1, 'zz': 2}", earlier, earlier),
            ("{'a': 'x'}", earlier, earlier),
            ("{'raise': 1}", None, Some(PREDICATE_ERROR)),
            ("{'raise': 1}", earlier, earlier),
        ] {
            let dict = evaluated(py, Some(&module), source);
            let state = WalkState::new();
            state.signals.stopped.set(before);
            let ctx = Ctx {
                pool: &pool,
                defs: &[],
                index: &index,
                state: &state,
                mode: WalkMode::Fast,
            };
            let mut unwritten = Unwritten::default();
            member(&map, &Value::Py(&dict), &mut unwritten.frame(ctx));
            assert_eq!(
                state.signals.stopped.get(),
                after,
                "{source} after {before:?}"
            );
        }
    });
}

/// The clause a map's other keys answer for is the complement of the union of
/// them: found whichever place it is sorted to, whatever its value and however many
/// keys stand beside it. A clause that leaves out a key, names one more or stands
/// alone is none, and a scalar kind beside its complement is left to the walk's
/// own reading of the two.
// THEORY: a-key-is-asked-once
#[test]
fn the_rest_of_a_maps_keys_is_the_complement_of_the_others() {
    Python::attach(|py| {
        let matching = |pattern: &str| {
            Schema::refine(Schema::Str, vec![Constraint::Regex(pattern.to_owned())])
        };
        let [a, b] = [matching("a.*"), matching("b.*")];
        let words = Schema::union([Schema::Int, a.clone()]);
        let clause = |key: &Schema, value: Schema| MapClause {
            key: key.clone(),
            value,
        };
        let rest = |of: &[&Schema]| not(Schema::union(of.iter().copied().cloned()));
        let of = |clauses: Vec<MapClause>| {
            let map = Schema::keyed_map(Vec::new(), clauses);
            let index = build_index(py, &map, &[], &[]);
            let Schema::KeyedMap { defaults, .. } = &map else {
                unreachable!("a mapping")
            };
            index
                .rest_clause(defaults)
                .map(|at| defaults.get(at).expect("a clause").key.clone())
        };
        let int = || Schema::Int;
        let any = || Schema::ANYTHING;
        for named in [
            &[&a][..],
            &[&a, &b],
            &[&words],
            &[&words, &b],
            &[&Schema::Int, &Schema::Str],
        ] {
            let clauses: Vec<_> = named.iter().map(|key| clause(key, int())).collect();
            for value in [any(), int()] {
                let mut clauses = clauses.clone();
                clauses.push(clause(&rest(named), value));
                assert_eq!(of(clauses), Some(rest(named)));
            }
        }
        for clauses in [
            vec![clause(&a, int()), clause(&rest(&[&a, &b]), any())],
            vec![
                clause(&a, int()),
                clause(&b, int()),
                clause(&rest(&[&a]), any()),
            ],
            vec![clause(&rest(&[&a]), any())],
            vec![clause(&a, int()), clause(&b, any())],
            opened(Schema::Str, Schema::Int).to_vec(),
        ] {
            assert_eq!(of(clauses.clone()), None, "{clauses:?}");
        }
        // A kind the walk tests a key's type for has none, and any other key has one.
        for key in [
            Schema::Bool,
            Schema::Int,
            Schema::Float,
            Schema::Str,
            Schema::Bytes,
            Schema::NoneType,
            words.clone(),
            Schema::tuple(SeqShape::homogeneous(Schema::Int)),
        ] {
            let clauses = vec![clause(&key, int()), clause(&rest(&[&key]), any())];
            assert_eq!(of(clauses).is_none(), scalar_of(&key).is_some(), "{key:?}");
        }
    });
}

/// A wide parsed object under an open mapping of a scalar is answered without the
/// table of the entries it means, as one under `dict[str, int]` is, and one under
/// two clauses that each hold every string is not.
#[test]
fn a_wide_parsed_open_mapping_is_answered_by_its_scalar() {
    Python::attach(|py| {
        let text = (0..=SMALL_OBJECT)
            .map(|at| format!(r#""k{at}": 1"#))
            .collect::<Vec<_>>()
            .join(", ");
        let text = format!("{{{text}}}");
        let parsed = JsonValue::parse(text.as_bytes(), false).expect("the JSON parses");
        let both = [Schema::Str, Schema::ANYTHING].map(|key| MapClause {
            key,
            value: Schema::Int,
        });
        for (clauses, want) in [(opened(Schema::Str, Schema::Int), 1), (both, 0)] {
            let map = Schema::keyed_map(Vec::new(), clauses.to_vec());
            let index = build_index(py, &map, &[], &[]);
            let (left, read) = counted(Reading::ScalarEntries, || {
                let place = (0, WalkMode::Fast, false);
                walk_left((&map, &[], &[]), &index, &Value::Json(py, &parsed), place)
            });
            // The walk, and the pass a union makes of it.
            assert_eq!(left[0], "true None []");
            assert_eq!(read, 2 * want, "{map:?}");
        }
    });
}

/// The rows of [`bounds_are_asked_where_a_parsed_value_lies_and_once_for_a_container`],
/// over a pool of the integer zero: the schema, the document, how often a value is asked
/// alone, and how often the bounds are read once for the document and for the object it
/// loads to.
fn documents_under_bounds() -> Vec<(Schema, String, usize, usize, usize)> {
    let refined = |base: Schema, constraints: Vec<Constraint>| Schema::Refine {
        base: Arc::new(base),
        constraints: constraints.into(),
    };
    let least = refined(Schema::Int, vec![Constraint::Ge(OperandIx::new(0))]);
    let above = refined(Schema::Float, vec![Constraint::Ge(OperandIx::new(0))]);
    let short = refined(Schema::Str, vec![Constraint::MaxLen(3)]);
    let met = Schema::Intersection(vec![Schema::Str, short.clone()].into());
    // A meet the index holds a leaf's plan of too is read by its bounds.
    let leaf = Schema::Intersection(vec![Schema::Int, least.clone()].into());
    let list = |element: &Schema| Schema::list(SeqShape::homogeneous(element.clone()));
    let clause = |value: &Schema| MapClause {
        key: Schema::Str,
        value: value.clone(),
    };
    let mapping = |value: &Schema| Schema::keyed_map(Vec::new(), vec![clause(value)]);
    let named = Schema::keyed_map(
        vec![Field {
            name: "k0".into(),
            schema: Schema::Str,
            required: true,
        }],
        vec![clause(&least)],
    );
    let sized = refined(mapping(&Schema::Int), vec![Constraint::MinLen(1)]);
    let object = |len: usize, first: &str, rest: &str| {
        let entries = (0..len).map(|at| {
            let value = if at == 0 { first } else { rest };
            format!("\"k{at}\": {value}")
        });
        format!("{{{}}}", entries.collect::<Vec<_>>().join(", "))
    };
    let wide = SMALL_OBJECT + 1;
    vec![
        (least.clone(), "1".into(), 1, 0, 0),
        (least.clone(), "true".into(), 1, 0, 0),
        (above.clone(), "0.5".into(), 1, 0, 0),
        (short.clone(), "\"ab\"".into(), 1, 0, 0),
        (sized.clone(), object(2, "1", "2"), 0, 0, 0),
        (list(&least), "[1, 2]".into(), 0, 1, 0),
        (list(&met), "[\"a\", \"b\"]".into(), 0, 1, 1),
        (list(&leaf), "[1, 2]".into(), 0, 1, 1),
        (mapping(&least), object(2, "1", "2"), 2, 0, 1),
        (mapping(&least), object(wide, "1", "2"), 0, 1, 1),
        (mapping(&met), object(wide, "\"a\"", "\"b\""), 0, 1, 1),
        (named.clone(), object(wide, "\"a\"", "2"), 0, 1, 0),
    ]
}

/// A parsed number or text is asked its refinement's bounds where it lies, alone, as a
/// field's value and in a narrow object; a parsed array and a wide object read the bounds
/// once, and ask none of their values alone, as a list and a mapping of `str` keys do. An
/// object under a length bound holds no scalar to ask, and a walk that explains asks none
/// alone or in an array.
#[test]
fn bounds_are_asked_where_a_parsed_value_lies_and_once_for_a_container() {
    Python::attach(|py| {
        let pool = vec![evaluated(py, None, "0").unbind()];
        for (schema, source, alone, parsed_once, loaded_once) in &documents_under_bounds() {
            // Without a leaf's plan, which reads a bounded number before its bounds are asked.
            let mut index = build_index(py, schema, &[], &pool);
            index.leaves = None;
            let parsed = JsonValue::parse(source.as_bytes(), false).expect("a document");
            let loads = py.import("json").and_then(|json| json.getattr("loads"));
            let loaded = loads
                .and_then(|loads| loads.call1((source,)))
                .expect("a document");
            let walk = |reading: Reading, value: &Value<'_, '_>, mode: WalkMode| {
                let state = WalkState::new();
                let ctx = Ctx {
                    pool: &pool,
                    defs: &[],
                    index: &index,
                    state: &state,
                    mode,
                };
                counted(reading, || {
                    member(
                        schema,
                        value,
                        &mut Frame::new(&mut Vec::new(), &mut Vec::new(), ctx),
                    )
                })
            };
            // The bounds answer for the value they are asked of.
            if let Schema::Refine { constraints, .. } = schema {
                let state = WalkState::new();
                let ctx = Ctx {
                    pool: &pool,
                    defs: &[],
                    index: &index,
                    state: &state,
                    mode: WalkMode::Fast,
                };
                let answer = parsed_bounds_hold(constraints, &parsed, ctx, py);
                assert_eq!(
                    answer,
                    (*alone == 1).then_some(true),
                    "{schema:?} at {source}"
                );
            }
            let document = Value::Json(py, &parsed);
            let at = format!("{schema:?} at {source}");
            assert_eq!(
                walk(Reading::ParsedBounds, &document, WalkMode::Fast),
                (true, *alone),
                "{at} alone"
            );
            assert_eq!(
                walk(Reading::BoundsOnce, &document, WalkMode::Fast),
                (true, *parsed_once),
                "{at} once"
            );
            assert_eq!(
                walk(Reading::BoundsOnce, &Value::Py(&loaded), WalkMode::Fast),
                (true, *loaded_once),
                "{at} once, loaded"
            );
            // An explained object is decided first, which asks its values.
            if !matches!(schema, Schema::KeyedMap { .. }) {
                assert_eq!(
                    walk(Reading::ParsedBounds, &document, WalkMode::Explain),
                    (true, 0),
                    "{at} explained"
                );
            }
        }
    });
}

/// An explained record that holds exactly the keys it declares has no
/// undeclared key to report, which the count of the fields it found shows, and
/// is explained without the scan for them; one holding a key more is scanned.
#[test]
fn a_record_holding_exactly_its_keys_is_explained_without_a_scan() {
    Python::attach(|py| {
        let field = |name: &str| Field {
            name: name.into(),
            schema: Schema::Int,
            required: true,
        };
        let schema = Schema::keyed_map(vec![field("a"), field("b")], Vec::new());
        let index = build_index(py, &schema, &[], &[]);
        for (source, scanned) in [("{'a': 1, 'b': 'x'}", 0), ("{'a': 1, 'b': 'x', 'c': 3}", 1)] {
            let value = evaluated(py, None, source);
            let walk = (&schema, &[][..], &[][..]);
            assert_eq!(
                taken(
                    Reading::UndeclaredScan,
                    walk,
                    &index,
                    &value,
                    WalkMode::Explain
                ),
                (false, scanned),
                "{source}"
            );
        }
    });
}

/// The list arm hands a union, a meet, a complement and a reference to the
/// readers of the index's readings only where the index holds one: with none,
/// no such reader is asked, and with one, each is.
#[test]
fn a_list_asks_the_readers_of_readings_only_where_the_index_holds_one() {
    Python::attach(|py| {
        let tree = Schema::Ref(DefIx::new(0));
        let defs = [Schema::Union(
            vec![
                Schema::Int,
                Schema::Str,
                Schema::list(SeqShape::homogeneous(tree.clone())),
            ]
            .into(),
        )];
        let union = Schema::Union(vec![Schema::NoneType, not(Schema::Str)].into());
        let meet = Schema::Intersection(vec![not(Schema::Bool), not(Schema::Str)].into());
        let complement = not(Schema::Union(vec![Schema::Int, Schema::Str].into()));
        for (element, source, reader) in [
            (union, "[None, 1]", Reading::LeafList),
            (meet, "[1, 0.5]", Reading::LeafList),
            (complement, "[None, 0.5]", Reading::LeafList),
            (tree, "[1, [2, 'x']]", Reading::TreeList),
        ] {
            let schema = Schema::list(SeqShape::homogeneous(element));
            let value = evaluated(py, None, source);
            let read = build_index(py, &schema, &defs, &[]);
            let mut walked = build_index(py, &schema, &defs, &[]);
            walked.forget_readings();
            assert!(read.has_readings() && !walked.has_readings());
            let walk = (&schema, &defs[..], &[][..]);
            let (admitted, asked) = taken(reader, walk, &read, &value, WalkMode::Fast);
            assert!(
                admitted && asked > 0,
                "{schema:?}: {reader:?} asked {asked}"
            );
            assert_eq!(
                taken(reader, walk, &walked, &value, WalkMode::Fast),
                (true, 0),
                "{schema:?} with no reading"
            );
        }
    });
}

/// A leaf in a record's field is read there by the value's type, declared, among
/// alternatives and optional alike, in a parsed record too, and so is one an attribute
/// holds and one that is the whole schema, a complement and a union among them; a field
/// of one kind, of a union of kinds and of a container is not. A walk that explains reads
/// a leaf that admits the value so too.
#[test]
fn a_leaf_in_a_field_is_read_where_it_stands() {
    Python::attach(|py| {
        let not = |schema: Schema| Schema::Complement(Arc::new(schema));
        let union = |members: Vec<Schema>| Schema::Union(members.into());
        let leaf = || Schema::Intersection(vec![not(Schema::Bool), not(Schema::Str)].into());
        let record = |fields: &[(&str, Schema)]| {
            let fields = fields.iter().map(|(name, schema)| Field {
                name: (*name).into(),
                schema: schema.clone(),
                required: *name != "o",
            });
            Schema::record(fields.collect(), valgebra_core::Openness::Closed)
        };
        let list = Schema::list(SeqShape::homogeneous(Schema::Int));
        let among = union(vec![
            record(&[("a", leaf()), ("t", Schema::Str)]),
            record(&[("a", leaf()), ("t", Schema::Bytes)]),
        ]);
        let attribute = |schema: Schema| Schema::AttrRecord {
            fields: [Attribute {
                name: "real".into(),
                schema,
            }]
            .into(),
        };
        let kinds = union(vec![Schema::Int, Schema::NoneType]);
        let pool = [0i64.into_pyobject(py).unwrap().into_any().unbind()];
        let from_zero = |base: Schema| Schema::Refine {
            base: base.into(),
            constraints: [Constraint::Ge(OperandIx::new(0))].into(),
        };
        for (schema, source, read) in [
            (leaf(), "1", 1),
            (not(Schema::Str), "1", 1),
            (from_zero(Schema::Int), "1", 1),
            (from_zero(Schema::Float), "1.5", 1),
            (
                union(vec![from_zero(Schema::Int), from_zero(Schema::Float)]),
                "1.5",
                1,
            ),
            (record(&[("a", leaf())]), "{'a': 1}", 1),
            (record(&[("a", leaf()), ("o", leaf())]), "{'a': 1}", 1),
            (
                record(&[("a", leaf()), ("o", leaf())]),
                "{'a': 1, 'o': 2}",
                2,
            ),
            (among, "{'a': 1, 't': 'x'}", 1),
            (record(&[("a", Schema::Int)]), "{'a': 1}", 0),
            (record(&[("a", kinds)]), "{'a': 1}", 0),
            (record(&[("a", list)]), "{'a': [1]}", 0),
            (attribute(leaf()), "1", 1),
            (attribute(Schema::Int), "1", 0),
        ] {
            let index = build_index(py, &schema, &[], &pool);
            let value = evaluated(py, None, source);
            let walk = (&schema, &[][..], &pool[..]);
            let mode = WalkMode::Fast;
            let (admitted, asked) = taken(Reading::LeafAlone, walk, &index, &value, mode);
            assert!(admitted, "{schema:?}");
            assert_eq!(asked, read, "{schema:?}");
            if !matches!(schema, Schema::Union(_) | Schema::KeyedMap { .. }) {
                let explained = taken(Reading::LeafAlone, walk, &index, &value, WalkMode::Explain);
                assert_eq!(explained, (true, read), "{schema:?} explained");
            }
            if source.starts_with('{') {
                let document = source.replace('\'', "\"");
                let parsed = JsonValue::parse(document.as_bytes(), false).expect("a document");
                let state = WalkState::new();
                let ctx = Ctx {
                    pool: &pool,
                    defs: &[],
                    index: &index,
                    state: &state,
                    mode,
                };
                let (admitted, asked) = counted(Reading::LeafAlone, || {
                    let (mut path, mut out) = (Vec::new(), Vec::new());
                    let frame = &mut Frame::new(&mut path, &mut out, ctx);
                    member(&schema, &Value::Json(py, &parsed), frame)
                });
                assert_eq!((admitted, asked), (true, read), "{schema:?} parsed");
            }
        }
    });
}

/// A deciding walk of a list of leaves writes no location, the elements it
/// hands the walk included: the buffers [`Unwritten`] holds stay empty and own
/// nothing, which is what lets it forget them.
#[test]
fn a_deciding_walk_of_a_list_of_leaves_writes_no_location() {
    Python::attach(|py| {
        let schema = Schema::list(SeqShape::homogeneous(not(Schema::Bytes)));
        let index = build_index(py, &schema, &[], &[]);
        assert!(index.has_readings());
        let module = module(py, "leaves_left_to_the_walk", "class S(str):\n    pass\n");
        let value = evaluated(py, Some(&module), "[1, object(), S('x'), 2 ** 80]");
        let state = WalkState::new();
        let ctx = Ctx {
            pool: &[],
            defs: &[],
            index: &index,
            state: &state,
            mode: WalkMode::Fast,
        };
        let mut unwritten = Unwritten::default();
        assert!(member(
            &schema,
            &Value::Py(&value),
            &mut unwritten.frame(ctx)
        ));
        assert_eq!(unwritten.path.capacity(), 0, "a location was written");
        assert_eq!(unwritten.out.capacity(), 0, "a violation was written");
    });
}

/// In a walk a memo keeps, a list of a tree's reference reads each scalar it
/// holds by its type, as the walk without the memo does, and walks only what
/// the type does not settle.
#[test]
fn a_kept_list_of_a_tree_reads_its_scalars_by_their_type() {
    Python::attach(|py| {
        let tree = Schema::Ref(DefIx::new(0));
        let defs = [Schema::Union(
            vec![
                Schema::Int,
                Schema::list(SeqShape::homogeneous(tree.clone())),
            ]
            .into(),
        )];
        let schema = Schema::Union(
            vec![
                Schema::list(SeqShape::homogeneous(tree.clone())),
                Schema::list(SeqShape::homogeneous(Schema::Union(
                    vec![tree, Schema::Bytes].into(),
                ))),
            ]
            .into(),
        );
        let index = build_index(py, &schema, &defs, &[]);
        let value = evaluated(py, None, "[b'x', [1, 2, 3]]");
        let state = WalkState::new();
        let ctx = Ctx {
            pool: &[],
            defs: &defs,
            index: &index,
            state: &state,
            mode: WalkMode::Fast,
        };
        let read = counted(Reading::KeptScalar, || {
            member(
                &schema,
                &Value::Py(&value),
                &mut Frame::new(&mut Vec::new(), &mut Vec::new(), ctx),
            )
        });
        assert!(state.memo.in_use(), "the memo was not armed");
        assert_eq!(read, (true, 3));
    });
}

/// A union of three records whose required `t` pins each to one of the pool's
/// `"a"`, `"b"` and `"c"`, beside an `a` each reads through the pool's
/// counting predicate and an `x` the third holds to a list of `str` and the
/// others to a list of `int`: the plan tags it, and each record reads `t`
/// before `a`, which is declared before it, and `x` after `a`, since neither
/// is decided by its own value.
fn tagged_by_t(py: Python<'_>, module: &Bound<'_, PyModule>) -> (Schema, Vec<Py<PyAny>>) {
    let field = |name: &str, schema: Schema| valgebra_core::Field {
        name: name.into(),
        schema,
        required: true,
    };
    let counted = Schema::Refine {
        base: Arc::new(Schema::Int),
        constraints: vec![Constraint::Predicate(PredIx::new(3))].into(),
    };
    let record = |tag: usize, x: Schema| {
        Schema::record(
            vec![
                field("a", counted.clone()),
                field("t", Schema::Literal(ConstIx::new(tag))),
                field("x", x),
            ],
            valgebra_core::Openness::Closed,
        )
    };
    let union = Schema::Union(
        vec![
            record(0, Schema::list(SeqShape::homogeneous(Schema::Int))),
            record(1, Schema::list(SeqShape::homogeneous(Schema::Int))),
            record(2, Schema::list(SeqShape::homogeneous(Schema::Str))),
        ]
        .into(),
    );
    let mut pool: Vec<Py<PyAny>> = ["a", "b", "c"]
        .iter()
        .map(|text| pyo3::types::PyString::new(py, text).into_any().unbind())
        .collect();
    pool.push(module.getattr("counted").expect("the predicate").unbind());
    (union, pool)
}

/// An explaining walk of a tagged union decides the record the tag names before
/// the others, and answers and reports as the scan does with the plan
/// forgotten: a value that record admits, one it refuses, a tag naming no
/// record, a tag of another type, a missing tag, and a value that is no dict,
/// alone and in a list, in the full report and the first failure. The named
/// record is decided once whether or not it admits, so the predicate it reads
/// runs as often as the scan runs it.
#[test]
fn an_explained_tagged_union_decides_the_named_record_first() {
    Python::attach(|py| {
        let module = module(
            py,
            "tagged_explained",
            "calls = 0\n\
             def counted(value):\n\
             \x20   global calls\n\
             \x20   calls += 1\n\
             \x20   return True\n\
             class S(str):\n\
             \x20   pass\n",
        );
        let (union, pool) = tagged_by_t(py, &module);
        let calls = || {
            module
                .getattr("calls")
                .and_then(|calls| calls.extract::<usize>())
                .expect("the count reads")
        };
        let list = Schema::list(SeqShape::homogeneous(union.clone()));
        // How often each walk decides the named record first, in the full
        // report and in the first failure, which stops a list at its first
        // refused element.
        let cases: [(&Schema, &str, bool, [usize; 2]); 12] = [
            (&union, "{'a': 1, 't': 'a', 'x': [1]}", true, [1, 1]),
            (&union, "{'a': 1, 't': 'c', 'x': ['s']}", true, [1, 1]),
            (&union, "{'a': 1, 't': 'b', 'x': 's'}", false, [1, 1]),
            (
                &union,
                "{'a': 1, 't': 'c', 'x': ['s'], 'y': 2}",
                false,
                [1, 1],
            ),
            (&union, "{'a': 1, 't': 'd', 'x': [1]}", false, [0, 0]),
            (&union, "{'a': 1, 't': 1, 'x': [1]}", false, [0, 0]),
            (&union, "{'a': 1, 't': S('a'), 'x': [1]}", false, [0, 0]),
            (&union, "{'a': 1, 'x': [1]}", false, [0, 0]),
            (&union, "[1]", false, [0, 0]),
            (
                &list,
                "[{'a': 1, 't': 'b', 'x': [2]}, {'a': 1, 't': 'c', 'x': ['s']}]",
                true,
                [2, 2],
            ),
            (
                &list,
                "[{'a': 1, 't': 'a', 'x': ['s']}, {'a': 1, 't': 'c', 'x': [1]}]",
                false,
                [2, 1],
            ),
            (
                &list,
                "[{'t': 'z'}, {'a': 1, 't': 'a', 'x': [1]}]",
                false,
                [1, 0],
            ),
        ];
        for (schema, source, admits, named) in cases {
            let value = evaluated(py, Some(&module), source);
            let read = build_index(py, schema, &[], &pool);
            let mut scanned = build_index(py, schema, &[], &pool);
            scanned.forget_tags();
            for (mode, named) in [WalkMode::Explain, WalkMode::ExplainFailFast]
                .into_iter()
                .zip(named)
            {
                let explained = |index: &ValidatorIndex| {
                    let state = WalkState::new();
                    let ctx = Ctx {
                        pool: &pool,
                        defs: &[],
                        index,
                        state: &state,
                        mode,
                    };
                    let mut out = Vec::new();
                    let before = calls();
                    let (admitted, taken) = counted(Reading::NamedRecord, || {
                        member(
                            schema,
                            &Value::Py(&value),
                            &mut Frame::new(&mut Vec::new(), &mut out, ctx),
                        )
                    });
                    (admitted, format!("{out:?}"), taken, calls() - before)
                };
                let (admitted, report, taken, ran) = explained(&read);
                let (scan_admitted, scan_report, scan_taken, scan_ran) = explained(&scanned);
                assert_eq!(admitted, admits, "{source} in {mode:?}");
                assert_eq!(
                    (admitted, &report),
                    (scan_admitted, &scan_report),
                    "{source}"
                );
                assert_eq!((taken, scan_taken), (named, 0), "{source} in {mode:?}");
                assert_eq!(ran, scan_ran, "{source} in {mode:?}: the predicate's runs");
            }
        }
    });
}

/// An explaining walk enters the function a union's report needs only for a value nothing
/// before it settles. A union a table of tags may decide asks the table, and any other asks
/// each branch by one test; where the tests leave one branch alone, whose failure is the
/// union's, that branch answers, admitting the value or refusing it.
#[test]
fn an_explained_union_enters_its_report_past_what_settles_it() {
    type Case<'a> = (&'a Schema, &'a [Py<PyAny>], &'a str, bool, [usize; 4]);
    Python::attach(|py| {
        let module = module(py, "reported_unions", "class P:\n    pass\n");
        let pool = vec![
            evaluated(py, Some(&module), "P").unbind(),
            evaluated(py, None, "'a'").unbind(),
        ];
        let class = Schema::Instance(ClassIx::new(0));
        let literal = Schema::Literal(ConstIx::new(1));
        let texts = Schema::list(SeqShape::homogeneous(Schema::Str));
        let ruled = Schema::Refine {
            base: Arc::new(Schema::Int),
            constraints: vec![Constraint::Ge(OperandIx::new(1))].into(),
        };
        let union = |members: [&Schema; 2]| Schema::Union(members.map(Clone::clone).into());
        let (tagged, tagged_pool) = tagged_by_t(
            py,
            &self::module(
                py,
                "reported_tags",
                "def counted(value):\n\x20   return True\n",
            ),
        );
        let optional = union([&Schema::NoneType, &class]);
        let either = union([&literal, &class]);
        let classed = union([&class, &texts]);
        let listed = union([&texts, &Schema::NoneType]);
        let bounded = union([&ruled, &texts]);
        let lists = union([&texts, &Schema::list(SeqShape::homogeneous(Schema::Int))]);
        // How often each walk asks the branches, asks the table, walks a branch alone and
        // enters the report.
        let cases: [Case<'_>; 17] = [
            (&optional, &pool, "None", true, [1, 0, 0, 0]),
            (&optional, &pool, "P()", true, [1, 0, 0, 0]),
            // No branch is left where each test refuses.
            (&optional, &pool, "1.5", false, [1, 0, 0, 1]),
            (&either, &pool, "'a'", true, [1, 0, 0, 0]),
            (&either, &pool, "'b'", false, [1, 0, 0, 1]),
            (&classed, &pool, "P()", true, [1, 0, 0, 0]),
            (&classed, &pool, "['b']", true, [1, 0, 1, 0]),
            (&listed, &pool, "None", true, [1, 0, 0, 0]),
            (&listed, &pool, "['b']", true, [1, 0, 1, 0]),
            (&listed, &pool, "[1]", false, [1, 0, 1, 0]),
            (&listed, &pool, "1.5", false, [1, 0, 0, 1]),
            (&bounded, &pool, "['b']", true, [1, 0, 1, 0]),
            (&lists, &pool, "[1]", true, [1, 0, 0, 1]),
            (&lists, &pool, "[1.5]", false, [1, 0, 0, 1]),
            (
                &tagged,
                &tagged_pool,
                "{'a': 1, 't': 'a', 'x': [1]}",
                true,
                [0, 1, 0, 0],
            ),
            (
                &tagged,
                &tagged_pool,
                "{'a': 1, 't': 'b', 'x': 's'}",
                false,
                [0, 1, 0, 1],
            ),
            (&tagged, &tagged_pool, "[1]", false, [0, 1, 0, 1]),
        ];
        for (schema, pool, source, admits, entered) in cases {
            let value = evaluated(py, Some(&module), source);
            let index = build_index(py, schema, &[], pool);
            let readings = [
                Reading::OneTestFirst,
                Reading::TagFirst,
                Reading::LoneBranch,
                Reading::UnionReport,
            ];
            for (reading, times) in readings.into_iter().zip(entered) {
                assert_eq!(
                    taken(
                        reading,
                        (schema, &[], pool),
                        &index,
                        &value,
                        WalkMode::Explain
                    ),
                    (admits, times),
                    "{source} in {reading:?}"
                );
            }
        }
    });
}

/// A tag, a constant or a word of a pattern, names a branch that narrows its record,
/// a rule over it or a meet with it, and the union reports what that branch alone does, the
/// rule's refusal at the union's own location among it. The rule runs once, and again where
/// it raised, for what it raised, whether the union is read at its tag or in turn, and
/// never for a value another branch is named for. A branch the tag refuses is not
/// reported however far into the value it fails, and one that is no record, a
/// reference here, is not where it goes no further than the one named.
#[test]
fn a_tag_names_the_branch_that_narrows_its_record() {
    Python::attach(|py| {
        let module = module(
            py,
            "narrowed_records",
            "calls = 0\n\
             def ruled(value):\n\
             \x20   global calls\n\
             \x20   calls += 1\n\
             \x20   return 1 // value['x'] == 1\n",
        );
        let field = |name: &str, schema: Schema| valgebra_core::Field {
            name: name.into(),
            schema,
            required: true,
        };
        let record = |tag: Schema, x: Schema| {
            Schema::record(
                vec![field("t", tag), field("x", x)],
                valgebra_core::Openness::Closed,
            )
        };
        let literal = |at: usize| Schema::Literal(ConstIx::new(at));
        let ruled = Schema::Refine {
            base: record(literal(0), Schema::Int).into(),
            constraints: vec![Constraint::Predicate(PredIx::new(3))].into(),
        };
        let typed = Schema::Intersection(vec![Schema::Str, literal(1)].into());
        let mut inner = field("y", Schema::list(SeqShape::homogeneous(Schema::Int)));
        inner.required = false;
        let open = Schema::record(
            vec![field("x", Schema::Int), inner],
            valgebra_core::Openness::Open,
        );
        let meet = Schema::Intersection(vec![open, record(typed, Schema::Int)].into());
        let listed = Schema::Refine {
            base: Schema::Str.into(),
            constraints: vec![Constraint::Regex("c|k".into())].into(),
        };
        let members = [ruled, meet, record(listed, Schema::Str)];
        let mut pool: Vec<Py<PyAny>> = ["a", "b", "c"]
            .map(|text| pyo3::types::PyString::new(py, text).into_any().unbind())
            .into();
        pool.push(module.getattr("ruled").expect("the rule").unbind());
        let calls = || {
            module
                .getattr("calls")
                .and_then(|calls| calls.extract::<usize>())
                .expect("the count reads")
        };
        let defs = [Schema::keyed_map(
            Vec::new(),
            vec![valgebra_core::MapClause {
                key: Schema::Str,
                value: Schema::Int,
            }],
        )];
        let reported = |schema: &Schema, source: &str, is_scanned: bool| {
            let value = evaluated(py, None, source);
            let mut index = build_index(py, schema, &defs, &pool);
            if is_scanned {
                index.forget_tags();
            }
            let state = WalkState::new();
            let ctx = Ctx {
                pool: &pool,
                defs: &defs,
                index: &index,
                state: &state,
                mode: WalkMode::Explain,
            };
            let (mut path, mut out) = (Vec::new(), Vec::new());
            let before = calls();
            let mut frame = Frame::new(&mut path, &mut out, ctx);
            let admitted = member(schema, &Value::Py(&value), &mut frame);
            (admitted, format!("{out:?}"), calls() - before)
        };
        let [first, second, third] = members.clone();
        let reference = Schema::Ref(valgebra_core::DefIx::new(0));
        let beside = Schema::Union(vec![first, second, reference, third].into());
        let union = Schema::Union(members.to_vec().into());
        for (source, named, ran) in [
            ("{'t': 'a', 'x': 1}", 0, 1),
            ("{'t': 'a', 'x': 2}", 0, 1),
            ("{'t': 'a', 'x': 0}", 0, 2),
            ("{'t': 'a', 'x': 's'}", 0, 0),
            ("{'t': 'b', 'x': 1}", 1, 0),
            ("{'t': 'b', 'x': 's'}", 1, 0),
            ("{'t': 'b', 'x': 0, 'z': 0}", 1, 0),
            ("{'t': 'c', 'x': 1}", 2, 0),
            ("{'x': 1, 'y': ['s'], 't': 'c'}", 2, 0),
        ] {
            let (admitted, report, _) = reported(&members[named], source, false);
            for (schema, is_scanned) in [(&union, false), (&union, true), (&beside, false)] {
                let read = reported(schema, source, is_scanned);
                assert_eq!(read, (admitted, report.clone(), ran), "{source}");
            }
        }
    });
}

/// A tagged union wider than the closest-branch probe decides the record its
/// tag names once, past the probe as within it, and answers and reports as the
/// scan does with the plan forgotten: seventy records pinning `t` to the
/// integers below seventy, each reading an `a` through a counting predicate
/// that refuses `0`, beside an `x` of a list of `int`. A record reads its
/// fields in an order of its own, and `{'a': 0, 't': 66, 'x': [1]}` holds every
/// field of the named record but `a`, so each deciding walk of that record runs
/// the predicate whatever the order, and a second one is counted.
#[test]
fn a_wide_tagged_union_decides_its_named_record_once() {
    Python::attach(|py| {
        const RECORDS: usize = 70;
        let module = module(
            py,
            "wide_tagged_explained",
            "calls = 0\n\
             def counted(value):\n\
             \x20   global calls\n\
             \x20   calls += 1\n\
             \x20   return value != 0\n",
        );
        let field = |name: &str, schema: Schema| valgebra_core::Field {
            name: name.into(),
            schema,
            required: true,
        };
        let counted_int = Schema::Refine {
            base: Arc::new(Schema::Int),
            constraints: vec![Constraint::Predicate(PredIx::new(RECORDS))].into(),
        };
        let union = Schema::Union(
            (0..RECORDS)
                .map(|tag| {
                    Schema::record(
                        vec![
                            field("a", counted_int.clone()),
                            field("t", Schema::Literal(ConstIx::new(tag))),
                            field("x", Schema::list(SeqShape::homogeneous(Schema::Int))),
                        ],
                        valgebra_core::Openness::Closed,
                    )
                })
                .collect::<Vec<_>>()
                .into(),
        );
        let mut pool: Vec<Py<PyAny>> = (0..RECORDS)
            .map(|tag| pyo3::types::PyInt::new(py, tag).into_any().unbind())
            .collect();
        pool.push(module.getattr("counted").expect("the predicate").unbind());
        let calls = || {
            module
                .getattr("calls")
                .and_then(|calls| calls.extract::<usize>())
                .expect("the count reads")
        };
        let read = build_index(py, &union, &[], &pool);
        let mut scanned = build_index(py, &union, &[], &pool);
        scanned.forget_tags();
        // The last figure is the predicate's runs: one as the record is decided, where that
        // reads as far as `a`, and one as it is explained, from its first field past the
        // probe and from where its pass stopped within it.
        for (source, admits, runs) in [
            ("{'a': 1, 't': 66, 'x': [1]}", true, 1),
            ("{'a': 1, 't': 66, 'x': 's'}", false, 1),
            ("{'a': 0, 't': 66, 'x': [1]}", false, 2),
            ("{'a': 1, 't': 3, 'x': 's'}", false, 1),
        ] {
            let value = evaluated(py, Some(&module), source);
            for mode in [WalkMode::Explain, WalkMode::ExplainFailFast] {
                let explained = |index: &ValidatorIndex| {
                    let state = WalkState::new();
                    let ctx = Ctx {
                        pool: &pool,
                        defs: &[],
                        index,
                        state: &state,
                        mode,
                    };
                    let mut out = Vec::new();
                    let before = calls();
                    let (admitted, taken) = counted(Reading::NamedRecord, || {
                        member(
                            &union,
                            &Value::Py(&value),
                            &mut Frame::new(&mut Vec::new(), &mut out, ctx),
                        )
                    });
                    (admitted, format!("{out:?}"), taken, calls() - before)
                };
                let (admitted, report, taken, ran) = explained(&read);
                let (scan_admitted, scan_report, _, scan_ran) = explained(&scanned);
                assert_eq!(admitted, admits, "{source} in {mode:?}");
                assert_eq!(
                    (admitted, &report),
                    (scan_admitted, &scan_report),
                    "{source}"
                );
                assert_eq!(taken, 1, "{source} in {mode:?}");
                assert_eq!((ran, scan_ran), (runs, runs), "{source} in {mode:?}");
            }
        }
    });
}

/// A tagged union's tag that is a constant the plan pools is found by its
/// address, and a tag equal to it that is another object, or of another type,
/// is read as the plan reads it otherwise, with the same answers: in the walk
/// that decides and in the one that explains, which reads the tag before any
/// branch. The tags are three letters long, since `CPython` keeps one object
/// for each one-letter string, which every spelling of the letter is.
#[test]
fn a_pooled_tag_is_found_by_its_address() {
    Python::attach(|py| {
        let pool: Vec<Py<PyAny>> = ["cat", "dog", "owl"]
            .iter()
            .map(|text| pyo3::types::PyString::new(py, text).into_any().unbind())
            .collect();
        let record = |tag: usize| {
            Schema::record(
                vec![
                    valgebra_core::Field {
                        name: "kind".into(),
                        schema: Schema::Literal(ConstIx::new(tag)),
                        required: true,
                    },
                    valgebra_core::Field {
                        name: "n".into(),
                        schema: Schema::Int,
                        required: true,
                    },
                ],
                valgebra_core::Openness::Closed,
            )
        };
        let union = Schema::Union(vec![record(0), record(1), record(2)].into());
        let index = build_index(py, &union, &[], &pool);
        let dog = pool[1].bind(py);
        let copy = pyo3::types::PyString::new(py, "dog").into_any();
        assert!(!copy.is(dog), "the copy is another object");
        let int = 1i64.into_pyobject(py).expect("an int").into_any();
        let two = 2i64.into_pyobject(py).expect("an int").into_any();
        for (tag, n, admitted, pooled) in [
            (dog, &int, true, 1),
            (dog, &copy, false, 1),
            (&copy, &int, true, 0),
            (&int, &int, false, 0),
            (&two, &int, false, 0),
        ] {
            let value = PyDict::new(py);
            value.set_item("kind", tag).expect("a field");
            value.set_item("n", n).expect("a field");
            for mode in [WalkMode::Fast, WalkMode::Explain] {
                let read = taken(
                    Reading::PooledTag,
                    (&union, &[], &pool),
                    &index,
                    value.as_any(),
                    mode,
                );
                assert_eq!(read, (admitted, pooled), "{value} in {mode:?}");
            }
        }
    });
}

/// An exact `str` under a union of patterns that list their words is answered by
/// the union's table, a member or none, and so is one a list holds, and a number the
/// table refuses. A `str` subclass, a member by its text, and a list are read by the
/// patterns, and so is a union one of whose patterns lists nothing.
#[test]
fn a_union_of_listed_patterns_is_read_by_its_table() {
    Python::attach(|py| {
        let module = module(
            py,
            "listed_patterns",
            "class S(str):\n\
             \x20   pass\n",
        );
        let union = |patterns: &[&str]| {
            let members = patterns.iter().map(|pattern| Schema::Refine {
                base: Schema::Str.into(),
                constraints: vec![Constraint::Regex((*pattern).into())].into(),
            });
            Schema::Union(members.collect::<Vec<_>>().into())
        };
        let listed = union(&["^(?:red|green)$", "blue"]);
        let list = Schema::list(SeqShape::homogeneous(listed.clone()));
        let other = union(&["^(?:red|green)$", "b+"]);
        for (schema, source, admitted, tables) in [
            (&listed, "'green'", true, 1),
            (&listed, "'blue'", true, 1),
            (&listed, "'gree'", false, 1),
            (&listed, "S('green')", true, 0),
            (&listed, "S('gree')", false, 0),
            (&listed, "1", false, 1),
            (&listed, "1.5", false, 1),
            (&listed, "[]", false, 0),
            (&list, "['green', 'blue', 'zz', 'red']", false, 0),
            (&other, "'green'", true, 0),
            (&other, "'c'", false, 0),
        ] {
            let value = evaluated(py, Some(&module), source);
            let index = build_index(py, schema, &[], &[]);
            let read = taken(
                Reading::ListedUnion,
                (schema, &[], &[]),
                &index,
                &value,
                WalkMode::Fast,
            );
            assert_eq!(read, (admitted, tables), "{source}");
        }
    });
}

/// A parsed string, machine integer, float, boolean or `null` under a union of literals is
/// answered by the union's table in a deciding walk, once for each element the walk reads,
/// and its answer is the walk's: in a list it stops at the first the table
/// refuses, and a list is read by the table found once for it. An item the
/// table does not decide is walked. An explaining walk, one settling a
/// complement, a parsed value of another kind and a live object never take
/// it.
#[test]
fn a_parsed_word_under_a_union_of_literals_is_answered_by_its_table() {
    Python::attach(|py| {
        let pool: Vec<Py<PyAny>> = ["red", "blue"]
            .iter()
            .map(|text| pyo3::types::PyString::new(py, text).into_any().unbind())
            .chain([7i64.into_pyobject(py).expect("an int").into_any().unbind()])
            .collect();
        let union = Schema::Union(
            (0..pool.len())
                .map(|at| Schema::Literal(ConstIx::new(at)))
                .collect::<Vec<_>>()
                .into(),
        );
        let words = Schema::list(SeqShape::homogeneous(union.clone()));
        let walk = |schema: &Schema, source: &str, mode| {
            let json = JsonValue::parse(source.as_bytes(), false).expect("the JSON parses");
            let index = build_index(py, schema, &[], &pool);
            let state = WalkState::new();
            let ctx = Ctx {
                pool: &pool,
                defs: &[],
                index: &index,
                state: &state,
                mode,
            };
            let (answered, arrays) = counted(Reading::ParsedLiteralArray, || {
                counted(Reading::ParsedLiteral, || {
                    member(
                        schema,
                        &Value::Json(py, &json),
                        &mut Frame::new(&mut Vec::new(), &mut Vec::new(), ctx),
                    )
                })
            });
            (answered, arrays)
        };
        for (schema, source, admitted, answered, arrays) in [
            (&words, r#"["red", "blue", 7, "red"]"#, true, 4, 1),
            (&words, r#"["red", "green", "blue"]"#, false, 2, 1),
            (&words, r#"["red", 8]"#, false, 2, 1),
            (&words, r#"["red", 7.0]"#, false, 2, 1),
            (&words, r#"["red", []]"#, false, 1, 1),
            (&words, r#"["red", null, true]"#, false, 2, 1),
            (&words, r#"["red", true, 7]"#, false, 2, 1),
            (&words, "[]", true, 0, 1),
            (&union, r#""blue""#, true, 1, 0),
            (&union, r#"{"red": 7}"#, false, 0, 0),
        ] {
            assert_eq!(
                walk(schema, source, WalkMode::Fast),
                ((admitted, answered), arrays),
                "{source}"
            );
            for mode in [WalkMode::Explain, WalkMode::Settle] {
                assert_eq!(
                    walk(schema, source, mode),
                    ((admitted, 0), 0),
                    "{source} in {mode:?}"
                );
            }
        }
        let index = build_index(py, &words, &[], &pool);
        let value = evaluated(py, None, "['red', 'blue', 7]");
        for mode in [WalkMode::Fast, WalkMode::Explain] {
            assert_eq!(
                taken(
                    Reading::ParsedLiteral,
                    (&words, &[], &pool),
                    &index,
                    &value,
                    mode
                ),
                (true, 0),
                "a live list in {mode:?}"
            );
        }
    });
}

/// At the walk's depth bound a union of patterns that list their words, alone and
/// in a list, live and parsed, answers as the scan of its patterns does in every
/// mode: its table answers only where a pattern's two levels are free, its own and its
/// `str`'s, and so does one a literal begins.
#[test]
fn a_union_of_listed_patterns_stops_at_the_depth_its_patterns_stop_at() {
    Python::attach(|py| {
        let members = ["^(?:red|green)$", "blue"].map(|pattern| Schema::Refine {
            base: Schema::Str.into(),
            constraints: vec![Constraint::Regex(pattern.into())].into(),
        });
        let pool = [pyo3::types::PyString::new(py, "a").into_any().unbind()];
        let union = Schema::Union(members.to_vec().into());
        let list = Schema::list(SeqShape::homogeneous(union.clone()));
        let [first, second] = members;
        let mixed = vec![Schema::Literal(ConstIx::new(0)), first, second];
        let mixed = Schema::Union(mixed.into());
        for (schema, source, text) in [
            (&union, "'green'", r#""green""#),
            (&mixed, "'green'", r#""green""#),
            (&mixed, "'a'", r#""a""#),
            (&list, "['green', 'blue']", r#"["green", "blue"]"#),
        ] {
            let read = build_index(py, schema, &[], &pool);
            let mut scanned = build_index(py, schema, &[], &pool);
            scanned.forget_literal_tables();
            let object = evaluated(py, None, source);
            let parsed = JsonValue::parse(text.as_bytes(), false).expect("the JSON parses");
            for value in [Value::Py(&object), Value::Json(py, &parsed)] {
                let mut admitted = Vec::new();
                for depth in MAX_WALK_DEPTH - 4..=MAX_WALK_DEPTH {
                    for mode in [WalkMode::Fast, WalkMode::Settle, WalkMode::Explain] {
                        let walk = |index: &ValidatorIndex| {
                            let state = WalkState::new();
                            state.depth.set(depth);
                            let ctx = Ctx {
                                pool: &pool,
                                defs: &[],
                                index,
                                state: &state,
                                mode,
                            };
                            let mut out = Vec::new();
                            let mut path = Vec::new();
                            let held =
                                member(schema, &value, &mut Frame::new(&mut path, &mut out, ctx));
                            (held, state.signals.stopped.get(), format!("{out:?}"))
                        };
                        let answer = walk(&read);
                        assert_eq!(answer, walk(&scanned), "{source} at {depth} in {mode:?}");
                        if mode == WalkMode::Fast {
                            admitted.push(answer.0);
                        }
                    }
                }
                assert!(
                    admitted.contains(&true) && admitted.contains(&false),
                    "{source}"
                );
            }
        }
    });
}

/// At the walk's depth bound a list of literals, live or parsed, answers as its
/// union's walk does in every mode: the table answers for the union's branches
/// only where both their levels are free, and a list whose union would open
/// the last level is refused, with the stop recorded, as the scan refuses it.
#[test]
fn a_list_of_literals_stops_at_the_depth_its_union_stops_at() {
    Python::attach(|py| {
        let pool: Vec<Py<PyAny>> = ["red", "blue"]
            .iter()
            .map(|text| pyo3::types::PyString::new(py, text).into_any().unbind())
            .chain([7i64.into_pyobject(py).expect("an int").into_any().unbind()])
            .collect();
        let union = Schema::Union(
            (0..pool.len())
                .map(|at| Schema::Literal(ConstIx::new(at)))
                .collect::<Vec<_>>()
                .into(),
        );
        let words = Schema::list(SeqShape::homogeneous(union));
        let read = build_index(py, &words, &[], &pool);
        let mut scanned = build_index(py, &words, &[], &pool);
        scanned.forget_literal_tables();
        let object = evaluated(py, None, "['red', 7, 'blue']");
        let parsed = JsonValue::parse(br#"["red", 7, "blue"]"#, false).expect("the JSON parses");
        let modes = [
            WalkMode::Fast,
            WalkMode::Settle,
            WalkMode::Explain,
            WalkMode::ExplainFailFast,
        ];
        // The parsed words are answered by the table where the table answers,
        // and never by the index without it, which the rows compare it with.
        let (mut by_table, mut by_scan) = (0, 0);
        for value in [Value::Py(&object), Value::Json(py, &parsed)] {
            let mut admitted = Vec::new();
            for depth in MAX_WALK_DEPTH - 4..=MAX_WALK_DEPTH {
                for mode in modes {
                    let walk = |index: &ValidatorIndex| {
                        let state = WalkState::new();
                        state.depth.set(depth);
                        let ctx = Ctx {
                            pool: &pool,
                            defs: &[],
                            index,
                            state: &state,
                            mode,
                        };
                        let mut out = Vec::new();
                        let held = member(
                            &words,
                            &value,
                            &mut Frame::new(&mut Vec::new(), &mut out, ctx),
                        );
                        (held, state.signals.stopped.get(), format!("{out:?}"))
                    };
                    let (answer, tabled) = counted(Reading::ParsedLiteral, || walk(&read));
                    let (scan, scanned_by_table) =
                        counted(Reading::ParsedLiteral, || walk(&scanned));
                    assert_eq!(answer, scan, "at {depth} in {mode:?}");
                    by_table += tabled;
                    by_scan += scanned_by_table;
                    if mode == WalkMode::Fast {
                        admitted.push(answer.0);
                    }
                }
            }
            assert_eq!(admitted, [true, true, false, false, false], "{admitted:?}");
        }
        assert!(by_table > 0, "the table answered no parsed word");
        assert_eq!(by_scan, 0, "the index without tables read one by a table");
    });
}

/// A narrow parsed object under a clause whose value is no scalar walks the
/// entries it means by a loop of their own, admitted or refused; one under a
/// scalar's clause, and one wider than the look forward, is read otherwise.
#[test]
fn a_narrow_parsed_map_walks_a_value_no_scalar_test_reads() {
    Python::attach(|py| {
        let clause = |value: Schema| MapClause {
            key: Schema::Str,
            value,
        };
        let lists = Schema::keyed_map(
            Vec::new(),
            vec![clause(Schema::list(SeqShape::homogeneous(Schema::Int)))],
        );
        let ints = Schema::keyed_map(Vec::new(), vec![clause(Schema::Int)]);
        let wide = (0..=SMALL_OBJECT)
            .map(|i| format!("\"k{i}\": [1]"))
            .collect::<Vec<_>>()
            .join(", ");
        let cases = [
            (&lists, r#"{"a": [1], "b": [2]}"#.to_owned(), true, 1),
            (&lists, r#"{"a": [1], "b": ["x"]}"#.to_owned(), false, 1),
            (&lists, format!("{{{wide}}}"), true, 0),
            (&ints, r#"{"a": 1, "b": 2}"#.to_owned(), true, 0),
        ];
        for (schema, text, admitted, taken) in cases {
            let index = build_index(py, schema, &[], &[]);
            let parsed = JsonValue::parse(text.as_bytes(), false).expect("the JSON parses");
            let state = WalkState::new();
            let ctx = Ctx {
                pool: &[],
                defs: &[],
                index: &index,
                state: &state,
                mode: WalkMode::Fast,
            };
            let mut out = Vec::new();
            let answer = counted(Reading::WalkedEntries, || {
                member(
                    schema,
                    &Value::Json(py, &parsed),
                    &mut Frame::new(&mut Vec::new(), &mut out, ctx),
                )
            });
            assert_eq!(answer, (admitted, taken), "{text}");
        }
    });
}

/// A parsed object wider than a small one, under a clause whose value is a
/// scalar, answers as the dict `json.loads` builds from it does: at every depth
/// up to the bound, in both deciding modes, and after a fatal signal. Where
/// every undeclared value holds and no signal is recorded, it is answered
/// without the table of the entries it means. The rows hold a later entry
/// replacing a refused one, one replacing an admitted one, a declared key the
/// clause would refuse, a value that is no scalar and a union of scalars; the
/// last two are the procedure's.
#[test]
fn a_wide_parsed_map_of_scalars_answers_as_the_dict_it_loads_to() {
    Python::attach(|py| {
        let cases = wide_map_cases();
        // The two modes a parsed value is read in: `validate_json` explains the
        // objects it parses into, which `loaded` is.
        let modes = [WalkMode::Fast, WalkMode::Settle];
        for (schema, text, admitted, taken) in &cases {
            let (schema, admitted, taken) = (schema, *admitted, *taken);
            let index = build_index(py, schema, &[], &[]);
            let parsed = JsonValue::parse(text.as_bytes(), false).expect("the JSON parses");
            let loaded = evaluated(py, None, &format!("__import__('json').loads({text:?})"));
            for depth in MAX_WALK_DEPTH - 3..=MAX_WALK_DEPTH {
                for (mode, fatal) in modes
                    .into_iter()
                    .flat_map(|mode| [(mode, false), (mode, true)])
                {
                    let walk = |value: &Value<'_, '_>| {
                        let state = WalkState::new();
                        state.depth.set(depth);
                        state.signals.fatal_seen.set(fatal);
                        let ctx = Ctx {
                            pool: &[],
                            defs: &[],
                            index: &index,
                            state: &state,
                            mode,
                        };
                        let mut out = Vec::new();
                        let (held, read) = counted(Reading::ScalarEntries, || {
                            member(
                                schema,
                                value,
                                &mut Frame::new(&mut Vec::new(), &mut out, ctx),
                            )
                        });
                        (
                            (held, state.signals.stopped.get(), format!("{out:?}")),
                            read,
                        )
                    };
                    let at = format!("{text} at {depth} in {mode:?}, fatal {fatal}");
                    let (answer, read) = walk(&Value::Json(py, &parsed));
                    assert_eq!(answer, walk(&Value::Py(&loaded)).0, "{at}");
                    if depth == MAX_WALK_DEPTH - 3 && mode == WalkMode::Fast && !fatal {
                        assert_eq!((answer.0, read), (admitted, taken), "{at}");
                    } else if depth == MAX_WALK_DEPTH || fatal {
                        assert_eq!(read, 0, "{at}");
                    }
                }
            }
        }
    });
}

/// The rows of [`a_wide_parsed_map_of_scalars_answers_as_the_dict_it_loads_to`]:
/// each map, an object wider than a small one, whether the map admits it, and
/// how often the scalar entries answer it.
fn wide_map_cases() -> Vec<(Schema, String, bool, usize)> {
    let clause = |value: Schema| MapClause {
        key: Schema::Str,
        value,
    };
    let ints = Schema::keyed_map(Vec::new(), vec![clause(Schema::Int)]);
    let record = Schema::keyed_map(
        vec![Field {
            name: "f0".into(),
            schema: Schema::Int,
            required: true,
        }],
        vec![clause(Schema::Str)],
    );
    let lists = Schema::keyed_map(
        Vec::new(),
        vec![clause(Schema::list(SeqShape::homogeneous(Schema::Int)))],
    );
    let either = Schema::keyed_map(
        Vec::new(),
        vec![clause(Schema::Union(vec![Schema::Int, Schema::Str].into()))],
    );
    let entries = |value: &str| {
        (0..=SMALL_OBJECT)
            .map(|at| format!(r#""k{at}": {value}"#))
            .collect::<Vec<_>>()
            .join(", ")
    };
    vec![
        (ints.clone(), format!("{{{}}}", entries("1")), true, 1),
        (
            ints.clone(),
            format!(r#"{{"k0": "x", {}}}"#, entries("1")),
            true,
            0,
        ),
        (
            ints.clone(),
            format!(r#"{{{}, "k0": "x"}}"#, entries("1")),
            false,
            0,
        ),
        (
            ints.clone(),
            format!(r#"{{"z": "x", {}}}"#, entries("1")),
            false,
            0,
        ),
        (
            record.clone(),
            format!(r#"{{"f0": 1, {}}}"#, entries(r#""s""#)),
            true,
            1,
        ),
        (
            record.clone(),
            format!(r#"{{"f0": "x", {}}}"#, entries(r#""s""#)),
            false,
            0,
        ),
        (
            record.clone(),
            format!("{{{}}}", entries(r#""s""#)),
            false,
            0,
        ),
        (lists.clone(), format!("{{{}}}", entries("[1]")), true, 0),
        (either.clone(), format!("{{{}}}", entries("1")), true, 0),
    ]
}

/// A parsed array of a tagged union reads each object at its tag, in the
/// deciding walk, and answers as the scan with the plan forgotten answers and
/// as the walk of the list `json.loads` builds of it does: the last of a
/// repeated tag names the record, as `json.loads` keeps it; a string or machine
/// integer naming no record, and a missing tag, are no record's; a tag of
/// another kind, an integer past a machine word and an item that is no object
/// are the union's own check. It stops at the first element refused. An
/// explaining walk and a union outside an array are the scan's, and report
/// what it reports, the predicate a record reads running as often.
#[test]
fn a_parsed_array_of_a_tagged_union_reads_the_record_each_last_tag_names() {
    Python::attach(|py| {
        let module = module(
            py,
            "tagged_parsed",
            "calls = 0\n\
             def counted(value):\n\
             \x20   global calls\n\
             \x20   calls += 1\n\
             \x20   return True\n",
        );
        let (union, pool) = tagged_by_t(py, &module);
        let calls = || {
            module
                .getattr("calls")
                .and_then(|calls| calls.extract::<usize>())
                .expect("the count reads")
        };
        let loads = py.import("json").expect("the json module");
        let list = Schema::list(SeqShape::homogeneous(union.clone()));
        let cases: [(&Schema, &str, bool, usize); 15] = [
            (&list, r#"[{"a": 1, "t": "a", "x": [1]}]"#, true, 1),
            (&list, r#"[{"a": 1, "t": "c", "x": ["s"]}]"#, true, 1),
            (&list, r#"[{"a": 1, "t": "b", "x": "s"}]"#, false, 1),
            (
                &list,
                r#"[{"a": 1, "t": "b", "t": "a", "x": [1]}]"#,
                true,
                1,
            ),
            (
                &list,
                r#"[{"a": 1, "t": "a", "t": "c", "x": [1]}]"#,
                false,
                1,
            ),
            (&list, r#"[{"a": 1, "t": "d", "x": [1]}]"#, false, 1),
            (&list, r#"[{"a": 1, "t": 1, "x": [1]}]"#, false, 1),
            (&list, r#"[{"a": 1, "x": [1]}]"#, false, 1),
            (&list, r#"[{"a": 1, "t": true, "x": [1]}]"#, false, 0),
            (
                &list,
                r#"[{"a": 1, "t": 100000000000000000000, "x": [1]}]"#,
                false,
                0,
            ),
            (&list, "[[1]]", false, 0),
            (
                &list,
                r#"[{"a": 1, "t": "b", "x": [2]}, {"a": 1, "t": "c", "x": ["s"]}]"#,
                true,
                2,
            ),
            (
                &list,
                r#"[{"a": 1, "t": "d", "x": [2]}, {"a": 1, "t": "c", "x": ["s"]}]"#,
                false,
                1,
            ),
            (&list, "[]", true, 0),
            (&union, r#"{"a": 1, "t": "a", "x": [1]}"#, true, 0),
        ];
        for (schema, source, admits, tags) in cases {
            let parsed = JsonValue::parse(source.as_bytes(), false).expect("the JSON parses");
            let built = loads
                .call_method1("loads", (source,))
                .expect("json.loads reads it");
            let read = build_index(py, schema, &[], &pool);
            let mut scanned = build_index(py, schema, &[], &pool);
            scanned.forget_tags();
            for mode in [WalkMode::Fast, WalkMode::Explain, WalkMode::ExplainFailFast] {
                let walked = |index: &ValidatorIndex, value: &Value<'_, '_>| {
                    walked_counting_tags(schema, value, index, &pool, mode, 0, &calls)
                };
                let json = Value::Json(py, &parsed);
                let (admitted, report, taken, ran) = walked(&read, &json);
                let (scan_admitted, scan_report, scan_taken, scan_ran) = walked(&scanned, &json);
                let (object_admitted, ..) = walked(&scanned, &Value::Py(&built));
                assert_eq!(admitted, admits, "{source} in {mode:?}");
                assert_eq!(object_admitted, admits, "{source} as json.loads builds it");
                assert_eq!(
                    (admitted, &report),
                    (scan_admitted, &scan_report),
                    "{source} in {mode:?}"
                );
                let read_tags = if mode == WalkMode::Fast { tags } else { 0 };
                assert_eq!((taken, scan_taken), (read_tags, 0), "{source} in {mode:?}");
                if mode.explains() {
                    assert_eq!(ran, scan_ran, "{source} in {mode:?}: the predicate's runs");
                }
            }
        }
    });
}

/// At the walk's depth bound a parsed array of a tagged union answers as the
/// scan does: the array holds the element's level only where it is free, and a
/// record past the bound is refused as the scan refuses it.
#[test]
fn a_parsed_array_of_a_tagged_union_stops_at_the_depth_the_scan_stops_at() {
    Python::attach(|py| {
        let module = module(
            py,
            "tagged_parsed_deep",
            "def counted(value):\n\
             \x20   return True\n",
        );
        let (union, pool) = tagged_by_t(py, &module);
        let list = Schema::list(SeqShape::homogeneous(union));
        let parsed =
            JsonValue::parse(br#"[{"a": 1, "t": "a", "x": [1]}]"#, false).expect("the JSON parses");
        let json = Value::Json(py, &parsed);
        let read = build_index(py, &list, &[], &pool);
        let mut scanned = build_index(py, &list, &[], &pool);
        scanned.forget_tags();
        let uncounted = || 0;
        let mut answers = Vec::new();
        for depth in MAX_WALK_DEPTH - 6..=MAX_WALK_DEPTH {
            let walked = |index| {
                walked_counting_tags(
                    &list,
                    &json,
                    index,
                    &pool,
                    WalkMode::Fast,
                    depth,
                    &uncounted,
                )
            };
            let (admitted, _, taken, _) = walked(&read);
            let (scan_admitted, ..) = walked(&scanned);
            assert_eq!(admitted, scan_admitted, "at {depth}");
            answers.push((admitted, taken));
        }
        assert_eq!(answers.first(), Some(&(true, 1)), "{answers:?}");
        assert_eq!(answers.last(), Some(&(false, 0)), "{answers:?}");
        assert!(answers.contains(&(false, 1)), "{answers:?}");
    });
}

/// A list of a tagged union reads each exact dict at its tag, in the deciding
/// walk, and answers and reports as the scan with the plan forgotten does: a
/// tag naming a record, one naming none, a missing tag and an integer naming
/// none are read off the tag; a tag of a `str` subclass or a `bool`, a dict
/// subclass and an element that is no dict are the union's walk. It stops at
/// the first element refused, in place and wide enough for a snapshot. An
/// explaining walk and a union outside a list are the scan's, and report what
/// it reports, the predicate a record reads running as often.
#[test]
fn a_list_of_a_tagged_union_reads_the_record_each_tag_names() {
    Python::attach(|py| {
        let module = module(
            py,
            "tagged_listed",
            "calls = 0\n\
             def counted(value):\n\
             \x20   global calls\n\
             \x20   calls += 1\n\
             \x20   return True\n\
             class S(str):\n\
             \x20   pass\n\
             class D(dict):\n\
             \x20   pass\n",
        );
        let (union, pool) = tagged_by_t(py, &module);
        let calls = || {
            module
                .getattr("calls")
                .and_then(|calls| calls.extract::<usize>())
                .expect("the count reads")
        };
        let list = Schema::list(SeqShape::homogeneous(union.clone()));
        let cases: [(&Schema, &str, bool, usize); 17] = [
            (&list, "[{'a': 1, 't': 'a', 'x': [1]}]", true, 1),
            (&list, "[{'a': 1, 't': 'c', 'x': ['s']}]", true, 1),
            (&list, "[{'a': 1, 't': 'b', 'x': 's'}]", false, 1),
            (&list, "[{'a': 1, 't': 'c', 'x': ['s'], 'y': 2}]", false, 1),
            (&list, "[{'a': 1, 't': 'd', 'x': [1]}]", false, 1),
            (&list, "[{'a': 1, 't': 1, 'x': [1]}]", false, 1),
            (&list, "[{'a': 1, 'x': [1]}]", false, 1),
            (&list, "[{'a': 1, 't': S('a'), 'x': [1]}]", false, 0),
            (&list, "[{'a': 1, 't': True, 'x': [1]}]", false, 0),
            (&list, "[D(a=1, t='a', x=[1])]", true, 0),
            (&list, "[[1]]", false, 0),
            (
                &list,
                "[{'a': 1, 't': 'b', 'x': [2]}, {'a': 1, 't': 'c', 'x': ['s']}]",
                true,
                2,
            ),
            (
                &list,
                "[{'a': 1, 't': 'd', 'x': [2]}, {'a': 1, 't': 'c', 'x': ['s']}]",
                false,
                1,
            ),
            (&list, "[{'a': 1, 't': 'a', 'x': [1]}] * 40", true, 40),
            (
                &list,
                "[{'a': 1, 't': 'a', 'x': [1]}] * 39 + [{'a': 1, 't': 'a'}]",
                false,
                40,
            ),
            (&list, "[]", true, 0),
            (&union, "{'a': 1, 't': 'a', 'x': [1]}", true, 0),
        ];
        for (schema, source, admits, tags) in cases {
            let value = evaluated(py, Some(&module), source);
            let read = build_index(py, schema, &[], &pool);
            let mut scanned = build_index(py, schema, &[], &pool);
            scanned.forget_tags();
            for mode in [WalkMode::Fast, WalkMode::Explain, WalkMode::ExplainFailFast] {
                let walked = |index: &ValidatorIndex| {
                    walked_counting_tags(schema, &Value::Py(&value), index, &pool, mode, 0, &calls)
                };
                let (admitted, report, taken, ran) = walked(&read);
                let (scan_admitted, scan_report, scan_taken, scan_ran) = walked(&scanned);
                assert_eq!(admitted, admits, "{source} in {mode:?}");
                assert_eq!(
                    (admitted, &report),
                    (scan_admitted, &scan_report),
                    "{source} in {mode:?}"
                );
                let read_tags = if mode == WalkMode::Fast { tags } else { 0 };
                assert_eq!((taken, scan_taken), (read_tags, 0), "{source} in {mode:?}");
                if mode.explains() {
                    assert_eq!(ran, scan_ran, "{source} in {mode:?}: the predicate's runs");
                }
            }
        }
    });
}

/// A list of a tagged union holds the mark its reader asks for, and a mapping
/// of one holds no reading: the reader of a mapping's values asks for leaves
/// alone, and a validator holding a reading asks for it at every list of a
/// union.
#[test]
fn a_tagged_union_is_marked_under_a_list_alone() {
    Python::attach(|py| {
        let module = module(
            py,
            "tagged_marked",
            "def counted(value):\n\x20   return True\n",
        );
        let (union, pool) = tagged_by_t(py, &module);
        let list = Schema::list(SeqShape::homogeneous(union.clone()));
        let Schema::Seq { shape, .. } = &list else {
            panic!("a list");
        };
        let element = shape.tail.as_deref().expect("a homogeneous tail");
        let index = build_index(py, &list, &[], &pool);
        assert!(matches!(index.list_plan(element), Some(ListPlan::Tagged)));
        let mapping = Schema::keyed_map(
            Vec::new(),
            vec![MapClause {
                key: Schema::Str,
                value: union,
            }],
        );
        assert!(!build_index(py, &mapping, &[], &pool).has_readings());
    });
}

/// At the walk's depth bound a list of a tagged union answers as the scan does:
/// the list reads an element at its tag only where the union's level is free,
/// and a record past the bound is refused as the scan refuses it. After a fatal signal it refuses an element it reads nothing of,
/// as [`member`] refuses every node after one.
#[test]
fn a_list_of_a_tagged_union_stops_where_the_scan_stops() {
    Python::attach(|py| {
        let module = module(
            py,
            "tagged_listed_deep",
            "def counted(value):\n\
             \x20   return True\n",
        );
        let (union, pool) = tagged_by_t(py, &module);
        let list = Schema::list(SeqShape::homogeneous(union));
        let value = evaluated(py, Some(&module), "[{'a': 1, 't': 'a', 'x': [1]}]");
        let listed = Value::Py(&value);
        let read = build_index(py, &list, &[], &pool);
        let mut scanned = build_index(py, &list, &[], &pool);
        scanned.forget_tags();
        let uncounted = || 0;
        let mut answers = Vec::new();
        for depth in MAX_WALK_DEPTH - 6..=MAX_WALK_DEPTH {
            let walked = |index| {
                walked_counting_tags(
                    &list,
                    &listed,
                    index,
                    &pool,
                    WalkMode::Fast,
                    depth,
                    &uncounted,
                )
            };
            let (admitted, _, taken, _) = walked(&read);
            let (scan_admitted, ..) = walked(&scanned);
            assert_eq!(admitted, scan_admitted, "at {depth}");
            // The list opens a level, and the union one below it: the tag is
            // read where both are free.
            assert_eq!(
                taken,
                usize::from(depth + 2 <= MAX_WALK_DEPTH),
                "at {depth}"
            );
            answers.push(admitted);
        }
        assert_eq!(answers.first(), Some(&true), "{answers:?}");
        assert_eq!(answers.last(), Some(&false), "{answers:?}");
        let state = WalkState::new();
        state.signals.fatal_seen.set(true);
        let ctx = Ctx {
            pool: &pool,
            defs: &[],
            index: &read,
            state: &state,
            mode: WalkMode::Fast,
        };
        let Schema::Seq { shape, .. } = &list else {
            panic!("a list");
        };
        let element = shape.tail.as_deref().expect("a homogeneous tail");
        let Schema::Union(members) = element else {
            panic!("a union");
        };
        let items = value.cast::<pyo3::types::PyList>().expect("a list");
        let (answer, taken) = counted(Reading::ListTag, || {
            super::sequence::tagged_list_matches(
                items,
                &[],
                element,
                members,
                &listed,
                &mut Frame::new(&mut Vec::new(), &mut Vec::new(), ctx),
            )
        });
        assert_eq!((answer, taken), (Some(false), 0));
    });
}

/// A refused union looks its tag up once, and not at all where no key tells a record: it
/// has one alone, or its first is closed and pins none. The first record that pins a key
/// names those looked up. A meet of mappings and one record that pins a key, on either side
/// of it, is told as that record. A meet of two such records, or with a rule in it, is
/// read.
#[test]
fn a_tag_is_looked_up_only_where_a_record_may_be_told() {
    Python::attach(|py| {
        let pool: Vec<Py<PyAny>> = (0..3)
            .map(|tag| PyInt::new(py, tag).into_any().unbind())
            .collect();
        let field = |name: &str, schema| Field {
            name: name.into(),
            schema,
            required: true,
        };
        let literal = |at| Schema::Literal(ConstIx::new(at));
        let open = |fields| Schema::record(fields, Openness::Open);
        let tagged = |at| open(vec![field("a", Schema::Str), field("t", literal(at))]);
        let clause = |value| MapClause {
            key: Schema::Str,
            value,
        };
        let keeping = |value| Schema::keyed_map(Vec::new(), vec![clause(value)]);
        let mapping = || keeping(Schema::ANYTHING);
        let ruled = |base: Schema| Schema::Refine {
            base: base.into(),
            constraints: vec![Constraint::MinLen(1)].into(),
        };
        let meet = |of: Vec<Schema>| Schema::Intersection(of.into());
        let closed = || Schema::record(vec![field("a", Schema::Str)], Openness::Closed);
        let clauses = Schema::keyed_map(vec![field("a", Schema::Str)], vec![clause(Schema::Str)]);
        let twice = open(vec![field("t", literal(0)), field("u", literal(0))]);
        let nested = Schema::Union(vec![tagged(0), tagged(2)].into());
        let both = |at| meet(vec![tagged(at), open(vec![field("u", literal(at))])]);
        let value = evaluated(py, None, "{'a': 1, 't': 1, 'u': 1}");
        for (members, lookups, met) in [
            (vec![tagged(0), tagged(1)], 1, 0),
            (vec![Schema::NoneType, tagged(1)], 0, 0),
            (vec![closed(), tagged(1)], 0, 0),
            (vec![ruled(closed()), tagged(1)], 0, 0),
            (vec![tagged(1), closed()], 1, 0),
            (vec![nested, twice], 1, 0),
            (vec![clauses, tagged(0), tagged(1)], 1, 0),
            (vec![tagged(0), meet(vec![tagged(1), mapping()])], 1, 1),
            (vec![meet(vec![mapping(), tagged(1)]), tagged(0)], 1, 1),
            (vec![both(0), both(1)], 1, 0),
            (
                vec![tagged(0), meet(vec![tagged(1), ruled(mapping())])],
                1,
                0,
            ),
            (
                vec![tagged(0), meet(vec![mapping(), keeping(Schema::Bytes)])],
                1,
                0,
            ),
        ] {
            let union = Schema::Union(members.into());
            let index = build_index(py, &union, &[], &pool);
            for (reading, times) in [(Reading::TagLookup, lookups), (Reading::MetRecord, met)] {
                let at = (&union, &[][..], &pool[..]);
                let walked = taken(reading, at, &index, &value, WalkMode::Explain);
                assert_eq!(walked, (false, times), "{reading:?} {union:?}");
            }
        }
    });
}

/// Walk `value` against `schema` in `mode` with `index`, `depth` levels into the
/// walk: whether it is admitted, the report it leaves, how many elements a
/// parsed array or a list read off their tag, and how often the predicate
/// `calls` counts ran.
fn walked_counting_tags(
    schema: &Schema,
    value: &Value<'_, '_>,
    index: &ValidatorIndex,
    pool: &[Py<PyAny>],
    mode: WalkMode,
    depth: usize,
    calls: &dyn Fn() -> usize,
) -> (bool, String, usize, usize) {
    let state = WalkState::new();
    state.depth.set(depth);
    let ctx = Ctx {
        pool,
        defs: &[],
        index,
        state: &state,
        mode,
    };
    let mut out = Vec::new();
    let before = calls();
    let ((admitted, listed), parsed) = counted(Reading::ParsedTag, || {
        counted(Reading::ListTag, || {
            member(
                schema,
                value,
                &mut Frame::new(&mut Vec::new(), &mut out, ctx),
            )
        })
    });
    (
        admitted,
        format!("{out:?}"),
        listed + parsed,
        calls() - before,
    )
}

/// A union asks the type tests of the scalars it begins with before a branch is walked, so
/// one a scalar admits a value of walks none, and nor does a union of scalars alone for a
/// value it refuses. Its first branch that takes a walk is where the walk of the branches
/// begins, once whatever the branches past it are.
#[test]
fn a_union_walks_no_branch_a_scalar_settles() {
    Python::attach(|py| {
        let scalars = Schema::Union(vec![Schema::NoneType, Schema::Int, Schema::Str].into());
        let lists = |element| Schema::list(SeqShape::homogeneous(element));
        let mixed = Schema::Union(
            vec![
                Schema::NoneType,
                Schema::Int,
                lists(Schema::Int),
                lists(Schema::Str),
            ]
            .into(),
        );
        let containers = Schema::Union(vec![lists(Schema::Int), lists(Schema::Str)].into());
        for (schema, source, admitted, walked) in [
            (&scalars, "None", true, 0),
            (&scalars, "'a'", true, 0),
            (&scalars, "1.5", false, 0),
            (&scalars, "[]", false, 0),
            (&mixed, "1", true, 0),
            (&mixed, "[1]", true, 1),
            (&mixed, "['a']", true, 1),
            (&mixed, "1.5", false, 1),
            (&containers, "['a']", true, 1),
            (&containers, "1", false, 1),
        ] {
            let value = evaluated(py, None, source);
            let index = build_index(py, schema, &[], &[]);
            let walk = (schema, &[][..], &[][..]);
            let read = taken(
                Reading::BranchesWalked,
                walk,
                &index,
                &value,
                WalkMode::Fast,
            );
            assert_eq!(read, (admitted, walked), "{schema:?} of {source}");
        }
    });
}

/// A union past literals asks a table where its validator holds one and it begins as a
/// union with one does: neither a union of kinds beside such a union, nor a union of a
/// record in a validator with no table, asks.
#[test]
fn a_union_asks_a_table_only_where_it_may_hold_one() {
    Python::attach(|py| {
        let pool: Vec<Py<PyAny>> = ["red", "blue"]
            .iter()
            .map(|text| pyo3::types::PyString::new(py, text).into_any().unbind())
            .collect();
        let literal = |at| Schema::Literal(ConstIx::new(at));
        let listed = Schema::Union(vec![Schema::NoneType, literal(0), literal(1)].into());
        let kinds = Schema::Union(vec![Schema::Int, Schema::Str].into());
        let record = Schema::record(
            vec![Field {
                name: "a".into(),
                schema: Schema::Int,
                required: true,
            }],
            Openness::Open,
        );
        let recorded = Schema::Union(vec![record, kinds.clone()].into());
        let pair = |first: &Schema, second: &Schema| {
            Schema::tuple(SeqShape::fixed([first.clone(), second.clone()]))
        };
        for (schema, source, admitted, asked) in [
            (pair(&listed, &listed), "('red', 'blue')", true, 2),
            (pair(&listed, &kinds), "('red', 1)", true, 1),
            (pair(&listed, &kinds), "('green', 1)", false, 1),
            (pair(&listed, &recorded), "('red', {'a': 1})", true, 2),
            (pair(&kinds, &recorded), "(1, {'a': 1})", true, 0),
            (pair(&kinds, &recorded), "(1, {'a': 'x'})", false, 0),
        ] {
            let value = evaluated(py, None, source);
            let index = build_index(py, &schema, &[], &pool);
            let walk = (&schema, &[][..], &pool[..]);
            let read = taken(Reading::TableAsked, walk, &index, &value, WalkMode::Fast);
            assert_eq!(read, (admitted, asked), "{schema:?} of {source}");
        }
    });
}

/// A scalar a definition alone reads is told by its type where the levels its walk opens are
/// free, admitted in either mode and refused where nothing is reported, and is walked past
/// that. A tuple is the walk's.
#[test]
fn a_reference_tells_a_scalar_by_its_type_while_its_levels_are_free() {
    Python::attach(|py| {
        // `T = int | tuple[T, T]`, eight levels at the most: its height is three.
        let schema = Schema::Ref(DefIx::new(0));
        let pair = Schema::tuple(SeqShape::fixed([schema.clone(), schema.clone()]));
        let defs = [Schema::Union(vec![Schema::Int, pair].into())];
        let index = build_index(py, &schema, &defs, &[]);
        let levels = index.memo.alone(DefIx::new(0)).expect("a scalar's").levels;
        assert_eq!(levels, 8);
        for (source, mode, depth, admitted, told) in [
            ("1", WalkMode::Fast, 0, true, 1),
            ("'a'", WalkMode::Fast, 0, false, 1),
            ("1", WalkMode::Explain, 0, true, 1),
            ("'a'", WalkMode::Explain, 0, false, 0),
            ("1", WalkMode::Fast, MAX_WALK_DEPTH / 2, true, 1),
            ("1", WalkMode::Fast, MAX_WALK_DEPTH - levels - 1, true, 1),
            ("1", WalkMode::Fast, MAX_WALK_DEPTH - levels, true, 0),
            ("(1, 'a')", WalkMode::Fast, 0, false, 2),
        ] {
            let value = evaluated(py, None, source);
            let state = WalkState::new();
            state.depth.set(depth);
            let ctx = Ctx {
                pool: &[],
                defs: &defs,
                index: &index,
                state: &state,
                mode,
            };
            let read = counted(Reading::ScalarTold, || {
                member(
                    &schema,
                    &Value::Py(&value),
                    &mut Frame::new(&mut Vec::new(), &mut Vec::new(), ctx),
                )
            });
            assert_eq!(read, (admitted, told), "{source} in {mode:?} from {depth}");
        }
        // Told while the trail has room for the pair a walk would enter, and refused as that
        // walk is where it has none.
        for (entered, admitted, told) in [
            (MAX_RECURSION_DEPTH - 1, true, 1),
            (MAX_RECURSION_DEPTH, false, 0),
        ] {
            let value = evaluated(py, None, "1");
            let state = WalkState::new();
            for at in 0..entered {
                state.guard.borrow_mut().enter((at, 1));
            }
            let ctx = Ctx {
                pool: &[],
                defs: &defs,
                index: &index,
                state: &state,
                mode: WalkMode::Fast,
            };
            let read = counted(Reading::ScalarTold, || {
                member(
                    &schema,
                    &Value::Py(&value),
                    &mut Frame::new(&mut Vec::new(), &mut Vec::new(), ctx),
                )
            });
            assert_eq!(read, (admitted, told), "past {entered} pairs");
            assert_eq!(state.signals.stopped.get().is_none(), admitted);
        }
    });
}
