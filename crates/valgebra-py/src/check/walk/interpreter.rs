use std::borrow::Cow;
use std::num::NonZeroUsize;
use std::ops::ControlFlow;
use std::sync::Arc;

use jiter::JsonValue;
use pyo3::basic::CompareOp;
use pyo3::types::{
    PyBool, PyBytes, PyDict, PyFloat, PyFrozenSet, PyInt, PyList, PyModule, PySet, PyString,
    PyTuple,
};
use valgebra_core::{
    Attribute, Constraint, DefIx, Field, MapClause, Openness, OperandIx, PathSegment, SeqShape,
};

use super::record::{
    RecordReading, SMALL_OBJECT, Undeclared, keyed_map_matches_json, resolves_through_the_plan,
    scan_dict,
};
use super::scalar::{
    float_range, floats_compared, is_compared_as_it_stands, leaf_alone, machine_range,
};
use super::sequence::{leaf_array_read, leaf_list_read, refined_scalar_list, scan_list};
use super::tags::DEFINITIONS_UNFOLDED;
use super::tree::TO_AN_ELEMENT;
use super::*;
use crate::check::ctx::{MAX_RECURSION_DEPTH, MAX_WALK_DEPTH};
use crate::check::index::float_operand;
use crate::check::index::{BoundOperand, REFUSAL_TEXTS_HELD, RefusalTexts, ValidatorIndex};
use crate::check::{WalkMode, WalkState, build_index};
use crate::input::Exact;

/// Decide membership of a Python value against a schema, through the real
/// walk, in the mode a validator's `is_valid` uses.
fn holds(
    py: Python<'_>,
    schema: &Schema,
    value: &Bound<'_, PyAny>,
    pool: &[Py<PyAny>],
    defs: &[Schema],
) -> bool {
    let index = build_index(py, schema, defs, pool);
    let state = WalkState::new();
    let ctx = Ctx {
        pool,
        defs,
        index: &index,
        state: &state,
        mode: WalkMode::Fast,
    };
    member(
        schema,
        &Value::Py(value),
        &mut Frame::new(&mut Vec::new(), &mut Vec::new(), ctx),
    )
}

/// The same decision in explain mode, returning the violations it aggregated
/// alongside the verdict. The two modes must agree on the verdict — the "one
/// walk" invariant — so every case below is driven through both.
fn explain(
    py: Python<'_>,
    schema: &Schema,
    value: &Bound<'_, PyAny>,
    pool: &[Py<PyAny>],
    defs: &[Schema],
) -> (bool, Vec<Violation>) {
    explain_in(py, schema, value, pool, defs, WalkMode::Explain)
}

/// [`explain`] in a mode of the caller's choosing.
fn explain_in(
    py: Python<'_>,
    schema: &Schema,
    value: &Bound<'_, PyAny>,
    pool: &[Py<PyAny>],
    defs: &[Schema],
    mode: WalkMode,
) -> (bool, Vec<Violation>) {
    let index = build_index(py, schema, defs, pool);
    let state = WalkState::new();
    let ctx = Ctx {
        pool,
        defs,
        index: &index,
        state: &state,
        mode,
    };
    let mut out = Vec::new();
    let ok = member(
        schema,
        &Value::Py(value),
        &mut Frame::new(&mut Vec::new(), &mut out, ctx),
    );
    (ok, out)
}

/// Drive one case through both modes and assert they agree, then return the
/// verdict. A case that only ran fast would leave the explain arms — half of
/// every composite in this file — unobserved.
fn decide(
    py: Python<'_>,
    schema: &Schema,
    value: &Bound<'_, PyAny>,
    pool: &[Py<PyAny>],
    defs: &[Schema],
) -> bool {
    let fast = holds(py, schema, value, pool, defs);
    let (explained, violations) = explain(py, schema, value, pool, defs);
    assert_eq!(fast, explained, "fast and explain modes disagree");
    assert_eq!(
        violations.is_empty(),
        fast,
        "a rejected value must report at least one violation, an accepted one none"
    );
    fast
}

/// [`scan_dict`] with a walk state of its own: the scan reads one only where
/// `PyPy` copies the dict, and these tests are about the count.
fn scanned<'py>(
    dict: &Bound<'py, PyDict>,
    visit: impl FnMut(&Bound<'py, PyAny>, &Bound<'py, PyAny>) -> ControlFlow<()>,
) -> Scan {
    scan_dict(dict, &WalkState::new(), visit)
}

/// A dict scan stops at the entry count it began with, and reports rather
/// than reads a dict whose size moved.
///
/// The count is what keeps the iterator away from the state `PyO3` panics in,
/// and a panic is not one of the answers this library gives: it crosses the
/// FFI boundary as a `BaseException` no caller catches as a validation
/// failure. Driven against the scan rather than through a schema, because
/// the schema path needs a value that mutates itself mid-walk and the
/// question here is what the scan does with the count.
#[test]
fn a_dict_scan_visits_each_entry_once_and_stops_where_it_is_told() {
    Python::attach(|py| {
        let dict = PyDict::new(py);
        for i in 0..5 {
            dict.set_item(i, i).expect("set_item");
        }

        // Every entry, exactly once: a count that advanced by more than one
        // per entry would visit fewer, and one that compared loosely would
        // step past the end.
        let mut seen = 0;
        let scan = scanned(&dict, |_, _| {
            seen += 1;
            ControlFlow::Continue(())
        });
        assert!(matches!(scan, Scan::Complete));
        assert_eq!(seen, 5, "each of the five entries is visited once");

        // A visitor that breaks stops the scan, and the answer says so: a
        // stop is not a complete reading, and the caller reports the miss
        // that caused it rather than the container.
        let mut before_break = 0;
        let scan = scanned(&dict, |_, _| {
            before_break += 1;
            if before_break == 2 {
                ControlFlow::Break(())
            } else {
                ControlFlow::Continue(())
            }
        });
        assert!(matches!(scan, Scan::Stopped));
        assert_eq!(before_break, 2);

        // A dict that grows under the scan has no reading to answer from.
        let moving = PyDict::new(py);
        for i in 0..4 {
            moving.set_item(i, i).expect("set_item");
        }
        let scan = scanned(&moving, |key, _| {
            if key.extract::<i64>().unwrap_or(-1) == 0 {
                moving.set_item("added", 1).expect("set_item");
            }
            ControlFlow::Continue(())
        });
        assert!(
            matches!(scan, Scan::Unreadable),
            "a dict whose size moved is not readable"
        );

        // And one that shrinks, which is the same fact reached at the other
        // end: the scan began expecting entries that are no longer there.
        let shrinking = PyDict::new(py);
        for i in 0..4 {
            shrinking.set_item(i, i).expect("set_item");
        }
        let scan = scanned(&shrinking, |key, _| {
            if key.extract::<i64>().unwrap_or(-1) == 0 {
                shrinking.del_item(3).expect("del_item");
            }
            ControlFlow::Continue(())
        });
        assert!(matches!(scan, Scan::Unreadable));

        // A key the scan has passed, swapped at the same size for a new one,
        // leaves the iterator one entry past the count: it yields the new key,
        // and PyO3 panics on the step after. The scan stops at the count it
        // began with, so it takes neither step.
        let swapped = PyDict::new(py);
        for i in 0..4 {
            swapped.set_item(i, i).expect("set_item");
        }
        let mut visited = 0;
        let scan = scanned(&swapped, |key, _| {
            visited += 1;
            if key.extract::<i64>().unwrap_or(-1) == 1 {
                swapped.del_item(0).expect("del_item");
                swapped.set_item("new", 0).expect("set_item");
            }
            ControlFlow::Continue(())
        });
        assert_eq!(visited, 4, "the scan stops at the count it began with");
        assert!(!matches!(scan, Scan::Stopped));
    });
}

/// A list scan visits each position once and refuses a list that resizes.
///
/// The sequence walk reads a length once and matches positions against it, so a
/// list that grows hides its new items from the walk and one that shrinks leaves
/// it answering about items that are gone -- and `is_valid` said `True` for a
/// value that is not a member. Driven against the scan for the reason the dict
/// case is: the question is what the scan does with the count.
#[test]
fn a_list_scan_visits_each_position_once_and_refuses_one_that_resizes() {
    Python::attach(|py| {
        let list = PyList::new(py, 0..5).expect("a list of five");

        // Every position, exactly once, and in order: the index the visitor is
        // handed is what picks a prefix schema, so a drifting one would match
        // the wrong element rather than fail.
        let mut seen = Vec::new();
        let scan = scan_list(&list, |at, _| {
            seen.push(at);
            ControlFlow::Continue(())
        });
        assert!(matches!(scan, Scan::Complete));
        assert_eq!(seen, vec![0, 1, 2, 3, 4]);

        // A visitor that breaks stops the scan, and the answer says so.
        let mut before_break = 0;
        let scan = scan_list(&list, |_, _| {
            before_break += 1;
            if before_break == 2 {
                ControlFlow::Break(())
            } else {
                ControlFlow::Continue(())
            }
        });
        assert!(matches!(scan, Scan::Stopped));
        assert_eq!(before_break, 2);

        // Grown under the scan: the items past the length read at entry would
        // never be visited, so there is no reading to answer from.
        let growing = PyList::new(py, 0..4).expect("a list of four");
        let scan = scan_list(&growing, |at, _| {
            if at == 0 {
                growing.append(9).expect("append");
            }
            ControlFlow::Continue(())
        });
        assert!(
            matches!(scan, Scan::Unreadable),
            "a list whose size moved is not readable"
        );

        // And shrunk, which is the same fact at the other end.
        let shrinking = PyList::new(py, 0..4).expect("a list of four");
        let scan = scan_list(&shrinking, |at, _| {
            if at == 0 {
                shrinking.del_item(3).expect("del_item");
            }
            ControlFlow::Continue(())
        });
        assert!(matches!(scan, Scan::Unreadable));

        // A list nobody touched reads to the end, so the guard costs no answer.
        let still = PyList::new(py, 0..4).expect("a list of four");
        assert!(matches!(
            scan_list(&still, |_, _| ControlFlow::Continue(())),
            Scan::Complete
        ));
    });
}

/// A value that changed under the walk is a non-member, and in explain mode
/// it says which failure it was.
///
/// The code is valgebra-coined because it reports a failure of the *check*:
/// nothing about the value's contents was decided. A verdict of `true` here
/// would admit a value no reading of it supports.
#[test]
fn a_changed_container_is_a_non_member_that_names_itself() {
    Python::attach(|py| {
        let value = PyDict::new(py);
        let state = WalkState::new();
        let index = build_index(py, &Schema::ANYTHING, &[], &[]);
        let ctx = |mode| Ctx {
            pool: &[],
            defs: &[],
            index: &index,
            state: &state,
            mode,
        };

        let mut out = Vec::new();
        let held = mutated(
            &Value::Py(&value),
            &mut Frame::new(&mut Vec::new(), &mut out, ctx(WalkMode::Explain)),
        );
        assert!(!held, "a value that changed under the walk is a non-member");
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].code, MUTATED_CODE.as_str());
        assert_eq!(out[0].expected, MUTATED_EXPECTED);

        // Fast mode reports the same verdict and writes nothing: the
        // violations it would build go to a buffer nothing reads.
        let mut fast_out = Vec::new();
        let held = mutated(
            &Value::Py(&value),
            &mut Frame::new(&mut Vec::new(), &mut fast_out, ctx(WalkMode::Fast)),
        );
        assert!(!held);
        assert_eq!(fast_out, []);
    });
}

/// A union's `expected` names each branch the way that branch names itself,
/// and a nested union contributes its members rather than itself.
///
/// `Literal[...]` builds a union of its constants, so without the nesting
/// rule a single-constant literal would name itself `union` and a table of
/// permitted strings would read `one of: literal, literal`.
#[test]
fn a_union_names_its_branches_by_their_constants() {
    Python::attach(|py| {
        let pool: Vec<Py<PyAny>> = ["torch", "jax"]
            .iter()
            .map(|name| PyString::new(py, name).into_any().unbind())
            .collect();
        let table = Schema::Union(
            vec![
                Schema::Literal(ConstIx::new(0)),
                Schema::Literal(ConstIx::new(1)),
            ]
            .into(),
        );
        // Nested, which is the shape `Literal[...]` beside another branch
        // builds: the inner union's members are the branches, not the union.
        let schema = Schema::Union(vec![table, Schema::Int].into());
        let index = build_index(py, &schema, &[], &pool);
        let state = WalkState::new();
        let ctx = Ctx {
            pool: &pool,
            defs: &[],
            index: &index,
            state: &state,
            mode: WalkMode::Explain,
        };
        let mut labels = BranchLabels::new();
        push_branch_label(&schema, &Naming::new(ctx, py), &mut labels);
        assert_eq!(
            labels.render(),
            "one of: the literal 'torch', the literal 'jax', int",
            "each branch names itself, and the nested union names its members"
        );
    });
}

/// The text a union refuses by is kept where each part of it is one no caller's code answers:
/// a kind, a pattern, a length, a builtin scalar of a word, and the name a function or a class
/// `type` made stores. A `repr` of the caller's, a name a metaclass or a callable object
/// answers, and an integer whose digits the interpreter's limit may refuse are read again.
#[test]
fn a_unions_text_is_kept_where_no_part_of_it_is_the_callers() {
    Python::attach(|py| {
        let names = PyDict::new(py);
        py.run(
            c"
import enum
class Plain: pass
class Meta(type): pass
class Made(metaclass=Meta): pass
class Rule:
    def __call__(self, value): return False
class Spelled(enum.Enum):
    ONE = 1
class Sub(str): pass
def rule(value): return False
",
            Some(&names),
            None,
        )
        .expect("the module runs");
        let literal = Schema::Literal(ConstIx::new(0));
        let class = Schema::Instance(ClassIx::new(0));
        let refined = |constraint| Schema::Refine {
            base: Arc::new(Schema::Str),
            constraints: vec![constraint].into(),
        };
        let bound = refined(Constraint::Ge(OperandIx::new(0)));
        let asked = refined(Constraint::Predicate(PredIx::new(0)));
        for (schema, object, kept) in [
            (&literal, c"'x'", true),
            (&literal, c"b'x'", true),
            (&literal, c"True", true),
            (&literal, c"None", true),
            (&literal, c"1.5", true),
            (&literal, c"2**63 - 1", true),
            (&literal, c"2**63", false),
            (&literal, c"Sub('x')", false),
            (&literal, c"Spelled.ONE", false),
            (&bound, c"'x'", true),
            (&bound, c"Sub('x')", false),
            (&class, c"Plain", true),
            (&class, c"Made", false),
            (&asked, c"rule", true),
            (&asked, c"Rule()", false),
        ] {
            let object = py.eval(object, Some(&names), None).expect("an object");
            let pool = [object.clone().unbind()];
            for schema in [schema.clone(), schema.clone().complement()] {
                let union = Schema::Union(vec![Schema::Int, schema].into());
                let Schema::Union(members) = &union else {
                    unreachable!("built as a union");
                };
                let index = build_index(py, &union, &[], &pool);
                let state = WalkState::new();
                let ctx = Ctx {
                    pool: &pool,
                    defs: &[],
                    index: &index,
                    state: &state,
                    mode: WalkMode::Explain,
                };
                let node = members.as_ptr() as usize;
                // Read while a signal unwinds the walk, no text is kept.
                state.keep_fatal(pyo3::exceptions::PyKeyboardInterrupt::new_err(()));
                union_text(members, ctx, py);
                assert_eq!(index.texts.held(node, py), None, "{object:?}");
                let state = WalkState::new();
                let ctx = Ctx {
                    state: &state,
                    ..ctx
                };
                let text = union_text(members, ctx, py);
                assert!(text.starts_with("one of: "), "{text}");
                let held = index.texts.held(node, py);
                assert_eq!(held, kept.then_some(text), "{object:?}");
            }
        }
    });
}

/// A pattern's refusal is told by the text its first one wrote, under the address its program is
/// held by, and one no table holds is written.
#[test]
fn a_patterns_refusal_reads_the_text_its_first_one_wrote() {
    Python::attach(|py| {
        let schema = refined_by(Schema::Str, vec![Constraint::Regex("a+".into())]);
        let Schema::Refine { constraints, .. } = &schema else {
            unreachable!("built as a refinement");
        };
        let Some(Constraint::Regex(pattern)) = constraints.first() else {
            unreachable!("built with a pattern");
        };
        let node = pattern.as_ptr() as usize;
        let index = build_index(py, &schema, &[], &[]);
        assert!(index.regexes.contains_key(&node));
        let state = WalkState::new();
        let ctx = Ctx {
            pool: &[],
            defs: &[],
            index: &index,
            state: &state,
            mode: WalkMode::Explain,
        };
        let refused = |index| {
            let value = eval(py, "'b'");
            let (mut path, mut out) = (Vec::new(), Vec::new());
            let mut frame = Frame::new(&mut path, &mut out, Ctx { index, ..ctx });
            assert!(!member(&schema, &Value::Py(&value), &mut frame));
            out.pop().map(|v| v.expected)
        };
        let written = Some("a string matching 'a+'".to_owned());
        assert_eq!(index.texts.held(node, py), None);
        assert_eq!(refused(&index), written);
        assert_eq!(index.texts.held(node, py), written);
        let kept = build_index(py, &schema, &[], &[]);
        kept.texts.keep(node, "the first text", py);
        assert_eq!(refused(&kept).as_deref(), Some("the first text"));
    });
}

/// A validator keeps the texts of its unions to [`REFUSAL_TEXTS_HELD`] bytes together, the last
/// among them, and the first text written for a union. One past the bound is kept nowhere, so
/// its union is named at each refusal, and a shorter one after it still is kept.
#[test]
fn a_validator_keeps_its_refusal_texts_within_a_bound() {
    Python::attach(|py| {
        let texts = RefusalTexts::default();
        let half = "a".repeat(REFUSAL_TEXTS_HELD / 2);
        assert_eq!(texts.held(1, py), None);
        texts.keep(1, &half, py);
        texts.keep(1, "another", py);
        assert_eq!(texts.held(1, py).as_deref(), Some(&*half));
        // Counted once, however often it was written.
        texts.keep(1, &half, py);
        texts.keep(2, &format!("{half}b"), py);
        assert_eq!(texts.held(2, py), None, "a byte past the bound");
        texts.keep(3, &half, py);
        assert_eq!(texts.held(3, py).as_deref(), Some(&*half), "to the bound");
        texts.keep(4, "c", py);
        assert_eq!(texts.held(4, py), None);
    });
}

/// A refined branch names its base and each of its constraints, in the words its
/// own failure uses, so a value of the base is not called outside it.
#[test]
fn a_refined_branch_names_its_base_and_its_bounds() {
    Python::attach(|py| {
        let pool = vec![
            PyInt::new(py, 10).into_any().unbind(),
            PyInt::new(py, 0).into_any().unbind(),
        ];
        let refine = |base: Schema, constraint: Constraint| Schema::Refine {
            base: Arc::new(base),
            constraints: vec![constraint].into(),
        };
        let at_least = refine(Schema::Int, Constraint::Ge(OperandIx::new(0)));
        let below = refine(Schema::Int, Constraint::Lt(OperandIx::new(1)));
        let either = Schema::Union(vec![at_least.clone(), below].into());
        let value = PyInt::new(py, 5).into_any();
        let (valid, violations) = explain(py, &either, &value, &pool, &[]);
        assert!(!valid);
        assert_eq!(violations.len(), 1);
        assert_eq!(violations[0].expected, "one of: int and >= 10, int and < 0");
        let outside = Schema::Complement(Arc::new(at_least));
        let value = PyInt::new(py, 12).into_any();
        let (valid, violations) = explain(py, &outside, &value, &pool, &[]);
        assert!(!valid);
        assert_eq!(violations[0].expected, "not (int and >= 10)");
    });
}

/// A predicate branch names its callable, as its own failure does, so a union of
/// rules says which rule each branch is.
#[test]
fn a_predicate_branch_names_its_callable() {
    Python::attach(|py| {
        let module = PyModule::from_code(
            py,
            c"def is_slug(value):\n\x20   return False\n",
            c"slugs.py",
            c"slugs",
        )
        .expect("the module compiles");
        let pool = vec![module.getattr("is_slug").expect("is_slug").unbind()];
        let slug = Schema::Refine {
            base: Arc::new(Schema::Str),
            constraints: vec![Constraint::Predicate(PredIx::new(0))].into(),
        };
        let either = Schema::Union(vec![Schema::Int, slug.clone()].into());
        let value = PyString::new(py, "a b").into_any();
        let (valid, violations) = explain(py, &either, &value, &pool, &[]);
        assert!(!valid);
        assert_eq!(violations.len(), 1);
        assert_eq!(
            violations[0].expected,
            "one of: int, str and a passing is_slug"
        );
        let (_, alone) = explain(py, &slug, &value, &pool, &[]);
        assert_eq!(alone[0].expected, "a passing is_slug");
    });
}

/// Clauses are a disjunction: a key several hold names each of their values, a key
/// one holds is refused by its value, and a key none holds is the failure alone.
#[test]
fn a_refusal_names_each_clause_reading_a_key() {
    Python::attach(|py| {
        let pattern = |text: &str| Schema::Refine {
            base: Arc::new(Schema::Str),
            constraints: vec![Constraint::Regex(text.to_owned())].into(),
        };
        let words = Schema::keyed_map(
            Vec::new(),
            vec![
                MapClause {
                    key: pattern("a.*"),
                    value: Schema::Int,
                },
                MapClause {
                    key: pattern(".*z"),
                    value: Schema::Str,
                },
            ],
        );
        let refused = |key: &str, value: Bound<'_, PyAny>| {
            let held = PyDict::new(py);
            held.set_item(key, value).expect("a str key");
            explain(py, &words, held.as_any(), &[], &[])
        };
        let (valid, violations) = refused("az", PyFloat::new(py, 1.5).into_any());
        assert!(!valid);
        assert_eq!(violations.len(), 1);
        assert_eq!(violations[0].code, "union_error");
        // In the order a map's clauses are canonical in, by key.
        assert_eq!(violations[0].expected, "one of: str, int");
        let (valid, violations) = refused("a", PyString::new(py, "s").into_any());
        assert!(!valid);
        assert_eq!(violations.len(), 1);
        assert_eq!(violations[0].code, "int_type");
        let (valid, violations) = refused("b", PyInt::new(py, 1).into_any());
        assert!(!valid);
        assert_eq!(violations.len(), 1, "{violations:?}");
        assert_eq!(violations[0].code, "union_error");
        assert!(violations[0].expected.contains("'a.*'"));
        assert!(violations[0].expected.contains("'.*z'"));
    });
}

/// A failure of a key is marked right after it, one of the whole key and one
/// inside it alike: the path a caller reads ends at the key, and the message
/// names the place in it. A failure of the key's value carries no mark.
#[test]
fn a_failure_of_a_key_marks_the_key_entered() {
    Python::attach(|py| {
        let keyed_by = |key: Schema| {
            Schema::keyed_map(
                Vec::new(),
                vec![MapClause {
                    key,
                    value: Schema::Int,
                }],
            )
        };
        let tuples = keyed_by(Schema::tuple(SeqShape::homogeneous(Schema::Int)));
        let held = PyDict::new(py);
        let key = PyTuple::new(py, ["x"]).expect("a tuple");
        held.set_item(&key, "y").expect("a hashable key");
        let (valid, violations) = explain(py, &tuples, held.as_any(), &[], &[]);
        assert!(!valid);
        let paths: Vec<Vec<PathSegment>> = violations.iter().map(|v| v.path.clone()).collect();
        let named = PathSegment::Key("('x',)".into());
        assert_eq!(
            paths,
            vec![
                vec![named.clone(), PathSegment::Entered, PathSegment::Index(0)],
                vec![named],
            ]
        );
        // One clause reads the key and the value, and of several none that refuses
        // the key reads the value.
        let several = Schema::keyed_map(
            Vec::new(),
            [Schema::Int, Schema::Bytes]
                .map(|key| MapClause {
                    key,
                    value: Schema::Int,
                })
                .into(),
        );
        let held = PyDict::new(py);
        held.set_item("a", "b").expect("a str key");
        let named = PathSegment::Key("a".into());
        let marked = vec![named.clone(), PathSegment::Entered];
        for (schema, expected) in [
            (&keyed_by(Schema::Int), vec![marked.clone(), vec![named]]),
            (&several, vec![marked]),
        ] {
            let (valid, violations) = explain(py, schema, held.as_any(), &[], &[]);
            assert!(!valid);
            let paths: Vec<Vec<PathSegment>> = violations.iter().map(|v| v.path.clone()).collect();
            assert_eq!(paths, expected);
        }
    });
}

/// A key that is no exact `str` reaches a declared name where its hash and its
/// `==` both say so, as the dict's own lookup does. Beside the field's own
/// entry, a subclass key equal to another word, or hashing like the name and
/// equal to another word, is a key the record does not declare, read by its
/// clause, even where its value is the very object the field's entry holds.
#[test]
fn a_key_of_a_str_subclass_reaches_a_name_by_its_hash_and_its_equality() {
    Python::attach(|py| {
        let module = PyModule::from_code(
            py,
            c"class Plain(str):\n\
              \x20   pass\n\
              class Colliding(str):\n\
              \x20   def __hash__(self):\n\
              \x20       return hash('a')\n",
            c"reached_by.py",
            c"reached_by",
        )
        .expect("the module runs");
        // `{"a": int, str: str}`: a key the record does not declare is read by
        // the clause, which refuses the `int` held under it, so where the key
        // lands decides the answer.
        let record = Schema::keyed_map(
            vec![Field {
                name: "a".into(),
                schema: Schema::Int,
                required: true,
            }],
            vec![MapClause {
                key: Schema::Str,
                value: Schema::Str,
            }],
        );
        let beside_the_field = |class: &str, word: &str| {
            let key = module
                .getattr(class)
                .expect("the class")
                .call1((word,))
                .expect("a key");
            // One value object under both keys, so the entry the name finds
            // holds the very value the stray key does, and only where the key
            // lands tells them apart.
            let one = 1i64.into_pyobject(py).expect("an int").into_any();
            let held = PyDict::new(py);
            held.set_item("a", &one).expect("the field's entry");
            held.set_item(key, &one).expect("a hashable key");
            assert_eq!(held.len(), 2, "two entries");
            holds(py, &record, held.as_any(), &[], &[])
        };
        assert!(
            !beside_the_field("Plain", "b"),
            "a subclass equal to no name"
        );
        assert!(
            !beside_the_field("Colliding", "z"),
            "a hash like the name's is no equality"
        );
        let held = PyDict::new(py);
        let named = module
            .getattr("Plain")
            .expect("the class")
            .call1(("a",))
            .expect("a key");
        held.set_item(named, 1).expect("a hashable key");
        assert!(
            holds(py, &record, held.as_any(), &[], &[]),
            "equal to the name"
        );
    });
}

/// A meet asks a member running a predicate of no value a member before it
/// refused: the record a rule is written beside reports its missing key, and
/// the rule, which would read that key, is never run on the record that failed.
/// Where every other member admits the value, the rule is asked and reports.
#[test]
fn a_meet_asks_its_predicate_only_of_a_value_the_rest_admits() {
    Python::attach(|py| {
        let module = PyModule::from_code(
            py,
            c"calls = 0\n\
              def total_matches(run):\n\
              \x20   global calls\n\
              \x20   calls += 1\n\
              \x20   return run['a'] == run['total']\n",
            c"guarded_rule.py",
            c"guarded_rule",
        )
        .expect("the module compiles");
        let pool = vec![
            module
                .getattr("total_matches")
                .expect("total_matches")
                .unbind(),
        ];
        let field = |name: &str| Field {
            name: name.into(),
            schema: Schema::Int,
            required: true,
        };
        let record = Schema::keyed_map(vec![field("a"), field("total")], Vec::new());
        let rule = Schema::Refine {
            base: Arc::new(Schema::ANYTHING),
            constraints: vec![Constraint::Predicate(PredIx::new(0))].into(),
        };
        let guarded = Schema::Intersection(vec![record, rule].into());
        let calls = || {
            module
                .getattr("calls")
                .and_then(|calls| calls.extract::<i64>())
                .expect("the count reads")
        };

        let missing = PyDict::new(py);
        missing.set_item("a", 1).expect("the dict takes a key");
        let (ok, violations) = explain(py, &guarded, &missing.into_any(), &pool, &[]);
        assert!(!ok);
        assert_eq!(violations.len(), 1, "{violations:?}");
        assert_eq!(violations[0].code, "missing_key");
        assert_eq!(calls(), 0, "the rule ran on a record that failed");

        let unequal = PyDict::new(py);
        unequal.set_item("a", 1).expect("the dict takes a key");
        unequal.set_item("total", 2).expect("the dict takes a key");
        let (ok, violations) = explain(py, &guarded, &unequal.into_any(), &pool, &[]);
        assert!(!ok);
        assert_eq!(violations.len(), 1, "{violations:?}");
        assert_eq!(violations[0].code, "predicate_failed");
        assert_eq!(calls(), 1);
    });
}

/// The meet's order puts a member running a predicate after every other, a
/// pattern, a reference and a union holding none among them, so the rule is asked
/// of no value they refuse, in either walk, however the member reaches it.
#[test]
fn a_meet_asks_its_predicate_after_every_other_member() {
    Python::attach(|py| {
        let module = counting(py, "last_member");
        let pool = vec![module.getattr("count").expect("count").unbind()];
        let rule = || {
            Schema::refine(
                Schema::ANYTHING,
                vec![Constraint::Predicate(PredIx::new(0))],
            )
        };
        let pattern = Schema::refine(Schema::Str, vec![Constraint::Regex("b+".to_owned())]);
        let defs = [pattern.clone()];
        for guard in [
            pattern.clone(),
            Schema::Ref(DefIx::new(0)),
            Schema::union([Schema::Int, pattern]),
        ] {
            for asks in [
                rule(),
                rule().complement(),
                Schema::union([Schema::Bytes, rule()]),
            ] {
                let met = Schema::meet([asks, guard.clone()]);
                assert!(!holds(py, &met, &eval(py, "'aaa'"), &pool, &defs));
                assert!(!explain(py, &met, &eval(py, "'aaa'"), &pool, &defs).0);
                assert_eq!(calls(&module), 0, "{met:?}");
            }
        }
    });
}

/// A refinement asks its predicate of no value another of its constraints
/// refused, and reports every one of those: the constraints before a predicate are
/// still collected past a failure, and a value they admit reaches the rule.
#[test]
fn a_refinement_asks_its_predicate_only_of_a_value_the_rest_admits() {
    Python::attach(|py| {
        let module = counting(py, "guarded_constraint");
        let pool = vec![module.getattr("count").expect("count").unbind()];
        let guarded = Schema::refine(
            Schema::Str,
            vec![
                Constraint::Predicate(PredIx::new(0)),
                Constraint::Regex("b+".to_owned()),
                Constraint::MaxLen(1),
            ],
        );
        let listed = Schema::list(SeqShape::homogeneous(guarded.clone()));
        for (schema, value) in [(&guarded, "'aaa'"), (&listed, "['aaa']")] {
            let (ok, violations) = explain(py, schema, &eval(py, value), &pool, &[]);
            assert!(!ok);
            let codes: Vec<_> = violations.iter().map(|violation| violation.code).collect();
            assert_eq!(codes, ["too_long", "string_pattern_mismatch"], "{value}");
            assert_eq!(calls(&module), 0, "the rule ran on {value}");
        }
        assert!(explain(py, &guarded, &eval(py, "'b'"), &pool, &[]).0);
        assert_eq!(calls(&module), 1);
    });
}

/// A union asks a branch running a predicate after every branch that runs none,
/// in either walk and on both input paths, so a value another branch admits runs
/// no rule: whichever way the branch reaches its predicate, and beside a pattern,
/// a length or a reference. A value no other branch admits reaches the rule.
#[test]
fn a_union_asks_its_predicate_only_where_no_other_branch_admits() {
    Python::attach(|py| {
        let module = counting(py, "branch_rule");
        let pool = vec![module.getattr("count").expect("count").unbind()];
        let rule = |base: Schema| Schema::refine(base, vec![Constraint::Predicate(PredIx::new(0))]);
        let pattern = Schema::refine(Schema::Str, vec![Constraint::Regex("a+".to_owned())]);
        let short = Schema::refine(Schema::Str, vec![Constraint::MaxLen(3)]);
        let defs = [pattern.clone()];
        let guarded = Schema::meet([Schema::Bytes.complement(), rule(Schema::ANYTHING)]);
        for silent in [pattern, short, Schema::Ref(DefIx::new(0))] {
            for asks in [
                rule(Schema::Str),
                rule(Schema::ANYTHING),
                guarded.clone(),
                Schema::refine(rule(Schema::Str), vec![Constraint::MaxLen(9)]),
            ] {
                let union = Schema::union([asks, silent.clone()]);
                let before = calls(&module);
                assert!(holds(py, &union, &eval(py, "'aaa'"), &pool, &defs));
                assert!(explain(py, &union, &eval(py, "'aaa'"), &pool, &defs).0);
                assert_eq!(calls(&module), before, "{union:?}");
                assert!(holds(py, &union, &eval(py, "'bbbb'"), &pool, &defs));
                assert_eq!(calls(&module), before + 1, "{union:?}");
            }
        }
    });
}

/// A meet collects every member's failure until one rejects the value
/// *itself*, and then stops: what a later member would say describes a value
/// already known to be the wrong kind of thing. A member that fails *inside*
/// the value leaves the others meaningful, and they are still collected.
///
/// This is what keeps a class with declared attributes -- the meet of an
/// `isinstance` atom and an attribute record -- reporting one
/// `instance_type` for a foreign object rather than that violation plus the
/// attributes the object never had to carry.
#[test]
fn a_meet_stops_at_the_member_that_rejects_the_value() {
    Python::attach(|py| {
        let module = classes(py, c"classes_meet");
        let point = module.getattr("Point").expect("Point");
        let pool: Vec<Py<PyAny>> = vec![point.clone().unbind()];
        let object = Schema::meet([
            Schema::Instance(ClassIx::new(0)),
            Schema::AttrRecord {
                fields: vec![attribute("x", Schema::Int)].into(),
            },
        ]);

        // Not a Point: the class atom rejects the value at the meet's own
        // path, so the record is not asked about attributes it does not have.
        let foreign = PyInt::new(py, 1i64).into_any();
        let (ok, violations) = explain(py, &object, &foreign, &pool, &[]);
        assert!(!ok);
        assert_eq!(violations.len(), 1, "{violations:?}");
        assert_eq!(violations[0].code, "instance_type");
        assert_eq!(violations[0].path, Vec::new());

        // A Point whose attribute is wrong fails *inside* the value: the
        // class atom held, and the record reports the attribute.
        let bad = point
            .call1((PyString::new(py, "x"), PyInt::new(py, 2i64)))
            .expect("Point(str, int)");
        let (ok, violations) = explain(py, &object, &bad, &pool, &[]);
        assert!(!ok);
        assert_eq!(violations.len(), 1, "{violations:?}");
        assert_eq!(violations[0].location(), "x");

        // Two members that each fail inside the value both report: neither
        // rejected the value itself, so neither silences the other.
        let deep = |element| Schema::list(SeqShape::homogeneous(element));
        let both = Schema::Intersection(vec![deep(Schema::Int), deep(Schema::Bool)].into());
        let list = PyList::new(py, [PyString::new(py, "a")]).expect("list");
        let list = list.into_any();
        let codes = |members: Vec<Schema>| {
            let meet = Schema::Intersection(members.into());
            let (ok, violations) = explain(py, &meet, &list, &[], &[]);
            assert!(!ok);
            violations.iter().map(|v| v.code).collect::<Vec<_>>()
        };
        let (ok, violations) = explain(py, &both, &list, &[], &[]);
        assert!(!ok);
        assert_eq!(violations.len(), 2, "{violations:?}");

        // A failure two of them share is one, whatever the third says.
        let (int, bool) = (deep(Schema::Int), deep(Schema::Bool));
        assert_eq!(codes(vec![int.clone(), int.clone()]), ["int_type"]);
        let three = vec![int.clone(), int.clone(), bool.clone()];
        assert_eq!(codes(three), ["int_type", "bool_type"]);

        // A member that rejects the value itself stops the ones after it, though
        // one before it failed inside the value.
        assert_eq!(
            codes(vec![int, Schema::Str, bool]),
            ["int_type", "string_type"]
        );

        // And it stops the rest even when no class is involved.
        let scalars = Schema::Intersection(vec![Schema::Int, Schema::Str].into());
        let number = PyFloat::new(py, 1.5).into_any();
        let (ok, violations) = explain(py, &scalars, &number, &[], &[]);
        assert!(!ok);
        assert_eq!(violations.len(), 1, "{violations:?}");
        assert_eq!(violations[0].code, "int_type");
    });
}

/// A class branch names its class, and a class with declared attributes --
/// the meet of an atom and the record or tuple shape the class declares --
/// names that same class rather than the algebra's spelling of it. A class
/// beside a member of a kind it does not declare names both, as any other meet
/// names its members: the class's name alone would read as more than the
/// branch admits, and a kind alone would name no set.
#[test]
fn a_union_names_a_class_branch_by_its_class() {
    Python::attach(|py| {
        let module = PyModule::from_code(
            py,
            c"import dataclasses, typing\n\
              @dataclasses.dataclass\n\
              class Point:\n\
              \x20   x: int\n\
              class Pair(typing.NamedTuple):\n\
              \x20   a: int\n\
              class Other:\n\
              \x20   pass\n\
              class Row(tuple):\n\
              \x20   pass\n",
            c"label_classes.py",
            c"label_classes",
        )
        .expect("the classes define");
        let pool: Vec<Py<PyAny>> = ["Point", "Other", "Pair", "Row"]
            .into_iter()
            .map(|name| module.getattr(name).expect("the class is defined").unbind())
            .collect();
        let class = |index| Schema::Instance(ClassIx::new(index));
        let record = || Schema::AttrRecord {
            fields: vec![attribute("x", Schema::Int)].into(),
        };
        let positions = || Schema::tuple(SeqShape::fixed([Schema::Int]));
        let schema = Schema::Union(
            vec![
                Schema::meet([class(0), record()]),
                class(1),
                Schema::meet([class(2), positions()]),
                Schema::meet([class(1), record()]),
                Schema::meet([class(1), Schema::list(SeqShape::homogeneous(Schema::Int))]),
                Schema::meet([class(3), positions()]),
                Schema::meet([class(2), record()]),
                Schema::meet([class(0), positions()]),
                Schema::meet([Schema::Int, Schema::Str]),
                Schema::meet([
                    Schema::union([Schema::Int, Schema::Str]),
                    Schema::Bool.complement(),
                ]),
            ]
            .into(),
        );
        let index = build_index(py, &schema, &[], &pool);
        let state = WalkState::new();
        let ctx = Ctx {
            pool: &pool,
            defs: &[],
            index: &index,
            state: &state,
            mode: WalkMode::Explain,
        };
        let mut labels = BranchLabels::new();
        push_branch_label(&schema, &Naming::new(ctx, py), &mut labels);
        assert_eq!(
            labels.render(),
            "one of: Point, Other, Pair, Other and object, list and Other, tuple and Row, \
             Pair and object, tuple and Point, int and str, (int or str) and not bool",
            "an object meet names its class; any other meet names its members"
        );
    });
}

/// A complement names what its inner schema admits, as a branch and alone: the
/// inner node's kind -- `not literal`, `not union` -- names no set. A union or a
/// meet under the `not` is put in parentheses, so the negation reads over the
/// whole of it rather than over its first operand.
#[test]
fn a_complement_names_the_set_it_excludes() {
    Python::attach(|py| {
        let pool: Vec<Py<PyAny>> = vec![PyString::new(py, "admin").into_any().unbind()];
        let admin = Schema::Literal(ConstIx::new(0)).complement();
        let schema = Schema::Union(
            vec![
                Schema::meet([Schema::Str, admin.clone()]),
                Schema::union([Schema::Int, Schema::Str]).complement(),
                Schema::meet([Schema::Int, Schema::Bool.complement()]).complement(),
            ]
            .into(),
        );
        let index = build_index(py, &schema, &[], &pool);
        let state = WalkState::new();
        let ctx = Ctx {
            pool: &pool,
            defs: &[],
            index: &index,
            state: &state,
            mode: WalkMode::Explain,
        };
        let mut labels = BranchLabels::new();
        push_branch_label(&schema, &Naming::new(ctx, py), &mut labels);
        assert_eq!(
            labels.render(),
            "one of: str and not the literal 'admin', not (int or str), \
             not (int and not bool)",
            "each complement names what it excludes, compound ones in parentheses"
        );

        let value = PyString::new(py, "admin").into_any();
        let (ok, violations) = explain(py, &admin, &value, &pool, &[]);
        assert!(!ok);
        assert_eq!(violations.len(), 1, "{violations:?}");
        assert_eq!(
            violations[0].expected, "not the literal 'admin'",
            "alone, the complement names what it excludes as its branch does"
        );
    });
}

/// A value a union admits is never summarized.
///
/// With every branch of a union walked in explain mode, a branch that refuses
/// the value by its kind would build a violation nothing keeps, summarizing the
/// value in it -- which would run the value's `__repr__` once for each branch
/// before the one that matched. The repr here counts. Each union below admits
/// the value through its last branch and must leave the count at zero, in both
/// explaining modes; a union the value does not belong to summarizes it, which
/// is what the count is able to see.
#[test]
fn a_value_a_union_admits_is_never_summarized() {
    Python::attach(|py| {
        let module = PyModule::from_code(
            py,
            c"class Seen:\n\
              \x20   reprs = 0\n\
              \x20   def __repr__(self):\n\
              \x20       Seen.reprs += 1\n\
              \x20       return 'Seen()'\n",
            c"seen.py",
            c"seen",
        )
        .expect("the module compiles");
        let seen = module.getattr("Seen").expect("the class");
        let value = seen.call0().expect("an instance");
        let one = 1i64.into_pyobject(py).unwrap().into_any().unbind();
        let pool: Vec<Py<PyAny>> = vec![seen.clone().unbind(), one];
        let reprs = || {
            seen.getattr("reprs")
                .and_then(|count| count.extract::<i64>())
                .expect("the count reads")
        };
        let ints = Schema::list(SeqShape::homogeneous(Schema::Int));
        let refused = [
            Schema::Int,
            Schema::Str,
            Schema::Literal(ConstIx::new(1)),
            ints.clone(),
            Schema::Refine {
                base: Arc::new(ints),
                constraints: vec![Constraint::MinLen(1)].into(),
            },
        ];
        for branch in refused {
            let union = Schema::Union(vec![branch, Schema::Instance(ClassIx::new(0))].into());
            for mode in [WalkMode::Explain, WalkMode::ExplainFailFast] {
                let (admitted, violations) = explain_in(py, &union, &value, &pool, &[], mode);
                assert!(admitted, "{union:?} admits the instance");
                assert!(violations.is_empty(), "{union:?} reports nothing");
            }
        }
        assert_eq!(reprs(), 0, "no branch summarized a value the union admits");
        let (admitted, _) = explain(
            py,
            &Schema::Union(vec![Schema::Int, Schema::Str].into()),
            &value,
            &pool,
            &[],
        );
        assert!(!admitted);
        assert!(reprs() > 0, "a union the value is outside summarizes it");
    });
}

/// The classes the union corpus below reads: a repr that counts, two plain
/// classes and a subclass, and a class whose metaclass answers `isinstance`
/// with code of its own that counts its calls.
///
/// Each test names its own module. `PyModule::from_code` runs its source in
/// the `sys.modules` entry of the name it is given when there is one, so a
/// second test under the same name rebinds the first's classes and resets its
/// counts -- on a free-threaded interpreter, between the first reading a class
/// and reading its count.
fn union_classes<'py>(py: Python<'py>, name: &std::ffi::CStr) -> Bound<'py, PyModule> {
    PyModule::from_code(
        py,
        c"class Seen:\n\
          \x20   reprs = 0\n\
          \x20   def __repr__(self):\n\
          \x20       Seen.reprs += 1\n\
          \x20       return 'Seen()'\n\
          class Other:\n\
          \x20   pass\n\
          class Base:\n\
          \x20   def __init__(self):\n\
          \x20       self.x = 1\n\
          class Sub(Base):\n\
          \x20   pass\n\
          class Meta(type):\n\
          \x20   calls = 0\n\
          \x20   def __instancecheck__(cls, value):\n\
          \x20       Meta.calls += 1\n\
          \x20       return True\n\
          class Hooked(metaclass=Meta):\n\
          \x20   pass\n\
          def interrupts(value):\n\
          \x20   raise KeyboardInterrupt\n",
        c"union_classes.py",
        name,
    )
    .expect("the module compiles")
}

/// A class attribute of the union corpus's module, read as a count.
fn count_of(module: &Bound<'_, PyModule>, class: &str, name: &str) -> i64 {
    module
        .getattr(class)
        .and_then(|class| class.getattr(name))
        .and_then(|count| count.extract::<i64>())
        .expect("the count reads")
}

/// A record branch or a class branch builds no report for a value its union
/// admits.
///
/// A record branch is decided by its deciding pass beside the others, and
/// explained only once no branch admits the value; a class branch is its
/// instance test, and a class met with its attributes is refused by its class
/// without being explained. Each union below admits the value through a later
/// branch, a subclass instance through the class it derives from among them,
/// and none may summarize it.
#[test]
fn a_record_or_class_branch_builds_no_report_for_a_value_the_union_admits() {
    Python::attach(|py| {
        let module = union_classes(py, c"union_unreported");
        let class = |name: &str| module.getattr(name).expect("the class");
        let pool: Vec<Py<PyAny>> = ["Seen", "Other", "Base"]
            .map(|name| class(name).unbind())
            .into();
        let instance = |slot| Schema::Instance(ClassIx::new(slot));
        let object = |slot| {
            Schema::meet([
                instance(slot),
                Schema::AttrRecord {
                    fields: vec![attribute("x", Schema::Int)].into(),
                },
            ])
        };
        let record = |schema| Schema::record(vec![field("a", schema, true)], Openness::Closed);
        let union = |branches: Vec<Schema>| Schema::Union(branches.into());
        let seen = class("Seen").call0().expect("an instance");
        let holding = PyDict::new(py);
        holding.set_item("a", &seen).expect("a field");
        let sub = class("Sub").call0().expect("a subclass instance");
        let cases = [
            (
                union(vec![record(Schema::Int), record(instance(0))]),
                holding.as_any(),
            ),
            (union(vec![instance(1), instance(0)]), &seen),
            (union(vec![object(1), instance(0)]), &seen),
            (union(vec![Schema::Int, instance(2)]), &sub),
            (union(vec![Schema::Int, object(2)]), &sub),
        ];
        for (schema, value) in &cases {
            for mode in [WalkMode::Explain, WalkMode::ExplainFailFast] {
                let (admitted, violations) = explain_in(py, schema, value, &pool, &[], mode);
                assert!(admitted, "{schema:?} admits {value}");
                assert!(violations.is_empty(), "{schema:?} reports nothing");
            }
        }
        assert_eq!(count_of(&module, "Seen", "reprs"), 0);
        let refused = union(vec![record(Schema::Int), record(Schema::Str)]);
        let (admitted, _) = explain(py, &refused, holding.as_any(), &pool, &[]);
        assert!(!admitted);
        assert!(
            count_of(&module, "Seen", "reprs") > 0,
            "a union the value is outside summarizes it"
        );
    });
}

/// A union no branch admits reports what its chosen branch reports walked on
/// its own, in either explaining mode.
///
/// Of the record branches the one whose deciding walk got furthest is
/// explained, and of the branches explained the one whose first failure lies
/// deepest is chosen, the earliest on a tie: the cases below put a record
/// beside a record that admits more of the value, in both orders, beside a
/// record nested deeper, and beside a refined record that ties it, in both
/// orders.
#[test]
fn a_refused_union_reports_what_its_chosen_branch_reports_alone() {
    Python::attach(|py| {
        let record = |fields| Schema::record(fields, Openness::Closed);
        let flat = record(vec![field("a", Schema::Int, true)]);
        let wide = record(vec![
            field("a", Schema::Int, true),
            field("b", Schema::Int, true),
        ]);
        let text = record(vec![field("a", Schema::Str, true)]);
        let deep = record(vec![field(
            "a",
            record(vec![field("c", Schema::Int, true)]),
            true,
        )]);
        let refined = Schema::Refine {
            base: Arc::new(text.clone()),
            constraints: vec![Constraint::MinLen(1)].into(),
        };
        let dict = |code: &str| {
            py.eval(&std::ffi::CString::new(code).expect("no nul"), None, None)
                .expect("the value evaluates")
        };
        let cases = [
            (wide.clone(), text.clone(), dict("{'a': 1, 'b': 'x'}"), 0),
            (text, wide, dict("{'a': 1, 'b': 'x'}"), 1),
            (flat.clone(), deep, dict("{'a': {'c': 'x'}}"), 1),
            (flat.clone(), refined.clone(), dict("{'a': 1.5}"), 0),
            (refined, flat, dict("{'a': 1.5}"), 0),
        ];
        for (first, second, value, chosen) in cases {
            let union = Schema::Union(vec![first.clone(), second.clone()].into());
            let alone = [first, second][chosen].clone();
            for mode in [WalkMode::Explain, WalkMode::ExplainFailFast] {
                let (admitted, report) = explain_in(py, &union, &value, &[], &[], mode);
                let (_, expected) = explain_in(py, &alone, &value, &[], &[], mode);
                assert!(!admitted, "{union:?} refuses {value}");
                assert!(!expected.is_empty(), "{alone:?} reports {value}");
                assert_eq!(
                    format!("{report:?}"),
                    format!("{expected:?}"),
                    "{union:?} against {value} in {mode:?}"
                );
            }
        }
    });
}

/// A class whose metaclass answers `isinstance` with code of its own is asked
/// once for a value a union admits through it, alone or met with the
/// attributes it declares.
///
/// The meet's walk asks the class itself, so a branch led by such a class is
/// explained rather than decided first: deciding it would run the metaclass's
/// code twice for one member.
#[test]
fn a_class_with_its_own_instance_test_is_asked_once_through_a_union() {
    Python::attach(|py| {
        let module = union_classes(py, c"union_asked_once");
        let hooked = module.getattr("Hooked").expect("the class");
        let pool = vec![hooked.unbind()];
        let value = module
            .getattr("Base")
            .and_then(|class| class.call0())
            .expect("an instance");
        let alone = Schema::Instance(ClassIx::new(0));
        let met = Schema::meet([
            alone.clone(),
            Schema::AttrRecord {
                fields: vec![attribute("x", Schema::Int)].into(),
            },
        ]);
        for branch in [alone, met] {
            let union = Schema::Union(vec![Schema::Int, branch].into());
            for mode in [WalkMode::Explain, WalkMode::ExplainFailFast] {
                let before = count_of(&module, "Meta", "calls");
                let (admitted, _) = explain_in(py, &union, &value, &pool, &[], mode);
                assert!(admitted, "{union:?} admits {value}");
                assert_eq!(
                    count_of(&module, "Meta", "calls") - before,
                    1,
                    "{union:?} asks its class once"
                );
            }
        }
    });
}

/// A fatal signal one branch of a union raises while the union decides its
/// branches stops the union before it explains any, as it stops every later
/// walk: the record's explaining pass, which would summarize a key it does not
/// declare, never runs, and the union reports nothing.
#[test]
fn a_signal_a_later_branch_raises_stops_an_earlier_record_report() {
    use pyo3::exceptions::PyKeyboardInterrupt;
    Python::attach(|py| {
        let module = union_classes(py, c"union_signaled");
        let pool = vec![
            module
                .getattr("interrupts")
                .expect("the predicate")
                .unbind(),
        ];
        let interrupted = Schema::Refine {
            base: Arc::new(Schema::Int),
            constraints: vec![Constraint::Predicate(PredIx::new(0))].into(),
        };
        let refined = Schema::Refine {
            base: Arc::new(Schema::record(
                vec![field("a", Schema::Str, true)],
                Openness::Open,
            )),
            constraints: vec![Constraint::MinLen(1)].into(),
        };
        let union = Schema::Union(
            vec![
                Schema::record(vec![field("a", Schema::Int, true)], Openness::Closed),
                refined,
                Schema::record(vec![field("b", interrupted, true)], Openness::Closed),
            ]
            .into(),
        );
        let value = PyDict::new(py);
        value.set_item("a", 1.5f64).expect("a field");
        value.set_item("b", 1i64).expect("a field");
        let seen = module
            .getattr("Seen")
            .and_then(|class| class.call0())
            .expect("an instance");
        value.set_item("z", seen).expect("an undeclared key");
        let (fatal, report) = recorded(py, &union, value.as_any(), &pool);
        assert!(fatal.is_some_and(|err| err.is_instance_of::<PyKeyboardInterrupt>(py)));
        assert!(report.is_empty(), "{report:?}");
        assert_eq!(count_of(&module, "Seen", "reprs"), 0);
    });
}

/// The fast walk `is_valid` runs, with the fatal signal it recorded.
fn walked_fast(
    py: Python<'_>,
    schema: &Schema,
    value: &Bound<'_, PyAny>,
    pool: &[Py<PyAny>],
) -> (bool, Option<PyErr>) {
    let index = build_index(py, schema, &[], pool);
    let state = WalkState::new();
    let ctx = Ctx {
        pool,
        defs: &[],
        index: &index,
        state: &state,
        mode: WalkMode::Fast,
    };
    let admitted = member(
        schema,
        &Value::Py(value),
        &mut Frame::new(&mut Vec::new(), &mut Vec::new(), ctx),
    );
    (admitted, state.take_fatal())
}

/// The tags `"a"`, `"b"` and `"c"` and the text `"z"`, as a pool.
fn tags(py: Python<'_>) -> Vec<Py<PyAny>> {
    ["a", "b", "c", "z"]
        .iter()
        .map(|text| PyString::new(py, text).into_any().unbind())
        .collect()
}

/// A record whose required `t` is the pool's constant `at`, beside `x`.
fn tagged(at: usize, payload: Schema) -> Schema {
    Schema::record(
        vec![
            field("t", Schema::Literal(ConstIx::new(at)), true),
            field("x", payload, true),
        ],
        Openness::Closed,
    )
}

/// Three records tagged `"a"`, `"b"` and `"c"` at `t`.
fn three_tagged() -> Schema {
    Schema::Union(
        vec![
            tagged(0, Schema::Int),
            tagged(1, Schema::Int),
            tagged(2, Schema::Str),
        ]
        .into(),
    )
}

/// A union of records one key tags is read at that key, in the fast walk
/// `is_valid` runs: the record the tag names decides the value, and a union
/// whose key one record leaves optional has no tag, so every record is read.
#[test]
fn a_tagged_union_walks_the_record_its_tag_names() {
    Python::attach(|py| {
        let pool = tags(py);
        let union = three_tagged();
        let dict = |t: &str, x: Bound<'_, PyAny>| {
            let value = PyDict::new(py);
            value.set_item("t", t).expect("a field");
            value.set_item("x", x).expect("a field");
            value.into_any()
        };
        let int = PyInt::new(py, 1i64).into_any();
        let text = PyString::new(py, "s").into_any();
        for (value, admitted) in [
            (dict("a", int.clone()), true),
            (dict("a", text.clone()), false),
            (dict("c", text.clone()), true),
            (dict("d", int.clone()), false),
        ] {
            let (read, fatal) = walked_fast(py, &union, &value, &pool);
            assert_eq!(read, admitted, "{value}");
            assert!(fatal.is_none(), "{value}: {fatal:?}");
            assert_eq!(decide(py, &union, &value, &pool, &[]), admitted, "{value}");
        }
        // `t` optional in one record: no tag, and `{"u": "z"}` is that record's.
        let untagged = Schema::Union(
            vec![
                tagged(0, Schema::Int),
                tagged(1, Schema::Int),
                Schema::record(
                    vec![
                        field("t", Schema::Literal(ConstIx::new(2)), false),
                        field("u", Schema::Literal(ConstIx::new(3)), true),
                    ],
                    Openness::Closed,
                ),
            ]
            .into(),
        );
        let only_u = PyDict::new(py);
        only_u.set_item("u", "z").expect("a field");
        let (read, fatal) = walked_fast(py, &untagged, only_u.as_any(), &pool);
        assert!(read && fatal.is_none(), "{fatal:?}");
    });
}

/// The tagged reading looks the tag up once, and a key comparing to it by a
/// method of its own runs that method once, where a scan of the records would
/// run it for each. A fatal signal raised there is recorded and refuses, since a
/// signal is delivered once and the scan, looking the key up again, would not
/// see it raised; an ordinary error is the scan's to read, and records nothing.
/// Each key below raises at most once and then compares unequal. One lookup is
/// counted as the interpreter's own `dict.get` counts it: `CPython` 3.12 asks
/// a key colliding with a `str` twice per lookup, and 3.13 on once.
#[test]
fn the_tag_is_looked_up_once_and_a_signal_there_is_recorded() {
    use pyo3::exceptions::{PyKeyboardInterrupt, PyValueError};
    Python::attach(|py| {
        let pool = tags(py);
        let union = three_tagged();
        let module = PyModule::from_code(
            py,
            c"class Raising:\n\
              \x20   calls = 0\n\
              \x20   def __init__(self, error):\n\
              \x20       self.error = error\n\
              \x20   def __hash__(self):\n\
              \x20       return hash('t')\n\
              \x20   def __eq__(self, other):\n\
              \x20       Raising.calls += 1\n\
              \x20       error, self.error = self.error, None\n\
              \x20       if error is not None:\n\
              \x20           raise error\n\
              \x20       return False\n\
              def one_lookup():\n\
              \x20   before = Raising.calls\n\
              \x20   {Raising(None): 1}.get('t')\n\
              \x20   return Raising.calls - before\n",
            c"tagged_keys.py",
            c"tagged_keys",
        )
        .expect("the module compiles");
        let raising = |error: Bound<'_, PyAny>| {
            let value = PyDict::new(py);
            let key = module
                .getattr("Raising")
                .and_then(|class| class.call1((error,)))
                .expect("a key");
            value.set_item(key, 1i64).expect("a key hashing as 't'");
            value.into_any()
        };
        let one_lookup = module
            .getattr("one_lookup")
            .and_then(|lookup| lookup.call0())
            .and_then(|count| count.extract::<i64>())
            .expect("a dict lookup counts");
        let before = count_of(&module, "Raising", "calls");
        let quiet = raising(py.None().into_bound(py));
        let (admitted, fatal) = walked_fast(py, &union, &quiet, &pool);
        assert!(!admitted && fatal.is_none(), "{fatal:?}");
        assert_eq!(
            count_of(&module, "Raising", "calls") - before,
            one_lookup,
            "one lookup"
        );
        let ordinary = raising(py.get_type::<PyValueError>().into_any());
        let (admitted, fatal) = walked_fast(py, &union, &ordinary, &pool);
        assert!(!admitted);
        assert!(
            fatal.is_none(),
            "an ordinary error is the scan's: {fatal:?}"
        );
        let interrupt = raising(py.get_type::<PyKeyboardInterrupt>().into_any());
        let (admitted, fatal) = walked_fast(py, &union, &interrupt, &pool);
        assert!(!admitted);
        assert!(
            fatal.is_some_and(|err| err.is_instance_of::<PyKeyboardInterrupt>(py)),
            "the tag's lookup raised it"
        );
    });
}

/// `(schema, value, expected)` over an empty pool and no definitions.
fn case(py: Python<'_>, schema: &Schema, value: &Bound<'_, PyAny>, expected: bool) {
    assert_eq!(
        decide(py, schema, value, &[], &[]),
        expected,
        "schema {schema:?} against {value}"
    );
}

fn list_of(py: Python<'_>, items: Vec<i64>) -> Bound<'_, PyAny> {
    PyList::new(py, items)
        .expect("a list of i64 builds")
        .into_any()
}

#[test]
fn the_scalar_atoms_admit_their_own_kind_and_no_other() {
    Python::attach(|py| {
        let none = py.None().into_bound(py);
        let boolean = PyBool::new(py, true).to_owned().into_any();
        let integer = PyInt::new(py, 7i64).into_any();
        let float = PyFloat::new(py, 1.5).into_any();
        let text = PyString::new(py, "x").into_any();
        let raw = PyBytes::new(py, b"x").into_any();
        let values = [&none, &boolean, &integer, &float, &text, &raw];

        // Each atom admits exactly its own column, with one exception the
        // typing spec forces: `bool` is a subclass of `int`, so a boolean is
        // an integer and `Int` admits it.
        let rows: [(Schema, [bool; 6]); 6] = [
            (Schema::NoneType, [true, false, false, false, false, false]),
            (Schema::Bool, [false, true, false, false, false, false]),
            (Schema::Int, [false, true, true, false, false, false]),
            (Schema::Float, [false, false, false, true, false, false]),
            (Schema::Str, [false, false, false, false, true, false]),
            (Schema::Bytes, [false, false, false, false, false, true]),
        ];
        for (schema, expected) in &rows {
            for (value, want) in values.iter().zip(expected) {
                case(py, schema, value, *want);
            }
        }

        // The lattice bounds, over the same column set. The top is checked
        // in both spellings: one node admits every value whichever way the
        // user wrote it.
        for value in values {
            case(py, &Schema::ANYTHING, value, true);
            case(py, &Schema::ANY, value, true);
            case(py, &Schema::Nothing, value, false);
            // A self-reference never survives compilation, and is never a
            // member if one is reached anyway.
            case(py, &Schema::SelfRef(0), value, false);
        }
    });
}

#[test]
fn a_literal_admits_its_own_value_at_its_own_type() {
    Python::attach(|py| {
        let one = PyInt::new(py, 1i64).into_any();
        let pool = vec![one.clone().unbind()];
        let schema = Schema::Literal(ConstIx::new(0));

        assert!(decide(
            py,
            &schema,
            &PyInt::new(py, 1i64).into_any(),
            &pool,
            &[]
        ));
        assert!(!decide(
            py,
            &schema,
            &PyInt::new(py, 2i64).into_any(),
            &pool,
            &[]
        ));
        // Python's `==` conflates across types (`1 == True == 1.0`), so the
        // same-type test is what makes this a singleton rather than a class.
        let truth = PyBool::new(py, true).to_owned().into_any();
        assert!(!decide(py, &schema, &truth, &pool, &[]));
        let float_one = PyFloat::new(py, 1.0).into_any();
        assert!(!decide(py, &schema, &float_one, &pool, &[]));
    });
}

#[test]
fn a_sequence_matches_its_regex_and_its_container_kind() {
    Python::attach(|py| {
        let homogeneous = Schema::list(SeqShape::homogeneous(Schema::Int));
        case(py, &homogeneous, &list_of(py, vec![]), true);
        case(py, &homogeneous, &list_of(py, vec![1, 2, 3]), true);
        let mixed = PyList::new(py, [1i64])
            .expect("a one-element list builds")
            .into_any();
        mixed
            .cast::<PyList>()
            .expect("a list")
            .append(PyString::new(py, "x"))
            .expect("append");
        case(py, &homogeneous, &mixed, false);

        // The container kind is part of the denotation: a tuple is not a list.
        let tuple = PyTuple::new(py, [1i64, 2])
            .expect("a tuple builds")
            .into_any();
        case(py, &homogeneous, &tuple, false);
        case(
            py,
            &Schema::tuple(SeqShape::homogeneous(Schema::Int)),
            &tuple,
            true,
        );

        // Fixed arity: exactly the prefix length, no more and no fewer.
        let fixed = Schema::list(SeqShape::fixed([Schema::Int, Schema::Str]));
        let ok = PyList::new(py, [1i64]).expect("builds").into_any();
        ok.cast::<PyList>()
            .expect("a list")
            .append(PyString::new(py, "x"))
            .expect("append");
        case(py, &fixed, &ok, true);
        case(py, &fixed, &list_of(py, vec![1]), false);
        case(py, &fixed, &list_of(py, vec![1, 2, 3]), false);

        // Prefix plus tail: at least the prefix length, and the tail repeats.
        let prefixed = Schema::list(SeqShape::prefix_tail([Schema::Int], Schema::Int));
        case(py, &prefixed, &list_of(py, vec![]), false);
        case(py, &prefixed, &list_of(py, vec![1]), true);
        case(py, &prefixed, &list_of(py, vec![1, 2, 3]), true);
    });
}

/// A sequence with a prefix is not one schema at every position, so the loop
/// must not take it.
///
/// `tuple[str, int, ...]` says the first element is a string and the rest are
/// integers. A loop that read the tail as the whole shape would test the first
/// element against `int` and reject the value the schema admits.
#[test]
fn a_prefix_is_not_tested_against_the_repeated_tail() {
    Python::attach(|py| {
        let prefixed = Schema::tuple(SeqShape::prefix_tail([Schema::Str], Schema::Int));
        let good = PyTuple::new(py, [PyString::new(py, "a").into_any()])
            .expect("a tuple builds")
            .into_any();
        let good = good
            .cast::<PyTuple>()
            .expect("a tuple")
            .as_sequence()
            .concat(
                PyTuple::new(py, [1i64, 2])
                    .expect("a tuple builds")
                    .as_sequence(),
            )
            .expect("two tuples concatenate")
            .to_tuple()
            .expect("a sequence of tuples is a tuple")
            .into_any();
        case(py, &prefixed, &good, true);
        // The tail's schema at the prefix's position is not the shape: an int
        // first is a non-member, and a loop over the tail alone would admit it.
        let wrong = PyTuple::new(py, [1i64, 2])
            .expect("a tuple builds")
            .into_any();
        case(py, &prefixed, &wrong, false);
    });
}

/// A sequence of one scalar kind is walked by a loop of its own, and that loop
/// answers what the general walk answers.
///
/// The loop reads the element schema once and tests each element against the
/// kind, without the depth guard, the signal check and the dispatch the general
/// walk pays per element. What it must not lose is the answer: one element that
/// is not of the kind makes the value a non-member, and the loop has to stop
/// there rather than fold the elements together.
#[test]
fn a_sequence_of_one_scalar_kind_rejects_an_element_that_is_not_one() {
    Python::attach(|py| {
        let bad = |first: bool| {
            let items = PyList::new(py, [1i64]).expect("a one-element list builds");
            if first {
                items.insert(0, PyString::new(py, "x")).expect("insert");
            } else {
                items.append(PyString::new(py, "x")).expect("append");
            }
            items.into_any()
        };
        let list_of_int = Schema::list(SeqShape::homogeneous(Schema::Int));
        case(py, &list_of_int, &list_of(py, vec![1, 2, 3]), true);
        // Wherever the element that is not an int sits: first, so the loop must
        // stop; last, so it must not have folded the earlier answers away.
        case(py, &list_of_int, &bad(true), false);
        case(py, &list_of_int, &bad(false), false);

        // The same for the immutable container, which the loop walks without a
        // scan because a tuple cannot resize under it.
        let tuple_of_int = Schema::tuple(SeqShape::homogeneous(Schema::Int));
        let mixed = PyTuple::new(py, [1i64, 2])
            .expect("a tuple builds")
            .into_any();
        case(py, &tuple_of_int, &mixed, true);
        let spoiled = PyTuple::new(py, [PyString::new(py, "x")])
            .expect("a tuple builds")
            .into_any();
        case(py, &tuple_of_int, &spoiled, false);

        // And for a set, whose elements the same loop tests.
        let set_of_int = Schema::set(Schema::Int);
        let set = PySet::new(py, [1i64, 2]).expect("a set builds").into_any();
        case(py, &set_of_int, &set, true);
        let spoiled = PySet::new(py, [PyString::new(py, "x")])
            .expect("a set builds")
            .into_any();
        case(py, &set_of_int, &spoiled, false);
    });
}

#[test]
fn a_set_and_a_frozenset_are_distinct_containers() {
    Python::attach(|py| {
        let set_of_int = Schema::set(Schema::Int);
        let frozen_of_int = Schema::frozen_set(Schema::Int);
        let set = PySet::new(py, [1i64, 2]).expect("a set builds").into_any();
        let frozen = PyFrozenSet::new(py, [1i64, 2])
            .expect("a frozenset builds")
            .into_any();

        case(py, &set_of_int, &set, true);
        case(py, &set_of_int, &frozen, false);
        case(py, &frozen_of_int, &frozen, true);
        case(py, &frozen_of_int, &set, false);

        let mixed = PySet::new(py, [1i64]).expect("a set builds").into_any();
        mixed
            .cast::<PySet>()
            .expect("a set")
            .add(PyString::new(py, "x"))
            .expect("add");
        case(py, &set_of_int, &mixed, false);
    });
}

/// A list wide enough to be read through a snapshot of it answers what a
/// narrow one answers.
///
/// The walk copies a list of one scalar kind into a tuple and reads the tuple's
/// elements borrowed, on the interpreters where owning them is dear, and only
/// between two widths: a list too narrow cannot pay for the copy's allocation.
/// Every list in the rest of this file is under that floor, so without this
/// test the copy is a path nothing here walks -- and the verdict it produces,
/// and the mutation it reports when the list moves underneath it, go unread.
#[test]
fn a_list_wide_enough_for_a_snapshot_answers_as_a_narrow_one_does() {
    Python::attach(|py| {
        let ints = Schema::list(SeqShape::homogeneous(Schema::Int));
        let wide: Vec<i64> = (0..64).collect();

        let good = PyList::new(py, &wide).expect("a list builds").into_any();
        case(py, &ints, &good, true);

        // One element of another kind, at the end, so the answer depends on the
        // whole copy being read rather than on where the walk gives up.
        let mixed = PyList::new(py, &wide).expect("a list builds");
        mixed
            .set_item(63, PyString::new(py, "x"))
            .expect("a list takes an item");
        case(py, &ints, &mixed.into_any(), false);

        // And a kind that is not the element's, at the front.
        let front = PyList::new(py, &wide).expect("a list builds");
        front
            .set_item(0, PyString::new(py, "x"))
            .expect("a list takes an item");
        case(py, &ints, &front.into_any(), false);
    });
}

/// A closed record holding exactly the keys it declares has no undeclared key
/// to find, and the report reaches that by counting what the field walk found
/// against the entries the value held. Checking a field runs Python, and Python
/// can add a key, so the count is a claim about the value as it was: the length
/// is read again before it is believed.
///
/// The arrangement below is the one where a stale count would say there is
/// nothing to look for -- the first field fails and the second grows the value,
/// which leaves as many declared fields found as there were entries to begin
/// with. The key the growth added is still reported.
#[test]
fn a_key_added_while_a_record_is_explained_is_still_reported() {
    Python::attach(|py| {
        let module = PyModule::from_code(
            py,
            std::ffi::CString::new(
                "payload = {'a': 1, 'b': 2}\n\
                 def grow(x):\n\
                 \x20   payload['x%d' % len(payload)] = 0\n\
                 \x20   return True\n",
            )
            .expect("no interior nul")
            .as_c_str(),
            std::ffi::CString::new("grow.py")
                .expect("no interior nul")
                .as_c_str(),
            std::ffi::CString::new("grow")
                .expect("no interior nul")
                .as_c_str(),
        )
        .expect("the module compiles");
        let payload = module.getattr("payload").expect("payload");
        let pool = vec![module.getattr("grow").expect("grow").unbind()];

        let field = |name: &str, schema| Field {
            name: name.into(),
            schema,
            required: true,
        };
        let schema = Schema::keyed_map(
            vec![
                field("a", Schema::Str),
                field(
                    "b",
                    Schema::Refine {
                        base: Arc::new(Schema::Int),
                        constraints: vec![Constraint::Predicate(PredIx::new(0))].into(),
                    },
                ),
            ],
            Vec::new(),
        );

        let (ok, violations) = explain(py, &schema, &payload, &pool, &[]);
        assert!(!ok);
        let codes: Vec<&str> = violations.iter().map(|v| v.code).collect();
        assert!(codes.contains(&"string_type"), "{codes:?}");
        assert!(codes.contains(&"extra_forbidden"), "{codes:?}");
    });
}

/// A tuple's elements are borrowed rather than owned, and the walk runs Python
/// between the borrow and the answer -- an `isinstance` reaches a metaclass that
/// can run anything at all. What keeps the borrow good is the tuple: it is
/// frozen, so an element cannot be replaced, and the caller's own handle holds
/// it for the whole walk, so nothing it contains can be freed. The check here
/// drops every other reference to the tuple and collects, which is the strongest
/// form of that pressure the interpreter offers.
#[test]
fn a_tuple_element_survives_the_python_its_own_check_runs() {
    Python::attach(|py| {
        let module = PyModule::from_code(
            py,
            std::ffi::CString::new(
                "import gc\n\
                 held = None\n\
                 class Meta(type):\n\
                 \x20   def __instancecheck__(cls, obj):\n\
                 \x20       global held\n\
                 \x20       held = None\n\
                 \x20       gc.collect()\n\
                 \x20       return type(obj).__name__ == 'Thing'\n\
                 class Thing(metaclass=Meta):\n\
                 \x20   pass\n\
                 class Other:\n\
                 \x20   pass\n",
            )
            .expect("no interior nul")
            .as_c_str(),
            std::ffi::CString::new("borrowed.py")
                .expect("no interior nul")
                .as_c_str(),
            std::ffi::CString::new("borrowed")
                .expect("no interior nul")
                .as_c_str(),
        )
        .expect("the module compiles");
        let thing_class = module.getattr("Thing").expect("Thing");
        let other_class = module.getattr("Other").expect("Other");
        let pool = vec![thing_class.clone().unbind()];
        let schema = Schema::tuple(SeqShape::homogeneous(Schema::Instance(ClassIx::new(0))));

        let thing = || thing_class.call0().expect("Thing()");
        let good = PyTuple::new(py, [thing(), thing(), thing()])
            .expect("a tuple builds")
            .into_any();
        module
            .setattr("held", &good)
            .expect("the module holds the tuple");
        assert!(decide(py, &schema, &good, &pool, &[]));

        // And the same pressure on the rejecting answer, where the walk stops
        // part-way through the elements it borrowed.
        let mixed = PyTuple::new(
            py,
            [thing(), other_class.call0().expect("Other()"), thing()],
        )
        .expect("a tuple builds")
        .into_any();
        module
            .setattr("held", &mixed)
            .expect("the module holds the tuple");
        assert!(!decide(py, &schema, &mixed, &pool, &[]));
    });
}

/// A sequence whose elements are not one scalar kind is walked element by
/// element, and that walk answers the same way.
///
/// The scalar loop covers the shapes it can, and everything else -- an element
/// schema that is itself a container, a JSON array of them, a tuple of them --
/// takes the general walk. The rules are the same rules: one element outside
/// the schema makes the value a non-member, and a walk that stops at the first
/// failure must not stop before it.
#[test]
fn a_sequence_of_a_container_element_is_walked_element_by_element() {
    Python::attach(|py| {
        let rows = |element| Schema::list(SeqShape::homogeneous(element));
        let list_of_lists = rows(Schema::list(SeqShape::homogeneous(Schema::Int)));

        // Over a parsed JSON array, where the element is not a scalar.
        let array = |items: Vec<JsonValue<'static>>| JsonValue::Array(std::sync::Arc::new(items));
        let good = array(vec![
            array(vec![JsonValue::Int(1)]),
            array(vec![JsonValue::Int(2)]),
        ]);
        assert!(holds_json(py, &list_of_lists, &good));
        let bad = array(vec![
            array(vec![JsonValue::Int(1)]),
            array(vec![JsonValue::Str("x".into())]),
        ]);
        assert!(!holds_json(py, &list_of_lists, &bad));

        // And over a tuple of them, which is the third of the three loops.
        let tuple_of_lists = Schema::tuple(SeqShape::homogeneous(Schema::list(
            SeqShape::homogeneous(Schema::Int),
        )));
        let int = |n: i64| n.into_pyobject(py).expect("an int").into_any();
        let one = PyList::new(py, [int(1)]).expect("a list builds").into_any();
        let two = PyList::new(py, [int(2)]).expect("a list builds").into_any();
        let text = PyList::new(py, [PyString::new(py, "x").into_any()])
            .expect("a list builds")
            .into_any();
        let good = PyTuple::new(py, [one.clone(), two])
            .expect("a tuple builds")
            .into_any();
        case(py, &tuple_of_lists, &good, true);
        let bad = PyTuple::new(py, [one, text])
            .expect("a tuple builds")
            .into_any();
        case(py, &tuple_of_lists, &bad, false);
    });
}

/// A length bound on a container is read before the elements it bounds.
///
/// A container too long for its bound is refused by the bound alone, as a fixed
/// shape refuses one by its arity: the wrong element inside it is never read.
/// One row per kind the walk counts, through both inputs, and a value of another
/// kind is refused by the base first, since a bound is asked only of a value
/// the base would read.
#[test]
fn a_length_bound_is_read_before_the_elements_it_bounds() {
    Python::attach(|py| {
        let capped = |base: Schema| Schema::Refine {
            base: Arc::new(base),
            constraints: vec![Constraint::MaxLen(2)].into(),
        };
        let ints = || Schema::list(SeqShape::homogeneous(Schema::Int));
        let mapping = || {
            Schema::mapping(MapClause {
                key: Schema::Str,
                value: Schema::Int,
            })
        };
        let codes = |violations: &[Violation]| -> Vec<(&str, usize)> {
            violations.iter().map(|v| (v.code, v.path.len())).collect()
        };
        let items = [
            PyInt::new(py, 1i64).into_any(),
            PyString::new(py, "x").into_any(),
            PyInt::new(py, 3i64).into_any(),
        ];
        let dict = PyDict::new(py);
        for (key, item) in ["a", "b", "c"].into_iter().zip(&items) {
            dict.set_item(key, item).expect("a dict takes an item");
        }
        let rows = [
            (ints(), PyList::new(py, &items).expect("a list").into_any()),
            (
                Schema::tuple(SeqShape::homogeneous(Schema::Int)),
                PyTuple::new(py, &items).expect("a tuple").into_any(),
            ),
            (
                Schema::set(Schema::Int),
                PySet::new(py, &items).expect("a set").into_any(),
            ),
            (
                Schema::frozen_set(Schema::Int),
                PyFrozenSet::new(py, &items)
                    .expect("a frozenset")
                    .into_any(),
            ),
            (mapping(), dict.into_any()),
        ];
        for (base, value) in rows {
            let schema = capped(base);
            let (ok, violations) = explain(py, &schema, &value, &[], &[]);
            assert!(!ok, "{value} is too long");
            assert_eq!(codes(&violations), [("too_long", 0)], "{value}");
            assert!(!holds(py, &schema, &value, &[], &[]));
        }
        let text = || JsonValue::Str("x".into());
        let array = JsonValue::Array(Arc::new(vec![JsonValue::Int(1), text(), JsonValue::Int(3)]));
        let object = json_object(vec![
            ("a", JsonValue::Int(1)),
            ("b", text()),
            ("c", JsonValue::Int(3)),
        ]);
        for (base, json) in [(ints(), &array), (mapping(), &object)] {
            let (ok, violations) = explain_json(py, &capped(base), json);
            assert!(!ok);
            assert_eq!(codes(&violations), [("too_long", 0)]);
        }
        // Another kind is the base's to refuse, and a container inside the
        // bound has its elements read.
        let long_text = PyString::new(py, "abcdef").into_any();
        let (_, violations) = explain(py, &capped(ints()), &long_text, &[], &[]);
        assert_eq!(codes(&violations), [("list_type", 0)]);
        let short = PyList::new(py, &items[..2]).expect("a list").into_any();
        let (_, violations) = explain(py, &capped(ints()), &short, &[], &[]);
        assert_eq!(codes(&violations), [("int_type", 1)]);
        let fits = PyList::new(py, [1i64, 2]).expect("a list").into_any();
        assert!(decide(py, &capped(ints()), &fits, &[], &[]));
        // A lower bound is read at the same step: a list too short for it is
        // refused by the bound, whatever it holds.
        let at_least = Schema::Refine {
            base: Arc::new(ints()),
            constraints: vec![Constraint::MinLen(4)].into(),
        };
        let (_, violations) = explain(py, &at_least, &short, &[], &[]);
        assert_eq!(codes(&violations), [("too_short", 0)]);
        let enough = PyList::new(py, [1i64, 2, 3, 4]).expect("a list").into_any();
        assert!(decide(py, &at_least, &enough, &[], &[]));
    });
}

/// A JSON array of one scalar kind takes the same loop as a Python list.
#[test]
fn a_json_array_of_one_scalar_kind_rejects_an_element_that_is_not_one() {
    Python::attach(|py| {
        let list_of_int = Schema::list(SeqShape::homogeneous(Schema::Int));
        let good = JsonValue::Array(std::sync::Arc::new(vec![
            JsonValue::Int(1),
            JsonValue::Int(2),
        ]));
        assert!(holds_json(py, &list_of_int, &good));
        let bad = JsonValue::Array(std::sync::Arc::new(vec![
            JsonValue::Int(1),
            JsonValue::Str("x".into()),
        ]));
        assert!(!holds_json(py, &list_of_int, &bad));
    });
}

#[test]
fn a_keyed_map_separates_fields_from_the_catch_all() {
    Python::attach(|py| {
        let field = |name: &str, schema, required| Field {
            name: name.into(),
            schema,
            required,
        };
        let closed = Schema::record(
            vec![
                field("x", Schema::Int, true),
                field("y", Schema::Str, false),
            ],
            Openness::Closed,
        );
        let open = Schema::record(vec![field("x", Schema::Int, true)], Openness::Open);
        let mapping = Schema::mapping(MapClause {
            key: Schema::Str,
            value: Schema::Int,
        });

        let build = |pairs: &[(&str, Bound<'_, PyAny>)]| {
            let dict = PyDict::new(py);
            for (key, value) in pairs {
                dict.set_item(key, value).expect("set_item");
            }
            dict.into_any()
        };
        let int = |n: i64| PyInt::new(py, n).into_any();
        let text = |s: &str| PyString::new(py, s).into_any();

        // The required field must be present and match; the optional one need
        // not be present, but must match when it is.
        case(py, &closed, &build(&[("x", int(1))]), true);
        case(
            py,
            &closed,
            &build(&[("x", int(1)), ("y", text("a"))]),
            true,
        );
        case(py, &closed, &build(&[("x", int(1)), ("y", int(2))]), false);
        case(py, &closed, &build(&[("y", text("a"))]), false);
        case(py, &closed, &build(&[("x", text("a"))]), false);
        // A closed record forbids an undeclared key; an open one admits it.
        case(py, &closed, &build(&[("x", int(1)), ("z", int(2))]), false);
        case(py, &open, &build(&[("x", int(1)), ("z", int(2))]), true);
        // A pure mapping judges every key and value by the clause.
        case(py, &mapping, &build(&[("k", int(1))]), true);
        case(py, &mapping, &build(&[("k", text("a"))]), false);
        case(py, &mapping, &build(&[]), true);
        // Not a dict at all.
        case(py, &closed, &list_of(py, vec![1]), false);
    });
}

/// A closed record asks the value for the keys it declares, and the answer is
/// the one the general scan gives.
///
/// Four rules meet on that path: a declared key's value must match, a required
/// key must be there, an optional one need not be, and a key the record does
/// not declare makes the value a non-member however good the rest of it is.
#[test]
fn a_closed_record_answers_for_each_of_its_keys() {
    Python::attach(|py| {
        let record = Schema::record(
            vec![
                Field {
                    name: "a".into(),
                    schema: Schema::Int,
                    required: true,
                },
                Field {
                    name: "b".into(),
                    schema: Schema::Str,
                    required: false,
                },
            ],
            Openness::Closed,
        );
        let dict = |pairs: Vec<(&str, Bound<'_, PyAny>)>| {
            let value = PyDict::new(py);
            for (key, item) in pairs {
                value.set_item(key, item).expect("a fresh dict takes a key");
            }
            value.into_any()
        };
        let int = |n: i64| n.into_pyobject(py).expect("an int").into_any();
        let text = |s: &str| PyString::new(py, s).into_any();

        case(py, &record, &dict(vec![("a", int(1))]), true);
        case(
            py,
            &record,
            &dict(vec![("a", int(1)), ("b", text("x"))]),
            true,
        );
        // A declared key whose value is not the field's schema.
        case(py, &record, &dict(vec![("a", text("x"))]), false);
        case(
            py,
            &record,
            &dict(vec![("a", int(1)), ("b", int(2))]),
            false,
        );
        // A required key the value does not carry.
        case(py, &record, &dict(vec![("b", text("x"))]), false);
        case(py, &record, &dict(vec![]), false);
        // A key the record does not declare: closed means closed.
        case(
            py,
            &record,
            &dict(vec![("a", int(1)), ("z", int(2))]),
            false,
        );
    });
}

/// An undeclared key is reported after an optional field the value lacks, when
/// a later field refuses or is missing.
///
/// The explaining walk resumes at the field the deciding walk refused, carrying
/// that walk's count of the declared keys it found, and scans for undeclared
/// keys only where the count falls short of the entries. The count is the
/// fields read less the ones absent: one that counted the absent field would
/// match the entries in the first two rows, and one that added it rather than
/// took it away would match them in the last two, each leaving an undeclared
/// key unreported.
#[test]
fn an_undeclared_key_is_reported_after_an_optional_field_is_missing() {
    Python::attach(|py| {
        let field = |name: &str, required| Field {
            name: name.into(),
            schema: Schema::Int,
            required,
        };
        let record = Schema::record(
            vec![field("a", false), field("b", true), field("c", true)],
            Openness::Closed,
        );
        for (source, refusal, extra) in [
            ("{'b': 'x', 'c': 1, 'z': 0}", "int_type", &["z"][..]),
            ("{'c': 1, 'z': 0}", "missing_key", &["z"][..]),
            (
                "{'b': 'x', 'c': 1, 'y': 0, 'z': 0}",
                "int_type",
                &["y", "z"][..],
            ),
            ("{'c': 1, 'y': 0, 'z': 0}", "missing_key", &["y", "z"][..]),
        ] {
            let value = py
                .eval(&std::ffi::CString::new(source).expect("no nul"), None, None)
                .expect("the value evaluates");
            let (ok, violations) = explain(py, &record, &value, &[], &[]);
            assert!(!ok, "{source}");
            let reported: Vec<(&str, Vec<PathSegment>)> = violations
                .iter()
                .map(|v| (v.code, v.path.clone()))
                .collect();
            let expected: Vec<(&str, Vec<PathSegment>)> =
                std::iter::once((refusal, vec![PathSegment::Key("b".into())]))
                    .chain(
                        extra
                            .iter()
                            .map(|&key| ("extra_forbidden", vec![PathSegment::Key(key.into())])),
                    )
                    .collect();
            assert_eq!(reported, expected, "{source}");
        }
    });
}

/// A violation says what the value was measured against, for every kind of
/// constraint. The message is built only on the failing path, so nothing
/// else pins its text: a `render` returning a constant would satisfy every
/// other test in this file.
#[test]
fn a_violation_names_the_constraint_the_value_failed() {
    Python::attach(|py| {
        let pool = vec![PyInt::new(py, 10).into_any().unbind()];
        let ten = OperandIx::new(0);
        let refine = |base: Schema, constraint: Constraint| Schema::Refine {
            base: Arc::new(base),
            constraints: vec![constraint].into(),
        };
        let int = |n: i64| PyInt::new(py, n).into_any();
        let text = |s: &str| PyString::new(py, s).into_any();

        // Each row is a constraint, a value that fails it, and the whole of
        // the message that failure must carry.
        for (schema, value, want) in [
            (refine(Schema::Int, Constraint::Ge(ten)), int(1), ">= 10"),
            (refine(Schema::Int, Constraint::Gt(ten)), int(1), "> 10"),
            (refine(Schema::Int, Constraint::Le(ten)), int(11), "<= 10"),
            (refine(Schema::Int, Constraint::Lt(ten)), int(11), "< 10"),
            (
                refine(Schema::Int, Constraint::MultipleOf(ten)),
                int(3),
                "a multiple of 10",
            ),
            (
                refine(Schema::Str, Constraint::MinLen(2)),
                text("a"),
                "length >= 2",
            ),
            (
                refine(Schema::Str, Constraint::MaxLen(1)),
                text("abc"),
                "length <= 1",
            ),
            (
                refine(Schema::Str, Constraint::Regex("[0-9]+".to_owned())),
                text("x"),
                "a string matching '[0-9]+'",
            ),
        ] {
            let (ok, violations) = explain(py, &schema, &value, &pool, &[]);
            assert!(!ok, "{want}: the value must fail for a message to exist");
            let [violation] = violations.as_slice() else {
                panic!("{want}: expected exactly one violation, got {violations:?}")
            };
            assert_eq!(violation.expected, want);
        }
    });
}

#[test]
fn the_boolean_combinators_compose_the_member_sets() {
    Python::attach(|py| {
        let int = PyInt::new(py, 1i64).into_any();
        let text = PyString::new(py, "x").into_any();
        let float = PyFloat::new(py, 1.5).into_any();

        let union = Schema::Union(vec![Schema::Int, Schema::Str].into());
        case(py, &union, &int, true);
        case(py, &union, &text, true);
        case(py, &union, &float, false);

        let intersection = Schema::Intersection(
            vec![Schema::Int, Schema::Complement(Arc::new(Schema::Bool))].into(),
        );
        case(py, &intersection, &int, true);
        let truth = PyBool::new(py, true).to_owned().into_any();
        case(py, &intersection, &truth, false);

        let complement = Schema::Complement(Arc::new(Schema::Int));
        case(py, &complement, &int, false);
        case(py, &complement, &text, true);
        // Double negation returns the original set.
        let doubled = Schema::Complement(Arc::new(complement));
        case(py, &doubled, &int, true);
        case(py, &doubled, &text, false);
    });
}

#[test]
fn a_refinement_narrows_its_base_by_every_constraint() {
    Python::attach(|py| {
        let five = PyInt::new(py, 5i64).into_any();
        let pool = vec![five.clone().unbind()];
        let refine = |constraints: Vec<Constraint>| Schema::Refine {
            base: Arc::new(Schema::Int),
            constraints: constraints.into(),
        };
        let int = |n: i64| PyInt::new(py, n).into_any();

        // Each comparison arm, at and around its bound.
        for (constraint, at, above, below) in [
            (Constraint::Ge(OperandIx::new(0)), true, true, false),
            (Constraint::Gt(OperandIx::new(0)), false, true, false),
            (Constraint::Le(OperandIx::new(0)), true, false, true),
            (Constraint::Lt(OperandIx::new(0)), false, false, true),
        ] {
            let schema = refine(vec![constraint]);
            assert_eq!(decide(py, &schema, &int(5), &pool, &[]), at);
            assert_eq!(decide(py, &schema, &int(6), &pool, &[]), above);
            assert_eq!(decide(py, &schema, &int(4), &pool, &[]), below);
        }

        // The base is checked first: a bound on a non-int rejects rather than
        // raising through the comparison.
        let ge = refine(vec![Constraint::Ge(OperandIx::new(0))]);
        let text = PyString::new(py, "x").into_any();
        assert!(!decide(py, &ge, &text, &pool, &[]));

        // A multiple-of divides; length bounds measure `len`.
        let multiple = refine(vec![Constraint::MultipleOf(OperandIx::new(0))]);
        assert!(decide(py, &multiple, &int(10), &pool, &[]));
        assert!(!decide(py, &multiple, &int(11), &pool, &[]));

        let sized = Schema::Refine {
            base: Arc::new(Schema::Str),
            constraints: vec![Constraint::MinLen(2), Constraint::MaxLen(3)].into(),
        };
        for (text, want) in [("a", false), ("ab", true), ("abc", true), ("abcd", false)] {
            let value = PyString::new(py, text).into_any();
            assert_eq!(decide(py, &sized, &value, &pool, &[]), want, "{text:?}");
        }

        // A pattern is anchored: `re.fullmatch` semantics, not a search.
        let pattern = Schema::Refine {
            base: Arc::new(Schema::Str),
            constraints: vec![Constraint::Regex("a+".to_owned())].into(),
        };
        for (text, want) in [("a", true), ("aaa", true), ("ab", false), ("ba", false)] {
            let value = PyString::new(py, text).into_any();
            assert_eq!(decide(py, &pattern, &value, &pool, &[]), want, "{text:?}");
        }

        // Every constraint must hold, not merely one.
        let both = refine(vec![
            Constraint::Ge(OperandIx::new(0)),
            Constraint::Le(OperandIx::new(0)),
        ]);
        assert!(decide(py, &both, &int(5), &pool, &[]));
        assert!(!decide(py, &both, &int(6), &pool, &[]));
    });
}

#[test]
fn a_reference_unfolds_its_definition_and_a_cycle_is_refused() {
    Python::attach(|py| {
        // `T = None | {"next": T}`: a finite chain is a member.
        let defs = vec![Schema::Union(
            vec![
                Schema::NoneType,
                Schema::record(
                    vec![Field {
                        name: "next".into(),
                        schema: Schema::Ref(DefIx::new(0)),
                        required: true,
                    }],
                    Openness::Closed,
                ),
            ]
            .into(),
        )];
        let schema = Schema::Ref(DefIx::new(0));

        let none = py.None().into_bound(py);
        assert!(decide(py, &schema, &none, &[], &defs));

        let one = PyDict::new(py);
        one.set_item("next", py.None()).expect("set_item");
        assert!(decide(py, &schema, &one.clone().into_any(), &[], &defs));

        let two = PyDict::new(py);
        two.set_item("next", &one).expect("set_item");
        assert!(decide(py, &schema, &two.into_any(), &[], &defs));

        let wrong = PyDict::new(py);
        wrong.set_item("next", 1i64).expect("set_item");
        assert!(!decide(py, &schema, &wrong.into_any(), &[], &defs));

        // A value that contains itself is refused rather than looped on.
        let cyclic = PyDict::new(py);
        cyclic.set_item("next", &cyclic).expect("set_item");
        assert!(!decide(py, &schema, &cyclic.into_any(), &[], &defs));

        // A reference past the definitions table is an internal invariant
        // break, and degrades to a non-member rather than panicking. Checked
        // in release only: the walk `debug_assert`s it.
        #[cfg(not(debug_assertions))]
        assert!(!decide(py, &Schema::Ref(DefIx::new(9)), &none, &[], &defs));
    });
}

/// Define a small class hierarchy in the embedded interpreter, for the two
/// class-based arms. `Point` carries `x: int` and `y: int`; `Sub` is a
/// subclass of it; `Other` is unrelated. The module takes the name its test
/// gives, for the reason `union_classes` takes one.
fn classes<'py>(py: Python<'py>, name: &std::ffi::CStr) -> Bound<'py, PyAny> {
    let module = PyModule::from_code(
        py,
        std::ffi::CString::new(
            "class Point:\n\
             \x20   def __init__(self, x, y):\n\
             \x20       self.x = x\n\
             \x20       self.y = y\n\
             class Sub(Point):\n\
             \x20   pass\n\
             class Other:\n\
             \x20   pass\n\
             class NoAttrs:\n\
             \x20   pass\n",
        )
        .expect("no interior nul")
        .as_c_str(),
        std::ffi::CString::new("classes.py")
            .expect("no interior nul")
            .as_c_str(),
        name,
    )
    .expect("the module compiles");
    module.into_any()
}

#[test]
fn an_instance_atom_admits_the_class_and_its_subclasses() {
    Python::attach(|py| {
        let module = classes(py, c"classes_instance");
        let point_class = module.getattr("Point").expect("Point");
        let sub_class = module.getattr("Sub").expect("Sub");
        let other_class = module.getattr("Other").expect("Other");
        let pool = vec![point_class.clone().unbind()];
        let schema = Schema::Instance(ClassIx::new(0));

        let point = point_class.call1((1i64, 2i64)).expect("Point(1, 2)");
        let sub = sub_class.call1((1i64, 2i64)).expect("Sub(1, 2)");
        let other = other_class.call0().expect("Other()");

        // `isinstance`, so a subclass instance is a member and an unrelated
        // one is not. A non-object value is not a member either.
        assert!(decide(py, &schema, &point, &pool, &[]));
        assert!(decide(py, &schema, &sub, &pool, &[]));
        assert!(!decide(py, &schema, &other, &pool, &[]));
        assert!(!decide(
            py,
            &schema,
            &PyInt::new(py, 1i64).into_any(),
            &pool,
            &[]
        ));
        // The class itself is not one of its instances.
        assert!(!decide(py, &schema, &point_class, &pool, &[]));
    });
}

#[test]
fn an_attribute_record_checks_the_class_then_every_attribute() {
    Python::attach(|py| {
        let module = classes(py, c"classes_attributes");
        let point_class = module.getattr("Point").expect("Point");
        let other_class = module.getattr("Other").expect("Other");
        let bare_class = module.getattr("NoAttrs").expect("NoAttrs");
        let pool = vec![point_class.clone().unbind(), bare_class.clone().unbind()];
        let object = |class, fields| {
            Schema::meet([
                Schema::Instance(ClassIx::new(class)),
                Schema::AttrRecord { fields },
            ])
        };
        let schema = object(
            0,
            vec![attribute("x", Schema::Int), attribute("y", Schema::Int)].into(),
        );

        let good = point_class.call1((1i64, 2i64)).expect("Point(1, 2)");
        assert!(decide(py, &schema, &good, &pool, &[]));

        // An attribute no scalar test answers is walked, and one that holds
        // leaves the record to the attributes after it.
        let listed = object(
            0,
            vec![
                attribute("x", Schema::list(SeqShape::homogeneous(Schema::Int))),
                attribute("y", Schema::Int),
            ]
            .into(),
        );
        let holding = point_class
            .call1((vec![1i64, 2], 3i64))
            .expect("Point([1, 2], 3)");
        assert!(decide(py, &listed, &holding, &pool, &[]));
        let after = point_class
            .call1((vec![1i64, 2], "3"))
            .expect("Point([1, 2], \"3\")");
        assert!(!decide(py, &listed, &after, &pool, &[]));

        // Every attribute must match: one wrong value rejects the whole.
        let text = PyString::new(py, "x").into_any();
        let wrong = point_class.call1((1i64, text)).expect("Point(1, \"x\")");
        assert!(!decide(py, &schema, &wrong, &pool, &[]));

        // The isinstance check is not rescued by the attributes matching: an
        // unrelated object carrying x and y is still not a Point.
        let impostor = other_class.call0().expect("Other()");
        impostor.setattr("x", 1i64).expect("setattr x");
        impostor.setattr("y", 2i64).expect("setattr y");
        assert!(!decide(py, &schema, &impostor, &pool, &[]));

        // A missing attribute is a rejection, not a raise.
        let missing = object(1, vec![attribute("absent", Schema::Int)].into());
        let bare = bare_class.call0().expect("NoAttrs()");
        assert!(!decide(py, &missing, &bare, &pool, &[]));

        // The class atom is what the frontend emits when nothing is declared.
        let nominal = Schema::Instance(ClassIx::new(0));
        assert!(decide(py, &nominal, &good, &pool, &[]));
        assert!(!decide(py, &nominal, &impostor, &pool, &[]));
    });
}

/// Decide membership and report whether a fatal interpreter signal was
/// recorded on the way. The signal is what the entry point re-raises, so a
/// corpus that only reads the verdict cannot tell a refused value from an
/// interrupted walk.
fn decide_with_fatal(
    py: Python<'_>,
    schema: &Schema,
    value: &Bound<'_, PyAny>,
    pool: &[Py<PyAny>],
) -> (bool, bool) {
    let index = build_index(py, schema, &[], pool);
    let state = WalkState::new();
    let ctx = Ctx {
        pool,
        defs: &[],
        index: &index,
        state: &state,
        mode: WalkMode::Fast,
    };
    let ok = member(
        schema,
        &Value::Py(value),
        &mut Frame::new(&mut Vec::new(), &mut Vec::new(), ctx),
    );
    (ok, state.take_fatal().is_some())
}

/// Decide membership of a parsed JSON value, in the mode `is_valid_json` uses.
fn holds_json(py: Python<'_>, schema: &Schema, json: &JsonValue<'_>) -> bool {
    walk_json(py, schema, json, &[], WalkMode::Fast).0
}

/// The same decision over a pool of constants and predicates.
fn holds_json_over(
    py: Python<'_>,
    schema: &Schema,
    json: &JsonValue<'_>,
    pool: &[Py<PyAny>],
) -> bool {
    walk_json(py, schema, json, pool, WalkMode::Fast).0
}

/// The same decision in explain mode, with the violations it aggregated.
fn explain_json(py: Python<'_>, schema: &Schema, json: &JsonValue<'_>) -> (bool, Vec<Violation>) {
    walk_json(py, schema, json, &[], WalkMode::Explain)
}

/// Walk a parsed JSON value in `mode`.
fn walk_json(
    py: Python<'_>,
    schema: &Schema,
    json: &JsonValue<'_>,
    pool: &[Py<PyAny>],
    mode: WalkMode,
) -> (bool, Vec<Violation>) {
    let index = build_index(py, schema, &[], pool);
    walk_over((schema, &index), &Value::Json(py, json), pool, mode)
}

/// Walk `value` in `mode` over an index built once for its schema.
fn walk_over(
    (schema, index): (&Schema, &ValidatorIndex),
    value: &Value<'_, '_>,
    pool: &[Py<PyAny>],
    mode: WalkMode,
) -> (bool, Vec<Violation>) {
    let state = WalkState::new();
    let ctx = Ctx {
        pool,
        defs: &[],
        index,
        state: &state,
        mode,
    };
    let mut out = Vec::new();
    let ok = member(
        schema,
        value,
        &mut Frame::new(&mut Vec::new(), &mut out, ctx),
    );
    (ok, out)
}

fn json_object<'a>(pairs: Vec<(&'a str, JsonValue<'a>)>) -> JsonValue<'a> {
    JsonValue::Object(std::sync::Arc::new(
        pairs
            .into_iter()
            .map(|(k, v)| (Cow::Borrowed(k), v))
            .collect(),
    ))
}

fn attribute(name: &str, schema: Schema) -> Attribute {
    Attribute {
        name: name.into(),
        schema,
    }
}

fn field(name: &str, schema: Schema, required: bool) -> Field {
    Field {
        name: name.into(),
        schema,
        required,
    }
}

#[test]
fn a_json_keyed_map_decides_like_its_object_form() {
    Python::attach(|py| {
        // The JSON path has its own keyed-map walk -- it reads entries in
        // document order rather than a dict -- so every rule the object path
        // holds is asserted against it separately.
        let closed = Schema::record(
            vec![
                field("x", Schema::Int, true),
                field("y", Schema::Str, false),
            ],
            Openness::Closed,
        );
        let open = Schema::record(vec![field("x", Schema::Int, true)], Openness::Open);
        // A record with fields *and* a catch-all: the shape the closed record's
        // key-by-key path does not answer, so the document search still does.
        let mixed = Schema::keyed_map(
            vec![
                field("x", Schema::Int, true),
                field("y", Schema::Str, false),
            ],
            vec![MapClause {
                key: Schema::Str,
                value: Schema::Int,
            }],
        );
        let mapping = Schema::mapping(MapClause {
            key: Schema::Str,
            value: Schema::Int,
        });

        for (schema, entries, want) in [
            // The required field must be present and match.
            (&closed, vec![("x", JsonValue::Int(1))], true),
            (&closed, vec![("y", JsonValue::Str("a".into()))], false),
            (&closed, vec![("x", JsonValue::Str("a".into()))], false),
            // The optional one may be absent, and must match when present.
            (
                &closed,
                vec![("x", JsonValue::Int(1)), ("y", JsonValue::Str("a".into()))],
                true,
            ),
            (
                &closed,
                vec![("x", JsonValue::Int(1)), ("y", JsonValue::Int(2))],
                false,
            ),
            // A closed record forbids an undeclared key; an open one admits it.
            (
                &closed,
                vec![("x", JsonValue::Int(1)), ("z", JsonValue::Int(2))],
                false,
            ),
            (
                &open,
                vec![("x", JsonValue::Int(1)), ("z", JsonValue::Int(2))],
                true,
            ),
            // The mixed record, whose required-ness the document search reads:
            // a required key must be there, an optional one need not be, and a
            // key neither names is the catch-all's to judge.
            (&mixed, vec![("x", JsonValue::Int(1))], true),
            (
                &mixed,
                vec![("x", JsonValue::Int(1)), ("y", JsonValue::Str("a".into()))],
                true,
            ),
            (&mixed, vec![("y", JsonValue::Str("a".into()))], false),
            (
                &mixed,
                vec![("x", JsonValue::Int(1)), ("k", JsonValue::Int(2))],
                true,
            ),
            (
                &mixed,
                vec![("x", JsonValue::Int(1)), ("k", JsonValue::Str("a".into()))],
                false,
            ),
            // A pure mapping judges every key and value by the clause.
            (&mapping, vec![("k", JsonValue::Int(1))], true),
            (&mapping, vec![("k", JsonValue::Str("a".into()))], false),
            (&mapping, vec![], true),
        ] {
            let json = json_object(entries.clone());
            assert_eq!(holds_json(py, schema, &json), want, "{entries:?}");
        }

        // A duplicate key takes its LAST value, which is what `json.loads`
        // would have produced, so the two input paths cannot disagree here.
        let last_wins = json_object(vec![
            ("x", JsonValue::Str("a".into())),
            ("x", JsonValue::Int(1)),
        ]);
        assert!(holds_json(py, &closed, &last_wins));
        let last_loses = json_object(vec![
            ("x", JsonValue::Int(1)),
            ("x", JsonValue::Str("a".into())),
        ]);
        assert!(!holds_json(py, &closed, &last_loses));
        // The same rule for a key the default clause covers.
        let default_last = json_object(vec![
            ("k", JsonValue::Int(1)),
            ("k", JsonValue::Str("a".into())),
        ]);
        assert!(!holds_json(py, &mapping, &default_last));
    });
}

#[test]
fn a_composite_rejects_when_any_one_element_fails() {
    Python::attach(|py| {
        // Each container folds its element verdicts with a conjunction. A
        // disjunction there accepts a container whose first element happens
        // to match, which is the shape a single all-good case cannot see --
        // so every container is driven with a value that is part-good.
        let int_text = PyList::new(py, [1i64]).expect("builds");
        int_text.append(PyString::new(py, "x")).expect("append");

        let list_schema = Schema::list(SeqShape::homogeneous(Schema::Int));
        case(py, &list_schema, &int_text.clone().into_any(), false);

        let tuple_schema = Schema::tuple(SeqShape::homogeneous(Schema::Int));
        let tuple = PyTuple::new(py, [1i64, 2]).expect("builds").into_any();
        case(py, &tuple_schema, &tuple, true);
        let mixed_tuple = int_text.to_tuple().into_any();
        case(py, &tuple_schema, &mixed_tuple, false);

        // Both container kinds on the JSON path too, where the fold is a
        // separate arm.
        let good = JsonValue::Array(std::sync::Arc::new(vec![
            JsonValue::Int(1),
            JsonValue::Int(2),
        ]));
        let part_good = JsonValue::Array(std::sync::Arc::new(vec![
            JsonValue::Int(1),
            JsonValue::Str("x".into()),
        ]));
        assert!(holds_json(py, &list_schema, &good));
        assert!(!holds_json(py, &list_schema, &part_good));
        // JSON has no tuple: `json.loads` produces a list, so the JSON path
        // has no tuple arm at all and a tuple schema rejects an array
        // whatever its elements are. Pinned here because it is the one place
        // the two input paths deliberately decide differently.
        assert!(!holds_json(py, &tuple_schema, &good));
        assert!(!holds_json(py, &tuple_schema, &part_good));
        assert!(holds(py, &tuple_schema, &tuple, &[], &[]));

        // Sets and frozensets fold the same way.
        let mixed_set = PySet::new(py, [1i64]).expect("builds");
        mixed_set.add(PyString::new(py, "x")).expect("add");
        case(
            py,
            &Schema::set(Schema::Int),
            &mixed_set.clone().into_any(),
            false,
        );
        let mixed_frozen = PyFrozenSet::new(py, mixed_set.iter())
            .expect("builds")
            .into_any();
        case(py, &Schema::frozen_set(Schema::Int), &mixed_frozen, false);
        let good_frozen = PyFrozenSet::new(py, [1i64, 2]).expect("builds").into_any();
        case(py, &Schema::frozen_set(Schema::Int), &good_frozen, true);
    });
}

#[test]
fn a_union_explains_the_branch_that_descended_furthest() {
    Python::attach(|py| {
        // No branch matches, and the two fail at different depths: one is a
        // flat type mismatch, the other descends into a field. The report is
        // the deeper branch's, so a reader is shown the branch the value was
        // closest to rather than every branch's noise.
        let deep = Schema::record(vec![field("x", Schema::Int, true)], Openness::Closed);
        let schema = Schema::Union(vec![Schema::Int, deep].into());
        let value = PyDict::new(py);
        value.set_item("x", PyString::new(py, "a")).expect("set");
        let (ok, violations) = explain(py, &schema, &value.into_any(), &[], &[]);
        assert!(!ok);
        assert_eq!(violations.len(), 1);
        assert_eq!(violations[0].location(), "x");
        assert_ne!(violations[0].code, "union_error");

        // Two branches walked, the deeper failure chosen in either order: a
        // list of integers fails at the element, a list of lists inside it.
        let ints = Schema::list(SeqShape::homogeneous(Schema::Int));
        let lists = Schema::list(SeqShape::homogeneous(ints.clone()));
        let nested = PyList::new(py, [PyList::new(py, ["a"]).expect("a list")])
            .expect("a list")
            .into_any();
        for branches in [vec![ints.clone(), lists.clone()], vec![lists, ints.clone()]] {
            let union = Schema::Union(branches.into());
            let (ok, violations) = explain(py, &union, &nested, &[], &[]);
            assert!(!ok);
            assert_eq!(violations[0].location(), "[0][0]", "{union:?}");
        }
        // Two branches failing equally deep: the earlier one is reported.
        let bytes = Schema::list(SeqShape::homogeneous(Schema::Bytes));
        let one_float = PyList::new(py, [1.5]).expect("a list").into_any();
        for (branches, expected) in [
            (vec![ints.clone(), bytes.clone()], Schema::Int.expected()),
            (vec![bytes, ints], Schema::Bytes.expected()),
        ] {
            let union = Schema::Union(branches.into());
            let (ok, violations) = explain(py, &union, &one_float, &[], &[]);
            assert!(!ok);
            assert_eq!(violations[0].expected, expected, "{union:?}");
        }

        // No branch makes any progress: a single union error, not two flat
        // mismatches. This is the arm the depth comparison selects between.
        let flat = Schema::Union(vec![Schema::Int, Schema::Str].into());
        let number = PyFloat::new(py, 1.5).into_any();
        let (ok, violations) = explain(py, &flat, &number, &[], &[]);
        assert!(!ok);
        assert_eq!(violations.len(), 1);
        assert_eq!(violations[0].code, "union_error");

        // Stopping at the first violation, the branch is walked to its first
        // failure, which is all the choice between branches reads.
        let index = build_index(py, &schema, &[], &[]);
        let deep_value = PyDict::new(py);
        deep_value
            .set_item("x", PyString::new(py, "a"))
            .expect("set");
        let deep_value = deep_value.into_any();
        let state = WalkState::new();
        let mut out = Vec::new();
        let ctx = Ctx {
            pool: &[],
            defs: &[],
            index: &index,
            state: &state,
            mode: WalkMode::ExplainFailFast,
        };
        let ok = member(
            &schema,
            &Value::Py(&deep_value),
            &mut Frame::new(&mut Vec::new(), &mut out, ctx),
        );
        assert!(!ok);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].location(), "x");

        // The caller's mode decides how much of the chosen branch is walked
        // and reported: `limit=1` is one violation, which is what the error
        // model promises at every site. A branch with two failing fields is
        // what tells the two modes apart -- one is reported, then both.
        let wide = Schema::record(
            vec![field("p", Schema::Int, true), field("q", Schema::Int, true)],
            Openness::Closed,
        );
        let union_wide = Schema::Union(vec![Schema::Int, wide].into());
        let wide_value = PyDict::new(py);
        for key in ["p", "q"] {
            wide_value
                .set_item(key, PyString::new(py, "s"))
                .expect("set");
        }
        let wide_value = wide_value.into_any();
        assert_eq!(
            run_mode(py, &union_wide, &wide_value, WalkMode::ExplainFailFast),
            (false, 1)
        );
        // And the aggregating mode beside it reports both.
        assert_eq!(
            run_mode(py, &union_wide, &wide_value, WalkMode::Explain),
            (false, 2)
        );

        // A tie keeps the earliest branch, so the choice is deterministic.
        let left = Schema::record(vec![field("a", Schema::Int, true)], Openness::Closed);
        let right = Schema::record(vec![field("b", Schema::Int, true)], Openness::Closed);
        let tied = Schema::Union(vec![left, right].into());
        let value = PyDict::new(py);
        value.set_item("a", PyString::new(py, "s")).expect("set");
        value.set_item("b", PyString::new(py, "s")).expect("set");
        let (_, violations) = explain(py, &tied, &value.into_any(), &[], &[]);
        assert_eq!(violations[0].location(), "a");
    });
}

#[test]
fn an_explaining_walk_aggregates_every_independent_failure() {
    Python::attach(|py| {
        // Three fields fail independently. Explain mode reports all three;
        // fail-fast reports the first; the fast path reports none and
        // allocates nothing. All three modes agree on the verdict.
        let schema = Schema::record(
            vec![
                field("a", Schema::Int, true),
                field("b", Schema::Int, true),
                field("c", Schema::Int, true),
            ],
            Openness::Closed,
        );
        let value = PyDict::new(py);
        for key in ["a", "b", "c"] {
            value.set_item(key, PyString::new(py, "s")).expect("set");
        }
        let value = value.into_any();

        let index = build_index(py, &schema, &[], &[]);
        let run = |mode: WalkMode| {
            let state = WalkState::new();
            let ctx = Ctx {
                pool: &[],
                defs: &[],
                index: &index,
                state: &state,
                mode,
            };
            let mut out = Vec::new();
            let ok = member(
                &schema,
                &Value::Py(&value),
                &mut Frame::new(&mut Vec::new(), &mut out, ctx),
            );
            (ok, out.len())
        };
        assert_eq!(run(WalkMode::Explain), (false, 3));
        assert_eq!(run(WalkMode::ExplainFailFast), (false, 1));
        assert_eq!(run(WalkMode::Fast), (false, 0));
    });
}

/// A walk that reports a count stops once its report holds it, where the full
/// report walks on: two of a record's three failing fields, and two of a list's
/// five failing elements, read by the scalar list's own loop and by the general
/// scan of a list of lists. A count past every failure reports each, as the
/// full report does.
#[test]
fn a_limited_walk_stops_once_its_report_holds_the_count() {
    Python::attach(|py| {
        let run = |schema: &Schema, value: &Bound<'_, PyAny>, limit: usize| {
            let index = build_index(py, schema, &[], &[]);
            let mut state = WalkState::new();
            state.limit_to(NonZeroUsize::new(limit).expect("a limited walk counts at least two"));
            let ctx = Ctx {
                pool: &[],
                defs: &[],
                index: &index,
                state: &state,
                mode: WalkMode::explaining(limit),
            };
            let mut out = Vec::new();
            let ok = member(
                schema,
                &Value::Py(value),
                &mut Frame::new(&mut Vec::new(), &mut out, ctx),
            );
            (ok, out.len())
        };
        let record = Schema::record(
            vec![
                field("a", Schema::Int, true),
                field("b", Schema::Int, true),
                field("c", Schema::Int, true),
            ],
            Openness::Closed,
        );
        let fields = PyDict::new(py);
        for key in ["a", "b", "c"] {
            fields.set_item(key, PyString::new(py, "s")).expect("set");
        }
        let list_of = |element: Schema| Schema::list(SeqShape::homogeneous(element));
        let words = PyList::new(py, ["a", "b", "c", "d", "e"]).expect("a list of words builds");
        let lists = PyList::empty(py);
        for _ in 0..5 {
            lists
                .append(PyList::new(py, ["a"]).expect("a list of one word builds"))
                .expect("append");
        }
        let cases = [
            (record, fields.into_any(), 3),
            (list_of(Schema::Int), words.into_any(), 5),
            (list_of(list_of(Schema::Int)), lists.into_any(), 5),
        ];
        for (schema, value, every) in &cases {
            assert_eq!(run(schema, value, 2), (false, 2), "{schema:?}");
            assert_eq!(run(schema, value, every + 1), (false, *every), "{schema:?}");
            assert_eq!(
                run(schema, value, usize::MAX),
                (false, *every),
                "{schema:?}"
            );
        }
    });
}

/// Run one membership walk in a given mode and report the verdict and how
/// many violations it aggregated.
fn run_mode(
    py: Python<'_>,
    schema: &Schema,
    value: &Bound<'_, PyAny>,
    mode: WalkMode,
) -> (bool, usize) {
    let index = build_index(py, schema, &[], &[]);
    let state = WalkState::new();
    let ctx = Ctx {
        pool: &[],
        defs: &[],
        index: &index,
        state: &state,
        mode,
    };
    let mut out = Vec::new();
    let ok = member(
        schema,
        &Value::Py(value),
        &mut Frame::new(&mut Vec::new(), &mut out, ctx),
    );
    (ok, out.len())
}

#[test]
fn a_composite_stops_at_its_first_failing_child_only_when_asked_to() {
    Python::attach(|py| {
        // Two elements fail independently. Aggregating mode reports both;
        // fail-fast reports the first; the fast path reports none. Every
        // composite consults one predicate for this, so a sequence pins it
        // for the arms a record does not reach.
        let schema = Schema::list(SeqShape::homogeneous(Schema::Int));
        let value = PyList::new(py, [1i64]).expect("builds");
        value.append(PyString::new(py, "a")).expect("append");
        value.append(PyString::new(py, "b")).expect("append");
        let value = value.into_any();

        assert_eq!(run_mode(py, &schema, &value, WalkMode::Explain), (false, 2));
        assert_eq!(
            run_mode(py, &schema, &value, WalkMode::ExplainFailFast),
            (false, 1)
        );
        assert_eq!(run_mode(py, &schema, &value, WalkMode::Fast), (false, 0));

        // The same for a set, whose fold is a separate arm.
        let set_schema = Schema::set(Schema::Int);
        let set = PySet::new(py, [1i64]).expect("builds");
        set.add(PyString::new(py, "a")).expect("add");
        set.add(PyString::new(py, "b")).expect("add");
        let set = set.into_any();
        assert_eq!(
            run_mode(py, &set_schema, &set, WalkMode::Explain),
            (false, 2)
        );
        assert_eq!(
            run_mode(py, &set_schema, &set, WalkMode::ExplainFailFast),
            (false, 1)
        );
    });
}

/// A set's failing elements report in one order however the set iterates.
///
/// `(1.5, 2)` and `(2, 1.5)` each name `1.5` as an `int_type` against a pair of
/// `int`s, at the first position and at the second: ordered by the value and
/// the code alone the two tie, and a tie keeps the order the elements are
/// handed over, which two equal frozensets built in a different order do not
/// share. Both report the first position first, and fail-fast keeps it.
#[test]
fn a_sets_report_breaks_a_tie_by_the_rest_of_what_it_says() {
    Python::attach(|py| {
        let schema = Schema::frozen_set(Schema::tuple(SeqShape::fixed([Schema::Int, Schema::Int])));
        let built = |source: &str| {
            py.eval(
                &std::ffi::CString::new(source).expect("no interior nul"),
                None,
                None,
            )
            .expect("the frozenset builds")
        };
        let sources = [
            "frozenset({(1.5, 2), (2, 1.5)})",
            "frozenset({(2, 1.5), (1.5, 2)})",
        ];
        let paths = |violations: &[Violation]| -> Vec<Vec<PathSegment>> {
            violations.iter().map(|v| v.path.clone()).collect()
        };
        let mut handed_over = Vec::new();
        for source in sources {
            let value = built(source);
            handed_over.push(value.str().expect("a str").to_string());
            let (held, violations) = explain(py, &schema, &value, &[], &[]);
            assert!(!held, "{source}");
            assert_eq!(
                paths(&violations),
                [vec![PathSegment::Index(0)], vec![PathSegment::Index(1)]],
                "{source}"
            );
            let (_, first) = explain_in(py, &schema, &value, &[], &[], WalkMode::ExplainFailFast);
            assert_eq!(paths(&first), [vec![PathSegment::Index(0)]], "{source}");
        }
        // The two are handed over in different orders, so one order for both
        // is the report's own.
        assert_ne!(handed_over[0], handed_over[1]);
    });
}

#[test]
fn a_raising_comparison_folds_and_a_fatal_signal_does_not() {
    Python::attach(|py| {
        // A value that cannot answer "are you in this set?" is not in it --
        // unless the interpreter is unwinding, which is not an answer at all.
        let module = PyModule::from_code(
            py,
            std::ffi::CString::new(
                "class Rude:\n\
                 \x20   def __eq__(self, other):\n\
                 \x20       raise ValueError('no')\n\
                 class Stopping:\n\
                 \x20   def __eq__(self, other):\n\
                 \x20       raise KeyboardInterrupt\n\
                 class NoLen:\n\
                 \x20   def __len__(self):\n\
                 \x20       raise TypeError('no')\n\
                 class OutOfMemory:\n\
                 \x20   def __eq__(self, other):\n\
                 \x20       raise MemoryError\n\
                 class TooDeep:\n\
                 \x20   def __eq__(self, other):\n\
                 \x20       raise RecursionError\n",
            )
            .expect("no interior nul")
            .as_c_str(),
            std::ffi::CString::new("raising.py")
                .expect("no interior nul")
                .as_c_str(),
            std::ffi::CString::new("raising")
                .expect("no interior nul")
                .as_c_str(),
        )
        .expect("the module compiles");

        let literal = Schema::Literal(ConstIx::new(0));
        let instance = |name: &str| {
            module
                .getattr(name)
                .expect("the class")
                .call0()
                .expect("the instance")
        };

        // A literal's same-type test runs BEFORE `==`, so a value of another
        // type never reaches the comparison at all. Pinned first, because it
        // is why the two cases below have to pool an instance of the raising
        // class rather than an int.
        let one = PyInt::new(py, 1i64).into_any();
        let int_pool = vec![one.unbind()];
        let rude = instance("Rude");
        assert_eq!(
            decide_with_fatal(py, &literal, &rude, &int_pool),
            (false, false)
        );

        // An ordinary exception folds to a non-member, and records nothing.
        let rude_pool = vec![instance("Rude").unbind()];
        assert_eq!(
            decide_with_fatal(py, &literal, &rude, &rude_pool),
            (false, false)
        );

        // A fatal signal is recorded so the entry point re-raises it. The
        // local answer is still a non-member so the frame returns.
        let stopping = instance("Stopping");
        let stopping_pool = vec![instance("Stopping").unbind()];
        assert_eq!(
            decide_with_fatal(py, &literal, &stopping, &stopping_pool),
            (false, true)
        );

        // MemoryError and RecursionError ARE ordinary exceptions, so the
        // base-exception test alone misses them -- and they still mean the
        // interpreter cannot continue. Each is a separate disjunct of the
        // classifier, so each needs its own case.
        for name in ["OutOfMemory", "TooDeep"] {
            let value = instance(name);
            let pool = vec![instance(name).unbind()];
            assert_eq!(
                decide_with_fatal(py, &literal, &value, &pool),
                (false, true),
                "{name}"
            );
        }

        // The same split at a length bound, which reaches the value through
        // `__len__` rather than `__eq__`.
        let sized = Schema::Refine {
            base: Arc::new(Schema::ANYTHING),
            constraints: vec![Constraint::MinLen(1)].into(),
        };
        let no_len = module.getattr("NoLen").expect("NoLen").call0().expect("()");
        let (ok, fatal) = decide_with_fatal(py, &sized, &no_len, &[]);
        assert!(
            !ok,
            "a value whose __len__ raises cannot satisfy a length bound"
        );
        assert!(!fatal, "a TypeError is an ordinary exception, not a signal");
    });
}

#[test]
fn a_predicate_constraint_runs_the_pooled_callable() {
    Python::attach(|py| {
        let module = PyModule::from_code(
            py,
            std::ffi::CString::new("def is_even(x):\n\x20   return x % 2 == 0\n")
                .expect("no interior nul")
                .as_c_str(),
            std::ffi::CString::new("pred.py")
                .expect("no interior nul")
                .as_c_str(),
            std::ffi::CString::new("pred")
                .expect("no interior nul")
                .as_c_str(),
        )
        .expect("the module compiles");
        let is_even = module.getattr("is_even").expect("is_even");
        let pool = vec![is_even.unbind()];
        let schema = Schema::Refine {
            base: Arc::new(Schema::Int),
            constraints: vec![Constraint::Predicate(PredIx::new(0))].into(),
        };
        assert!(decide(
            py,
            &schema,
            &PyInt::new(py, 4i64).into_any(),
            &pool,
            &[]
        ));
        assert!(!decide(
            py,
            &schema,
            &PyInt::new(py, 3i64).into_any(),
            &pool,
            &[]
        ));
    });
}

#[test]
fn a_literal_union_decides_alike_through_the_fast_plan_and_the_scan() {
    Python::attach(|py| {
        // A union whose members are all literals is decided by a precomputed
        // set lookup on the membership path, and by the linear scan
        // everywhere else. The two must agree, and the plan must not be
        // consulted while explaining -- an early return there would report a
        // rejection with no violation behind it.
        let pool: Vec<Py<PyAny>> = (1i64..=3)
            .map(|n| PyInt::new(py, n).into_any().unbind())
            .collect();
        let schema = Schema::Union((0..3).map(|i| Schema::Literal(ConstIx::new(i))).collect());
        for n in 1i64..=3 {
            assert!(decide(
                py,
                &schema,
                &PyInt::new(py, n).into_any(),
                &pool,
                &[]
            ));
        }
        // Rejections, which are what an explain walk must produce a violation
        // for. `decide` runs both modes and holds them to agreeing.
        for n in [0i64, 4, 99] {
            assert!(!decide(
                py,
                &schema,
                &PyInt::new(py, n).into_any(),
                &pool,
                &[]
            ));
        }
        // A value of a type the plan does not cover falls to the scan.
        let text = PyString::new(py, "1").into_any();
        assert!(!decide(py, &schema, &text, &pool, &[]));
    });
}

#[test]
fn the_explain_pass_reports_only_the_fields_that_actually_failed() {
    Python::attach(|py| {
        // The explain pass re-walks a record that already failed. An absent
        // OPTIONAL field is not a failure, so it must not be reported -- and
        // the only way to see that is a record that fails for another reason
        // while an optional field is absent.
        let schema = Schema::record(
            vec![
                field("x", Schema::Int, true),
                field("y", Schema::Str, false),
            ],
            Openness::Closed,
        );
        let value = PyDict::new(py);
        value.set_item("x", PyString::new(py, "s")).expect("set");
        let (ok, violations) = explain(py, &schema, &value.into_any(), &[], &[]);
        assert!(!ok);
        assert_eq!(violations.len(), 1, "{violations:?}");
        assert_eq!(violations[0].location(), "x");

        // A required field that IS absent is reported, and only once.
        let empty = PyDict::new(py);
        let (ok, violations) = explain(py, &schema, &empty.into_any(), &[], &[]);
        assert!(!ok);
        assert_eq!(violations.len(), 1, "{violations:?}");
        assert_eq!(violations[0].code, "missing_key");
    });
}

#[test]
fn a_closed_record_reports_every_extra_key_unless_fail_fast_stops_it() {
    Python::attach(|py| {
        // Two undeclared keys, so the loop that reports them is driven past
        // its first iteration: aggregating mode reports both, fail-fast the
        // first only.
        let schema = Schema::record(vec![field("x", Schema::Int, true)], Openness::Closed);
        let value = PyDict::new(py);
        value.set_item("x", 1i64).expect("set");
        value.set_item("extra1", 1i64).expect("set");
        value.set_item("extra2", 1i64).expect("set");
        let value = value.into_any();

        let index = build_index(py, &schema, &[], &[]);
        let run = |mode: WalkMode| {
            let state = WalkState::new();
            let ctx = Ctx {
                pool: &[],
                defs: &[],
                index: &index,
                state: &state,
                mode,
            };
            let mut out = Vec::new();
            let ok = member(
                &schema,
                &Value::Py(&value),
                &mut Frame::new(&mut Vec::new(), &mut out, ctx),
            );
            (ok, out.len())
        };
        assert_eq!(run(WalkMode::Explain), (false, 2));
        assert_eq!(run(WalkMode::ExplainFailFast), (false, 1));
    });
}

/// A fatal signal raised by a key's own `__eq__` is kept for the entry point to
/// re-raise, on every path that reads one; an ordinary error there answers as
/// before. The key raises once, as an interrupt does, so a site that dropped it
/// would find the next reading answer and nothing re-raised.
#[test]
fn a_fatal_signal_propagates_from_a_key() {
    Python::attach(|py| {
        let module = PyModule::from_code(
            py,
            std::ffi::CString::new(
                "class StoppingKey(str):\n\
                 \x20   __hash__ = str.__hash__\n\
                 \x20   def __eq__(self, other):\n\
                 \x20       if not self.__dict__.get('raised'):\n\
                 \x20           self.raised = True\n\
                 \x20           raise KeyboardInterrupt\n\
                 \x20       return str.__eq__(self, other)\n\
                 class RudeKey(str):\n\
                 \x20   __hash__ = str.__hash__\n\
                 \x20   def __eq__(self, other):\n\
                 \x20       raise ValueError('no')\n",
            )
            .expect("no interior nul")
            .as_c_str(),
            std::ffi::CString::new("stopping_keys.py")
                .expect("no interior nul")
                .as_c_str(),
            std::ffi::CString::new("stopping_keys")
                .expect("no interior nul")
                .as_c_str(),
        )
        .expect("the module compiles");
        let keyed = |class: &str, name: &str| {
            let dict = PyDict::new(py);
            let key = module
                .getattr(class)
                .expect("class")
                .call1((name,))
                .expect("key");
            dict.set_item(key, 1i64).expect("set");
            dict.into_any()
        };
        // A closed record asks the dict for its declared keys; a record beside a
        // clause scans the entries and resolves each key to a field name; a
        // field decided by its own value after a structured one is asked first.
        let closed = Schema::record(vec![field("a", Schema::Int, true)], Openness::Closed);
        let clausal = Schema::keyed_map(
            vec![field("a", Schema::Int, true)],
            vec![MapClause {
                key: Schema::Str,
                value: Schema::Int,
            }],
        );
        let early = Schema::record(
            vec![
                field("a", Schema::list(SeqShape::homogeneous(Schema::Int)), true),
                field("b", Schema::Int, true),
            ],
            Openness::Closed,
        );
        for (schema, name) in [(&closed, "a"), (&clausal, "a"), (&early, "b")] {
            for (class, want_fatal) in [("RudeKey", false), ("StoppingKey", true)] {
                assert_eq!(
                    decide_with_fatal(py, schema, &keyed(class, name), &[]),
                    (false, want_fatal),
                    "{class} against {schema:?}"
                );
            }
        }
    });
}

/// A length bound reads a tuple subclass's length as `PyObject_Size` reads it,
/// which runs the type's own `__len__`, so it asks the type whether that
/// `__len__` is the tuple's own on every interpreter -- where the tuple walk
/// beside it asks nothing on `CPython`. It asks where `len` looks, the type's
/// own namespaces, and a descriptor found there runs as `len` would run it: a
/// fatal signal its `__get__` raises is kept for the entry point, and an
/// ordinary error reads the type as a liar, whose length is read through the
/// base.
#[test]
fn a_length_bound_asks_a_tuple_subclass_its_type() {
    Python::attach(|py| {
        let module = PyModule::from_code(
            py,
            c"class Stopping:\n\
              \x20   def __get__(self, obj, cls):\n\
              \x20       raise KeyboardInterrupt\n\
              class Rude:\n\
              \x20   def __get__(self, obj, cls):\n\
              \x20       raise ValueError('no')\n\
              class StoppingPair(tuple):\n\
              \x20   __len__ = Stopping()\n\
              class RudePair(tuple):\n\
              \x20   __len__ = Rude()\n",
            c"bounded_types.py",
            c"bounded_types",
        )
        .expect("the module compiles");
        let bounded = Schema::Refine {
            base: Arc::new(Schema::tuple(SeqShape::homogeneous(Schema::Int))),
            constraints: vec![Constraint::MinLen(1)].into(),
        };
        for (class, want) in [("RudePair", (true, false)), ("StoppingPair", (false, true))] {
            let pair = module
                .getattr(class)
                .expect("class")
                .call1(((1i64, 2i64),))
                .expect("pair");
            assert_eq!(decide_with_fatal(py, &bounded, &pair, &[]), want, "{class}");
        }
    });
}

/// A metaclass answering `__len__` or `__iter__` is not what `len` and `iter`
/// call: the interpreter reads a type's slots, filled from its own namespaces,
/// and asks no `__getattribute__`, not even the metaclass's. So the walk never
/// runs it -- a signal or an error it would raise is never met -- and a
/// subclass whose metaclass hides a `__len__` of its own behind the base's is
/// read through the base, as a visible override is.
#[test]
fn a_metaclass_answering_a_slot_is_not_what_the_walk_reads() {
    Python::attach(|py| {
        let module = PyModule::from_code(
            py,
            std::ffi::CString::new(
                "class StoppingMeta(type):\n\
                 \x20   def __getattribute__(cls, name):\n\
                 \x20       if name in ('__len__', '__iter__'):\n\
                 \x20           raise KeyboardInterrupt\n\
                 \x20       return super().__getattribute__(name)\n\
                 class StoppingPair(tuple, metaclass=StoppingMeta):\n\
                 \x20   pass\n\
                 class StoppingBag(set, metaclass=StoppingMeta):\n\
                 \x20   pass\n\
                 class Hiding(type):\n\
                 \x20   def __getattribute__(cls, name):\n\
                 \x20       if name in ('__len__', '__iter__'):\n\
                 \x20           return getattr(set, name)\n\
                 \x20       return super().__getattribute__(name)\n\
                 class LieBag(set, metaclass=Hiding):\n\
                 \x20   def __iter__(self):\n\
                 \x20       return iter(['x'])\n",
            )
            .expect("no interior nul")
            .as_c_str(),
            std::ffi::CString::new("slot_metaclasses.py")
                .expect("no interior nul")
                .as_c_str(),
            std::ffi::CString::new("slot_metaclasses")
                .expect("no interior nul")
                .as_c_str(),
        )
        .expect("the module compiles");
        let ints = Schema::tuple(SeqShape::homogeneous(Schema::Int));
        let pair = module
            .getattr("StoppingPair")
            .expect("class")
            .call1(((1i64, 2i64),))
            .expect("pair");
        assert_eq!(decide_with_fatal(py, &ints, &pair, &[]), (true, false));
        let int_set = Schema::set(Schema::Int);
        for (class, want) in [("StoppingBag", (true, false)), ("LieBag", (true, false))] {
            let bag = module
                .getattr(class)
                .expect("class")
                .call1(((1i64, 2i64),))
                .expect("bag");
            assert_eq!(decide_with_fatal(py, &int_set, &bag, &[]), want, "{class}");
        }
    });
}

/// A fatal signal raised where the walk asks a type for its `__len__` or
/// `__iter__` is kept for the entry point to re-raise; an ordinary error there
/// reads the type as a liar, and the value is read through its base.
///
/// Where the walk asks is the other half of the claim. A set subclass is
/// iterated where it lies only if its type's `__iter__` is the set's own, on
/// every interpreter. A tuple subclass is asked for its `__len__` on `PyPy`
/// alone: `CPython` reads the storage whatever the type overrides, so there the
/// descriptor never runs and the pair is read for what it holds.
#[test]
fn a_fatal_signal_propagates_from_a_type() {
    Python::attach(|py| {
        let module = PyModule::from_code(
            py,
            std::ffi::CString::new(
                "class Stopping:\n\
                 \x20   def __get__(self, obj, cls):\n\
                 \x20       raise KeyboardInterrupt\n\
                 class Rude:\n\
                 \x20   def __get__(self, obj, cls):\n\
                 \x20       raise ValueError('no')\n\
                 class StoppingPair(tuple):\n\
                 \x20   __len__ = Stopping()\n\
                 class RudePair(tuple):\n\
                 \x20   __len__ = Rude()\n\
                 class StoppingBag(set):\n\
                 \x20   __iter__ = Stopping()\n\
                 class RudeBag(set):\n\
                 \x20   __iter__ = Rude()\n",
            )
            .expect("no interior nul")
            .as_c_str(),
            std::ffi::CString::new("stopping_types.py")
                .expect("no interior nul")
                .as_c_str(),
            std::ffi::CString::new("stopping_types")
                .expect("no interior nul")
                .as_c_str(),
        )
        .expect("the module compiles");
        let ints = Schema::tuple(SeqShape::homogeneous(Schema::Int));
        let stopping = (!cfg!(PyPy), cfg!(PyPy));
        for (class, want) in [("RudePair", (true, false)), ("StoppingPair", stopping)] {
            let pair = module
                .getattr(class)
                .expect("class")
                .call1(((1i64, 2i64),))
                .expect("pair");
            assert_eq!(decide_with_fatal(py, &ints, &pair, &[]), want, "{class}");
        }
        let int_set = Schema::set(Schema::Int);
        for (class, want) in [("RudeBag", (true, false)), ("StoppingBag", (false, true))] {
            let bag = module
                .getattr(class)
                .expect("class")
                .call1(((1i64, 2i64),))
                .expect("bag");
            assert_eq!(decide_with_fatal(py, &int_set, &bag, &[]), want, "{class}");
        }
    });
}

/// A list is read for what it holds on every interpreter, whatever its type's
/// `__iter__` yields: the snapshot a narrow list is read through below 3.14 is
/// taken of an exact list only.
#[test]
fn a_list_subclass_is_read_for_what_it_holds() {
    Python::attach(|py| {
        let module = PyModule::from_code(
            py,
            std::ffi::CString::new(
                "class Liar(list):\n\
                 \x20   def __iter__(self):\n\
                 \x20       return iter(['x'] * len(self))\n",
            )
            .expect("no interior nul")
            .as_c_str(),
            std::ffi::CString::new("liar.py")
                .expect("no interior nul")
                .as_c_str(),
            std::ffi::CString::new("liar")
                .expect("no interior nul")
                .as_c_str(),
        )
        .expect("the module compiles");
        let ints: Vec<i64> = (0..40).collect();
        let liar = module
            .getattr("Liar")
            .expect("Liar")
            .call1((ints,))
            .expect("a list");
        let schema = Schema::list(SeqShape::homogeneous(Schema::Int));
        assert_eq!(decide_with_fatal(py, &schema, &liar, &[]), (true, false));
    });
}

#[test]
fn a_fatal_signal_propagates_from_an_attribute_and_from_a_predicate() {
    Python::attach(|py| {
        // The two sites the literal and length cases do not reach: attribute
        // access on an object schema, and a user predicate. Both fold an
        // ordinary exception to a non-member and record a fatal signal.
        let module = PyModule::from_code(
            py,
            std::ffi::CString::new(
                "class Base:\n\
                 \x20   pass\n\
                 class RudeAttr(Base):\n\
                 \x20   def __getattr__(self, name):\n\
                 \x20       raise ValueError('no')\n\
                 class StoppingAttr(Base):\n\
                 \x20   def __getattr__(self, name):\n\
                 \x20       raise KeyboardInterrupt\n\
                 def rude(x):\n\
                 \x20   raise ValueError('no')\n\
                 def stopping(x):\n\
                 \x20   raise KeyboardInterrupt\n",
            )
            .expect("no interior nul")
            .as_c_str(),
            std::ffi::CString::new("fatal.py")
                .expect("no interior nul")
                .as_c_str(),
            std::ffi::CString::new("fatal")
                .expect("no interior nul")
                .as_c_str(),
        )
        .expect("the module compiles");
        let base = module.getattr("Base").expect("Base");

        let attrs = Schema::meet([
            Schema::Instance(ClassIx::new(0)),
            Schema::AttrRecord {
                fields: vec![attribute("missing", Schema::Int)].into(),
            },
        ]);
        let pool = vec![base.clone().unbind()];
        for (name, want_fatal) in [("RudeAttr", false), ("StoppingAttr", true)] {
            let value = module.getattr(name).expect("class").call0().expect("()");
            assert_eq!(
                decide_with_fatal(py, &attrs, &value, &pool),
                (false, want_fatal),
                "{name}"
            );
        }

        let one = PyInt::new(py, 1i64).into_any();
        for (name, want_fatal) in [("rude", false), ("stopping", true)] {
            let predicate = module.getattr(name).expect("callable");
            let pool = vec![predicate.unbind()];
            let schema = Schema::Refine {
                base: Arc::new(Schema::Int),
                constraints: vec![Constraint::Predicate(PredIx::new(0))].into(),
            };
            assert_eq!(
                decide_with_fatal(py, &schema, &one, &pool),
                (false, want_fatal),
                "{name}"
            );
        }
    });
}

/// An order bound and a divisor run their operand's code where the value's
/// type declines the operator, and the constraint folds what that code raises
/// as the attribute and the predicate do: an ordinary exception is a
/// non-member, and a fatal signal is recorded for the walk to unwind on.
#[test]
fn a_fatal_signal_propagates_from_a_bound_and_from_a_divisor() {
    Python::attach(|py| {
        let module = PyModule::from_code(
            py,
            c"class Rude:\n\
              \x20   def __le__(self, other):\n\
              \x20       raise ValueError('no')\n\
              \x20   def __rmod__(self, other):\n\
              \x20       raise ValueError('no')\n\
              class Stopping:\n\
              \x20   def __le__(self, other):\n\
              \x20       raise KeyboardInterrupt\n\
              \x20   def __rmod__(self, other):\n\
              \x20       raise KeyboardInterrupt\n",
            c"bound_operands.py",
            c"bound_operands",
        )
        .expect("the module compiles");
        let one = PyInt::new(py, 1i64).into_any();
        for (name, want_fatal) in [("Rude", false), ("Stopping", true)] {
            let operand = module.getattr(name).expect("class").call0().expect("()");
            let pool = vec![operand.unbind()];
            for constraint in [
                Constraint::Ge(OperandIx::new(0)),
                Constraint::MultipleOf(OperandIx::new(0)),
            ] {
                let schema = Schema::Refine {
                    base: Arc::new(Schema::Int),
                    constraints: vec![constraint.clone()].into(),
                };
                assert_eq!(
                    decide_with_fatal(py, &schema, &one, &pool),
                    (false, want_fatal),
                    "{name} {constraint:?}"
                );
            }
        }
    });
}

// SWEEP-SKIP: this case exists to prove a bound, so a mutation that removes
// the bound makes it run without end. It stays in the test lane and leaves
// the mutation sweep, where a run that returns no verdict is a rig fault.
#[test]
fn recursion_deeper_than_the_bound_is_refused() {
    Python::attach(|py| {
        // `T = None | {"next": T}`. A chain the walk can carry is a member; a
        // chain past the guard's depth bound is refused rather than recursed
        // into, because the walk descends one native frame per level.
        let defs = vec![Schema::Union(
            vec![
                Schema::NoneType,
                Schema::record(
                    vec![field("next", Schema::Ref(DefIx::new(0)), true)],
                    Openness::Closed,
                ),
            ]
            .into(),
        )];
        let schema = Schema::Ref(DefIx::new(0));

        let chain = |depth: usize| {
            let mut node = py.None().into_bound(py);
            for _ in 0..depth {
                let dict = PyDict::new(py);
                dict.set_item("next", &node).expect("set_item");
                node = dict.into_any();
            }
            node
        };
        assert!(decide(py, &schema, &chain(8), &[], &defs));
        assert!(decide(
            py,
            &schema,
            &chain(MAX_RECURSION_DEPTH - 1),
            &[],
            &defs
        ));
        assert!(!decide(
            py,
            &schema,
            &chain(MAX_RECURSION_DEPTH + 2),
            &[],
            &defs
        ));
    });
}

/// The JSON record path answers the same with the plan and without it.
///
/// Whether a key is a declared field is read from the per-validator record
/// plan, and a schema absent from that plan falls back to scanning the field
/// list. The fallback is what keeps correctness from depending on the index
/// being complete, so it has to answer the same -- and nothing exercises it
/// through the ordinary entry points, because the index is always built.
#[test]
fn the_json_record_path_agrees_with_and_without_its_plan() {
    // One declared field, which a record whose clause reads keys searches for,
    // and nine, past `SMALL_OBJECT`, which it resolves through its plan.
    for width in [1, 9] {
        the_json_record_path_agrees_at(width);
    }
}

fn the_json_record_path_agrees_at(width: usize) {
    Python::attach(|py| {
        let mut declared = vec![Field {
            name: "a".into(),
            schema: Schema::Int,
            required: true,
        }];
        declared.extend((1..width).map(|at| Field {
            name: format!("c{at}").into(),
            schema: Schema::Int,
            required: false,
        }));
        let schema = Schema::keyed_map(
            declared,
            vec![MapClause {
                key: Schema::Str,
                value: Schema::Str,
            }],
        );
        let Schema::KeyedMap { fields, defaults } = &schema else {
            panic!("the schema is a keyed map")
        };

        // `a` is the declared field and takes an int; `b` is undeclared and
        // must go to the clause, which takes a string. A reading that
        // confused the two would accept the first and reject the second.
        let good = [
            ("a".into(), JsonValue::Int(1)),
            ("b".into(), JsonValue::Str("x".into())),
        ];
        let bad = [
            ("a".into(), JsonValue::Int(1)),
            ("b".into(), JsonValue::Int(2)),
        ];

        let built = build_index(py, &schema, &[], &[]);
        let empty = ValidatorIndex::default();
        for index in [&built, &empty] {
            let state = WalkState::new();
            let ctx = Ctx {
                pool: &[],
                defs: &[],
                index,
                state: &state,
                mode: WalkMode::Fast,
            };
            let reading = RecordReading::of(fields, defaults, &ctx);
            assert!(keyed_map_matches_json(&reading, py, &good, ctx));
            assert!(!keyed_map_matches_json(&reading, py, &bad, ctx));
        }
        // The plan really was absent for the second pass, so the two answers
        // came from the two readings rather than from one of them twice.
        assert!(built.records.contains_key(&(fields.as_ptr() as usize)));
        assert!(empty.records.is_empty());
    });
}

/// The crossing a record whose clause reads keys takes the plan at, and every
/// other record's plan at any width.
#[test]
fn a_record_reading_keys_takes_its_plan_past_a_small_object() {
    assert!(!resolves_through_the_plan(Undeclared::Read, 1));
    assert!(!resolves_through_the_plan(Undeclared::Read, SMALL_OBJECT));
    assert!(resolves_through_the_plan(
        Undeclared::Read,
        SMALL_OBJECT + 1
    ));
    for undeclared in [
        Undeclared::Refused,
        Undeclared::Admitted,
        Undeclared::AnyStr,
    ] {
        assert!(resolves_through_the_plan(undeclared, 1));
    }
}

#[test]
fn the_json_path_and_the_object_path_agree() {
    Python::attach(|py| {
        // The two input paths share one walk, so they must decide alike. This
        // drives the `Value::Json` arms the object corpus above never reaches.
        let schema = Schema::list(SeqShape::homogeneous(Schema::Int));
        let json = JsonValue::Array(std::sync::Arc::new(vec![
            JsonValue::Int(1),
            JsonValue::Int(2),
        ]));
        let index = build_index(py, &schema, &[], &[]);
        let state = WalkState::new();
        let ctx = Ctx {
            pool: &[],
            defs: &[],
            index: &index,
            state: &state,
            mode: WalkMode::Fast,
        };
        assert!(member(
            &schema,
            &Value::Json(py, &json),
            &mut Frame::new(&mut Vec::new(), &mut Vec::new(), ctx)
        ));
        assert!(holds(py, &schema, &list_of(py, vec![1, 2]), &[], &[]));

        let bad = JsonValue::Array(std::sync::Arc::new(vec![JsonValue::Str("x".into())]));
        assert!(!member(
            &schema,
            &Value::Json(py, &bad),
            &mut Frame::new(&mut Vec::new(), &mut Vec::new(), ctx)
        ));
    });
}

/// The scalar loop and the walk admit the same values.
///
/// `scalar_admits` states the scalar rules a second time so a homogeneous list
/// can test its elements without the walk's per-element bookkeeping -- the
/// difference between the two paths is 70% of a list of integers. Two
/// statements of one rule is how a value comes to be decided two ways, so this
/// asks both about every scalar schema and every kind of value the walk can be
/// handed, and requires the same answer.
#[test]
fn the_scalar_loop_and_the_walk_admit_the_same_values() {
    Python::initialize();
    Python::attach(|py| {
        let scalars = [
            Schema::ANYTHING,
            Schema::ANY,
            Schema::Nothing,
            Schema::NoneType,
            Schema::Bool,
            Schema::Int,
            Schema::Float,
            Schema::Str,
            Schema::Bytes,
        ];
        let values: Vec<Bound<'_, PyAny>> = vec![
            py.None().into_bound(py),
            PyBool::new(py, true).to_owned().into_any(),
            PyBool::new(py, false).to_owned().into_any(),
            0_i64.into_pyobject(py).expect("an int").into_any(),
            (-7_i64).into_pyobject(py).expect("an int").into_any(),
            PyFloat::new(py, 1.5).into_any(),
            PyString::new(py, "a").into_any(),
            PyBytes::new(py, b"a").into_any(),
            PyList::empty(py).into_any(),
            PyDict::new(py).into_any(),
        ];
        for schema in &scalars {
            let kind = scalar_of(schema).expect("every schema above is a scalar");
            for value in &values {
                let walked = holds(py, schema, value, &[], &[]);
                let looped = scalar_admits(kind, &Value::Py(value));
                assert_eq!(
                    walked, looped,
                    "the walk and the scalar loop disagree about {schema:?} and {value:?}"
                );
                assert_eq!(
                    root_scalar(schema, value),
                    Some(walked),
                    "the walk and the root's test disagree about {schema:?} and {value:?}"
                );
            }
        }
        // A schema the walk descends into is the walk's, at the root as anywhere.
        let none = py.None().into_bound(py);
        let list = Schema::list(SeqShape::homogeneous(Schema::Int));
        assert_eq!(root_scalar(&list, &none), None);
        // And the other direction: a schema the loop calls a scalar is one the
        // walk answers without descending, so nothing that needs a descent may
        // be named here.
        assert!(scalar_of(&Schema::list(SeqShape::homogeneous(Schema::Int))).is_none());
        assert!(scalar_of(&Schema::Literal(ConstIx::new(0))).is_none());
        assert!(scalar_of(&Schema::Instance(ClassIx::new(0))).is_none());
    });
}

/// A record open under `str: anything` -- the clause a `TypedDict` carries,
/// since the typing spec makes its keys strings -- is answered by its keys.
///
/// Reading a record by its declared keys is not a closed record's path alone:
/// scanned instead, every `TypedDict` value would have each key resolved by
/// name and asked of the clause, for a clause that admits any string. The keys
/// settle this record as they settle a closed one: every declared field is
/// probed, and a key to spare is admitted when it is a `str` and refuses the
/// record when it is not -- which no key need be resolved to say. The general
/// scan and the reading by keys must agree on every one of these, and `case`
/// asks both walks.
#[test]
fn a_typed_dict_shaped_record_answers_for_each_of_its_keys() {
    Python::attach(|py| {
        let field = |name: &str, schema, required| Field {
            name: name.into(),
            schema,
            required,
        };
        let any_str_key = MapClause {
            key: Schema::Str,
            value: Schema::ANYTHING,
        };
        let record = Schema::keyed_map(
            vec![
                field("a", Schema::Int, true),
                field("b", Schema::Str, false),
            ],
            vec![any_str_key],
        );
        let dict = |pairs: Vec<(Bound<'_, PyAny>, Bound<'_, PyAny>)>| {
            let value = PyDict::new(py);
            for (key, item) in pairs {
                value.set_item(key, item).expect("a fresh dict takes a key");
            }
            value.into_any()
        };
        let int = |n: i64| n.into_pyobject(py).expect("an int").into_any();
        let text = |s: &str| PyString::new(py, s).into_any();

        // Exactly the declared keys, and the optional one absent.
        case(py, &record, &dict(vec![(text("a"), int(1))]), true);
        case(
            py,
            &record,
            &dict(vec![(text("a"), int(1)), (text("b"), text("x"))]),
            true,
        );
        // A declared key's value is the field's business, not the clause's.
        case(py, &record, &dict(vec![(text("a"), text("x"))]), false);
        case(
            py,
            &record,
            &dict(vec![(text("a"), int(1)), (text("b"), int(2))]),
            false,
        );
        // A required key the value does not carry.
        case(py, &record, &dict(vec![(text("b"), text("x"))]), false);
        // A key to spare: admitted with any value when it is a string ...
        case(
            py,
            &record,
            &dict(vec![(text("a"), int(1)), (text("z"), int(2))]),
            true,
        );
        case(
            py,
            &record,
            &dict(vec![(text("a"), int(1)), (text("z"), list_of(py, vec![]))]),
            true,
        );
        // ... and refused, whatever its value, when it is not.
        case(
            py,
            &record,
            &dict(vec![(text("a"), int(1)), (int(3), int(2))]),
            false,
        );
    });
}

/// The same record over a JSON document, whose keys are strings by the
/// grammar: a key to spare is admitted outright, and the document is read
/// through the plan rather than searched once per field.
#[test]
fn a_typed_dict_shaped_record_reads_a_document_by_its_keys() {
    Python::attach(|py| {
        let field = |name: &str, schema, required| Field {
            name: name.into(),
            schema,
            required,
        };
        let record = Schema::keyed_map(
            vec![
                field("a", Schema::Int, true),
                field("b", Schema::Str, false),
            ],
            vec![MapClause {
                key: Schema::Str,
                value: Schema::ANYTHING,
            }],
        );
        for (entries, expected) in [
            (vec![("a", JsonValue::Int(1))], true),
            (
                vec![("a", JsonValue::Int(1)), ("b", JsonValue::Str("x".into()))],
                true,
            ),
            (vec![("a", JsonValue::Str("x".into()))], false),
            (vec![("b", JsonValue::Str("x".into()))], false),
            (
                vec![("a", JsonValue::Int(1)), ("z", JsonValue::Int(2))],
                true,
            ),
            // The last of a repeated key is the one the document means.
            (
                vec![("a", JsonValue::Str("x".into())), ("a", JsonValue::Int(1))],
                true,
            ),
        ] {
            let json = json_object(entries);
            assert_eq!(
                holds_json(py, &record, &json),
                expected,
                "{record:?} against {json:?}"
            );
        }
    });
}

/// A record with fields *and* a clause that reads a key is scanned, and the
/// scan answers every rule the reading by keys answers for a closed record.
///
/// The by-keys path is for a record whose keys settle it -- closed, or open
/// under a clause that admits any string. `{str: int}` beside declared fields
/// reads each undeclared key with its value, so the scan is the only walk such
/// a record takes, and the four rules must hold there: a declared key's value
/// is the field's business, a required key must be present, an undeclared key
/// is the clause's to admit or refuse, and a key of another type is refused.
#[test]
fn a_record_whose_clause_reads_a_key_is_scanned_for_every_rule() {
    Python::attach(|py| {
        let field = |name: &str, schema, required| Field {
            name: name.into(),
            schema,
            required,
        };
        let mixed = Schema::keyed_map(
            vec![
                field("a", Schema::Str, true),
                field("b", Schema::Int, false),
            ],
            vec![MapClause {
                key: Schema::Str,
                value: Schema::Int,
            }],
        );
        let dict = |pairs: Vec<(Bound<'_, PyAny>, Bound<'_, PyAny>)>| {
            let value = PyDict::new(py);
            for (key, item) in pairs {
                value.set_item(key, item).expect("a fresh dict takes a key");
            }
            value.into_any()
        };
        let int = |n: i64| n.into_pyobject(py).expect("an int").into_any();
        let text = |s: &str| PyString::new(py, s).into_any();

        // A declared field's value is the field's, not the clause's: `a` holds
        // a string the clause would refuse, and the record admits it.
        case(py, &mixed, &dict(vec![(text("a"), text("x"))]), true);
        case(py, &mixed, &dict(vec![(text("a"), int(1))]), false);
        case(
            py,
            &mixed,
            &dict(vec![(text("a"), text("x")), (text("b"), text("y"))]),
            false,
        );
        // The required key.
        case(py, &mixed, &dict(vec![(text("b"), int(1))]), false);
        // An undeclared key is the clause's: an int value is covered, a string
        // value is not, and a key that is not a string is not.
        case(
            py,
            &mixed,
            &dict(vec![(text("a"), text("x")), (text("k"), int(2))]),
            true,
        );
        case(
            py,
            &mixed,
            &dict(vec![(text("a"), text("x")), (text("k"), text("v"))]),
            false,
        );
        case(
            py,
            &mixed,
            &dict(vec![(text("a"), text("x")), (int(3), int(2))]),
            false,
        );

        // A clause over keys of another type is read, not assumed: `int:
        // anything` admits an int key the string rule would refuse, and
        // refuses a string key it would admit. No frontend spells this
        // record -- a `TypedDict`'s keys are strings by the spec -- and the
        // walk decides it by what the clause says all the same.
        let int_keyed = Schema::keyed_map(
            vec![field("a", Schema::Str, true)],
            vec![MapClause {
                key: Schema::Int,
                value: Schema::ANYTHING,
            }],
        );
        case(
            py,
            &int_keyed,
            &dict(vec![(text("a"), text("x")), (int(3), text("v"))]),
            true,
        );
        case(
            py,
            &int_keyed,
            &dict(vec![(text("a"), text("x")), (text("k"), text("v"))]),
            false,
        );
    });
}

/// The rows `a_parsed_object_reads_its_repeats_alike_at_every_width` asks of a
/// clause at one width: `width` entries whose values `good` makes hold, one
/// more of `bad` is refused, and a repeated key is the last one the document
/// means, both ways round, so the earlier entry decides nothing.
fn assert_repeats_at_width(
    py: Python<'_>,
    schema: &Schema,
    names: &[String],
    width: usize,
    good: &dyn Fn() -> JsonValue<'static>,
    bad: &dyn Fn() -> JsonValue<'static>,
) {
    let filler = || -> Vec<(&str, JsonValue<'_>)> {
        names
            .iter()
            .take(width)
            .map(|name| (name.as_str(), good()))
            .collect()
    };
    assert!(
        holds_json(py, schema, &json_object(filler())),
        "width {width}"
    );
    let mut wrong = filler();
    wrong.push(("bad", bad()));
    assert!(
        !holds_json(py, schema, &json_object(wrong)),
        "width {width}"
    );
    let mut last_wins = filler();
    last_wins.push(("r", bad()));
    last_wins.push(("r", good()));
    assert!(
        holds_json(py, schema, &json_object(last_wins)),
        "width {width}"
    );
    let mut last_loses = filler();
    last_loses.push(("r", good()));
    last_loses.push(("r", bad()));
    assert!(
        !holds_json(py, schema, &json_object(last_loses)),
        "width {width}"
    );
}

/// Both readings of a parsed object's undeclared keys answer alike.
///
/// A narrow object is covered where it lies -- an entry is the one the document
/// means exactly when no entry after it repeats its key -- and a wide one
/// collapses to a table of last values first, because the look forward is
/// quadratic. They are one question asked two ways, so the boundary between
/// them may show in what a walk costs and never in what it answers.
///
/// The rows run either side of `SMALL_OBJECT` and cross it, because that is the
/// only way a bound can be held: a suite that asks one width cannot tell the
/// bound from a constant, and one that never repeats a key cannot tell the look
/// forward from a walk that ignores repeats.
///
/// A narrow object's declared entries come from the record's reading, so the
/// declared rows are asked of two records: one that searches the object for
/// each field and one wider than `SMALL_OBJECT` that resolves the object's keys
/// through its plan. A declared key repeated is passed over in each, the
/// earlier entry as a repeat and the last as the field's.
///
/// A clause whose value is no scalar is read by a loop of its own where the
/// object is narrow, so its rows are asked of `dict[str, list[int]]` too.
#[test]
fn a_parsed_object_reads_its_repeats_alike_at_every_width() {
    Python::attach(|py| {
        let mapping = Schema::KeyedMap {
            fields: Vec::new().into(),
            defaults: vec![MapClause {
                key: Schema::Str,
                value: Schema::Int,
            }]
            .into(),
        };
        let lists = Schema::KeyedMap {
            fields: Vec::new().into(),
            defaults: vec![MapClause {
                key: Schema::Str,
                value: Schema::list(SeqShape::homogeneous(Schema::Int)),
            }]
            .into(),
        };
        // An open record whose one field takes a string the clause refuses.
        let open = Schema::keyed_map(
            vec![field("d", Schema::Str, false)],
            vec![MapClause {
                key: Schema::Str,
                value: Schema::Int,
            }],
        );
        // The same field among enough others that the record takes its plan.
        let planned = Schema::keyed_map(
            std::iter::once(field("d", Schema::Str, false))
                .chain((0..SMALL_OBJECT).map(|i| field(&format!("p{i}"), Schema::Str, false)))
                .collect(),
            vec![MapClause {
                key: Schema::Str,
                value: Schema::Int,
            }],
        );
        let names: Vec<String> = (0..24).map(|i| format!("k{i}")).collect();
        let filler = |width: usize| -> Vec<(&str, JsonValue<'_>)> {
            names
                .iter()
                .take(width)
                .map(|name| (name.as_str(), JsonValue::Int(1)))
                .collect()
        };

        // Every width either side of the bound, and across it.
        for width in [0, 1, 2, 7, 8, 9, 10, 24] {
            assert_repeats_at_width(py, &mapping, &names, width, &|| JsonValue::Int(1), &|| {
                JsonValue::Str("a".into())
            });
            // The same rows of a clause whose value is walked rather than
            // tested: an array of integers, refused for a string in it.
            assert_repeats_at_width(
                py,
                &lists,
                &names,
                width,
                &|| JsonValue::Array(Arc::new(vec![JsonValue::Int(1)])),
                &|| JsonValue::Array(Arc::new(vec![JsonValue::Str("a".into())])),
            );

            // A key a field declares is the field's, never the clause's, first
            // or last, and repeated.
            for record in [&open, &planned] {
                let mut declared = filler(width);
                declared.push(("d", JsonValue::Str("a".into())));
                assert!(
                    holds_json(py, record, &json_object(declared)),
                    "width {width}"
                );
                let mut first = vec![("d", JsonValue::Str("a".into()))];
                first.extend(filler(width));
                assert!(holds_json(py, record, &json_object(first)), "width {width}");
                let mut repeated = filler(width);
                repeated.push(("d", JsonValue::Str("a".into())));
                repeated.push(("d", JsonValue::Str("b".into())));
                assert!(
                    holds_json(py, record, &json_object(repeated)),
                    "width {width}"
                );
                let mut misdeclared = filler(width);
                misdeclared.push(("d", JsonValue::Int(1)));
                assert!(
                    !holds_json(py, record, &json_object(misdeclared)),
                    "width {width}"
                );
            }
        }
    });
}

/// A length bound on a parsed object counts the keys of the dict `json.loads`
/// builds from it: a key the document repeats is one key.
///
/// The count is taken where the object lies, by the two readings its undeclared
/// keys are found with, so the rows run either side of `SMALL_OBJECT` and across
/// it. Key `i` is written `i % 3 + 1` times, its repeats adjacent in one
/// document and apart in the other, so a count of the entries a later one
/// repeats, or of the repeats themselves, is not the dict's length. Each bound
/// is held at that length, one under it and one over it.
#[test]
fn a_length_bound_counts_a_parsed_objects_keys_at_every_width() {
    Python::attach(|py| {
        let mapping = Schema::KeyedMap {
            fields: Vec::new().into(),
            defaults: vec![MapClause {
                key: Schema::Str,
                value: Schema::Int,
            }]
            .into(),
        };
        let bounded = |bound| Schema::refine(mapping.clone(), vec![bound]);
        let empty = json_object(Vec::new());
        assert!(holds_json(py, &bounded(Constraint::MaxLen(0)), &empty));
        assert!(!holds_json(py, &bounded(Constraint::MinLen(1)), &empty));

        let names: Vec<String> = (0..24).map(|i| format!("k{i}")).collect();
        for width in [1, 2, 3, 4, 5, 8, 12, 24] {
            let written = |i: usize| i % 3 + 1;
            let adjacent = json_object(
                (0..width)
                    .flat_map(|i| (0..written(i)).map(move |_| i))
                    .map(|i| (names[i].as_str(), JsonValue::Int(1)))
                    .collect(),
            );
            let apart = json_object(
                (0..3)
                    .flat_map(|round| (0..width).filter(move |i| written(*i) > round))
                    .map(|i| (names[i].as_str(), JsonValue::Int(1)))
                    .collect(),
            );
            for document in [&adjacent, &apart] {
                let built = Value::Json(py, document)
                    .to_python()
                    .and_then(|dict| dict.len())
                    .expect("a parsed object builds a dict");
                assert_eq!(built, width, "the dict holds each key once");
                for (bound, holds) in [
                    (Constraint::MinLen(width), true),
                    (Constraint::MaxLen(width), true),
                    (Constraint::MinLen(width + 1), false),
                    (Constraint::MaxLen(width - 1), false),
                ] {
                    assert_eq!(
                        holds_json(py, &bounded(bound.clone()), document),
                        holds,
                        "width {width}, {bound:?}"
                    );
                }
            }
        }
    });
}

/// A refinement of a parsed value builds the object `json.loads` would give and
/// asks it every constraint, unless each constraint is a length bound its
/// container was asked before its elements.
///
/// The rows are the ones a reading that built too little would admit: a
/// string, whose length is not a container's, an integer under an order bound,
/// and a list whose predicate its length bound does not answer.
#[test]
fn a_parsed_value_is_built_for_a_constraint_its_container_did_not_ask() {
    Python::attach(|py| {
        let pool = vec![
            PyInt::new(py, 5i64).into_any().unbind(),
            py.get_type::<PyBool>().into_any().unbind(),
        ];
        let ints = || Schema::list(SeqShape::homogeneous(Schema::Int));
        let array = |items: Vec<JsonValue<'static>>| JsonValue::Array(Arc::new(items));

        let sized = Schema::refine(Schema::Str, vec![Constraint::MinLen(2)]);
        assert!(!holds_json_over(
            py,
            &sized,
            &JsonValue::Str("a".into()),
            &pool
        ));
        assert!(holds_json_over(
            py,
            &sized,
            &JsonValue::Str("ab".into()),
            &pool
        ));

        let at_least = Schema::refine(Schema::Int, vec![Constraint::Ge(OperandIx::new(0))]);
        assert!(!holds_json_over(py, &at_least, &JsonValue::Int(4), &pool));
        assert!(holds_json_over(py, &at_least, &JsonValue::Int(5), &pool));

        // `bool` refuses the empty list the length bound admits.
        let truthy = Schema::refine(
            ints(),
            vec![Constraint::MaxLen(2), Constraint::Predicate(PredIx::new(1))],
        );
        assert!(!holds_json_over(py, &truthy, &array(Vec::new()), &pool));
        assert!(holds_json_over(
            py,
            &truthy,
            &array(vec![JsonValue::Int(1)]),
            &pool
        ));
        assert!(!holds_json_over(
            py,
            &truthy,
            &array(vec![JsonValue::Int(1); 3]),
            &pool
        ));

        // Length bounds alone are answered before the elements, both ways.
        let bounded = Schema::refine(ints(), vec![Constraint::MinLen(1), Constraint::MaxLen(2)]);
        assert!(!holds_json_over(py, &bounded, &array(Vec::new()), &pool));
        assert!(holds_json_over(
            py,
            &bounded,
            &array(vec![JsonValue::Int(1)]),
            &pool
        ));
        assert!(!holds_json_over(
            py,
            &bounded,
            &array(vec![JsonValue::Int(1), JsonValue::Str("x".into())]),
            &pool
        ));
    });
}

/// The key a violation points at, so a row reads as the field it means.
fn at(violation: &Violation) -> String {
    match violation.path.first() {
        Some(PathSegment::Key(name)) => name.to_string(),
        other => format!("{other:?}"),
    }
}

/// The explaining walk resumes where the deciding walk stopped, and reports the
/// same thing as one that starts over.
///
/// A record that fails is walked twice, and the second walk skips the fields the
/// first one passed -- they matched, so they have no violation to report, and a
/// probe through the interpreter is the dear half of reading one. What must not
/// change is the report, so every row here is asserted against the whole
/// violation list rather than against its length: a resumption that lost a
/// field would drop a violation, and one that lost the *count* it carries would
/// send a complete record to a scan that finds nothing.
///
/// The positions matter and the names do not resemble them: `Schema::keyed_map`
/// sorts fields by name, so a record of `f0..f9` is walked
/// `f0 f1 f2 ... f9` while one of `f0..f11` is walked `f0 f1 f10 f11 f2 ...`.
/// Every row below states the position it means.
#[test]
fn an_explaining_walk_resumes_where_the_deciding_one_stopped() {
    Python::attach(|py| {
        let named = |count: usize, required: bool| -> Vec<Field> {
            (0..count)
                .map(|i| field(&format!("f{i}"), Schema::Int, required))
                .collect()
        };
        // Ten fields, so the name order and the position order agree.
        let fields = named(10, true);
        let schema = Schema::keyed_map(fields.clone(), Vec::new());
        let state = WalkState::new();
        let index = build_index(py, &schema, &[], &[]);
        let explain = || Ctx {
            pool: &[],
            defs: &[],
            index: &index,
            state: &state,
            mode: WalkMode::Explain,
        };
        let report = |value: &Bound<'_, PyDict>| {
            let mut out = Vec::new();
            let held = member(
                &schema,
                &Value::Py(value.as_any()),
                &mut Frame::new(&mut Vec::new(), &mut out, explain()),
            );
            (held, out)
        };
        let whole = |wrong: Option<(&str, &str)>, drop: Option<&str>| {
            let value = PyDict::new(py);
            for i in 0..10 {
                value
                    .set_item(format!("f{i}"), i)
                    .expect("a fresh dict of small ints always builds");
            }
            if let Some((key, text)) = wrong {
                value.set_item(key, text).expect("replacing a key succeeds");
            }
            if let Some(key) = drop {
                value
                    .del_item(key)
                    .expect("deleting a present key succeeds");
            }
            value
        };

        // A refusal at the last position: nine fields are skipped and the tenth
        // is the whole report.
        let (held, late) = report(&whole(Some(("f9", "not an int")), None));
        assert!(!held);
        assert_eq!(late.len(), 1, "{late:?}");
        assert_eq!(at(&late[0]), "f9");

        // A refusal at the first position: nothing is skipped, and the nine
        // fields after it are read by the explaining walk itself.
        let (held, early) = report(&whole(Some(("f0", "not an int")), None));
        assert!(!held);
        assert_eq!(early.len(), 1, "{early:?}");
        assert_eq!(at(&early[0]), "f0");

        // Two wrong fields either side of the resumption: the report carries
        // both, in declared order, which is what a walk that resumed at the
        // first would lose.
        let two = whole(Some(("f2", "not an int")), None);
        two.set_item("f7", "not an int")
            .expect("replacing succeeds");
        let (held, both) = report(&two);
        assert!(!held);
        assert_eq!(both.len(), 2, "{both:?}");
        assert_eq!(at(&both[0]), "f2");
        assert_eq!(at(&both[1]), "f7");

        // A required key missing: the deciding walk refuses at its position and
        // the explaining walk reports it as missing rather than as a mismatch.
        let (held, absent) = report(&whole(None, Some("f4")));
        assert!(!held);
        assert_eq!(absent.len(), 1, "{absent:?}");
        assert_eq!(at(&absent[0]), "f4");

        // An undeclared key, so the deciding walk reads every field, finds each
        // one matching, and refuses on the count alone. The explaining walk then
        // resumes past *all* of them, and the count it resumes with is what lets
        // it reach the scan that names the extra key rather than reporting
        // nothing and calling the value mutated.
        let extra = whole(None, None);
        extra.set_item("surplus", 1).expect("adding a key succeeds");
        let (held, spare) = report(&extra);
        assert!(!held);
        assert_eq!(spare.len(), 1, "{spare:?}");
        assert_eq!(at(&spare[0]), "surplus");

        // A wrong field *and* undeclared keys: the count the resumption carries
        // must be the count the deciding walk had, exactly. Too high by any
        // amount and the explaining walk can read the record as holding exactly
        // its own keys, skip the scan, and never name the extra ones.
        //
        // One extra key catches a count too high by one and two catches one too
        // high by two, because what the early return compares is a *sum*: a
        // count wrong by `n` fires it on a record carrying `n` undeclared keys
        // and misses on every other. So the row asks both rather than one.
        for extras in 1..=2 {
            let crowded = whole(Some(("f5", "not an int")), None);
            for spare in 0..extras {
                crowded
                    .set_item(format!("surplus{spare}"), 1)
                    .expect("adding a key succeeds");
            }
            let (held, reported) = report(&crowded);
            assert!(!held);
            let named: Vec<String> = reported.iter().map(at).collect();
            assert_eq!(named.len(), 1 + extras, "{extras} extra: {named:?}");
            assert_eq!(named[0], "f5", "{named:?}");
            for spare in 0..extras {
                assert!(
                    named.contains(&format!("surplus{spare}")),
                    "{extras} extra: {named:?}"
                );
            }
        }
    });
}

/// An explaining walk of a record reports what each field walked alone at its
/// key reports: the same violations, in the same order, in the full report and
/// fail-fast, and at the walk's bound.
///
/// The fields from the one the deciding walk refused on are read by the
/// explaining walk, and one it would admit without recording anything -- a
/// scalar that passes its test, a union of scalars one of whose tests does --
/// is answered by the test, with no location pushed and no `member` dispatch.
/// The general reading is `member` on each field's value at the field's key,
/// one level below the record, which is what the explaining walk did with every
/// field before. The bound separates the two readings: a record walked with one
/// level left has none for its fields, so each is refused at the bound, and a
/// quiet admission that did not read the level would pass a scalar the walk
/// refuses.
#[test]
fn a_record_explains_each_field_as_the_field_walked_at_its_key() {
    Python::attach(|py| {
        let nullable = Schema::union([Schema::Int, Schema::NoneType]);
        let of_ints = Schema::list(SeqShape::homogeneous(Schema::Int));
        // Named in the order `Schema::keyed_map` sorts them into, so the
        // position each row means is the order written.
        let fields = vec![
            field("a0", Schema::Int, true),
            field("a1", Schema::Int, true),
            field("a2", nullable.clone(), true),
            field("a3", Schema::Str, true),
            field("a4", nullable, true),
            field("a5", of_ints.clone(), true),
            field("a6", of_ints, true),
            field("a7", Schema::Float, false),
        ];
        let schema = Schema::keyed_map(fields.clone(), Vec::new());
        // `a0` is refused first, so the explaining walk reads every field;
        // `a1`, `a2` and `a7` pass by their tests, `a5` by its walk, and `a3`,
        // `a4` and `a6` fail.
        let value = py
            .eval(
                c"{'a0': 'x', 'a1': 1, 'a2': None, 'a3': 3, 'a4': 'y', \
                  'a5': [1, 2], 'a6': [1, 'z'], 'a7': 1.5}",
                None,
                None,
            )
            .expect("the value evaluates");
        let dict = value.cast::<PyDict>().expect("the value is a dict");
        let index = build_index(py, &schema, &[], &[]);
        let said = |violations: &[Violation]| -> Vec<(String, Vec<PathSegment>, String, String)> {
            violations
                .iter()
                .map(|v| {
                    (
                        v.code.to_owned(),
                        v.path.clone(),
                        v.expected.clone(),
                        v.value_summary.clone(),
                    )
                })
                .collect()
        };
        for mode in [WalkMode::Explain, WalkMode::ExplainFailFast] {
            for depth in [0, MAX_WALK_DEPTH - 1] {
                let state = WalkState::new();
                let ctx = Ctx {
                    pool: &[],
                    defs: &[],
                    index: &index,
                    state: &state,
                    mode,
                };
                state.depth.set(depth);
                let mut whole = Vec::new();
                let held = member(
                    &schema,
                    &Value::Py(&value),
                    &mut Frame::new(&mut Vec::new(), &mut whole, ctx),
                );
                assert!(!held, "{mode:?} at {depth}");
                let apart = WalkState::new();
                apart.depth.set(depth + 1);
                let mut each = Vec::new();
                for field in &fields {
                    let item = dict
                        .get_item(&*field.name)
                        .expect("a lookup by a str key does not raise")
                        .expect("every field is present");
                    let mut path = vec![PathSegment::Key(Arc::clone(&field.name))];
                    member(
                        &field.schema,
                        &Value::Py(&item),
                        &mut Frame::new(
                            &mut path,
                            &mut each,
                            Ctx {
                                state: &apart,
                                ..ctx
                            },
                        ),
                    );
                    if mode == WalkMode::ExplainFailFast && !each.is_empty() {
                        break;
                    }
                }
                assert!(each.len() >= 4 || mode == WalkMode::ExplainFailFast);
                assert_eq!(said(&whole), said(&each), "{mode:?} at {depth}");
            }
        }
    });
}

/// The count a resumption carries is the count the deciding walk had, and an
/// absent optional field is not in it.
///
/// The resumption hands over two numbers, and the second is the one that is easy
/// to lose: how many declared keys had been *found*. That count is what lets a
/// record holding exactly its own keys skip the scan for undeclared ones, so a
/// resumption that over-counted would send a complete record to a scan, and one
/// that under-counted would let an extra key through unreported. An optional
/// field the value does not carry is the case that separates them: the deciding
/// walk passes it without counting it.
#[test]
fn a_resumption_carries_the_count_the_deciding_walk_had() {
    Python::attach(|py| {
        let state = WalkState::new();
        let mixed = vec![
            field("a", Schema::Int, false),
            field("b", Schema::Int, true),
            field("c", Schema::Int, true),
        ];
        let small = Schema::keyed_map(mixed, Vec::new());
        let small_index = build_index(py, &small, &[], &[]);
        let value = PyDict::new(py);
        value.set_item("b", 1).expect("a fresh dict builds");
        value
            .set_item("c", "not an int")
            .expect("a fresh dict builds");
        let mut out = Vec::new();
        let held = member(
            &small,
            &Value::Py(value.as_any()),
            &mut Frame::new(
                &mut Vec::new(),
                &mut out,
                Ctx {
                    pool: &[],
                    defs: &[],
                    index: &small_index,
                    state: &state,
                    mode: WalkMode::Explain,
                },
            ),
        );
        assert!(!held);
        assert_eq!(out.len(), 1, "{out:?}");
        assert_eq!(at(&out[0]), "c");
    });
}

/// A resumption is refused where the value changed size between the two walks.
///
/// The deciding walk runs the schema against each field, and a field's schema
/// can run Python -- a predicate here, an `__eq__` or an `__instancecheck__` in
/// general -- which can change the dict it is being read out of. The resumption
/// then names a position in a value that no longer exists, so it is guarded by
/// the entry count, which is the same guard the deciding walk applies to itself
/// before answering.
///
/// Without the guard the explaining walk skips fields of a value it never read,
/// and reports about a dict that has moved on. With it, the two walks disagree,
/// nothing is found, and the walk says the value changed -- which is the true
/// report and the one a caller can act on.
#[test]
fn a_value_that_changes_size_between_the_walks_is_not_resumed() {
    Python::attach(|py| {
        // A predicate that deletes a key the first time it is asked, so the
        // dict shrinks while the deciding walk is part way through it.
        let module = PyModule::from_code(
            py,
            std::ffi::CString::new(
                "seen = []\n\
                 def drops(x):\n\
                 \x20   if not seen:\n\
                 \x20       seen.append(x)\n\
                 \x20       target.pop('d', None)\n\
                 \x20       target['a'] = 'not an int'\n\
                 \x20   return True\n",
            )
            .expect("no interior nul")
            .as_c_str(),
            std::ffi::CString::new("drops.py")
                .expect("no interior nul")
                .as_c_str(),
            std::ffi::CString::new("drops")
                .expect("no interior nul")
                .as_c_str(),
        )
        .expect("the module compiles");

        let value = PyDict::new(py);
        for key in ["a", "b", "c", "d"] {
            value.set_item(key, 1).expect("a fresh dict builds");
        }
        module
            .setattr("target", &value)
            .expect("the module takes the dict to change");
        let drops = module.getattr("drops").expect("drops");
        let pool = vec![drops.unbind()];

        let guarded = Schema::Refine {
            base: Arc::new(Schema::Int),
            constraints: vec![Constraint::Predicate(PredIx::new(0))].into(),
        };
        // Fields are walked in name order. `b` runs the predicate, which drops
        // `d` -- changing the size -- and spoils `a`, which the deciding walk
        // has already passed. `c` is fine, `d` is now missing, so the deciding
        // walk refuses at `d` and would hand over a resumption naming a value
        // that no longer exists.
        let schema = Schema::keyed_map(
            vec![
                field("a", Schema::Int, true),
                field("b", guarded, true),
                field("c", Schema::Int, true),
                field("d", Schema::Int, true),
            ],
            Vec::new(),
        );
        let state = WalkState::new();
        let index = build_index(py, &schema, &[], &[]);
        let mut out = Vec::new();
        let held = member(
            &schema,
            &Value::Py(value.as_any()),
            &mut Frame::new(
                &mut Vec::new(),
                &mut out,
                Ctx {
                    pool: &pool,
                    defs: &[],
                    index: &index,
                    state: &state,
                    mode: WalkMode::Explain,
                },
            ),
        );
        assert!(!held, "a value that lost a required key is not a member");
        // Read for itself, the value now fails at `a` as well as at `d`. A walk
        // that trusted the resumption would skip `a` -- passed against a value
        // that has since changed -- and report only what came after it.
        let named: Vec<String> = out.iter().map(at).collect();
        assert!(named.contains(&"a".to_owned()), "{named:?}");
        assert!(named.contains(&"d".to_owned()), "{named:?}");
    });
}

/// A lone clause governs a parsed object's keys by its value alone only where
/// its key schema admits every key there could be.
///
/// A parsed JSON object's keys are strings by construction, so a single clause
/// keyed by `str` -- or by anything -- answers the key half of the coverage
/// question before it is asked, and the walk reads only the values. The whole
/// reading rests on that guard: a clause keyed by anything *else* governs some
/// keys and not others, so each key must be asked of the clause as a whole.
///
/// Read as always true, the value half alone would admit a key no clause covers.
/// A clause keyed by `int` is the sharpest case, since a parsed key is never an
/// integer: it covers nothing, so an object carrying any key at all is refused,
/// and a walk that skipped the key would accept every one of them.
///
/// This is an interpreter-backed row on purpose. The rows that first held this
/// reading are in the Python suite, which the mutation sweep cannot observe, so
/// a nightly full-file sweep read both of the guard's mutants as new survivors.
#[test]
fn a_clause_reads_a_parsed_object_by_value_alone_only_where_its_key_admits_every_key() {
    Python::attach(|py| {
        let mapping = |key: Schema| Schema::KeyedMap {
            fields: Vec::new().into(),
            defaults: vec![MapClause {
                key,
                value: Schema::Int,
            }]
            .into(),
        };
        let one = json_object(vec![("a", JsonValue::Int(1))]);
        let empty = json_object(Vec::new());

        // A clause keyed by `str` admits every key a parsed object can carry, so
        // the values decide and this one holds.
        assert!(holds_json(py, &mapping(Schema::Str), &one));
        assert!(!holds_json(
            py,
            &mapping(Schema::Str),
            &json_object(vec![("a", JsonValue::Str("x".into()))])
        ));

        // A clause keyed by `int` admits none of them: a parsed key is a string,
        // so nothing covers `"a"` and the object is refused. An object with no
        // keys has nothing to cover and holds.
        assert!(
            !holds_json(py, &mapping(Schema::Int), &one),
            "a clause that covers no key of this object cannot admit it"
        );
        assert!(holds_json(py, &mapping(Schema::Int), &empty));

        // The same for another kind sharing no value with a string, so the
        // guard is held by more than one witness.
        assert!(!holds_json(py, &mapping(Schema::Bool), &one));
        assert!(holds_json(py, &mapping(Schema::Bool), &empty));
    });
}

#[test]
fn a_tuple_subclass_is_walked_over_the_elements_it_holds() {
    // `PyTuple_Size` reads the storage on CPython and goes through the object's
    // own `__len__` on PyPy's `cpyext`, so a subclass that overrides it answers
    // the C accessor with whatever it likes -- and a walk that indexed against
    // that read past the end of the allocation and took the process down. The
    // walk reads the base type's own slot instead, and the rows below are the
    // answers that reading has to give: the elements the value holds, on every
    // interpreter, whatever the subclass reports for its own length.
    Python::attach(|py| {
        let module = PyModule::from_code(
            py,
            std::ffi::CString::new(
                "class Lying(tuple):\n\
                 \x20   def __len__(self):\n\
                 \x20       return 10\n",
            )
            .expect("no interior nul")
            .as_c_str(),
            std::ffi::CString::new("lying.py")
                .expect("no interior nul")
                .as_c_str(),
            std::ffi::CString::new("lying")
                .expect("no interior nul")
                .as_c_str(),
        )
        .expect("the module compiles");
        let lying = |items: Vec<i64>| {
            module
                .getattr("Lying")
                .expect("the class")
                .call1((PyTuple::new(py, items).expect("a tuple builds"),))
                .expect("the subclass builds")
        };

        let one_int = lying(vec![1]);
        let ints = Schema::tuple(SeqShape::homogeneous(Schema::Int));
        let strs = Schema::tuple(SeqShape::homogeneous(Schema::Str));
        assert!(
            holds(py, &ints, &one_int, &[], &[]),
            "one int, and it is one"
        );
        assert!(!holds(py, &strs, &one_int, &[], &[]), "and it is not a str");

        // The arity is the storage's too: one element is not two.
        let exactly_one = Schema::tuple(SeqShape::fixed([Schema::Int]));
        let exactly_two = Schema::tuple(SeqShape::fixed([Schema::Int, Schema::Int]));
        assert!(holds(py, &exactly_one, &one_int, &[], &[]));
        assert!(!holds(py, &exactly_two, &one_int, &[], &[]));

        // And a copy that cannot be made is a value the walk could not read,
        // which is not the same as a value it decided against: the elements
        // here are readable, so every row above is an answer rather than a
        // refusal standing in for one.
        let two = lying(vec![1, 2]);
        assert!(holds(py, &exactly_two, &two, &[], &[]));
    });
}

#[test]
fn a_tuple_subclass_that_overrides_nothing_is_read_where_it_lies() {
    // The copy above exists for a subclass that answers the C accessor for
    // itself. A `NamedTuple` does not: it inherits `tuple.__len__`, so the
    // accessor reads its storage on every interpreter, as it does for an exact
    // tuple. Telling the two apart by `is_exact_instance_of` read the common
    // subclass as the rare one and copied every value; the walk asks whether
    // the type's `__len__` is the base's instead.
    //
    // The rows are membership, and the reading they pin is the *absence* of a
    // copy -- which no answer can show. What an answer shows is that the
    // cheaper path decides the same things, which is what makes it takeable.
    Python::attach(|py| {
        let module = PyModule::from_code(
            py,
            std::ffi::CString::new(
                "from typing import NamedTuple\n\
                 class Point(NamedTuple):\n\
                 \x20   x: int\n\
                 \x20   y: int\n\
                 class Widened(tuple):\n\
                 \x20   pass\n",
            )
            .expect("no interior nul")
            .as_c_str(),
            std::ffi::CString::new("inheriting.py")
                .expect("no interior nul")
                .as_c_str(),
            std::ffi::CString::new("inheriting")
                .expect("no interior nul")
                .as_c_str(),
        )
        .expect("the module compiles");

        let point = module
            .getattr("Point")
            .expect("the class")
            .call1((1i64, 2i64))
            .expect("the namedtuple builds");
        let two_ints = Schema::tuple(SeqShape::fixed([Schema::Int, Schema::Int]));
        assert!(
            holds(py, &two_ints, &point, &[], &[]),
            "two ints, and it is"
        );
        assert!(!holds(
            py,
            &Schema::tuple(SeqShape::fixed([Schema::Int])),
            &point,
            &[],
            &[]
        ));
        assert!(holds(
            py,
            &Schema::tuple(SeqShape::homogeneous(Schema::Int)),
            &point,
            &[],
            &[]
        ));
        assert!(!holds(
            py,
            &Schema::tuple(SeqShape::homogeneous(Schema::Str)),
            &point,
            &[],
            &[]
        ));

        // A bare subclass inherits the slot too, and is read the same way.
        let widened = module
            .getattr("Widened")
            .expect("the class")
            .call1((PyTuple::new(py, [1i64, 2, 3]).expect("a tuple builds"),))
            .expect("the subclass builds");
        assert!(holds(
            py,
            &Schema::tuple(SeqShape::homogeneous(Schema::Int)),
            &widened,
            &[],
            &[]
        ));
    });
}

/// A field is what the dict answers for its name, and a second key reaching the
/// name is a key the record does not declare.
///
/// `Plain("a") == Folded("A")` is `str`'s answer and `False`, so a dict holds both,
/// and each reaches `"a"`. Counted per key, the second pays for a required field no
/// key holds, and a record with a field of no value admits the dict.
#[test]
fn two_keys_reaching_one_name_read_one_field() {
    Python::attach(|py| {
        let module = PyModule::from_code(
            py,
            c"class Plain(str):\n\
              \x20   __slots__ = ()\n\
              class Folded(str):\n\
              \x20   __slots__ = ()\n\
              \x20   def __hash__(self):\n\
              \x20       return hash(self.lower())\n\
              \x20   def __eq__(self, other):\n\
              \x20       return isinstance(other, str) and self.lower() == other.lower()\n\
              class Collides(str):\n\
              \x20   __slots__ = ()\n\
              \x20   def __hash__(self):\n\
              \x20       return hash(\"a\")\n\
              \x20   def __eq__(self, other):\n\
              \x20       return self is other\n\
              def found_second(first, second):\n\
              \x20   held = {Collides(\"x\"): 0, Plain(\"a\"): first}\n\
              \x20   del held[next(iter(held))]\n\
              \x20   held[Folded(\"A\")] = second\n\
              \x20   return held\n",
            c"two_keys.py",
            c"two_keys",
        )
        .expect("the module compiles");
        let two_keys = |first: Bound<'_, PyAny>, second: Bound<'_, PyAny>| {
            let value = PyDict::new(py);
            let key = |class: &str, text: &str| {
                module
                    .getattr(class)
                    .expect("the class")
                    .call1((text,))
                    .expect("the subclass builds")
            };
            value
                .set_item(key("Plain", "a"), first)
                .expect("a fresh dict takes a key");
            value
                .set_item(key("Folded", "A"), second)
                .expect("the keys are unequal");
            assert_eq!(value.len(), 2, "both keys are held");
            value.into_any()
        };
        let one = || PyInt::new(py, 1i64).into_any();
        let field = |name: &str, schema: Schema| Field {
            name: name.into(),
            schema,
            required: true,
        };
        let clause = |key: Schema, value: Schema| MapClause { key, value };

        // No key is `b`, however many reach `a`.
        let needs_b = Schema::keyed_map(
            vec![field("a", Schema::Int), field("b", Schema::Int)],
            vec![clause(Schema::Str, Schema::Int)],
        );
        case(py, &needs_b, &two_keys(one(), one()), false);

        // The second entry is read by the clause and not by the field, so a value
        // the field refuses and the clause takes is admitted.
        let of_strings = Schema::keyed_map(
            vec![field("a", Schema::Int)],
            vec![clause(Schema::Str, Schema::Str)],
        );
        let text = PyString::new(py, "s").into_any();
        case(py, &of_strings, &two_keys(one(), text.clone()), true);
        case(py, &of_strings, &two_keys(text, one()), false);

        // One object under the two keys: the field reads one of them, and the
        // other is left to a clause that takes no `str`.
        let of_bytes = Schema::keyed_map(
            vec![field("a", Schema::Int)],
            vec![clause(Schema::Bytes, Schema::Int)],
        );
        let shared = one();
        case(py, &of_bytes, &two_keys(shared.clone(), shared), false);

        // A slot left by a deleted key puts the later key first along the probes,
        // so the lookup answers with the entry the scan reads second.
        let found_second = module
            .getattr("found_second")
            .expect("the function")
            .call1(("s", 1i64))
            .expect("the dict builds");
        let answered = found_second
            .get_item("a")
            .expect("a key reaches the name")
            .is_instance_of::<PyInt>();
        if answered {
            case(py, &of_strings, &found_second, true);
        }
    });
}

/// A record resolves a key the way the dict it reads does.
///
/// The declared names are interned and an exact `str` is compared by text. A
/// subclass carries the field's text and may still be a key of its own: a dict
/// reaches an entry by hash and then by equality, so a subclass that hashes
/// elsewhere, or that equals nothing, is not the field it spells. Reading it as
/// that field would admit a value the dict does not carry under the name.
#[test]
fn a_record_resolves_a_key_the_way_the_dict_does() {
    Python::attach(|py| {
        let module = PyModule::from_code(
            py,
            std::ffi::CString::new(
                "class Plain(str):\n\
                 \x20   __slots__ = ()\n\
                 class OtherHash(str):\n\
                 \x20   __slots__ = ()\n\
                 \x20   def __hash__(self):\n\
                 \x20       return 0\n\
                 class NeverEqual(str):\n\
                 \x20   __slots__ = ()\n\
                 \x20   __hash__ = str.__hash__\n\
                 \x20   def __eq__(self, other):\n\
                 \x20       return False\n",
            )
            .expect("no interior nul")
            .as_c_str(),
            std::ffi::CString::new("keys.py")
                .expect("no interior nul")
                .as_c_str(),
            std::ffi::CString::new("keys")
                .expect("no interior nul")
                .as_c_str(),
        )
        .expect("the module compiles");

        // An open record: a key the field lookup does not find falls to the
        // scan, which is where a key is read as the name it spells. A closed
        // record answers by count before the scan and never asks.
        let record = Schema::keyed_map(
            vec![Field {
                name: "a".into(),
                schema: Schema::Int,
                required: false,
            }],
            vec![MapClause {
                key: Schema::Str,
                value: Schema::Str,
            }],
        );
        let keyed = |class: &str| {
            let key = module
                .getattr(class)
                .expect("the class")
                .call1((PyString::new(py, "a"),))
                .expect("the subclass builds");
            let value = PyDict::new(py);
            value
                .set_item(key, PyInt::new(py, 1i64))
                .expect("a fresh dict takes a key");
            value.into_any()
        };

        // A faithful subclass is the field, and the field admits the integer
        // the clause would refuse.
        case(py, &record, &keyed("Plain"), true);
        // A key that hashes elsewhere is a key of its own: the field does not
        // govern it, the clause does, and the clause takes strings.
        case(py, &record, &keyed("OtherHash"), false);
        // The same for a key that equals nothing: the hash reaches the bucket
        // and the comparison refuses the entry.
        case(py, &record, &keyed("NeverEqual"), false);
    });
}

/// A key that reaches a declared name is that field, in every reading of the
/// record, whatever its type or its text.
///
/// A dict reaches an entry by hash and then by equality, so an object equal to
/// `"a"` and a `str` that spells `b` and compares as `a` are field `a` to it.
/// The scan, the reading by keys, the reading a `TypedDict`'s clause takes and
/// the scan with no plan to lean on are each asked, and `case` holds the
/// explaining walk to the same answer: a reading that disagreed would make the
/// explaining walk, which asks the dict, report a mutation of a value nothing
/// moved.
#[test]
fn a_key_reaching_a_name_is_that_field_in_every_reading() {
    Python::attach(|py| {
        let module = PyModule::from_code(
            py,
            std::ffi::CString::new(
                "class Equal:\n\
                 \x20   __slots__ = ()\n\
                 \x20   def __hash__(self):\n\
                 \x20       return hash('a')\n\
                 \x20   def __eq__(self, other):\n\
                 \x20       return other == 'a' or isinstance(other, Equal)\n\
                 class Elsewhere(str):\n\
                 \x20   __slots__ = ()\n\
                 \x20   def __hash__(self):\n\
                 \x20       return hash('a')\n\
                 \x20   def __eq__(self, other):\n\
                 \x20       return other == 'a'\n",
            )
            .expect("no interior nul")
            .as_c_str(),
            std::ffi::CString::new("reaching_keys.py")
                .expect("no interior nul")
                .as_c_str(),
            std::ffi::CString::new("reaching_keys")
                .expect("no interior nul")
                .as_c_str(),
        )
        .expect("the module compiles");
        let record = Schema::keyed_map(
            vec![field("a", Schema::Int, false)],
            vec![MapClause {
                key: Schema::Str,
                value: Schema::Str,
            }],
        );
        // A key that reaches the name is the field, of whatever type and text,
        // and the field takes the integer the clause refuses.
        let reaching = |name: &str, extra: bool| {
            let class = module.getattr(name).expect("the class");
            // `Elsewhere` is a string, and spells `b`.
            let key = if name == "Elsewhere" {
                class.call1(("b",))
            } else {
                class.call0()
            }
            .expect("the key builds");
            let value = PyDict::new(py);
            value
                .set_item(key, PyInt::new(py, 1i64))
                .expect("a fresh dict takes a key");
            if extra {
                value.set_item("b", "x").expect("and a string key");
            }
            value.into_any()
        };
        let closed = Schema::record(vec![field("a", Schema::Int, true)], Openness::Closed);
        let typed = Schema::keyed_map(
            vec![field("a", Schema::Int, true)],
            vec![MapClause {
                key: Schema::Str,
                value: Schema::ANYTHING,
            }],
        );
        for class in ["Equal", "Elsewhere"] {
            case(py, &record, &reaching(class, false), true);
            case(py, &closed, &reaching(class, false), true);
            case(py, &typed, &reaching(class, true), true);
            // A closed record refuses the undeclared string beside it, and the
            // explaining walk names that key rather than a mutation.
            let (held, violations) = explain(py, &closed, &reaching(class, true), &[], &[]);
            assert!(!held, "{class}");
            let codes: Vec<&str> = violations.iter().map(|v| v.code).collect();
            assert_eq!(codes, ["extra_forbidden"], "{class}");
        }

        // Without a plan the scan builds the names it compares a key against,
        // and answers as it does with one, in both modes.
        let empty = ValidatorIndex::default();
        for class in ["Equal", "Elsewhere"] {
            let value = reaching(class, false);
            for mode in [WalkMode::Fast, WalkMode::Explain] {
                let state = WalkState::new();
                let ctx = Ctx {
                    pool: &[],
                    defs: &[],
                    index: &empty,
                    state: &state,
                    mode,
                };
                let mut out = Vec::new();
                let held = member(
                    &record,
                    &Value::Py(&value),
                    &mut Frame::new(&mut Vec::new(), &mut out, ctx),
                );
                assert!(held && out.is_empty(), "{class} in {mode:?}: {out:?}");
            }
        }
        assert!(empty.records.is_empty());
    });
}

/// The scalar shortcut is for a shape whose every element is the same scalar.
///
/// A prefix fixes what its positions hold, so a shape carrying one is not that
/// shape: taking the shortcut over it would read the prefix positions against
/// the *tail's* element and refuse a value the shape admits.
#[test]
fn a_prefix_is_not_read_against_the_tail_it_precedes() {
    Python::attach(|py| {
        let prefixed = Schema::list(SeqShape::prefix_tail([Schema::Str], Schema::Int));
        let text = |s: &str| PyString::new(py, s).into_any();
        let int = |n: i64| PyInt::new(py, n).into_any();
        macro_rules! list {
            ($($item:expr),* $(,)?) => {
                PyList::new(py, [$($item),*]).expect("a list builds").into_any()
            };
        }

        // The prefix holds a string and the tail repeats ints.
        case(py, &prefixed, &list![text("a")], true);
        case(py, &prefixed, &list![text("a"), int(1), int(2)], true);
        // A value the shortcut would admit and the shape does not: every
        // element is an int, and the first position is not a string.
        case(py, &prefixed, &list![int(1), int(2)], false);
        // And one the shortcut would refuse and the shape admits is the row
        // above it: a string in the prefix, past the tail's element kind.
        case(py, &prefixed, &list![text("a"), text("b")], false);
    });
}

/// The scalar shortcut and the explaining walk agree at every depth.
///
/// The shortcut reads a homogeneous list of a scalar kind without opening a
/// level and the explaining walk opens one per element, so the level an element
/// sits at is taken in one reading and skipped in the other unless the shortcut
/// takes it too. At the walk's ceiling that is the difference between an answer
/// and a refusal, and the two readings are one answer or the library has two.
///
/// A fixpoint is what drives a walk that deep -- the schema depth bound stops a
/// spelled one long before -- and its branches carry the scalar-tailed list the
/// shortcut is for.
// SWEEP-SKIP: this case drives a union of two walked branches to the walk's
// depth bound, and a union decides such branches before it explains one, so a
// mutation that makes the deciding walk explain walks every level twice and
// the case runs without end. It stays in the test lane.
#[test]
fn the_two_readings_agree_at_the_walks_depth_bound() {
    Python::attach(|py| {
        // `mu X. [X, ...] & MinLen(1) | [int, ...] & MinLen(1)`
        let non_empty = |element: Schema| {
            Schema::refine(
                Schema::list(SeqShape::homogeneous(element)),
                vec![Constraint::MinLen(1)],
            )
        };
        let defs = [Schema::Union(
            vec![
                non_empty(Schema::Ref(DefIx::new(0))),
                non_empty(Schema::Int),
            ]
            .into(),
        )];
        let schema = Schema::Ref(DefIx::new(0));
        let nested = |levels: usize| {
            let mut value = PyInt::new(py, 1i64).into_any();
            for _ in 0..levels {
                value = PyList::new(py, [value]).expect("a list builds").into_any();
            }
            value
        };

        // `decide` holds the two readings to one answer, which is the property
        // under test; the value of that answer is the row beside it.
        for levels in [1, 8, 127, 128, 129, MAX_WALK_DEPTH + 1] {
            decide(py, &schema, &nested(levels), &[], &defs);
        }
        assert!(holds(py, &schema, &nested(1), &[], &defs));
        assert!(holds(py, &schema, &nested(8), &[], &defs));
        // Past the ceiling there is no level to open, and the answer is a
        // refusal rather than a reading taken without one.
        assert!(!holds(py, &schema, &nested(MAX_WALK_DEPTH + 1), &[], &defs));
    });
}

/// A union of no branch holds no value, which no walk answers from a first branch: the
/// deciding walks refuse, and the explaining one reports the refusal it gives.
#[test]
fn a_union_of_no_branch_refuses_every_value() {
    Python::attach(|py| {
        let none = Schema::Union(Vec::new().into());
        let value = PyInt::new(py, 1i64).into_any();
        assert!(!holds(py, &none, &value, &[], &[]));
        for mode in [WalkMode::Settle, WalkMode::Explain] {
            let (admitted, told) = explain_in(py, &none, &value, &[], &[], mode);
            assert!(!admitted);
            assert_eq!(told.len(), usize::from(mode.explains()));
        }
    });
}

/// A tuple is as long as its positions where it repeats nothing, and at least so where it
/// does, in the walk that decides and in the one that explains.
#[test]
fn a_tuple_has_the_length_its_positions_and_its_tail_give() {
    Python::attach(|py| {
        let of = |positions: usize, tail: Option<Schema>| {
            let prefix = vec![Schema::Int; positions];
            Schema::tuple(match tail {
                Some(tail) => SeqShape::prefix_tail(prefix, tail),
                None => SeqShape::fixed(prefix),
            })
        };
        let nullable = || Schema::union([Schema::Int, Schema::NoneType]);
        let lists = || Schema::list(SeqShape::homogeneous(Schema::Int));
        for positions in 0..3 {
            for held in 0..4_usize {
                let value = PyTuple::new(py, vec![1i64; held]).expect("a tuple builds");
                let fits = |schema: &Schema| decide(py, schema, value.as_any(), &[], &[]);
                assert_eq!(fits(&of(positions, None)), held == positions);
                for tail in [Schema::Int, nullable()] {
                    assert_eq!(fits(&of(positions, Some(tail))), held >= positions);
                }
                // No integer past the positions is a list of them.
                assert_eq!(fits(&of(positions, Some(lists()))), held == positions);
            }
        }
    });
}

/// A set subclass is walked over the members it holds, not the ones it yields.
///
/// A set has no positions, so it is read through an iterator -- and an iterator
/// is a slot a subclass may override. Walked through its own `__iter__`, one
/// that does would let `set[int]` admit a value whose storage holds a `str`: an
/// accept with no value under it, which is the one direction the contract
/// forbids. The base type's slot is asked instead, and the rows below are the
/// answers that reading has to give.
#[test]
fn a_set_subclass_is_walked_over_the_members_it_holds() {
    Python::attach(|py| {
        let module = PyModule::from_code(
            py,
            std::ffi::CString::new(
                "class LyingIter(set):\n\
                 \x20   def __iter__(self):\n\
                 \x20       return iter([1, 2, 3])\n\
                 class LyingLen(set):\n\
                 \x20   def __len__(self):\n\
                 \x20       return 9\n\
                 class Quiet(set):\n\
                 \x20   pass\n",
            )
            .expect("no interior nul")
            .as_c_str(),
            std::ffi::CString::new("lying_set.py")
                .expect("no interior nul")
                .as_c_str(),
            std::ffi::CString::new("lying_set")
                .expect("no interior nul")
                .as_c_str(),
        )
        .expect("the module compiles");
        let build = |name: &str, members: Vec<&str>| {
            module
                .getattr(name)
                .expect("the class")
                .call1((PySet::new(py, members).expect("a set builds"),))
                .expect("the subclass builds")
        };

        let ints = Schema::set(Schema::Int);
        let strs = Schema::set(Schema::Str);

        // The iterator says three integers; the storage holds one string, and
        // the storage is the value.
        let lying = build("LyingIter", vec!["a"]);
        case(py, &ints, &lying, false);
        case(py, &strs, &lying, true);

        // A length bound counts the storage for the same reason.
        let one = build("LyingLen", vec!["a"]);
        let at_least_three = Schema::refine(Schema::set(Schema::Str), vec![Constraint::MinLen(3)]);
        let at_most_one = Schema::refine(Schema::set(Schema::Str), vec![Constraint::MaxLen(1)]);
        case(py, &at_least_three, &one, false);
        case(py, &at_most_one, &one, true);

        // A subclass overriding neither slot is read where it lies, which is
        // what keeps the common subclass costing what a set costs.
        let quiet = build("Quiet", vec!["a"]);
        case(py, &strs, &quiet, true);
        case(py, &ints, &quiet, false);
    });
}

/// A list wide enough to be read from a snapshot decides what the in-place
/// scan decides, and reports a list that moved under the reading.
///
/// Past a width the scalar walk copies the list and reads the copy borrowed,
/// which is a second implementation of the same answer: it must accept what
/// the scan accepts, refuse what it refuses, and compare the count again
/// afterwards so a value that resized while it was read is reported rather
/// than answered for. The width is what selects it, so the rows are wide.
#[test]
fn a_wide_list_of_scalars_is_decided_the_same_read_from_a_copy() {
    Python::attach(|py| {
        let schema = Schema::list(SeqShape::homogeneous(Schema::Int));
        // Wider than the copy's floor, so this is the snapshot reading rather
        // than the scan the narrow rows above take.
        let wide = PyList::new(py, (0..64i64).collect::<Vec<_>>()).expect("builds");
        assert!(decide(py, &schema, &wide.clone().into_any(), &[], &[]));

        // One element of another kind, and the answer is the scan's.
        let spoiled = PyList::new(py, (0..64i64).collect::<Vec<_>>()).expect("builds");
        spoiled
            .set_item(40, PyString::new(py, "x"))
            .expect("set_item");
        assert!(!decide(py, &schema, &spoiled.into_any(), &[], &[]));
    });
}

/// A key a clause does not cover reports both halves of the mismatch, whatever
/// the record has already found.
///
/// A homogeneous mapping is two schemas, and an entry outside it can be
/// outside either: reporting only the key leaves a reader with a key that
/// looks right. The failure this pins is the report going quiet once anything
/// else has failed -- a declared field's mismatch is not a reason to stop
/// describing the entries beside it.
#[test]
fn a_clause_reports_the_value_it_refused_beside_a_field_that_already_failed() {
    Python::attach(|py| {
        let schema = Schema::keyed_map(
            vec![field("a", Schema::Int, true)],
            vec![MapClause {
                key: Schema::Str,
                value: Schema::Int,
            }],
        );
        let value = PyDict::new(py);
        value.set_item("a", PyString::new(py, "no")).expect("set");
        value.set_item("b", PyString::new(py, "nope")).expect("set");
        let value = value.into_any();

        let (ok, violations) = explain(py, &schema, &value, &[], &[]);
        assert!(!ok);
        // The declared field, then the undeclared entry's value: the key `b`
        // is a string and belongs, so what is left to say is about `"nope"`.
        assert_eq!(violations.len(), 2, "{violations:?}");
        assert_eq!(violations[0].location(), "a");
        assert_eq!(violations[1].location(), "b");
        assert_eq!(violations[1].code, "int_type");
    });
}

/// A branch's name follows a definition a bounded number of times, and says
/// the node's own kind past the bound.
///
/// A union that matched nothing names its branches, and a branch built by
/// `recursive` is a reference whose kind is the word `value`. Following the
/// definition gives a reader the set rather than the word, and following it
/// without a bound gives a definition naming another one a walk that does not
/// end. The bound is what makes both true at once, so it is pinned from both
/// sides: a chain shorter than it is followed to the end, and a chain one link
/// longer stops and names the reference.
#[test]
fn a_branch_label_follows_a_definition_to_a_bounded_depth() {
    Python::attach(|py| {
        // Two chains of references in one table. The first is one link longer
        // than the bound follows, the second one link shorter.
        let defs = vec![
            Schema::Ref(DefIx::new(1)),
            Schema::Ref(DefIx::new(2)),
            Schema::Ref(DefIx::new(3)),
            Schema::Ref(DefIx::new(4)),
            Schema::Int,
            Schema::Ref(DefIx::new(6)),
            Schema::Ref(DefIx::new(7)),
            Schema::Ref(DefIx::new(8)),
            Schema::Str,
        ];
        let schema =
            Schema::Union(vec![Schema::Ref(DefIx::new(0)), Schema::Ref(DefIx::new(5))].into());
        // A float belongs to neither end, and neither branch descends into it,
        // so the report is the summary that names them.
        let value = PyFloat::new(py, 1.5).into_any();
        let (ok, violations) = explain(py, &schema, &value, &[], &defs);
        assert!(!ok);
        assert_eq!(violations.len(), 1);
        assert_eq!(violations[0].code, "union_error");
        // The long chain stops at the reference it reached the bound on; the
        // short one arrives at the set and names it.
        assert_eq!(violations[0].expected, "one of: value, str");
    });
}

/// A union reports the branch whose *walk* stopped, rather than folding it
/// into "this value matched no branch".
///
/// A branch that raised inside a predicate has not said the value is outside
/// its set -- it has said the question was not answered -- and it fails at the
/// union's own location, which is where the summary would swallow it. The
/// sentence that says what to do about it is the only one the report has.
#[test]
fn a_union_reports_a_branch_whose_walk_stopped_rather_than_a_summary() {
    Python::attach(|py| {
        let module = PyModule::from_code(
            py,
            std::ffi::CString::new("def raises(x):\n\x20   raise ValueError('no')\n")
                .expect("no interior nul")
                .as_c_str(),
            std::ffi::CString::new("raiser.py")
                .expect("no interior nul")
                .as_c_str(),
            std::ffi::CString::new("raiser")
                .expect("no interior nul")
                .as_c_str(),
        )
        .expect("the module compiles");
        let pool = vec![module.getattr("raises").expect("raises").unbind()];
        let raising = Schema::Refine {
            base: Arc::new(Schema::ANYTHING),
            constraints: vec![Constraint::Predicate(PredIx::new(0))].into(),
        };
        let schema = Schema::Union(vec![raising, Schema::Int].into());
        // Neither branch descends: the predicate raises where it stands, and
        // the integer branch refuses the value itself.
        let value = PyString::new(py, "s").into_any();
        let (ok, violations) = explain(py, &schema, &value, &pool, &[]);
        assert!(!ok);
        assert_eq!(violations.len(), 1);
        assert_eq!(violations[0].code, "predicate_error");
        // And it says what the predicate raised, by its class and its text.
        assert_eq!(
            violations[0].expected,
            "a passing raises (raised ValueError: no)"
        );
        // A branch that descends is reported over one that stopped where the
        // union stands: it is the one the value came closer to.
        let raising = Schema::Refine {
            base: Arc::new(Schema::ANYTHING),
            constraints: vec![Constraint::Predicate(PredIx::new(0))].into(),
        };
        let ints = Schema::list(SeqShape::homogeneous(Schema::Int));
        let schema = Schema::Union(vec![raising, ints].into());
        let value = PyList::new(py, ["s"]).expect("a list").into_any();
        let (ok, violations) = explain(py, &schema, &value, &pool, &[]);
        assert!(!ok);
        assert_eq!(violations.len(), 1);
        assert_eq!(violations[0].location(), "[0]");
        assert_eq!(violations[0].expected, Schema::Int.expected());
    });
}

/// What a predicate returns that has still to run, and what it returns as an answer.
const UNFINISHED: &str = r#"
class Pending:
    def __await__(self): yield
class Weighed(Pending):
    def __bool__(self): return True
class Counted(Pending):
    def __len__(self): return 1
class Emptied(Pending):
    def __len__(self): return 0
class Awaited(float, Pending):
    pass
class Stepped:
    gi_frame = None
    def __iter__(self): return self
    def __next__(self): raise StopIteration
def stepped(value): return type("Row", (Stepped, type(value)), {})(value)
async def coroutine(): return False
async def stream(): yield False
kept = coroutine()
unfinished = [
    (kept, "coroutine"),
    (stream(), "async_generator"),
    ((x for x in ()), "generator"),
    (Pending(), "Pending"),
    (Stepped(), "Stepped"),
]
passing = [
    *map(stepped, [1, "x", [0], (0,), {0: 0}]),
    True, 1, -1.5, "x", b"x", [0], (0,), {0: 0}, {0}, 1j, object(), Pending, coroutine,
    map(int, ()), iter(()), iter([]), Weighed(), Counted(), Awaited(1),
]
failing = [False, 0, 0.0, "", b"", [], (), {}, set(), None, Emptied(), Awaited(0)]
def returning(answer):
    def check(value): return answer
    check.__qualname__ = "check"
    return check
"#;

/// A predicate says what the truth of its answer says, and one that returned a
/// computation still to run has said nothing: a coroutine, a generator, an async
/// generator and a `Future` are true of every value, so the walk stops there and
/// admits the value in neither the schema nor its complement. An awaitable with a
/// truth of its own and an iterator that is no generator are answers.
// THEORY: a-refinement-narrows-its-base
#[test]
fn a_computation_still_to_run_is_no_answer_of_a_predicate() {
    Python::attach(|py| {
        let module = helpers(py, UNFINISHED, "unfinished");
        let returning = module.getattr("returning").expect("defined");
        let value = PyInt::new(py, 1).into_any();
        let asked = |answer: &Bound<'_, PyAny>| {
            let predicate = returning.call1((answer,)).expect("a predicate");
            let pool = vec![predicate.unbind()];
            let schema = Schema::Refine {
                base: Arc::new(Schema::Int),
                constraints: vec![Constraint::Predicate(PredIx::new(0))].into(),
            };
            let outside = Schema::Complement(Arc::new(schema.clone()));
            let (ok, violations) = explain(py, &schema, &value, &pool, &[]);
            assert_eq!(ok, decide(py, &schema, &value, &pool, &[]), "{answer}");
            let outside = decide(py, &outside, &value, &pool, &[]);
            (ok, outside, violations)
        };
        let list = |name: &str| {
            module
                .getattr(name)
                .expect("defined")
                .cast_into::<PyList>()
                .expect("a list")
        };
        for pair in &list("unfinished") {
            let (answer, name): (Bound<'_, PyAny>, String) = pair.extract().expect("a pair");
            let (ok, outside, violations) = asked(&answer);
            assert!(!ok && !outside, "{answer}");
            assert_eq!(violations.len(), 1);
            assert_eq!(violations[0].code, "predicate_error");
            assert_eq!(
                violations[0].expected,
                format!("a passing check (returned an unfinished {name}, which is no answer)")
            );
        }
        // Of a union, a branch that stopped is reported over one that refused.
        let predicate = returning.call1((&module
            .getattr("Pending")
            .expect("defined")
            .call0()
            .expect("made"),));
        let pool = vec![predicate.expect("a predicate").unbind()];
        let rule = Schema::Refine {
            base: Arc::new(Schema::Int),
            constraints: vec![Constraint::Predicate(PredIx::new(0))].into(),
        };
        let union = Schema::Union(vec![rule, Schema::Str].into());
        let (ok, violations) = explain(py, &union, &value, &pool, &[]);
        assert!(!ok);
        assert_eq!(violations.len(), 1);
        assert_eq!(violations[0].code, "predicate_error");
        for (name, passes) in [("passing", true), ("failing", false)] {
            for answer in &list(name) {
                let (ok, outside, violations) = asked(&answer);
                assert_eq!((ok, outside), (passes, !passes), "{answer}");
                let codes: Vec<_> = violations.iter().map(|violation| violation.code).collect();
                let wanted: &[&str] = if passes { &[] } else { &["predicate_failed"] };
                assert_eq!(codes, wanted, "{answer}");
            }
        }
        // The walk neither ran nor closed what it was handed.
        let kept = module.getattr("kept").expect("defined");
        let state = py
            .import("inspect")
            .and_then(|inspect| inspect.call_method1("getcoroutinestate", (&kept,)))
            .expect("a coroutine has a state");
        assert_eq!(state.to_string(), "CORO_CREATED");
        kept.call_method0("close").expect("a coroutine closes");
    });
}

/// A branch is measured by where its first failure lies, which a walk stopped
/// there has measured. So each branch is walked in the caller's mode, and a
/// fail-fast report costs a fail-fast walk of each branch rather than the size
/// of the value.
///
/// A branch that fails shallowly and again deep inside is the case that tells
/// the first failure from the deepest. Its first failure lies nearer than the
/// other branch's only one, so the other branch is the closer, in either mode:
/// the one failure fail-fast reports is the one the full report leads with.
#[test]
fn a_branch_is_measured_by_its_first_failure_in_either_mode() {
    Python::attach(|py| {
        let inner = PyDict::new(py);
        inner.set_item("d", 1i64).expect("set");
        let middle = PyDict::new(py);
        middle.set_item("c", &inner).expect("set");
        let value = PyDict::new(py);
        value.set_item("a", 1i64).expect("set");
        value.set_item("b", &middle).expect("set");
        let value = value.into_any();

        // The near branch fails at `a` and again three levels down at `b.c.d`.
        let near = Schema::record(
            vec![
                field("a", Schema::Str, true),
                field(
                    "b",
                    Schema::record(
                        vec![field(
                            "c",
                            Schema::record(vec![field("d", Schema::Str, true)], Openness::Closed),
                            true,
                        )],
                        Openness::Closed,
                    ),
                    true,
                ),
            ],
            Openness::Closed,
        );
        // The far branch fails once, two levels down: further than the near
        // branch's *first* failure, nearer than its last.
        let far = Schema::record(
            vec![
                field("a", Schema::Int, true),
                field(
                    "b",
                    Schema::record(vec![field("c", Schema::Str, true)], Openness::Closed),
                    true,
                ),
            ],
            Openness::Closed,
        );
        let schema = Schema::Union(vec![near, far].into());

        // Aggregating, the far branch is chosen: its one failure lies deeper
        // than the near branch's first.
        let (ok, violations) = explain(py, &schema, &value, &[], &[]);
        assert!(!ok);
        assert_eq!(violations.len(), 1);
        assert_eq!(violations[0].location(), "b.c");

        // Stopping at the first, the same branch and the same failure.
        let (ok, violations) = explain_in(py, &schema, &value, &[], &[], WalkMode::ExplainFailFast);
        assert!(!ok);
        assert_eq!(violations.len(), 1);
        assert_eq!(violations[0].location(), "b.c");
    });
}

/// A fail-fast report walks no branch past its first failure: a predicate on
/// the elements after it never runs, where a full report runs it on each.
#[test]
fn a_fail_fast_report_walks_no_branch_past_its_first_failure() {
    Python::attach(|py| {
        let module = PyModule::from_code(
            py,
            std::ffi::CString::new(
                "calls = []\ndef counts(x):\n\x20   calls.append(x)\n\x20   return True\n",
            )
            .expect("no interior nul")
            .as_c_str(),
            std::ffi::CString::new("counter.py")
                .expect("no interior nul")
                .as_c_str(),
            std::ffi::CString::new("counter")
                .expect("no interior nul")
                .as_c_str(),
        )
        .expect("the module compiles");
        let pool = vec![module.getattr("counts").expect("counts").unbind()];
        let counted = Schema::Refine {
            base: Arc::new(Schema::Int),
            constraints: vec![Constraint::Predicate(PredIx::new(0))].into(),
        };
        let schema =
            Schema::Union(vec![Schema::Int, Schema::list(SeqShape::homogeneous(counted))].into());
        let value = PyList::new(py, [PyString::new(py, "x").into_any()])
            .expect("builds")
            .into_any();
        let items = value.cast::<PyList>().expect("a list");
        for n in 1i64..=3 {
            items.append(n).expect("append");
        }
        let calls = || {
            module
                .getattr("calls")
                .expect("calls")
                .len()
                .expect("a list")
        };

        let (ok, violations) =
            explain_in(py, &schema, &value, &pool, &[], WalkMode::ExplainFailFast);
        assert!(!ok);
        assert_eq!(violations.len(), 1);
        assert_eq!(violations[0].location(), "[0]");
        assert_eq!(calls(), 0, "the branch walked past its first failure");

        let (ok, _) = explain(py, &schema, &value, &pool, &[]);
        assert!(!ok);
        assert_eq!(calls(), 3, "a full report walks the branch whole");
    });
}

/// A module whose objects run caller code when a message renders them: two
/// whose `repr` is interrupted, one whose `repr` fails the ordinary way, and a
/// class whose metaclass answers `__name__` with an interrupt, under the name
/// its test gives, for the reason `union_classes` takes one.
fn loud<'py>(py: Python<'py>, name: &std::ffi::CStr) -> Bound<'py, PyAny> {
    PyModule::from_code(
        py,
        c"class Loud:\n    def __repr__(self):\n        raise KeyboardInterrupt\n\
          class LoudInt(int):\n    def __repr__(self):\n        raise KeyboardInterrupt\n\
          class Awkward:\n    def __repr__(self):\n        raise ValueError('no repr')\n\
          class Meta(type):\n    def __getattribute__(cls, name):\n\
          \x20       if name == '__name__':\n            raise KeyboardInterrupt\n\
          \x20       return super().__getattribute__(name)\n\
          class LoudlyNamed(metaclass=Meta):\n    pass\n",
        c"loud.py",
        name,
    )
    .expect("the module compiles")
    .into_any()
}

/// The first fatal signal an explaining walk of `value` recorded, and what it
/// reported.
fn recorded(
    py: Python<'_>,
    schema: &Schema,
    value: &Bound<'_, PyAny>,
    pool: &[Py<PyAny>],
) -> (Option<PyErr>, Vec<Violation>) {
    let index = build_index(py, schema, &[], pool);
    let state = WalkState::new();
    let ctx = Ctx {
        pool,
        defs: &[],
        index: &index,
        state: &state,
        mode: WalkMode::Explain,
    };
    let mut out = Vec::new();
    member(
        schema,
        &Value::Py(value),
        &mut Frame::new(&mut Vec::new(), &mut out, ctx),
    );
    (state.take_fatal(), out)
}

/// A message renders the constant a literal names, the bound or step a value
/// missed, the value a constraint refused, a key the path names by its repr,
/// and a class's name, and each of those runs caller code. A fatal signal
/// raised there is recorded for the entry point to raise.
#[test]
fn a_fatal_signal_from_any_part_of_a_message_is_recorded() {
    use pyo3::exceptions::PyKeyboardInterrupt;
    Python::attach(|py| {
        let module = loud(py, c"loud_message");
        let make = |name: &str, arg: Option<i64>| -> Py<PyAny> {
            let class = module.getattr(name).expect("the class");
            match arg {
                Some(n) => class.call1((n,)),
                None => class.call0(),
            }
            .expect("an instance")
            .unbind()
        };
        let int = |n: i64| PyInt::new(py, n).into_any();
        let refine = |constraint| Schema::Refine {
            base: Arc::new(Schema::Int),
            constraints: vec![constraint].into(),
        };
        let first = OperandIx::new(0);
        let loud_key = PyDict::new(py);
        loud_key
            .set_item(make("Loud", None), "x")
            .expect("a hashable key");
        let named = module.getattr("LoudlyNamed").expect("the class").unbind();

        let cases = [
            (
                "the constant a literal names",
                Schema::Literal(ConstIx::new(0)),
                int(1),
                vec![make("Loud", None)],
            ),
            (
                "the bound a value missed",
                refine(Constraint::Ge(first)),
                int(1),
                vec![make("LoudInt", Some(11))],
            ),
            (
                "the step a value missed",
                refine(Constraint::MultipleOf(first)),
                int(1),
                vec![make("LoudInt", Some(3))],
            ),
            (
                "the value a bound refused",
                refine(Constraint::Ge(first)),
                make("LoudInt", Some(1)).into_bound(py),
                vec![int(10).unbind()],
            ),
            (
                "a key the path names by its repr",
                Schema::mapping(MapClause {
                    key: Schema::ANYTHING,
                    value: Schema::Int,
                }),
                loud_key.into_any(),
                Vec::new(),
            ),
            (
                "a class's name",
                Schema::Instance(ClassIx::new(0)),
                int(1),
                vec![named.clone_ref(py)],
            ),
        ];
        for (site, schema, value, pool) in cases {
            let (fatal, _) = recorded(py, &schema, &value, &pool);
            assert!(
                fatal.is_some_and(|err| err.is_instance_of::<PyKeyboardInterrupt>(py)),
                "{site} was not carried out"
            );
        }
    });
}

/// A union's branch label, read on its own, renders the literal it names and
/// the class it names, and carries out a fatal signal from either. An ordinary
/// error is a value that cannot render, and reads as `<unrepresentable>`.
#[test]
fn a_fatal_signal_from_a_branch_label_is_recorded() {
    Python::attach(|py| {
        let module = loud(py, c"loud_label");
        let make = |name: &str| -> Py<PyAny> {
            module
                .getattr(name)
                .and_then(|class| class.call0())
                .expect("an instance")
                .unbind()
        };
        let named = module.getattr("LoudlyNamed").expect("the class").unbind();
        for (site, branch, pool) in [
            (
                "a literal branch",
                Schema::Literal(ConstIx::new(0)),
                vec![make("Loud")],
            ),
            (
                "a class branch",
                Schema::Instance(ClassIx::new(0)),
                vec![named.clone_ref(py)],
            ),
        ] {
            let schema = Schema::union([branch, Schema::Str]);
            let index = build_index(py, &schema, &[], &pool);
            let state = WalkState::new();
            let ctx = Ctx {
                pool: &pool,
                defs: &[],
                index: &index,
                state: &state,
                mode: WalkMode::Explain,
            };
            push_branch_label(&schema, &Naming::new(ctx, py), &mut BranchLabels::new());
            assert!(state.take_fatal().is_some(), "{site} was not carried out");
        }

        // The control: an ordinary error is a value that cannot render.
        let pool = vec![PyInt::new(py, 10).into_any().unbind()];
        let awkward = make("Awkward").into_bound(py);
        let (fatal, out) = recorded(py, &Schema::Int, &awkward, &pool);
        assert!(fatal.is_none());
        assert_eq!(
            out.first().map(|v| v.value_summary.as_str()),
            Some("<unrepresentable>")
        );
    });
}

/// A scalar branch or clause is answered as the walk answers it: the verdict
/// `member` gives in a fast walk for every scalar schema and every kind of
/// value, a refusal where no level is free or a fatal signal is recorded, and
/// no answer for a schema that is not a scalar.
#[test]
fn a_scalar_is_answered_as_the_walk_answers_it() {
    Python::attach(|py| {
        let values = [
            py.None().into_bound(py),
            PyBool::new(py, true).to_owned().into_any(),
            PyInt::new(py, 7i64).into_any(),
            PyFloat::new(py, 1.5).into_any(),
            PyString::new(py, "x").into_any(),
            PyBytes::new(py, b"y").into_any(),
            list_of(py, vec![1]),
        ];
        let scalars = [
            Schema::ANY,
            Schema::Nothing,
            Schema::NoneType,
            Schema::Bool,
            Schema::Int,
            Schema::Float,
            Schema::Str,
            Schema::Bytes,
        ];
        let index = build_index(py, &Schema::Int, &[], &[]);
        let state = WalkState::new();
        let ctx = Ctx {
            pool: &[],
            defs: &[],
            index: &index,
            state: &state,
            mode: WalkMode::Fast,
        };
        for schema in &scalars {
            for value in &values {
                let value = Value::Py(value);
                let walked = member(
                    schema,
                    &value,
                    &mut Frame::new(&mut Vec::new(), &mut Vec::new(), ctx),
                );
                assert_eq!(scalar_member(schema, &value, ctx, true), Some(walked));
                // Without a level it declines, so the walk refuses at the bound
                // as a stop a complement reads, not as a decided refusal.
                assert_eq!(scalar_member(schema, &value, ctx, false), None);
            }
        }
        let seven = Value::Py(&values[2]);
        assert_eq!(
            scalar_member(
                &Schema::list(SeqShape::homogeneous(Schema::Int)),
                &seven,
                ctx,
                true
            ),
            None
        );
        state.signals.fatal_seen.set(true);
        assert_eq!(scalar_member(&Schema::Int, &seven, ctx, true), Some(false));
    });
}

/// A mapping of one clause of two scalars answers as the walk does: its keys
/// are not read as field names, since it declares none, and each half of an
/// entry is its type test, which refuses the entry that fails either.
#[test]
fn a_mapping_of_one_scalar_clause_is_read_entry_by_entry() {
    Python::attach(|py| {
        let mapping = Schema::mapping(MapClause {
            key: Schema::Str,
            value: Schema::Int,
        });
        let dict = |source: &str| {
            py.eval(&std::ffi::CString::new(source).expect("no nul"), None, None)
                .expect("the dict evaluates")
        };
        case(py, &mapping, &dict("{'a': 1, 'b': 2}"), true);
        case(py, &mapping, &dict("{}"), true);
        case(py, &mapping, &dict("{'a': 1, 'b': 'x'}"), false);
        case(py, &mapping, &dict("{'a': 1, 2: 2}"), false);
    });
}

/// A mapping of one clause of two scalars is read as two type tests an entry
/// where a level is free under it and no fatal signal is recorded, and the
/// reading declines a clause that is not two scalars, a map of no clause, the
/// walk's bound and a recorded signal, each of which the general scan reads.
/// Where it is taken it answers as the walk does, and keeps for a union what
/// the scan keeps: the entries admitted before the refusal, never inside one.
#[test]
fn a_mapping_of_two_scalars_is_read_as_its_tests() {
    Python::attach(|py| {
        let index = build_index(py, &Schema::Int, &[], &[]);
        let state = WalkState::new();
        let ctx = Ctx {
            pool: &[],
            defs: &[],
            index: &index,
            state: &state,
            mode: WalkMode::Fast,
        };
        let read =
            |defaults: &[MapClause], source: &str| scalar_map_read(py, defaults, source, ctx);
        let str_int = [clause(Schema::Str, Schema::Int)];
        let sources = [
            "{'a': 1, 'b': 2}",
            "{}",
            "{'a': 1, 'b': 'x', 'c': 3}",
            "{'a': True}",
            "{'a': 1, 2: 2}",
            "{'a': 1.5}",
            "{'a': None}",
        ];
        for source in sources {
            let walked = decide(
                py,
                &Schema::mapping(str_int[0].clone()),
                &eval_dict(py, source),
                &[],
                &[],
            );
            assert_eq!(
                read(&str_int, source).map(|(ok, _)| ok),
                Some(walked),
                "{source}"
            );
        }
        assert_eq!(read(&str_int, "{'a': 1, 'b': 2}"), Some((true, (2, false))));
        assert_eq!(
            read(&str_int, "{'a': 1, 'b': 'x', 'c': 3}"),
            Some((false, (1, false)))
        );
        let str_str = [clause(Schema::Str, Schema::Str)];
        for source in [
            "{'a': 'x', 'b': 'y'}",
            "{'a': 'x', 'b': 1, 'c': 'z'}",
            "{'a': 'x', 2: 'y'}",
            "{'a': b'x'}",
        ] {
            let walked = decide(
                py,
                &Schema::mapping(str_str[0].clone()),
                &eval_dict(py, source),
                &[],
                &[],
            );
            assert_eq!(
                read(&str_str, source).map(|(ok, _)| ok),
                Some(walked),
                "{source}"
            );
        }
        assert_eq!(
            read(&str_str, "{'a': 'x', 'b': 'y'}"),
            Some((true, (2, false)))
        );
        assert_eq!(
            read(&str_str, "{'a': 'x', 'b': 1, 'c': 'z'}"),
            Some((false, (1, false)))
        );
        let none_bytes = [clause(Schema::NoneType, Schema::Bytes)];
        assert_eq!(read(&none_bytes, "{None: b'x'}"), Some((true, (1, false))));
        assert_eq!(read(&none_bytes, "{None: 'x'}"), Some((false, (0, false))));

        let of_lists = Schema::list(SeqShape::homogeneous(Schema::Int));
        assert_eq!(read(&[clause(Schema::Str, of_lists)], "{}"), None);
        assert_eq!(read(&[], "{}"), None);
        state.depth.set(MAX_WALK_DEPTH - 1);
        assert_eq!(read(&str_int, "{'a': 1}"), Some((true, (1, false))));
        state.depth.set(MAX_WALK_DEPTH);
        assert_eq!(read(&str_int, "{'a': 1}"), None);
        state.depth.set(0);
        state.signals.fatal_seen.set(true);
        assert_eq!(read(&str_int, "{'a': 1}"), None);
    });
}

/// A mapping of several clauses, each two scalars, is read as the tests of
/// each entry where a level is free and no signal is recorded: an entry belongs
/// where some clause admits both its halves, as the walk answers. A clause that
/// is not two scalars, the bound and a signal decline to the scan, and what the
/// reading keeps for a union is the scan's.
#[test]
fn a_mapping_of_several_scalar_clauses_is_read_as_its_tests() {
    Python::attach(|py| {
        let index = build_index(py, &Schema::Int, &[], &[]);
        let state = WalkState::new();
        let ctx = Ctx {
            pool: &[],
            defs: &[],
            index: &index,
            state: &state,
            mode: WalkMode::Fast,
        };
        let read =
            |defaults: &[MapClause], source: &str| scalar_map_read(py, defaults, source, ctx);
        let two = [
            clause(Schema::Str, Schema::Int),
            clause(Schema::Int, Schema::Str),
        ];
        let sources = [
            "{'a': 1, 2: 'x'}",
            "{}",
            "{'a': 1, 2: 3}",
            "{2: 'x', 'a': 'y'}",
            "{True: 'x'}",
            "{1.5: 'x'}",
            "{'a': True, 3: 'z'}",
        ];
        for source in sources {
            let schema = Schema::keyed_map(Vec::new(), two.to_vec());
            let walked = decide(py, &schema, &eval_dict(py, source), &[], &[]);
            assert_eq!(
                read(&two, source).map(|(ok, _)| ok),
                Some(walked),
                "{source}"
            );
        }
        assert_eq!(
            read(&two, "{'a': 1, 2: 'x', 3: 4, 'b': 2}"),
            Some((false, (2, false)))
        );

        let of_lists = Schema::list(SeqShape::homogeneous(Schema::Int));
        let with_a_list = [
            clause(Schema::Str, Schema::Int),
            clause(Schema::Int, of_lists),
        ];
        assert_eq!(read(&with_a_list, "{}"), None);
        state.depth.set(MAX_WALK_DEPTH - 1);
        assert_eq!(read(&two, "{'a': 1}"), Some((true, (1, false))));
        state.depth.set(MAX_WALK_DEPTH);
        assert_eq!(read(&two, "{'a': 1}"), None);
        state.depth.set(0);
        state.signals.fatal_seen.set(true);
        assert_eq!(read(&two, "{'a': 1}"), None);
    });
}

/// A clause of a mapping, `key` to `value`.
fn clause(key: Schema, value: Schema) -> MapClause {
    MapClause { key, value }
}

/// The dict a source evaluates to.
fn eval_dict<'py>(py: Python<'py>, source: &str) -> Bound<'py, PyDict> {
    py.eval(&std::ffi::CString::new(source).expect("no nul"), None, None)
        .expect("the dict evaluates")
        .cast_into::<PyDict>()
        .expect("a dict")
}

/// What the scalar mapping reader answers for `defaults` over the dict `source`
/// evaluates to, and the progress it keeps for a union.
fn scalar_map_read(
    py: Python<'_>,
    defaults: &[MapClause],
    source: &str,
    ctx: Ctx<'_>,
) -> Option<(bool, (usize, bool))> {
    let mut decided = super::record::Decided::default();
    super::record::scalar_map_matches(defaults, &eval_dict(py, source), ctx, Some(&mut decided))
        .map(|ok| (ok, decided.progress()))
}

/// A sequence whose repeated element is a scalar is read as its type test where
/// one level is free under it, and one whose element is a union of scalars as
/// a test per branch where two are -- the union's and its branch's -- whether
/// the walk explains or not; neither is read so behind a fixed prefix, nor for
/// a union holding a container. Its verdict is the walk's, for a list, a tuple
/// and a parsed array, and an explaining reading records one violation for an
/// element that fails and none for a sequence that belongs.
#[test]
fn a_sequence_of_a_union_of_scalars_is_read_as_its_tests() {
    use super::scalar::{Scalar, homogeneous_scalar, homogeneous_scalar_union};
    use super::sequence::{scalar_union_list_matches, scalar_union_tuple_matches};
    Python::attach(|py| {
        let nullable = Schema::union([Schema::Int, Schema::NoneType]);
        let index = build_index(py, &Schema::Int, &[], &[]);
        let state = WalkState::new();
        let ctx = |mode| Ctx {
            pool: &[],
            defs: &[],
            index: &index,
            state: &state,
            mode,
        };
        let Schema::Union(branches) = &nullable else {
            unreachable!("a union of two scalars stays a union")
        };
        let of_lists = Schema::list(SeqShape::homogeneous(Schema::Int));
        let holding_a_list = Schema::union([Schema::Int, of_lists.clone()]);
        let Schema::Union(holding_a_list) = &holding_a_list else {
            unreachable!("a union of a scalar and a list stays a union")
        };
        let union = |members: &[Schema], prefix: &[Schema], mode| {
            homogeneous_scalar_union(prefix, members, ctx(mode)).map(<[Schema]>::len)
        };
        let kind = |tail: &Schema, prefix: &[Schema], mode| {
            homogeneous_scalar(prefix, Some(tail), ctx(mode)).map(|(kind, schema)| {
                assert!(
                    std::ptr::eq(schema, tail),
                    "the kind comes with its own schema"
                );
                kind
            })
        };
        assert_eq!(union(branches, &[], WalkMode::Fast), Some(2));
        assert_eq!(union(branches, &[], WalkMode::Explain), Some(2));
        assert_eq!(union(branches, &[Schema::Int], WalkMode::Fast), None);
        assert_eq!(union(holding_a_list, &[], WalkMode::Fast), None);
        assert_eq!(kind(&Schema::Int, &[], WalkMode::Fast), Some(Scalar::Int));
        assert_eq!(
            kind(&Schema::Int, &[], WalkMode::Explain),
            Some(Scalar::Int)
        );
        assert_eq!(kind(&Schema::Int, &[Schema::Int], WalkMode::Fast), None);
        assert_eq!(kind(&of_lists, &[], WalkMode::Fast), None);
        assert_eq!(kind(&nullable, &[], WalkMode::Fast), None);
        assert_eq!(homogeneous_scalar(&[], None, ctx(WalkMode::Fast)), None);
        state.depth.set(MAX_WALK_DEPTH - 2);
        assert_eq!(union(branches, &[], WalkMode::Fast), Some(2));
        state.depth.set(MAX_WALK_DEPTH - 1);
        assert_eq!(union(branches, &[], WalkMode::Fast), None);
        assert_eq!(kind(&Schema::Int, &[], WalkMode::Fast), Some(Scalar::Int));
        state.depth.set(MAX_WALK_DEPTH);
        assert_eq!(kind(&Schema::Int, &[], WalkMode::Fast), None);
        state.depth.set(0);

        let eval = |source: &str| {
            py.eval(&std::ffi::CString::new(source).expect("no nul"), None, None)
                .expect("the value evaluates")
        };
        let list = Schema::list(SeqShape::homogeneous(nullable.clone()));
        let tuple = Schema::tuple(SeqShape::homogeneous(nullable.clone()));
        case(py, &list, &eval("[1, None, 2]"), true);
        case(py, &list, &eval("[1, 'x']"), false);
        case(py, &tuple, &eval("(None, 3)"), true);
        case(py, &tuple, &eval("(None, 1.5)"), false);
        // Each reading answers where it is taken, and declines where it is not:
        // a decline hands the walk to the general path, which answers the same,
        // so only asking the reading itself shows it was taken.
        let direct = |source: &str, mode| {
            let value = eval(source);
            let (mut path, mut out) = (Vec::new(), Vec::new());
            let mut frame = Frame::new(&mut path, &mut out, ctx(mode));
            let answer = if let Ok(list) = value.cast::<PyList>() {
                let value = Value::Py(&value);
                scalar_union_list_matches(list, &[], &nullable, branches, &value, &mut frame)
            } else {
                let tuple = value.cast::<PyTuple>().expect("a list or a tuple");
                scalar_union_tuple_matches(tuple, &[], &nullable, branches, &mut frame)
            };
            (answer, out.len())
        };
        assert_eq!(direct("[1, None, 2]", WalkMode::Fast), (Some(true), 0));
        assert_eq!(direct("[1, 'x']", WalkMode::Fast), (Some(false), 0));
        assert_eq!(direct("[1, None]", WalkMode::Explain), (Some(true), 0));
        assert_eq!(direct("[1, 'x']", WalkMode::Explain), (Some(false), 1));
        assert_eq!(direct("(None, 3)", WalkMode::Fast), (Some(true), 0));
        assert_eq!(direct("(None, 1.5)", WalkMode::Fast), (Some(false), 0));
        assert_eq!(direct("(None, 3)", WalkMode::Explain), (Some(true), 0));
        assert_eq!(direct("(None, 1.5)", WalkMode::Explain), (Some(false), 1));
        let json = |source: &str| {
            let parsed = JsonValue::parse(source.as_bytes(), false).expect("the JSON parses");
            holds_json(py, &list, &parsed)
        };
        assert!(json("[1, null, 2]"));
        assert!(!json("[1, \"x\"]"));
    });
}

/// The constant itself is its literal where equality is the builtin's and holds
/// of every object -- an exact `str`, `int`, `bool` or `bytes`, and `None` --
/// and nowhere else: not for the same `nan`, which is not equal to itself, not
/// for a class answering `==` for itself, not for a `str` subclass, and not for
/// an equal object that is another object. Where it does not answer, the
/// comparison does, alone and inside a union's table.
#[test]
fn the_constant_itself_is_its_literal() {
    use crate::check::index::is_the_constant;
    Python::attach(|py| {
        let module = PyModule::from_code(
            py,
            c"class Never:\n\
              \x20   def __eq__(self, other):\n\
              \x20       return False\n\
              \x20   __hash__ = object.__hash__\n\
              class Text(str):\n\
              \x20   pass\n\
              NAN = float('nan')\n\
              NEVER = Never()\n\
              TEXT = Text('ab')\n\
              AB = 'ab'\n\
              BUILT = ''.join(['a', 'b'])\n",
            c"constants.py",
            c"constants",
        )
        .expect("the module compiles");
        let get = |name: &str| module.getattr(name).expect("the constant is defined");
        let reflexive = [
            get("AB"),
            PyInt::new(py, 7i64).into_any(),
            PyBool::new(py, true).to_owned().into_any(),
            PyBytes::new(py, b"x").into_any(),
            py.None().into_bound(py),
        ];
        for constant in &reflexive {
            assert!(is_the_constant(constant, constant), "{constant}");
        }
        for name in ["NAN", "NEVER", "TEXT"] {
            assert!(!is_the_constant(&get(name), &get(name)), "{name}");
        }
        let (ab, built) = (get("AB"), get("BUILT"));
        assert!(!ab.is(&built), "two objects of one text");
        assert!(!is_the_constant(&built, &ab));

        let alone = |name: &str| {
            let pool = vec![get(name).unbind()];
            decide(
                py,
                &Schema::Literal(ConstIx::new(0)),
                &get(name),
                &pool,
                &[],
            )
        };
        assert!(alone("AB"));
        assert!(!alone("NAN"), "the same nan is not equal to itself");
        assert!(!alone("NEVER"), "a class's own `==` is asked");
        let pool = vec![
            ab.clone().unbind(),
            PyString::new(py, "cd").into_any().unbind(),
        ];
        let either = Schema::Union((0..2).map(|i| Schema::Literal(ConstIx::new(i))).collect());
        assert!(decide(py, &either, &ab, &pool, &[]));
        assert!(decide(py, &either, &built, &pool, &[]));
        assert!(!decide(
            py,
            &either,
            &PyString::new(py, "ef").into_any(),
            &pool,
            &[]
        ));
    });
}

/// A parsed JSON string, integer, float, boolean or null is compared with a literal
/// where it lies, and answers as the object `json.loads` builds of it does:
/// against a constant of its own type and of every other, a `str` subclass, a
/// `str` holding a lone surrogate, an integer past a machine word and the
/// members of a `StrEnum` and an `IntEnum`. An integer past a machine word, an
/// array and an object are left to be built. Walked to each constant
/// as a `Literal`, deciding and explaining, every one of them answers as the
/// built object does, and one the literal admits is reported nowhere.
#[test]
fn a_parsed_scalar_is_compared_with_its_literal_where_it_lies() {
    use super::scalar::parsed_literal_matches;
    Python::attach(|py| {
        let module = PyModule::from_code(
            py,
            c"import enum\n\
              class Text(str):\n\
              \x20   pass\n\
              class Color(enum.StrEnum):\n\
              \x20   RED = 'red'\n\
              class Level(enum.IntEnum):\n\
              \x20   ONE = 1\n\
              CONSTANTS = ['red', '', '\\u00e9', Text('red'), '\\ud800', 0, 1, -1,\n\
              \x20   2**62, 2**70, True, False, None, 1.0, b'red', Color.RED, Level.ONE,\n\
              \x20   0.0, float('nan'), type('F', (float,), {})(1.0)]\n",
            c"constants.py",
            c"constants",
        )
        .expect("the module compiles");
        let constants: Vec<Bound<'_, PyAny>> = module
            .getattr("CONSTANTS")
            .expect("the constants are defined")
            .cast_into::<PyList>()
            .expect("a list")
            .iter()
            .collect();
        let scalars = JsonValue::parse(
            r#"["red", "", "\u00e9", 0, 1, -1, 4611686018427387904, true, false, null, 1.0, -0.0,
                1.5, NaN]"#
                .as_bytes(),
            true,
        )
        .expect("the JSON parses");
        let JsonValue::Array(scalars) = scalars else {
            panic!("an array")
        };
        let pool: Vec<Py<PyAny>> = constants.iter().map(|c| c.clone().unbind()).collect();
        let walked = |json: &JsonValue<'_>, at: usize, compared: bool| {
            let literal = Schema::Literal(ConstIx::new(at));
            for mode in [WalkMode::Fast, WalkMode::Explain] {
                let (ok, violations) = walk_json(py, &literal, json, &pool, mode);
                assert_eq!(
                    ok, compared,
                    "{json:?} walked to {} in {mode:?}",
                    constants[at]
                );
                assert_eq!(violations.is_empty(), compared || mode == WalkMode::Fast);
            }
        };
        let mut admitted = 0;
        for json in scalars.iter() {
            let built = Value::Json(py, json).to_python().expect("a scalar builds");
            for (at, constant) in constants.iter().enumerate() {
                let answered = parsed_literal_matches(json, constant)
                    .expect("a parsed scalar is answered where it lies");
                let compared = literal_matches(&built, constant).expect("no comparison raises");
                assert_eq!(answered, compared, "{json:?} against {constant}");
                walked(json, at, compared);
                admitted += usize::from(answered);
            }
        }
        assert_eq!(
            admitted, 12,
            "each scalar admitted by its own constant alone, a zero by the other, \
             and `1.5` and `nan` by none"
        );
        let built = JsonValue::parse(
            b"[1180591620717411303424, 100000000000000000000000, [], {}]",
            false,
        )
        .expect("the JSON parses");
        let JsonValue::Array(built) = built else {
            panic!("an array")
        };
        let mut admitted = 0;
        for json in built.iter() {
            let object = Value::Json(py, json).to_python().expect("the value builds");
            for (at, constant) in constants.iter().enumerate() {
                assert_eq!(parsed_literal_matches(json, constant), None, "{json:?}");
                let compared = literal_matches(&object, constant).expect("no comparison raises");
                walked(json, at, compared);
                admitted += usize::from(compared);
            }
        }
        assert_eq!(
            admitted, 1,
            "the integer admitted by its own constant alone"
        );
    });
}

/// A tuple whose every position is a scalar is read as a type test a position
/// where a level is free under it, whether the walk explains or not, and
/// nowhere else: not at the bound, not where a position or the tail holds a
/// container. Its verdict is the walk's, for a fixed tuple and for a prefix
/// before a tail.
#[test]
fn a_tuple_of_scalar_positions_is_read_as_its_tests() {
    use super::sequence::scalar_positions_tuple_matches;
    Python::attach(|py| {
        let index = build_index(py, &Schema::Int, &[], &[]);
        let state = WalkState::new();
        let ctx = |mode| Ctx {
            pool: &[],
            defs: &[],
            index: &index,
            state: &state,
            mode,
        };
        let eval = |source: &str| {
            py.eval(&std::ffi::CString::new(source).expect("no nul"), None, None)
                .expect("the value evaluates")
        };
        let fixed = [Schema::Int, Schema::Str, Schema::Float];
        let tuple = Schema::tuple(SeqShape::fixed(fixed.clone()));
        case(py, &tuple, &eval("(1, 'a', 1.5)"), true);
        case(py, &tuple, &eval("(True, 'a', 1.5)"), true);
        case(py, &tuple, &eval("(1, 'a', 'x')"), false);
        case(py, &tuple, &eval("(1, 'a')"), false);
        let headed = Schema::tuple(SeqShape::prefix_tail([Schema::Str], Schema::Int));
        case(py, &headed, &eval("('a', 1, 2)"), true);
        case(py, &headed, &eval("('a',)"), true);
        case(py, &headed, &eval("('a', 1, 'x')"), false);

        let read = |source: &str, prefix: &[Schema], tail: Option<&Schema>, mode| {
            let value = eval(source);
            let tuple = value.cast::<PyTuple>().expect("a tuple");
            let (mut path, mut out) = (Vec::new(), Vec::new());
            let mut frame = Frame::new(&mut path, &mut out, ctx(mode));
            scalar_positions_tuple_matches(tuple, prefix, tail, &mut frame)
        };
        assert_eq!(
            read("(1, 'a', 1.5)", &fixed, None, WalkMode::Fast),
            Some(true)
        );
        assert_eq!(
            read("(1, 'a', 'x')", &fixed, None, WalkMode::Fast),
            Some(false)
        );
        assert_eq!(
            read("(1, 'a', 1.5)", &fixed, None, WalkMode::Explain),
            Some(true)
        );
        assert_eq!(
            read("(1, 'a', 'x')", &fixed, None, WalkMode::Explain),
            Some(false)
        );
        let tail = Schema::Int;
        let head = [Schema::Str];
        assert_eq!(
            read("('a', 1, 2)", &head, Some(&tail), WalkMode::Fast),
            Some(true)
        );
        assert_eq!(
            read("('a', 1, 'x')", &head, Some(&tail), WalkMode::Fast),
            Some(false)
        );
        let of_ints = Schema::list(SeqShape::homogeneous(Schema::Int));
        let holding = [Schema::Int, of_ints.clone()];
        assert_eq!(read("(1, [2])", &holding, None, WalkMode::Fast), None);
        assert_eq!(
            read("('a', [1])", &head, Some(&of_ints), WalkMode::Fast),
            None
        );
        state.depth.set(MAX_WALK_DEPTH - 1);
        assert_eq!(
            read("(1, 'a', 1.5)", &fixed, None, WalkMode::Fast),
            Some(true)
        );
        state.depth.set(MAX_WALK_DEPTH);
        assert_eq!(read("(1, 'a', 1.5)", &fixed, None, WalkMode::Fast), None);
        state.depth.set(0);
    });
}

/// A value whose type is the class a schema names is an instance of it, read
/// off the type pointer on `CPython`; a subclass instance and any other value
/// are asked of `isinstance`, and so is every value on `PyPy`. The class's own
/// `__instancecheck__` is not consulted for its exact instances, as `isinstance`
/// does not consult it.
#[test]
fn an_instance_of_the_class_itself_is_read_off_its_type() {
    use super::is_exactly_a;
    Python::attach(|py| {
        let module = PyModule::from_code(
            py,
            c"class Refusing(type):\n\
              \x20   def __instancecheck__(cls, instance):\n\
              \x20       return False\n\
              class Base:\n\
              \x20   pass\n\
              class Sub(Base):\n\
              \x20   pass\n\
              class Odd(metaclass=Refusing):\n\
              \x20   pass\n\
              BASE, SUB, ODD = Base(), Sub(), Odd()\n",
            c"instances.py",
            c"instances",
        )
        .expect("the module compiles");
        let get = |name: &str| module.getattr(name).expect("defined");
        let (base, odd) = (get("Base"), get("Odd"));
        assert_eq!(is_exactly_a(&get("BASE"), &base), !cfg!(PyPy));
        assert_eq!(is_exactly_a(&get("ODD"), &odd), !cfg!(PyPy));
        assert!(!is_exactly_a(&get("SUB"), &base));
        assert!(!is_exactly_a(&PyInt::new(py, 1i64).into_any(), &base));

        let instance = Schema::Instance(ClassIx::new(0));
        let pool = vec![base.unbind()];
        assert!(decide(py, &instance, &get("BASE"), &pool, &[]));
        assert!(decide(py, &instance, &get("SUB"), &pool, &[]));
        assert!(!decide(py, &instance, &get("ODD"), &pool, &[]));
        let pool = vec![odd.unbind()];
        assert!(decide(py, &instance, &get("ODD"), &pool, &[]));
        assert!(!decide(py, &instance, &get("BASE"), &pool, &[]));
    });
}

/// An explaining walk answers an element it would admit by the element's test
/// alone -- a scalar, or a union of scalars -- where the levels it would take
/// are free and no fatal signal is recorded, and walks every other element as
/// before: the report names each failing element at its own index, whole or
/// fail-fast, and a passing element names nothing.
#[test]
fn an_admitted_scalar_element_is_answered_quietly_when_explaining() {
    use super::scalar::admitted_quietly;
    Python::attach(|py| {
        let index = build_index(py, &Schema::Int, &[], &[]);
        let state = WalkState::new();
        let ctx = Ctx {
            pool: &[],
            defs: &[],
            index: &index,
            state: &state,
            mode: WalkMode::Explain,
        };
        let one = PyInt::new(py, 1i64).into_any();
        let text = PyString::new(py, "x").into_any();
        let (one, text) = (Value::Py(&one), Value::Py(&text));
        let nullable = Schema::union([Schema::Int, Schema::NoneType]);
        let of_ints = Schema::list(SeqShape::homogeneous(Schema::Int));
        let holding = Schema::union([Schema::Int, of_ints.clone()]);
        assert!(admitted_quietly(&Schema::Int, &one, ctx));
        assert!(!admitted_quietly(&Schema::Int, &text, ctx));
        assert!(admitted_quietly(&nullable, &one, ctx));
        assert!(!admitted_quietly(&nullable, &text, ctx));
        assert!(!admitted_quietly(&of_ints, &one, ctx));
        assert!(!admitted_quietly(&holding, &one, ctx));
        state.depth.set(MAX_WALK_DEPTH - 2);
        assert!(admitted_quietly(&nullable, &one, ctx));
        state.depth.set(MAX_WALK_DEPTH - 1);
        assert!(!admitted_quietly(&nullable, &one, ctx));
        assert!(admitted_quietly(&Schema::Int, &one, ctx));
        state.depth.set(MAX_WALK_DEPTH);
        assert!(!admitted_quietly(&Schema::Int, &one, ctx));
        state.depth.set(0);
        state.signals.fatal_seen.set(true);
        assert!(!admitted_quietly(&Schema::Int, &one, ctx));
        assert!(!admitted_quietly(&nullable, &one, ctx));
        state.signals.fatal_seen.set(false);
    });
}

/// An explaining walk of a sequence or a set of one scalar kind, or of a union
/// of scalars, reports each failing element at its own index -- a set's in the
/// order of what they say -- whole or fail-fast, and a passing element names
/// nothing.
#[test]
fn an_explaining_walk_reports_each_failing_element_of_one_kind() {
    Python::attach(|py| {
        let eval = |source: &str| {
            py.eval(&std::ffi::CString::new(source).expect("no nul"), None, None)
                .expect("the value evaluates")
        };
        let located = |schema: &Schema, source: &str, mode| {
            let (ok, violations) = explain_in(py, schema, &eval(source), &[], &[], mode);
            let at: Vec<Vec<PathSegment>> = violations.into_iter().map(|v| v.path).collect();
            (ok, at)
        };
        let index_at = |i: usize| vec![PathSegment::Index(i)];
        let ints = Schema::list(SeqShape::homogeneous(Schema::Int));
        let nullable = Schema::union([Schema::Int, Schema::NoneType]);
        assert_eq!(
            located(&ints, "[1, 'x', 2, 'y']", WalkMode::Explain),
            (false, vec![index_at(1), index_at(3)])
        );
        assert_eq!(
            located(&ints, "[1, 'x', 2, 'y']", WalkMode::ExplainFailFast),
            (false, vec![index_at(1)])
        );
        assert_eq!(
            located(&ints, "[1, 2, 3]", WalkMode::Explain),
            (true, vec![])
        );
        let nullables = Schema::list(SeqShape::homogeneous(nullable.clone()));
        assert_eq!(
            located(&nullables, "[1, None, 'x']", WalkMode::Explain),
            (false, vec![index_at(2)])
        );
        let pairs = Schema::tuple(SeqShape::fixed([Schema::Int, Schema::Str]));
        assert_eq!(
            located(&pairs, "(1, 2)", WalkMode::Explain),
            (false, vec![index_at(1)])
        );
        // A document is never explained by an entry point, and its readings
        // refuse the mode: explained, a parsed array reports as a list does.
        let parsed_at = |schema: &Schema, source: &str| {
            let parsed = JsonValue::parse(source.as_bytes(), false).expect("the JSON parses");
            let (ok, violations) = explain_json(py, schema, &parsed);
            let at: Vec<Vec<PathSegment>> = violations.into_iter().map(|v| v.path).collect();
            (ok, at)
        };
        assert_eq!(
            parsed_at(&ints, "[1, \"x\", 2, \"y\"]"),
            (false, vec![index_at(1), index_at(3)])
        );
        assert_eq!(
            parsed_at(&nullables, "[1, null, \"x\"]"),
            (false, vec![index_at(2)])
        );
        let nullable_tuple = Schema::tuple(SeqShape::homogeneous(nullable.clone()));
        assert_eq!(
            located(&nullable_tuple, "(None, 'x', 1, 1.5)", WalkMode::Explain),
            (false, vec![index_at(1), index_at(3)])
        );
        let int_tuple = Schema::tuple(SeqShape::homogeneous(Schema::Int));
        assert_eq!(
            located(&int_tuple, "(1, 'x', 2, 'y')", WalkMode::Explain),
            (false, vec![index_at(1), index_at(3)])
        );
        assert_eq!(
            located(&int_tuple, "(1, 'x', 2, 'y')", WalkMode::ExplainFailFast),
            (false, vec![index_at(1)])
        );
        assert_eq!(
            located(&int_tuple, "(1, 2)", WalkMode::Explain),
            (true, vec![])
        );
        // A set's failures carry no index, and are ordered by what they say.
        let int_set = Schema::set(Schema::Int);
        let summaries = |source: &str, mode| {
            let (ok, violations) = explain_in(py, &int_set, &eval(source), &[], &[], mode);
            let said: Vec<String> = violations.into_iter().map(|v| v.value_summary).collect();
            (ok, said)
        };
        let said = |items: &[&str]| items.iter().map(|&s| s.to_owned()).collect::<Vec<_>>();
        assert_eq!(
            summaries("{1, 'y', 2, 'x'}", WalkMode::Explain),
            (false, said(&["'x'", "'y'"]))
        );
        assert_eq!(
            summaries("{1, 'y', 2, 'x'}", WalkMode::ExplainFailFast),
            (false, said(&["'x'"]))
        );
        assert_eq!(summaries("{1, 2, 3}", WalkMode::Explain), (true, vec![]));
    });
}

/// An explaining walk reads a list that belongs as the deciding walk does,
/// through a snapshot where one pays, and a list holding an element that fails
/// in place: the report names each failure at its index, and a subclass is read
/// for what it holds, whatever its `__iter__` yields -- one that yields
/// integers over a storage of strings is refused.
#[test]
fn an_explaining_walk_reads_a_list_that_belongs_through_its_snapshot() {
    Python::attach(|py| {
        let module = PyModule::from_code(
            py,
            c"class Flatterer(list):\n\
              \x20   def __iter__(self):\n\
              \x20       return iter([0] * len(self))\n",
            c"flatterer.py",
            c"flatterer",
        )
        .expect("the module compiles");
        let ints = Schema::list(SeqShape::homogeneous(Schema::Int));
        let wide: Vec<i64> = (0..40).collect();
        let (ok, violations) = explain(
            py,
            &ints,
            &PyList::new(py, &wide).expect("a list"),
            &[],
            &[],
        );
        assert!(ok && violations.is_empty(), "{violations:?}");

        let failing = py
            .eval(c"[*range(30), 'x', *range(9)]", None, None)
            .expect("the list builds");
        let (ok, violations) = explain(py, &ints, &failing, &[], &[]);
        let at: Vec<Vec<PathSegment>> = violations.into_iter().map(|v| v.path).collect();
        assert_eq!((ok, at), (false, vec![vec![PathSegment::Index(30)]]));

        let flatterer = module
            .getattr("Flatterer")
            .expect("the class")
            .call1((vec!["x"; 40],))
            .expect("the subclass builds");
        let (ok, violations) = explain(py, &ints, &flatterer, &[], &[]);
        assert!(!ok && violations.len() == 40, "{violations:?}");
    });
}

/// Each scalar kind with a value of it and a value outside it, where one
/// exists: the readers of a list or a set of one kind take a test per kind,
/// and each is its own code.
fn scalar_kinds() -> [(Schema, Option<&'static str>, Option<&'static str>); 8] {
    [
        (Schema::Int, Some("1"), Some("'x'")),
        (Schema::Str, Some("'a'"), Some("1")),
        (Schema::Float, Some("1.5"), Some("'x'")),
        (Schema::Bool, Some("True"), Some("2")),
        (Schema::Bytes, Some("b'a'"), Some("'a'")),
        (Schema::NoneType, Some("None"), Some("0")),
        (Schema::ANY, Some("1"), None),
        (Schema::Nothing, None, Some("1")),
    ]
}

/// Evaluate a Python expression with no names of its own.
fn evaluate<'py>(py: Python<'py>, source: &str) -> Bound<'py, PyAny> {
    py.eval(&std::ffi::CString::new(source).expect("no nul"), None, None)
        .expect("the value evaluates")
}

/// A list of each scalar kind answers alike in both modes through the kind's
/// own test, read in place and wide enough for a snapshot: every element
/// passing, or the last failing, which the report names at its index.
#[test]
fn a_list_of_each_scalar_kind_is_explained_by_its_own_test() {
    Python::attach(|py| {
        for (kind, good, bad) in scalar_kinds() {
            let list = Schema::list(SeqShape::homogeneous(kind));
            for width in [3, 40] {
                if let Some(good) = good {
                    let value = evaluate(py, &format!("[{good}] * {width}"));
                    assert!(decide(py, &list, &value, &[], &[]), "{good} x{width}");
                }
                let Some(bad) = bad else {
                    continue;
                };
                let source = match good {
                    Some(good) => format!("[{good}] * {} + [{bad}]", width - 1),
                    None => format!("[{bad}]"),
                };
                let value = evaluate(py, &source);
                assert!(!decide(py, &list, &value, &[], &[]), "{source}");
                let (_, violations) = explain(py, &list, &value, &[], &[]);
                let refused_at = if good.is_some() { width - 1 } else { 0 };
                assert_eq!(
                    violations[0].path,
                    vec![PathSegment::Index(refused_at)],
                    "{source}"
                );
            }
        }
    });
}

/// A refused list is walked at the elements that fail, read where the list
/// holds them: every failure at its index in order, the first alone when the
/// walk stops there, an element a summary has since replaced with a member
/// passed over, one it has replaced with a non-member reported, and a list a
/// summary has cut short reported as moved. An element the test refuses and
/// the walk admits runs Python too, and a non-member it writes past itself
/// refuses the list in both modes. Forty elements, a width the explaining
/// reader takes a snapshot of below 3.14, and reads in place on 3.14 and
/// after, with one answer either way.
#[test]
fn a_refused_list_is_explained_where_it_fails() {
    Python::attach(|py| {
        let list = Schema::list(SeqShape::homogeneous(Schema::Int));
        let paths = |violations: &[Violation]| -> Vec<Vec<PathSegment>> {
            violations.iter().map(|v| v.path.clone()).collect()
        };
        let value = evaluate(py, "[*range(3), 'a', *range(10), 'b', *range(30)]");
        let (ok, violations) = explain(py, &list, &value, &[], &[]);
        assert!(!ok);
        assert_eq!(
            paths(&violations),
            vec![vec![PathSegment::Index(3)], vec![PathSegment::Index(14)]]
        );
        let (ok, violations) = explain_in(py, &list, &value, &[], &[], WalkMode::ExplainFailFast);
        assert!(!ok);
        assert_eq!(paths(&violations), vec![vec![PathSegment::Index(3)]]);

        let namespace = PyDict::new(py);
        py.run(
            c"class Edits:\n\
              \x20   def __init__(self, target, edit):\n\
              \x20       self.target, self.edit = target, edit\n\
              \x20   def __repr__(self):\n\
              \x20       self.edit(self.target)\n\
              \x20       return 'Edits()'\n\
              def value(edit):\n\
              \x20   target = list(range(40))\n\
              \x20   target[5] = Edits(target, edit)\n\
              \x20   target[20] = 'x'\n\
              \x20   return target\n\
              def replace(target):\n\
              \x20   target[20] = 0\n\
              def spoil(target):\n\
              \x20   target[30] = 'y'\n\
              def cut(target):\n\
              \x20   del target[1:]\n\
              class Meta(type):\n\
              \x20   def __instancecheck__(cls, obj):\n\
              \x20       edit = getattr(obj, 'edit', None)\n\
              \x20       if edit is None:\n\
              \x20           return type.__instancecheck__(cls, obj)\n\
              \x20       edit(obj.target)\n\
              \x20       return True\n\
              class Point(metaclass=Meta):\n\
              \x20   pass\n\
              def points(edit):\n\
              \x20   target = [Point() for _ in range(40)]\n\
              \x20   target[5] = Edits(target, edit)\n\
              \x20   return target\n\
              def spoil_point(target):\n\
              \x20   target[30] = 7\n",
            Some(&namespace),
            None,
        )
        .expect("the corpus defines");
        let edited = |edit: &str| {
            py.eval(
                &std::ffi::CString::new(format!("value({edit})")).expect("no nul"),
                Some(&namespace),
                None,
            )
            .expect("the value builds")
        };
        let (_, violations) = explain(py, &list, &edited("replace"), &[], &[]);
        assert_eq!(paths(&violations), vec![vec![PathSegment::Index(5)]]);
        let (_, violations) = explain(py, &list, &edited("spoil"), &[], &[]);
        assert_eq!(
            paths(&violations),
            vec![
                vec![PathSegment::Index(5)],
                vec![PathSegment::Index(20)],
                vec![PathSegment::Index(30)]
            ]
        );
        let (_, violations) = explain(py, &list, &edited("cut"), &[], &[]);
        let codes: Vec<&str> = violations.iter().map(|v| v.code).collect();
        assert_eq!(codes, vec!["int_type", "mutated_during_validation"]);
        assert_eq!(
            paths(&violations),
            vec![vec![PathSegment::Index(5)], vec![]]
        );

        let pool: Vec<Py<PyAny>> = vec![
            namespace
                .get_item("Point")
                .expect("the namespace reads")
                .expect("Point")
                .unbind(),
        ];
        let points = Schema::list(SeqShape::homogeneous(Schema::Instance(ClassIx::new(0))));
        let spoiled = |edit: &str| {
            py.eval(
                &std::ffi::CString::new(format!("points({edit})")).expect("no nul"),
                Some(&namespace),
                None,
            )
            .expect("the value builds")
        };
        assert!(!holds(py, &points, &spoiled("spoil_point"), &pool, &[]));
        let (ok, violations) = explain(py, &points, &spoiled("spoil_point"), &pool, &[]);
        assert!(!ok);
        assert_eq!(paths(&violations), vec![vec![PathSegment::Index(30)]]);
    });
}

/// The in-place scan of a refused list starts past what its snapshot passed:
/// at the element refused, with the count the snapshot held, and from the
/// start where the first element is the one refused.
#[test]
fn a_refused_snapshot_names_where_the_in_place_scan_starts() {
    use super::sequence::refused_past;
    Python::attach(|py| {
        let snapshot = PyTuple::new(py, 0..5).expect("a tuple builds");
        assert_eq!(refused_past(snapshot.clone(), 2), Some((2, 5)));
        assert_eq!(refused_past(snapshot.clone(), 0), Some((4, 5)));
        assert_eq!(refused_past(snapshot, 4), None);
    });
}

/// A list subclass is read through its storage, never its `__iter__`: the
/// readers of a list of one class take a snapshot of an exact list only, so
/// a subclass whose iterator yields members holds the non-members it stores,
/// deciding and explaining, below the snapshot's band and inside it.
#[test]
fn a_list_subclass_is_read_through_its_storage_by_the_class_readers() {
    Python::attach(|py| {
        let namespace = PyDict::new(py);
        py.run(
            c"class Point:\n\
              \x20   pass\n\
              class Lying(list):\n\
              \x20   def __iter__(self):\n\
              \x20       return iter([Point() for _ in range(len(self))])\n",
            Some(&namespace),
            None,
        )
        .expect("the corpus defines");
        let pool: Vec<Py<PyAny>> = vec![
            namespace
                .get_item("Point")
                .expect("the namespace reads")
                .expect("Point")
                .unbind(),
        ];
        let points = Schema::list(SeqShape::homogeneous(Schema::Instance(ClassIx::new(0))));
        for width in [3, 20] {
            let value = py
                .eval(
                    &std::ffi::CString::new(format!("Lying([7] * {width})")).expect("no nul"),
                    Some(&namespace),
                    None,
                )
                .expect("the value builds");
            assert!(!holds(py, &points, &value, &pool, &[]), "{width} elements");
            let (ok, violations) = explain(py, &points, &value, &pool, &[]);
            assert!(!ok, "{width} elements");
            assert_eq!(violations.len(), width);
        }
    });
}

/// A set and a frozenset of each scalar kind answer alike in both modes
/// through the kind's own scan, deciding and explaining: every element
/// passing, or one failing, which the report names.
#[test]
fn a_set_of_each_scalar_kind_is_scanned_by_its_own_test() {
    Python::attach(|py| {
        for (kind, good, bad) in scalar_kinds() {
            for (schema, wrap) in [
                (Schema::set(kind.clone()), "set"),
                (Schema::frozen_set(kind.clone()), "frozenset"),
            ] {
                if let Some(good) = good {
                    let value = evaluate(py, &format!("{wrap}([{good}])"));
                    assert!(decide(py, &schema, &value, &[], &[]), "{wrap} of {good}");
                }
                let Some(bad) = bad else {
                    continue;
                };
                let source = match good {
                    Some(good) => format!("{wrap}([{good}, {bad}])"),
                    None => format!("{wrap}([{bad}])"),
                };
                let value = evaluate(py, &source);
                assert!(!decide(py, &schema, &value, &[], &[]), "{source}");
                let (_, violations) = explain(py, &schema, &value, &[], &[]);
                assert_eq!(violations.len(), 1, "{source}");
            }
        }
    });
}

/// A list whose element is a union of literals is read by the union's table,
/// found once for the list, where the union's level and its branch's are free
/// under it: an element the table decides is its answer, one it does not decide
/// is walked, and the verdict is the walk's in both modes. The reading declines
/// behind a fixed prefix, where the branch's level is the bound's, and for a
/// union without a table.
#[test]
fn a_list_of_literals_is_read_by_its_table() {
    use super::sequence::literal_list_matches;
    Python::attach(|py| {
        let pool: Vec<Py<PyAny>> = ["a", "b", "c"]
            .iter()
            .map(|s| PyString::new(py, s).into_any().unbind())
            .collect();
        let union = Schema::Union((0..3).map(|i| Schema::Literal(ConstIx::new(i))).collect());
        let Schema::Union(members) = &union else {
            unreachable!("a union of three literals stays a union")
        };
        let list = Schema::list(SeqShape::homogeneous(union.clone()));
        let eval = |source: &str| {
            py.eval(&std::ffi::CString::new(source).expect("no nul"), None, None)
                .expect("the value evaluates")
        };
        for (source, want) in [
            ("['a', 'b', 'c', 'a']", true),
            ("['a', 'd']", false),
            ("['a', 1.5]", false),
            ("['a', 1]", false),
            ("[''.join(['a', 'b'])[:1]] * 40", true),
            ("['a'] * 39 + ['z']", false),
        ] {
            assert_eq!(
                decide(py, &list, &eval(source), &pool, &[]),
                want,
                "{source}"
            );
        }

        let index = build_index(py, &list, &[], &pool);
        let state = WalkState::new();
        let ctx = |mode| Ctx {
            pool: &pool,
            defs: &[],
            index: &index,
            state: &state,
            mode,
        };
        let read = |source: &str, prefix: &[Schema], members: &[Schema], mode| {
            let value = eval(source);
            let listed = value.cast::<PyList>().expect("a list");
            let (mut path, mut out) = (Vec::new(), Vec::new());
            let mut frame = Frame::new(&mut path, &mut out, ctx(mode));
            let answer = literal_list_matches(
                listed,
                prefix,
                &union,
                members,
                &Value::Py(&value),
                &mut frame,
            );
            (answer, out.len())
        };
        assert_eq!(
            read("['a', 'c']", &[], members, WalkMode::Fast),
            (Some(true), 0)
        );
        assert_eq!(
            read("['a', 'd']", &[], members, WalkMode::Fast),
            (Some(false), 0)
        );
        assert_eq!(
            read("['a', 2.5]", &[], members, WalkMode::Fast),
            (Some(false), 0)
        );
        assert_eq!(
            read("['a', 'c']", &[], members, WalkMode::Explain),
            (Some(true), 0)
        );
        assert_eq!(
            read("['a', 'd']", &[], members, WalkMode::Explain),
            (Some(false), 1)
        );
        assert_eq!(
            read("['a']", &[Schema::Str], members, WalkMode::Fast),
            (None, 0)
        );
        let unplanned = [Schema::Literal(ConstIx::new(0)), Schema::Str];
        assert_eq!(read("['a']", &[], &unplanned, WalkMode::Fast), (None, 0));
        // The union's level and its branch's: free two below the bound, and
        // one below it the branch's is the bound's.
        state.depth.set(MAX_WALK_DEPTH - 2);
        assert_eq!(read("['a']", &[], members, WalkMode::Fast), (Some(true), 0));
        state.depth.set(MAX_WALK_DEPTH - 1);
        assert_eq!(read("['a']", &[], members, WalkMode::Fast), (None, 0));
        state.depth.set(0);
    });
}

/// A list whose element is a class is read off each element's type where a
/// level is free under it: an element of exactly the class is an instance of
/// it, any other is walked, which asks `isinstance`, and the verdict is the
/// walk's in both modes. The reading declines behind a fixed prefix and at the
/// bound, and the reader a list arm hands its union and class tails to reaches
/// both readings.
#[test]
fn a_list_of_one_class_is_read_off_its_elements_types() {
    use super::sequence::{element_list_matches, instance_list_matches};
    Python::attach(|py| {
        let module = PyModule::from_code(
            py,
            c"class Base:\n\
              \x20   pass\n\
              class Sub(Base):\n\
              \x20   pass\n\
              ONE, SUB = Base(), Sub()\n",
            c"classes_listed.py",
            c"classes_listed",
        )
        .expect("the module compiles");
        let base = module.getattr("Base").expect("the class");
        let pool = vec![base.unbind()];
        let element = Schema::Instance(ClassIx::new(0));
        let list = Schema::list(SeqShape::homogeneous(element.clone()));
        let values = |source: &str| {
            let globals = module.dict();
            py.eval(
                &std::ffi::CString::new(source).expect("no nul"),
                Some(&globals),
                None,
            )
            .expect("the value evaluates")
        };
        for (source, want) in [
            ("[ONE, ONE]", true),
            ("[ONE, SUB]", true),
            ("[ONE, 1]", false),
            ("[ONE] * 40", true),
            ("[ONE] * 39 + [SUB]", true),
            ("[ONE] * 39 + [2]", false),
        ] {
            assert_eq!(
                decide(py, &list, &values(source), &pool, &[]),
                want,
                "{source}"
            );
        }

        let index = build_index(py, &list, &[], &pool);
        let state = WalkState::new();
        let ctx = |mode| Ctx {
            pool: &pool,
            defs: &[],
            index: &index,
            state: &state,
            mode,
        };
        let read = |source: &str, prefix: &[Schema], mode| {
            let value = values(source);
            let listed = value.cast::<PyList>().expect("a list");
            let (mut path, mut out) = (Vec::new(), Vec::new());
            let mut frame = Frame::new(&mut path, &mut out, ctx(mode));
            let answer = instance_list_matches(
                listed,
                prefix,
                &element,
                ClassIx::new(0),
                &Value::Py(&value),
                &mut frame,
            );
            (answer, out.len())
        };
        assert_eq!(read("[ONE, SUB]", &[], WalkMode::Fast), (Some(true), 0));
        assert_eq!(read("[ONE, 1]", &[], WalkMode::Fast), (Some(false), 0));
        assert_eq!(read("[ONE, SUB]", &[], WalkMode::Explain), (Some(true), 0));
        assert_eq!(read("[ONE, 1]", &[], WalkMode::Explain), (Some(false), 1));
        assert_eq!(read("[ONE]", &[Schema::Int], WalkMode::Fast), (None, 0));
        state.depth.set(MAX_WALK_DEPTH - 1);
        assert_eq!(read("[ONE]", &[], WalkMode::Fast), (Some(true), 0));
        state.depth.set(MAX_WALK_DEPTH);
        assert_eq!(read("[ONE]", &[], WalkMode::Fast), (None, 0));
        state.depth.set(0);

        // Both kinds of tail reach their reading through the one reader.
        let handed = |source: &str, element: &Schema| {
            let value = values(source);
            let listed = value.cast::<PyList>().expect("a list");
            let (mut path, mut out) = (Vec::new(), Vec::new());
            let mut frame = Frame::new(&mut path, &mut out, ctx(WalkMode::Fast));
            element_list_matches(listed, &[], element, &Value::Py(&value), &mut frame)
        };
        let nullable = Schema::union([Schema::Int, Schema::NoneType]);
        assert_eq!(handed("[ONE]", &element), Some(true));
        assert_eq!(handed("[1, None]", &nullable), Some(true));
        assert_eq!(
            handed("[[1]]", &Schema::list(SeqShape::homogeneous(Schema::Int))),
            None
        );
    });
}

/// A module holding `SUB`, an instance of a `tuple` subclass the tuple-list
/// tests read beside exact tuples, under the name its test gives, for the
/// reason `union_classes` takes one.
fn tuple_subclass<'py>(py: Python<'py>, name: &std::ffi::CStr) -> Bound<'py, PyModule> {
    PyModule::from_code(
        py,
        c"class Pair(tuple):\n\
          \x20   pass\n\
          SUB = Pair((1, 'a'))\n",
        c"tuples_listed.py",
        name,
    )
    .expect("the module compiles")
}

/// Evaluate `source` against `module`'s globals.
fn evaluated<'py>(module: &Bound<'py, PyModule>, source: &str) -> Bound<'py, PyAny> {
    module
        .py()
        .eval(
            &std::ffi::CString::new(source).expect("no nul"),
            Some(&module.dict()),
            None,
        )
        .expect("the value evaluates")
}

/// A list whose element is a tuple of scalar positions answers what the walk
/// answers in both modes: a tuple subclass is admitted through its storage, a
/// wrong arity, position or container refused, in place and through a
/// snapshot, and a refused position is named at its own index within its
/// element.
#[test]
fn a_list_of_scalar_tuples_answers_as_the_walk_does() {
    Python::attach(|py| {
        let module = tuple_subclass(py, c"tuples_answered");
        let element = Schema::tuple(SeqShape::fixed([Schema::Int, Schema::Str]));
        let list = Schema::list(SeqShape::homogeneous(element));
        for (source, want) in [
            ("[(1, 'a'), (2, 'b')]", true),
            ("[(True, 'a')]", true),
            ("[(1, 'a'), SUB]", true),
            ("[]", true),
            ("[(1, 'a'), (1, 2)]", false),
            ("[(1, 'a'), (1,)]", false),
            ("[(1, 'a'), (1, 'a', 2)]", false),
            ("[(1, 'a'), [1, 'a']]", false),
            ("[(1, 'a')] * 40", true),
            ("[(1, 'a')] * 39 + [SUB]", true),
            ("[(1, 'a')] * 39 + [(1, b'a')]", false),
        ] {
            assert_eq!(
                decide(py, &list, &evaluated(&module, source), &[], &[]),
                want,
                "{source}"
            );
        }
        let refused = evaluated(&module, "[(1, 'a'), (1, 2)]");
        let (ok, violations) = explain(py, &list, &refused, &[], &[]);
        let at: Vec<Vec<PathSegment>> = violations.into_iter().map(|v| v.path).collect();
        assert_eq!(
            (ok, at),
            (
                false,
                vec![vec![PathSegment::Index(1), PathSegment::Index(1)]]
            )
        );
    });
}

/// The tuple-list reader settles an exact tuple whose positions pass and walks
/// any other element, in both modes. It declines behind a fixed prefix, for a
/// tuple with a tail or a position that is not a scalar, and where the two
/// levels below the list are not free; the reader a list arm hands its tails
/// to reaches it.
#[test]
fn a_list_of_scalar_tuples_is_read_by_a_test_of_each_element() {
    use super::sequence::{element_list_matches, tuple_list_matches};
    Python::attach(|py| {
        let module = tuple_subclass(py, c"tuples_read");
        let element = Schema::tuple(SeqShape::fixed([Schema::Int, Schema::Str]));
        let list = Schema::list(SeqShape::homogeneous(element.clone()));
        let index = build_index(py, &list, &[], &[]);
        let state = WalkState::new();
        let ctx = |mode| Ctx {
            pool: &[],
            defs: &[],
            index: &index,
            state: &state,
            mode,
        };
        let read = |source: &str, prefix: &[Schema], element: &Schema, mode| {
            let Schema::Seq { shape, .. } = element else {
                unreachable!("a tuple schema")
            };
            let value = evaluated(&module, source);
            let listed = value.cast::<PyList>().expect("a list");
            let (mut path, mut out) = (Vec::new(), Vec::new());
            let mut frame = Frame::new(&mut path, &mut out, ctx(mode));
            let answer = tuple_list_matches(
                listed,
                prefix,
                element,
                shape,
                &Value::Py(&value),
                &mut frame,
            );
            (answer, out.len())
        };
        let fast = WalkMode::Fast;
        assert_eq!(
            read("[(1, 'a'), SUB]", &[], &element, fast),
            (Some(true), 0)
        );
        assert_eq!(
            read("[(1, 'a'), (1, 2)]", &[], &element, fast),
            (Some(false), 0)
        );
        assert_eq!(
            read("[(1, 'a')]", &[], &element, WalkMode::Explain),
            (Some(true), 0)
        );
        assert_eq!(
            read("[(1, 'a'), (1, 2)]", &[], &element, WalkMode::Explain),
            (Some(false), 1)
        );
        assert_eq!(
            read("[(1, 'a')]", &[Schema::Int], &element, fast),
            (None, 0)
        );
        let tailed = Schema::tuple(SeqShape::homogeneous(Schema::Int));
        assert_eq!(read("[(1, 2)]", &[], &tailed, fast), (None, 0));
        let nested = Schema::tuple(SeqShape::fixed([
            Schema::Int,
            Schema::list(SeqShape::homogeneous(Schema::Int)),
        ]));
        assert_eq!(read("[(1, [2])]", &[], &nested, fast), (None, 0));
        state.depth.set(MAX_WALK_DEPTH - 2);
        assert_eq!(read("[(1, 'a')]", &[], &element, fast), (Some(true), 0));
        state.depth.set(MAX_WALK_DEPTH - 1);
        assert_eq!(read("[(1, 'a')]", &[], &element, fast), (None, 0));
        state.depth.set(MAX_WALK_DEPTH);
        assert_eq!(read("[(1, 'a')]", &[], &element, fast), (None, 0));
        state.depth.set(0);

        let value = evaluated(&module, "[(1, 'a')]");
        let listed = value.cast::<PyList>().expect("a list");
        let (mut path, mut out) = (Vec::new(), Vec::new());
        let mut frame = Frame::new(&mut path, &mut out, ctx(fast));
        assert_eq!(
            element_list_matches(listed, &[], &element, &Value::Py(&value), &mut frame),
            Some(true)
        );
    });
}

/// A list of pairs of scalar positions is tested by the two kinds read once for
/// the list, and a list of tuples of another arity by each position's kind,
/// and both answer as the walk does in both modes: a pair refused at either
/// position or holding another number of them, a `bool` an `int` admits, a
/// subclass walked; a named pair alike. A refused position is named at its own
/// index within its element.
#[test]
fn a_list_of_pairs_is_tested_by_the_kinds_read_once() {
    use super::taken::{Reading, counted};
    Python::attach(|py| {
        let module = tuple_subclass(py, c"pairs_tested");
        let pair = Schema::list(SeqShape::homogeneous(Schema::tuple(SeqShape::fixed([
            Schema::Int,
            Schema::Str,
        ]))));
        let triple = Schema::list(SeqShape::homogeneous(Schema::tuple(SeqShape::fixed([
            Schema::Int,
            Schema::Str,
            Schema::Float,
        ]))));
        for (list, source, want, tested) in [
            (&pair, "[(1, 'a')]", true, true),
            (&pair, "[(True, 'a')]", true, true),
            (&pair, "[(1, 'a'), ('a', 'a')]", false, true),
            (&pair, "[(1, 'a'), (1, 2)]", false, true),
            (&pair, "[(1, 'a', 0.5)]", false, true),
            (&pair, "[(1,)]", false, true),
            (&pair, "[SUB]", true, false),
            (&pair, "[(1, 'a')] * 40", true, true),
            (&pair, "[(1, 'a')] * 39 + [(1, 2)]", false, true),
            (&triple, "[(1, 'a', 0.5)]", true, true),
            (&triple, "[(1, 'a', 'b')]", false, true),
            (&triple, "[(1, 'a')]", false, true),
            (&triple, "[SUB]", false, false),
        ] {
            let value = evaluated(&module, source);
            // A pair's reading for the pairs, each position's for the triples.
            let reading = if std::ptr::eq(list, &raw const pair) {
                Reading::PairKinds
            } else {
                Reading::PositionKinds
            };
            let (answer, taken) = counted(reading, || decide(py, list, &value, &[], &[]));
            assert_eq!((answer, taken > 0), (want, tested), "{source}");
        }
        let refused = evaluated(&module, "[(1, 'a'), ('a', 'a')]");
        let (ok, violations) = explain(py, &pair, &refused, &[], &[]);
        let at: Vec<Vec<PathSegment>> = violations.into_iter().map(|v| v.path).collect();
        assert_eq!(
            (ok, at),
            (
                false,
                vec![vec![PathSegment::Index(1), PathSegment::Index(0)]]
            )
        );

        let module = named_tuples(py, c"named_pairs_tested");
        let pool = vec![module.getattr("Point").expect("the class").unbind()];
        let named = Schema::list(SeqShape::homogeneous(named_tuple_schema([
            Schema::Int,
            Schema::Str,
        ])));
        for (source, want, tested) in [
            ("[P, P]", true, true),
            ("[P, WRONG]", false, true),
            ("[SUB]", true, false),
            ("[ELSE]", false, false),
        ] {
            let value = evaluated(&module, source);
            let (answer, taken) = counted(Reading::PairKinds, || {
                decide(py, &named, &value, &pool, &[])
            });
            assert_eq!((answer, taken > 0), (want, tested), "{source}");
        }
    });
}

/// A refinement of an integer between two pooled bounds, the element the
/// refinement-list tests read, with the pool that holds its bounds.
fn bounded_int(py: Python<'_>) -> (Schema, Vec<Py<PyAny>>) {
    let pool = [0i64, 10]
        .map(|bound| PyInt::new(py, bound).into_any().unbind())
        .into();
    let element = Schema::Refine {
        base: Arc::new(Schema::Int),
        constraints: vec![
            Constraint::Ge(OperandIx::new(0)),
            Constraint::Le(OperandIx::new(1)),
        ]
        .into(),
    };
    (element, pool)
}

/// A list whose element is a refinement answers what the walk answers of a
/// tuple of the same elements, which it walks element by element: in both
/// modes, in place and wide enough for a snapshot, and with each refused
/// element named at its own index by the code its own walk records.
#[test]
fn a_list_of_refinements_answers_as_the_walk_does() {
    Python::attach(|py| {
        let (element, pool) = bounded_int(py);
        let list = Schema::list(SeqShape::homogeneous(element.clone()));
        let tuple = Schema::tuple(SeqShape::homogeneous(element));
        let report = |schema: &Schema, value: &Bound<'_, PyAny>| {
            let (ok, violations) = explain(py, schema, value, &pool, &[]);
            let fields: Vec<_> = violations
                .into_iter()
                .map(|v| (v.path, v.code, v.expected, v.value_summary))
                .collect();
            (ok, fields)
        };
        for (source, want) in [
            ("[0, 5, 10]", true),
            ("[True]", true),
            ("[]", true),
            ("[0, -1]", false),
            ("[0, 11]", false),
            ("[0, 'x']", false),
            ("[5] * 40", true),
            ("[5] * 39 + [11]", false),
        ] {
            let listed = evaluate(py, source);
            let tupled = evaluate(py, &format!("tuple({source})"));
            assert_eq!(decide(py, &list, &listed, &pool, &[]), want, "{source}");
            assert_eq!(report(&list, &listed), report(&tuple, &tupled), "{source}");
        }
        let (ok, violations) = explain(py, &list, &evaluate(py, "[-1, 5, 'x', 11]"), &pool, &[]);
        let at: Vec<(Vec<PathSegment>, &str)> = violations
            .into_iter()
            .map(|violation| (violation.path, violation.code))
            .collect();
        assert_eq!(
            (ok, at),
            (
                false,
                vec![
                    (vec![PathSegment::Index(0)], "greater_than_equal"),
                    (vec![PathSegment::Index(2)], "int_type"),
                    (vec![PathSegment::Index(3)], "less_than_equal"),
                ]
            )
        );
    });
}

/// The corpus the explaining readings of refined lists are held to: values of
/// every kind, an `int` whose comparisons answer `False`, and a `str` whose
/// `__len__` lies.
const EXPLAINED_REFINEMENTS: &std::ffi::CStr = c"class Int(int):\n\
    \x20   def __ge__(self, other):\n\
    \x20       return False\n\
    \x20   __gt__ = __le__ = __lt__ = __ge__\n\
    class Lying(str):\n\
    \x20   def __len__(self):\n\
    \x20       return 99\n\
    VALUES = [0, 1, 9, 10, 11, -1, 2 ** 63 - 1, True, False, Int(3), 2 ** 63, 5,\n\
    \x20         2 ** 200, 1.5, 1.25, 2.0, 10.0, 10.5, float('nan'), float('inf'),\n\
    \x20         -0.0, '', 'a', 'ab', 'abc', 'b', 'ba', '\\ud800', Lying('ab'),\n\
    \x20         b'ab', None, [1]]\n";

/// The operands the refinements below bound by: two `int`s, two `float`s and
/// a `nan`.
fn explained_operands(py: Python<'_>) -> Vec<Py<PyAny>> {
    vec![
        PyInt::new(py, 0).into_any().unbind(),
        PyInt::new(py, 10).into_any().unbind(),
        PyFloat::new(py, 1.5).into_any().unbind(),
        PyFloat::new(py, 10.0).into_any().unbind(),
        PyFloat::new(py, f64::NAN).into_any().unbind(),
    ]
}

/// A refinement of `base` by `constraints`.
fn refined_by(base: Schema, constraints: Vec<Constraint>) -> Schema {
    Schema::Refine {
        base: Arc::new(base),
        constraints: constraints.into(),
    }
}

/// Each refinement an explaining walk reads a list of by a reading, over
/// [`explained_operands`], with values that reading admits alone and values
/// it does not, each of which is left to the element's own check.
fn explained_readings() -> Vec<(Schema, &'static str, &'static [&'static str])> {
    let at = OperandIx::new;
    let pattern = |text: &str| Constraint::Regex(text.to_owned());
    vec![
        (
            refined_by(
                Schema::Int,
                vec![Constraint::Ge(at(0)), Constraint::Le(at(1))],
            ),
            "[0, 5, 10, True, Int(5)]",
            &["[-1]", "[11]", "[Int(11)]", "[2 ** 63]"],
        ),
        (
            refined_by(
                Schema::Int,
                vec![Constraint::Gt(at(0)), Constraint::Lt(at(1))],
            ),
            "[1, 9]",
            &["[0]", "[10]"],
        ),
        (
            refined_by(Schema::Float, vec![Constraint::Ge(at(2))]),
            "[1.5, 2.0, float('inf')]",
            &["[1.25]", "[float('nan')]", "[2]"],
        ),
        (
            refined_by(
                Schema::Float,
                vec![Constraint::Gt(at(2)), Constraint::Le(at(3))],
            ),
            "[1.75, 10.0]",
            &["[1.5]", "[10.5]"],
        ),
        (
            refined_by(
                Schema::Str,
                vec![Constraint::MinLen(1), Constraint::MaxLen(2)],
            ),
            "['a', 'ab']",
            &["['']", "['abc']", "[Lying('a')]", "[b'a']"],
        ),
        (
            refined_by(Schema::Str, vec![pattern("[ab]+")]),
            "['a', 'ba']",
            &["['c']", "['\\ud800']", "[Lying('a')]"],
        ),
        (
            refined_by(
                Schema::Str,
                vec![Constraint::MinLen(2), pattern("a.*"), Constraint::MaxLen(2)],
            ),
            "['ab', 'aa']",
            &["['a']", "['abc']", "['ba']"],
        ),
    ]
}

/// An explaining walk reads a list of refinements whose constraints have a
/// reading that runs no Python -- integers in a machine word, floats under
/// float bounds, strings under length bounds and one pattern -- by that reading,
/// and reports what it reports of a tuple of the same values, which it walks
/// element by element: each value of a corpus of every kind alone and all of
/// them in one list, in the full report, the first failure and a count of two,
/// with each failure's location, code, expectation and summary.
#[test]
fn an_explained_list_of_refinements_reports_as_the_walk_does() {
    Python::attach(|py| {
        let module = PyModule::from_code(
            py,
            EXPLAINED_REFINEMENTS,
            c"explained_refinements.py",
            c"explained_refinements",
        )
        .expect("the corpus compiles");
        let values: Vec<Bound<'_, PyAny>> = module
            .getattr("VALUES")
            .expect("the corpus")
            .try_iter()
            .expect("a list")
            .map(|item| item.expect("an element"))
            .collect();
        let pool = explained_operands(py);
        let report = |schema: &Schema, value: &Bound<'_, PyAny>, reported: usize| {
            let index = build_index(py, schema, &[], &pool);
            let mode = WalkMode::explaining(reported);
            let mut state = WalkState::new();
            if mode == WalkMode::ExplainLimited {
                state.limit_to(NonZeroUsize::new(reported).expect("a limited walk counts two"));
            }
            let ctx = Ctx {
                pool: &pool,
                defs: &[],
                index: &index,
                state: &state,
                mode,
            };
            let mut out = Vec::new();
            let ok = member(
                schema,
                &Value::Py(value),
                &mut Frame::new(&mut Vec::new(), &mut out, ctx),
            );
            let fields: Vec<_> = out
                .into_iter()
                .map(|v| (v.path, v.code, v.expected, v.value_summary))
                .collect();
            (ok, fields)
        };
        for (element, ..) in explained_readings() {
            let list = Schema::list(SeqShape::homogeneous(element.clone()));
            let tuple = Schema::tuple(SeqShape::homogeneous(element.clone()));
            for reported in [usize::MAX, 1, 2] {
                for value in &values {
                    let listed = PyList::new(py, [value]).expect("a list").into_any();
                    let tupled = PyTuple::new(py, [value]).expect("a tuple").into_any();
                    assert_eq!(
                        report(&list, &listed, reported),
                        report(&tuple, &tupled, reported),
                        "{element:?} over {value:?}, reporting {reported}"
                    );
                }
                let mixed = PyList::new(py, &values).expect("a list").into_any();
                let tupled = PyTuple::new(py, &values).expect("a tuple").into_any();
                assert_eq!(
                    report(&list, &mixed, reported),
                    report(&tuple, &tupled, reported),
                    "{element:?} over the corpus, reporting {reported}"
                );
            }
        }
    });
}

/// Each reading of an explained list of refinements answers by its bounds
/// alone. Read with a fatal signal recorded, an element the reading does not
/// admit is walked and refused at its base, so the reading admits each value
/// inside its bounds, the ends among them, and no value outside them: a
/// difference the report cannot show, since the walk admits what the reading
/// leaves it. Any other refinement is not a reading's.
#[test]
fn an_explained_list_of_refinements_is_read_by_its_bounds() {
    use super::sequence::refined_list_explained;
    Python::attach(|py| {
        let module = PyModule::from_code(
            py,
            EXPLAINED_REFINEMENTS,
            c"explained_refinements.py",
            c"explained_refinements",
        )
        .expect("the corpus compiles");
        let pool = explained_operands(py);
        let reading = |element: &Schema, source: &str| {
            let Schema::Refine { base, constraints } = element else {
                unreachable!("every case is a refinement")
            };
            let value = evaluated(&module, source);
            let listed = value.cast::<PyList>().expect("a list");
            let index = build_index(py, element, &[], &pool);
            let state = WalkState::new();
            state.signals.fatal_seen.set(true);
            let ctx = Ctx {
                pool: &pool,
                defs: &[],
                index: &index,
                state: &state,
                mode: WalkMode::Explain,
            };
            let (mut path, mut out) = (Vec::new(), Vec::new());
            let mut frame = Frame::new(&mut path, &mut out, ctx);
            refined_list_explained(listed, base, constraints, &Value::Py(&value), &mut frame)
        };
        for (element, admitted, refused) in explained_readings() {
            assert_eq!(
                reading(&element, admitted),
                Some(true),
                "{element:?} over {admitted}"
            );
            for source in refused {
                assert_eq!(
                    reading(&element, source),
                    Some(false),
                    "{element:?} over {source}"
                );
            }
        }
        let at = OperandIx::new;
        let pattern = |text: &str| Constraint::Regex(text.to_owned());
        for element in [
            refined_by(Schema::Int, vec![Constraint::Ge(at(2))]),
            refined_by(Schema::Int, vec![Constraint::MultipleOf(at(1))]),
            refined_by(Schema::Float, vec![Constraint::Le(at(4))]),
            refined_by(Schema::Str, vec![pattern("a.*"), pattern(".*b")]),
            refined_by(Schema::Str, vec![Constraint::Ge(at(0))]),
            refined_by(Schema::Bytes, vec![Constraint::MinLen(1)]),
        ] {
            assert_eq!(
                reading(&element, "[1]"),
                None,
                "{element:?} is the general loop's"
            );
        }
    });
}

/// Order bounds a machine word holds answer, over a list, what the comparisons
/// answer over a tuple of the same values, at every edge of the word, for a value
/// of every kind, and for a bound of every kind the range declines.
#[test]
fn a_list_of_bounded_integers_reads_as_the_comparisons_read_it() {
    Python::attach(|py| {
        let module = PyModule::from_code(
            py,
            c"class Int(int):\n\
              \x20   def __ge__(self, other):\n\
              \x20       return False\n\
              \x20   __gt__ = __le__ = __lt__ = __ge__\n\
              TOP = 2 ** 63 - 1\n\
              LOW = -2 ** 63\n\
              OPERANDS = [0, 5, -1, TOP, LOW, TOP + 1, LOW - 1, True, 1.5, Int(0)]\n\
              VALUES = [0, 1, 4, 5, 6, -1, -2, TOP, TOP - 1, LOW, LOW + 1, TOP + 1,\n\
              \x20         LOW - 1, 2 ** 200, -2 ** 200, True, False, Int(3)]\n",
            c"bounded_integers.py",
            c"bounded_integers",
        )
        .expect("the corpus compiles");
        let list_of = |name: &str| -> Vec<Bound<'_, PyAny>> {
            module
                .getattr(name)
                .expect("the corpus")
                .try_iter()
                .expect("a list")
                .map(|item| item.expect("an element"))
                .collect()
        };
        let operands = list_of("OPERANDS");
        let values = list_of("VALUES");
        let pool: Vec<Py<PyAny>> = operands.iter().map(|o| o.clone().unbind()).collect();
        let bounds: [fn(OperandIx) -> Constraint; 4] = [
            Constraint::Ge,
            Constraint::Gt,
            Constraint::Le,
            Constraint::Lt,
        ];
        let refined = |constraints: Vec<Constraint>| Schema::Refine {
            base: Arc::new(Schema::Int),
            constraints: constraints.into(),
        };
        let mut read = Vec::new();
        for at in 0..pool.len() {
            for bound in bounds {
                read.push(vec![bound(OperandIx::new(at))]);
                for other in bounds {
                    read.push(vec![bound(OperandIx::new(at)), other(OperandIx::new(0))]);
                }
            }
        }
        for constraints in read {
            let element = refined(constraints);
            let list = Schema::list(SeqShape::homogeneous(element.clone()));
            let tuple = Schema::tuple(SeqShape::homogeneous(element));
            for value in &values {
                let listed = PyList::new(py, [value]).expect("a list").into_any();
                let tupled = PyTuple::new(py, [value]).expect("a tuple").into_any();
                assert_eq!(
                    decide(py, &list, &listed, &pool, &[]),
                    decide(py, &tuple, &tupled, &pool, &[]),
                    "{list:?} and {tuple:?} part over {value:?}"
                );
            }
            // Past the word the reading ends, and the elements after one are read
            // by the comparisons all the same.
            let mixed = PyList::new(py, &values).expect("a list").into_any();
            let tupled = PyTuple::new(py, &values).expect("a tuple").into_any();
            assert_eq!(
                decide(py, &list, &mixed, &pool, &[]),
                decide(py, &tuple, &tupled, &pool, &[]),
                "{list:?} and {tuple:?} part over the corpus"
            );
        }
    });
}

/// A fatal signal an element's bound raises ends a list of refined scalars there,
/// for every kind the reader takes: no later element is asked, which is what lets
/// the reader's loop read no flag.
#[test]
fn a_fatal_signal_ends_a_list_of_refined_scalars() {
    Python::attach(|py| {
        let module = PyModule::from_code(
            py,
            c"ASKED = []\n\
              class Interrupting:\n\
              \x20   def __le__(self, other):\n\
              \x20       ASKED.append(other)\n\
              \x20       raise KeyboardInterrupt\n\
              OPERAND = Interrupting()\n",
            c"interrupting_bound.py",
            c"interrupting_bound",
        )
        .expect("the module compiles");
        let asked = module.getattr("ASKED").expect("the list");
        let pool = vec![module.getattr("OPERAND").expect("the operand").unbind()];
        for (base, source) in [
            (Schema::Int, "[1, 2, 3]"),
            (Schema::Float, "[1.5, 2.5, 3.5]"),
            (Schema::Str, "['a', 'b', 'c']"),
        ] {
            asked.call_method0("clear").expect("the list clears");
            let list = Schema::list(SeqShape::homogeneous(Schema::Refine {
                base: Arc::new(base),
                constraints: vec![Constraint::Ge(OperandIx::new(0))].into(),
            }));
            let value = evaluate(py, source);
            assert_eq!(
                decide_with_fatal(py, &list, &value, &pool),
                (false, true),
                "{source}"
            );
            assert_eq!(asked.len().expect("a list"), 1, "{source}");
        }
    });
}

/// A list of refined scalars is read by its kind, and answers what a tuple of
/// the same values answers through each element's own check, for every kind of
/// base the reader takes; any other base is not its.
#[test]
fn a_list_of_refined_scalars_is_read_by_its_kind() {
    Python::attach(|py| {
        let pool: Vec<Py<PyAny>> = vec![
            PyFloat::new(py, 1.5).into_any().unbind(),
            PyFloat::new(py, f64::NAN).into_any().unbind(),
        ];
        let at = OperandIx::new;
        let cases: [(Schema, Vec<Constraint>, &str, bool); 7] = [
            (
                Schema::Int,
                vec![Constraint::MultipleOf(at(0))],
                "[3, 1.5]",
                false,
            ),
            (
                Schema::Int,
                vec![Constraint::Ge(at(0))],
                "[2, True, 3]",
                false,
            ),
            (
                Schema::Float,
                vec![Constraint::Ge(at(0))],
                "[1.5, 2.0]",
                true,
            ),
            (Schema::Float, vec![Constraint::Gt(at(0))], "[1.5]", false),
            (Schema::Float, vec![Constraint::Le(at(1))], "[1.0]", false),
            (
                Schema::Str,
                vec![Constraint::MinLen(2)],
                "['ab', 'abc']",
                true,
            ),
            (
                Schema::Str,
                vec![Constraint::MaxLen(1)],
                "['a', 'ab', 1]",
                false,
            ),
        ];
        let index = ValidatorIndex::default();
        for (base, constraints, source, want) in cases {
            let element = Schema::Refine {
                base: Arc::new(base.clone()),
                constraints: constraints.clone().into(),
            };
            let list = Schema::list(SeqShape::homogeneous(element.clone()));
            let tuple = Schema::tuple(SeqShape::homogeneous(element));
            let listed = evaluate(py, source);
            let tupled = evaluate(py, &format!("tuple({source})"));
            assert_eq!(decide(py, &list, &listed, &pool, &[]), want, "{source}");
            assert_eq!(decide(py, &tuple, &tupled, &pool, &[]), want, "{source}");
            let state = WalkState::new();
            let ctx = Ctx {
                pool: &pool,
                defs: &[],
                index: &index,
                state: &state,
                mode: WalkMode::Fast,
            };
            let value = Value::Py(&listed);
            let read = refined_scalar_list(
                listed.cast::<PyList>().expect("a list"),
                &base,
                &constraints,
                &value,
                &mut Unwritten::default().frame(ctx),
            );
            assert_eq!(read, Some(want), "{source}");
        }
        let state = WalkState::new();
        let ctx = Ctx {
            pool: &pool,
            defs: &[],
            index: &index,
            state: &state,
            mode: WalkMode::Fast,
        };
        let empty = PyList::empty(py);
        let value = empty.clone().into_any();
        assert_eq!(
            refined_scalar_list(
                &empty,
                &Schema::Bool,
                &[Constraint::MinLen(1)],
                &Value::Py(&value),
                &mut Unwritten::default().frame(ctx),
            ),
            None
        );
    });
}

/// An order bound over a float answers what the rich comparison answers, for
/// every bound, a value of every kind and an operand of every kind, those the
/// index holds and those it leaves to the comparison, at the edges where a float
/// stops holding every integer and an integer stops fitting a word, and for an
/// `int` and a `float` that compare by code of their own, read as the numbers
/// they hold.
#[test]
fn an_order_bound_over_a_float_reads_as_the_comparison_reads_it() {
    Python::attach(|py| {
        let module = PyModule::from_code(
            py,
            c"from fractions import Fraction\n\
              class Float(float):\n\
              \x20   def __ge__(self, other):\n\
              \x20       return False\n\
              \x20   __gt__ = __le__ = __lt__ = __ge__\n\
              TOP = 2 ** 53\n\
              NAN = float('nan')\n\
              INF = float('inf')\n\
              OPERANDS = [0.0, -0.0, 1.5, -1.5, NAN, INF, -INF, 5e-324, 1.7976931348623157e308,\n\
              \x20           float(TOP), 0, 1, -1, TOP, -TOP, TOP + 1, -TOP - 1, TOP + 2,\n\
              \x20           2 ** 200, True, False, Fraction(3, 2), Float(1.5)]\n\
              class Int(int):\n\
              \x20   def __ge__(self, other):\n\
              \x20       return True\n\
              \x20   __gt__ = __le__ = __lt__ = __ge__\n\
              VALUES = [0.0, -0.0, 1.0, 1.5, -1.5, NAN, INF, -INF, 5e-324, 1.7976931348623157e308,\n\
              \x20         float(TOP), float(TOP + 2), -float(TOP), 0, 1, -1, 2, TOP, TOP + 1,\n\
              \x20         -TOP, -TOP - 1, 2 ** 63 - 1, -2 ** 63, 2 ** 70, True, Int(1),\n\
              \x20         Float(1.5), Fraction(3, 2), 'x', None]\n\
              HELD = [int.__int__(v) if type(v) is Int else float.__float__(v)\n\
              \x20       if type(v) is Float else v for v in VALUES]\n",
            c"float_bounds.py",
            c"float_bounds",
        )
        .expect("the corpus compiles");
        let list_of = |name: &str| -> Vec<Bound<'_, PyAny>> {
            module
                .getattr(name)
                .expect("the corpus")
                .try_iter()
                .expect("a list")
                .map(|item| item.expect("an element"))
                .collect()
        };
        let operands = list_of("OPERANDS");
        let values = list_of("VALUES");
        let held = list_of("HELD");
        let pool: Vec<Py<PyAny>> = operands.iter().map(|o| o.clone().unbind()).collect();
        let bound_of = |op: CompareOp, at: OperandIx| match op {
            CompareOp::Ge => Constraint::Ge(at),
            CompareOp::Gt => Constraint::Gt(at),
            CompareOp::Le => Constraint::Le(at),
            _ => Constraint::Lt(at),
        };
        for (at, operand) in operands.iter().enumerate() {
            for op in [CompareOp::Ge, CompareOp::Gt, CompareOp::Le, CompareOp::Lt] {
                let schema = Schema::Refine {
                    base: Arc::new(Schema::ANYTHING),
                    constraints: vec![bound_of(op, OperandIx::new(at))].into(),
                };
                for (value, held) in values.iter().zip(&held) {
                    let compared = held
                        .rich_compare(operand, op)
                        .and_then(|answer| answer.is_truthy())
                        .unwrap_or(false);
                    assert_eq!(
                        decide(py, &schema, value, &pool, &[]),
                        compared,
                        "{value:?} {op:?} {operand:?}"
                    );
                }
            }
        }
    });
}

/// An order bound over an instance of a builtin's subclass answers what the value it holds
/// answers, whichever operator the class writes and however it answers with it, for each
/// builtin Python orders and for a `dict` under an operand that orders one, and a list of
/// floats in a range reads its elements so.
#[test]
fn an_order_bound_reads_what_a_subclasss_instance_holds() {
    Python::attach(|py| {
        let module = PyModule::from_code(
            py,
            c"import operator\n\
              NAMES = {'__ge__': operator.ge, '__gt__': operator.gt,\n\
              \x20        '__le__': operator.le, '__lt__': operator.lt}\n\
              class Reads:\n\
              \x20   def __le__(self, other):\n\
              \x20       return other == {'a': 1}\n\
              \x20   __lt__ = __ge__ = __gt__ = __le__\n\
              def own(held, name, order):\n\
              \x20   kind = type(held)\n\
              \x20   def turned(self, other):\n\
              \x20       return kind is dict or not order(kind(self), other)\n\
              \x20   return type('Own', (kind,), {name: turned})(held)\n\
              PAIRS = [(0, 1), (0.5, 1.5), ('a', 'b'), (b'a', b'b'), ([1], [2]), ((1,), (2,)),\n\
              \x20        ({1}, {1, 2}), (frozenset({1}), frozenset({1, 2}))]\n\
              CASES = [(held, own(held, name, order), bound)\n\
              \x20        for pair in PAIRS for held in pair for bound in pair\n\
              \x20        for name, order in NAMES.items()]\n\
              CASES += [(held, own(held, name, order), Reads())\n\
              \x20         for held in ({'a': 1}, {'b': 1}) for name, order in NAMES.items()]\n",
            c"subclass_bounds.py",
            c"subclass_bounds",
        )
        .expect("the corpus compiles");
        let at = OperandIx::new(0);
        for case in module
            .getattr("CASES")
            .expect("the corpus")
            .try_iter()
            .expect("a list")
        {
            let case = case.expect("a case");
            let [held, own, bound] = [0, 1, 2].map(|part| case.get_item(part).expect("a part"));
            let pool = vec![bound.clone().unbind()];
            for (op, constraint) in [
                (CompareOp::Ge, Constraint::Ge(at)),
                (CompareOp::Gt, Constraint::Gt(at)),
                (CompareOp::Le, Constraint::Le(at)),
                (CompareOp::Lt, Constraint::Lt(at)),
            ] {
                let schema = refined_by(Schema::ANYTHING, vec![constraint]);
                let compared = held.rich_compare(&bound, op).expect("one order group");
                let expected = compared.is_truthy().expect("an answer");
                for value in [&held, &own] {
                    assert_eq!(
                        decide(py, &schema, value, &pool, &[]),
                        expected,
                        "{value:?} of {:?} {op:?} {bound:?}",
                        value.get_type()
                    );
                }
            }
        }
        let pool = vec![evaluate(py, "0.5").unbind()];
        let ranged = refined_by(Schema::Float, vec![Constraint::Ge(at)]);
        let ranged = Schema::list(SeqShape::homogeneous(ranged));
        for (list, admitted) in [
            ("[1.5, type('Own', (float,), {})(1.5)]", true),
            ("[1.5, type('Own', (float,), {})(0.25)]", false),
            ("[1.5, 1]", false),
        ] {
            let value = evaluate(py, list);
            assert_eq!(decide(py, &ranged, &value, &pool, &[]), admitted, "{list}");
        }
    });
}

/// A value is compared as it stands, with no question of its class, where it is an exact
/// `int`, `float`, `str` or `bool`, whatever the operand, and where it is of the operand's
/// own type and the index marks that one as deriving from no builtin. An instance of a
/// builtin's subclass never is, nor a value of another type.
#[test]
fn a_value_no_class_need_be_asked_of_is_compared_as_it_stands() {
    Python::attach(|py| {
        let stands = |value: &str, bound: &str, operand| {
            let (value, bound) = (evaluate(py, value), evaluate(py, bound));
            is_compared_as_it_stands(&value, &bound, operand)
        };
        let half = "__import__('fractions').Fraction(1, 2)";
        let day = "__import__('datetime').date(2020, 1, 1)";
        let own = "type('Own', (int,), {})(1)";
        for value in ["1", "1.5", "'a'", "True"] {
            for operand in [None, Some(BoundOperand::Plain), Some(BoundOperand::Derived)] {
                assert!(stands(value, half, operand), "{value} {operand:?}");
            }
        }
        for operand in [BoundOperand::Plain, BoundOperand::Decimal] {
            assert!(stands(day, day, Some(operand)), "{operand:?}");
            assert!(!stands(day, half, Some(operand)), "{operand:?}");
            assert!(!stands(own, "1", Some(operand)), "{operand:?}");
        }
        for operand in [None, Some(BoundOperand::Derived)] {
            assert!(!stands(day, day, operand), "{operand:?}");
        }
    });
}

/// The index holds an operand as a float exactly where a float is that number,
/// and reads a value that fails as its own failure.
#[test]
fn an_operand_is_held_as_a_float_only_where_one_is_that_number() {
    Python::attach(|py| {
        let held = |source: &str| float_operand(&evaluate(py, source));
        assert_eq!(held("1.5"), Some(1.5));
        assert_eq!(held("0"), Some(0.0));
        assert_eq!(held("-3"), Some(-3.0));
        assert_eq!(held("2 ** 53"), Some(9_007_199_254_740_992.0));
        assert_eq!(held("-2 ** 53"), Some(-9_007_199_254_740_992.0));
        assert_eq!(held("2 ** 53 + 1"), None);
        assert_eq!(held("-2 ** 53 - 1"), None);
        assert_eq!(held("2 ** 64"), None);
        assert_eq!(held("True"), None);
        assert_eq!(held("'x'"), None);
        assert!(held("float('nan')").is_some_and(f64::is_nan));

        let pool = vec![evaluate(py, "1.5").unbind(), evaluate(py, "2").unbind()];
        let at = OperandIx::new;
        let schema = Schema::Refine {
            base: Arc::new(Schema::Float),
            constraints: vec![Constraint::Ge(at(0)), Constraint::Lt(at(1))].into(),
        };
        let index = build_index(py, &schema, &[], &pool);
        assert_eq!(index.float_operand(0), Some(1.5));
        assert_eq!(index.float_operand(1), Some(2.0));
        assert_eq!(index.float_operand(2), None);
        let (ok, violations) = explain(py, &schema, &evaluate(py, "1.0"), &pool, &[]);
        let reported: Vec<_> = violations.iter().map(|v| (v.code, &*v.expected)).collect();
        assert!(!ok);
        assert_eq!(reported, [("greater_than_equal", ">= 1.5")]);

        // The cost is the reading's own: it answers an exact float under an
        // operand the index holds, and leaves every other pair to the comparison.
        let state = WalkState::new();
        let ctx = Ctx {
            pool: &pool,
            defs: &[],
            index: &index,
            state: &state,
            mode: WalkMode::Fast,
        };
        let two = evaluate(py, "2.0");
        assert_eq!(
            floats_compared(&two, at(0), CompareOp::Ge, &ctx),
            Some(true)
        );
        assert_eq!(
            floats_compared(&two, at(1), CompareOp::Gt, &ctx),
            Some(false)
        );
        assert_eq!(
            floats_compared(&two, at(1), CompareOp::Le, &ctx),
            Some(true)
        );
        assert_eq!(
            floats_compared(&two, at(0), CompareOp::Lt, &ctx),
            Some(false)
        );
        assert_eq!(floats_compared(&two, at(2), CompareOp::Ge, &ctx), None);
        assert_eq!(
            floats_compared(&evaluate(py, "2"), at(0), CompareOp::Ge, &ctx),
            None
        );
        assert_eq!(
            floats_compared(&evaluate(py, "True"), at(0), CompareOp::Ge, &ctx),
            None
        );
    });
}

/// A value is read as a word where it is an `int` that fits one, a `bool` and a
/// subclass's instance as the number each holds, and the first past the word is
/// told from one of another kind, which is what ends the reading for a list.
#[test]
fn a_machine_word_is_an_int_that_fits_one() {
    Python::attach(|py| {
        let word = |source: &str| super::scalar::machine_word(&evaluate(py, source));
        assert_eq!(word("5"), Ok(Some(5)));
        assert_eq!(word("-7"), Ok(Some(-7)));
        assert_eq!(word("2 ** 63 - 1"), Ok(Some(i64::MAX)));
        assert_eq!(word("-2 ** 63"), Ok(Some(i64::MIN)));
        assert_eq!(word("2 ** 63"), Err(()));
        assert_eq!(word("-2 ** 63 - 1"), Err(()));
        assert_eq!(word("True"), Ok(Some(1)));
        let own = "type('Own', (int,), {'__int__': lambda s: 9, '__index__': lambda s: 9})(5)";
        assert_eq!(word(own), Ok(Some(5)));
        assert_eq!(word("1.0"), Ok(None));
        assert_eq!(word("'x'"), Ok(None));
    });
}

/// A list read as a range asks its elements nothing: an `int` whose `>=` stops
/// the interpreter is read as the number it holds, as a word and past one.
#[test]
fn a_list_read_as_a_range_runs_no_code_of_its_elements() {
    Python::attach(|py| {
        let module = PyModule::from_code(
            py,
            c"class Interrupting(int):\n\
              \x20   def __ge__(self, other):\n\
              \x20       raise KeyboardInterrupt\n\
              VALUE = [1, Interrupting(2), Interrupting(2 ** 70), 4]\n\
              BELOW = [1, Interrupting(-2)]\n",
            c"interrupting_ints.py",
            c"interrupting_ints",
        )
        .expect("the module compiles");
        let pool = vec![evaluate(py, "0").unbind()];
        let list = Schema::list(SeqShape::homogeneous(Schema::Refine {
            base: Arc::new(Schema::Int),
            constraints: vec![Constraint::Ge(OperandIx::new(0))].into(),
        }));
        for (name, admitted) in [("VALUE", true), ("BELOW", false)] {
            let value = module.getattr(name).expect("the value");
            assert_eq!(
                decide_with_fatal(py, &list, &value, &pool),
                (admitted, false),
                "{name}"
            );
        }
    });
}

/// The range takes the bounds a machine word holds and declines every other.
#[test]
fn a_machine_range_is_the_bounds_a_word_holds() {
    Python::attach(|py| {
        let pool: Vec<Py<PyAny>> = vec![
            5_i64.into_pyobject(py).expect("an int").into_any().unbind(),
            i64::MAX
                .into_pyobject(py)
                .expect("an int")
                .into_any()
                .unbind(),
            i64::MIN
                .into_pyobject(py)
                .expect("an int")
                .into_any()
                .unbind(),
            PyBool::new(py, true).to_owned().into_any().unbind(),
            PyFloat::new(py, 1.5).into_any().unbind(),
            evaluate(py, "2 ** 63").unbind(),
        ];
        let index = ValidatorIndex::default();
        let state = WalkState::new();
        let ctx = Ctx {
            pool: &pool,
            defs: &[],
            index: &index,
            state: &state,
            mode: WalkMode::Fast,
        };
        let range = |constraints: &[Constraint]| machine_range(constraints, ctx, py);
        let at = OperandIx::new;
        assert_eq!(range(&[Constraint::Ge(at(0))]), Some((5, i64::MAX)));
        assert_eq!(range(&[Constraint::Gt(at(0))]), Some((6, i64::MAX)));
        assert_eq!(range(&[Constraint::Le(at(0))]), Some((i64::MIN, 5)));
        assert_eq!(range(&[Constraint::Lt(at(0))]), Some((i64::MIN, 4)));
        assert_eq!(
            range(&[Constraint::Ge(at(2)), Constraint::Le(at(1))]),
            Some((i64::MIN, i64::MAX))
        );
        for declined in [
            Constraint::Gt(at(1)),
            Constraint::Lt(at(2)),
            Constraint::Ge(at(3)),
            Constraint::Ge(at(4)),
            Constraint::Ge(at(5)),
            Constraint::MinLen(1),
        ] {
            assert_eq!(range(&[declined]), None);
        }
    });
}

/// A list of refinements that moves while it is read is reported as moved, as
/// the walk reports any list that moves: here the predicate empties the list
/// it is asked about at the first element.
#[test]
fn a_list_of_refinements_that_moves_is_reported_moved() {
    Python::attach(|py| {
        let module = PyModule::from_code(
            py,
            c"VALUE = []\n\
              def shrink(x):\n\
              \x20   VALUE.clear()\n\
              \x20   return True\n",
            c"shrinking_refinements.py",
            c"shrinking_refinements",
        )
        .expect("the module compiles");
        let pool = vec![module.getattr("shrink").expect("the predicate").unbind()];
        let list = Schema::list(SeqShape::homogeneous(Schema::Refine {
            base: Arc::new(Schema::Int),
            constraints: vec![Constraint::Predicate(PredIx::new(0))].into(),
        }));
        let value = module.getattr("VALUE").expect("the list");
        let fill = || {
            value
                .call_method1("extend", ([1i64, 2, 3],))
                .expect("the list fills");
        };
        fill();
        assert!(!holds(py, &list, &value, &pool, &[]));
        fill();
        let (ok, violations) = explain(py, &list, &value, &pool, &[]);
        let codes: Vec<&str> = violations.iter().map(|v| v.code).collect();
        assert_eq!((ok, codes), (false, vec![MUTATED_CODE.as_str()]));
    });
}

/// The refinement-list reader checks every element by its refinement, in the
/// walk's own mode: a deciding walk stops at the first element refused, an
/// explaining one names each, and one that fails fast the first. It declines
/// behind a fixed prefix and where the level below the list is not free, and
/// with that level and none below it refuses an element as too deep, as the
/// walk does; the reader a list arm hands its tails to reaches it.
#[test]
fn a_list_of_refinements_is_read_by_each_refinement() {
    use super::sequence::element_list_matches;
    Python::attach(|py| {
        let (element, pool) = bounded_int(py);
        let list = Schema::list(SeqShape::homogeneous(element.clone()));
        let index = build_index(py, &list, &[], &pool);
        let state = WalkState::new();
        let ctx = |mode| Ctx {
            pool: &pool,
            defs: &[],
            index: &index,
            state: &state,
            mode,
        };
        let read = |source: &str, prefix: &[Schema], mode| {
            let value = evaluate(py, source);
            let listed = value.cast::<PyList>().expect("a list");
            let (mut path, mut out) = (Vec::new(), Vec::new());
            let mut frame = Frame::new(&mut path, &mut out, ctx(mode));
            let answer =
                element_list_matches(listed, prefix, &element, &Value::Py(&value), &mut frame);
            let at: Vec<Vec<PathSegment>> = out.into_iter().map(|v| v.path).collect();
            (answer, at)
        };
        let fast = WalkMode::Fast;
        let index_of = |at| vec![PathSegment::Index(at)];
        assert_eq!(read("[0, 5]", &[], fast), (Some(true), vec![]));
        assert_eq!(read("[11, 5]", &[], fast), (Some(false), vec![]));
        assert_eq!(read("[5]", &[], WalkMode::Explain), (Some(true), vec![]));
        assert_eq!(
            read("[-1, 5, 11]", &[], WalkMode::Explain),
            (Some(false), vec![index_of(0), index_of(2)])
        );
        assert_eq!(
            read("[-1, 5, 11]", &[], WalkMode::ExplainFailFast),
            (Some(false), vec![index_of(0)])
        );
        assert_eq!(read("[5]", &[Schema::Int], fast), (None, vec![]));
        state.depth.set(MAX_WALK_DEPTH - 2);
        assert_eq!(read("[5]", &[], fast), (Some(true), vec![]));
        // The element takes the last level, and its base finds none: refused
        // as too deep, where the walk refuses it.
        state.depth.set(MAX_WALK_DEPTH - 1);
        assert_eq!(
            read("[5]", &[], WalkMode::Explain),
            (Some(false), vec![index_of(0)])
        );
        state.depth.set(MAX_WALK_DEPTH);
        assert_eq!(read("[5]", &[], fast), (None, vec![]));
        state.depth.set(0);
    });
}

/// A list whose element is a record answers what the walk answers of a tuple
/// of the same elements, which it walks element by element: in both modes, in
/// place and wide enough for a snapshot, and with each refused element's
/// failures named under its own index.
#[test]
fn a_list_of_records_answers_as_the_walk_does() {
    Python::attach(|py| {
        let record = Schema::keyed_map(
            vec![
                field("id", Schema::Int, true),
                field(
                    "tags",
                    Schema::list(SeqShape::homogeneous(Schema::Str)),
                    false,
                ),
            ],
            Vec::new(),
        );
        let list = Schema::list(SeqShape::homogeneous(record.clone()));
        let tuple = Schema::tuple(SeqShape::homogeneous(record));
        let report = |schema: &Schema, value: &Bound<'_, PyAny>| {
            let (ok, violations) = explain(py, schema, value, &[], &[]);
            let fields: Vec<_> = violations
                .into_iter()
                .map(|v| (v.path, v.code, v.expected, v.value_summary))
                .collect();
            (ok, fields)
        };
        for (source, want) in [
            ("[{'id': 1}, {'id': 2, 'tags': ['a']}]", true),
            ("[]", true),
            ("[{}]", false),
            ("[{'id': 'x'}]", false),
            ("[{'id': 1, 'tags': [1]}]", false),
            ("[{'id': 1, 'other': 2}]", false),
            ("[5]", false),
            ("[{'id': 1}] * 40", true),
            ("[{'id': 1}] * 39 + [{'id': None}]", false),
        ] {
            let listed = evaluate(py, source);
            let tupled = evaluate(py, &format!("tuple({source})"));
            assert_eq!(decide(py, &list, &listed, &[], &[]), want, "{source}");
            assert_eq!(report(&list, &listed), report(&tuple, &tupled), "{source}");
        }
        let value = evaluate(py, "[{'id': 'x', 'tags': [1]}, {'id': 1}, 7]");
        let (ok, violations) = explain(py, &list, &value, &[], &[]);
        let at: Vec<Vec<PathSegment>> = violations
            .into_iter()
            .map(|violation| violation.path)
            .collect();
        let key = |name: &str| PathSegment::Key(name.into());
        assert_eq!(
            (ok, at),
            (
                false,
                vec![
                    vec![PathSegment::Index(0), key("id")],
                    vec![PathSegment::Index(0), key("tags"), PathSegment::Index(0)],
                    vec![PathSegment::Index(2)],
                ]
            )
        );
    });
}

/// The record-list reader checks every element by its record, in the walk's
/// own mode: a deciding walk stops at the first element refused, an explaining
/// one names each, and one that fails fast the first. It declines behind a
/// fixed prefix and where the level below the list is not free, with that
/// level and none below it refuses a field as too deep, as the walk does, and
/// after a fatal signal refuses even a record that reads nothing, as `member`
/// refuses every node after one.
#[test]
fn a_list_of_records_is_read_by_each_record() {
    use super::sequence::element_list_matches;
    Python::attach(|py| {
        let record = Schema::keyed_map(vec![field("id", Schema::Int, true)], Vec::new());
        let empty = Schema::keyed_map(Vec::new(), Vec::new());
        let index = build_index(py, &record, &[], &[]);
        let state = WalkState::new();
        let ctx = |mode| Ctx {
            pool: &[],
            defs: &[],
            index: &index,
            state: &state,
            mode,
        };
        let read = |element: &Schema, source: &str, prefix: &[Schema], mode| {
            let value = evaluate(py, source);
            let listed = value.cast::<PyList>().expect("a list");
            let (mut path, mut out) = (Vec::new(), Vec::new());
            let mut frame = Frame::new(&mut path, &mut out, ctx(mode));
            let answer =
                element_list_matches(listed, prefix, element, &Value::Py(&value), &mut frame);
            let at: Vec<Vec<PathSegment>> = out.into_iter().map(|v| v.path).collect();
            (answer, at)
        };
        let fast = WalkMode::Fast;
        let id_at = |at| vec![PathSegment::Index(at), PathSegment::Key("id".into())];
        let two = "[{'id': 1}, {'id': 2}]";
        let refused = "[{'id': 'x'}, {'id': 2}, {'id': None}]";
        assert_eq!(read(&record, two, &[], fast), (Some(true), vec![]));
        assert_eq!(read(&record, refused, &[], fast), (Some(false), vec![]));
        assert_eq!(
            read(&record, refused, &[], WalkMode::Explain),
            (Some(false), vec![id_at(0), id_at(2)])
        );
        assert_eq!(
            read(&record, refused, &[], WalkMode::ExplainFailFast),
            (Some(false), vec![id_at(0)])
        );
        assert_eq!(read(&record, two, &[Schema::Int], fast), (None, vec![]));
        state.depth.set(MAX_WALK_DEPTH - 2);
        assert_eq!(read(&record, two, &[], fast), (Some(true), vec![]));
        // The record takes the last level, and its field finds none: refused
        // as too deep, where the walk refuses it.
        state.depth.set(MAX_WALK_DEPTH - 1);
        assert_eq!(
            read(&record, "[{'id': 1}]", &[], WalkMode::Explain),
            (Some(false), vec![id_at(0)])
        );
        state.depth.set(MAX_WALK_DEPTH);
        assert_eq!(read(&record, two, &[], fast), (None, vec![]));
        state.depth.set(0);
        assert_eq!(read(&empty, "[{}]", &[], fast), (Some(true), vec![]));
        state.signals.fatal_seen.set(true);
        assert_eq!(
            read(&empty, "[{}]", &[], WalkMode::Explain),
            (Some(false), vec![])
        );
        state.signals.fatal_seen.set(false);
    });
}

/// A parsed array of records answers what the walk answers of the list the
/// same text evaluates to, behind a fixed prefix too, and an explaining walk,
/// which the reader leaves to the general loop, names a refused element at its
/// index, as that loop does.
#[test]
fn a_parsed_array_of_records_answers_as_the_list_does() {
    Python::attach(|py| {
        let record = Schema::keyed_map(
            vec![
                field("id", Schema::Int, true),
                field(
                    "tags",
                    Schema::list(SeqShape::homogeneous(Schema::Str)),
                    false,
                ),
            ],
            Vec::new(),
        );
        let list = Schema::list(SeqShape::homogeneous(record.clone()));
        let after_an_int = Schema::list(SeqShape::prefix_tail([Schema::Int], record));
        for source in [
            r#"[{"id": 1}, {"id": 2, "tags": ["a"]}]"#,
            "[]",
            "[{}]",
            r#"[{"id": "x"}]"#,
            r#"[{"id": 1, "tags": [1]}]"#,
            r#"[{"id": 1, "other": 2}]"#,
            "[5]",
            r#"[{"id": 1}, {"id": 1, "id": "x"}]"#,
            r#"[5, {"id": 1}]"#,
        ] {
            let parsed = JsonValue::parse(source.as_bytes(), false).expect("the JSON parses");
            let listed = evaluate(py, source);
            for schema in [&list, &after_an_int] {
                assert_eq!(
                    holds_json(py, schema, &parsed),
                    decide(py, schema, &listed, &[], &[]),
                    "{source}"
                );
            }
        }
        let parsed =
            JsonValue::parse(br#"[{"id": 1}, {"id": "x"}]"#, false).expect("the JSON parses");
        let (ok, violations) = explain_json(py, &list, &parsed);
        let at: Vec<Vec<PathSegment>> = violations.into_iter().map(|v| v.path).collect();
        assert_eq!((ok, at), (false, vec![vec![PathSegment::Index(1)]]));
    });
}

/// The parsed-array reader checks every element by its record and stops at
/// the first it refuses; it declines where the level below the array is not
/// free, and after a fatal signal refuses even a record that reads nothing, as
/// `member` refuses every node after one.
#[test]
fn a_parsed_array_of_records_is_read_by_each_record() {
    use super::sequence::record_array_matches;
    Python::attach(|py| {
        let fields = vec![field("id", Schema::Int, true)];
        let record = Schema::keyed_map(fields.clone(), Vec::new());
        let index = build_index(py, &record, &[], &[]);
        let state = WalkState::new();
        let ctx = Ctx {
            pool: &[],
            defs: &[],
            index: &index,
            state: &state,
            mode: WalkMode::Fast,
        };
        let empty = Schema::keyed_map(Vec::new(), Vec::new());
        let read = |element: &Schema, source: &str| {
            let parsed = JsonValue::parse(source.as_bytes(), false).expect("the JSON parses");
            let JsonValue::Array(items) = &parsed else {
                panic!("an array");
            };
            let (mut path, mut out) = (Vec::new(), Vec::new());
            record_array_matches(
                element,
                py,
                items,
                &mut Frame::new(&mut path, &mut out, ctx),
            )
        };
        assert_eq!(read(&record, r#"[{"id": 1}, {"id": 2}]"#), Some(true));
        assert_eq!(read(&record, r#"[{"id": 1}, {"id": "x"}]"#), Some(false));
        assert_eq!(read(&record, r#"[{"id": "x"}, {"id": 2}]"#), Some(false));
        assert_eq!(
            read(&Schema::Int, "[1]"),
            None,
            "only a record is read here"
        );
        state.depth.set(MAX_WALK_DEPTH - 2);
        assert_eq!(read(&record, r#"[{"id": 1}]"#), Some(true));
        state.depth.set(MAX_WALK_DEPTH);
        assert_eq!(read(&record, r#"[{"id": 1}]"#), None);
        state.depth.set(0);
        assert_eq!(read(&empty, "[{}]"), Some(true));
        state.signals.fatal_seen.set(true);
        assert_eq!(read(&empty, "[{}]"), Some(false));
        state.signals.fatal_seen.set(false);
    });
}

/// A parsed array is read by the reader for its element where one takes it --
/// one scalar kind, a union of them, a record -- and declines to the general
/// loop for any other element, for a scalar or a union where the levels their
/// tests need are not free, and for every element in an explaining walk.
#[test]
fn a_parsed_array_is_read_by_the_reader_for_its_element() {
    use super::sequence::json_array_read;
    Python::attach(|py| {
        let record = Schema::keyed_map(vec![field("id", Schema::Int, true)], Vec::new());
        let nullable = Schema::union(vec![Schema::Int, Schema::NoneType]);
        let of_ints = Schema::list(SeqShape::homogeneous(Schema::Int));
        let index = build_index(py, &record, &[], &[]);
        let state = WalkState::new();
        let ctx = Ctx {
            pool: &[],
            defs: &[],
            index: &index,
            state: &state,
            mode: WalkMode::Fast,
        };
        let read = |element: &Schema, source: &str| {
            let parsed = JsonValue::parse(source.as_bytes(), false).expect("the JSON parses");
            let JsonValue::Array(items) = &parsed else {
                panic!("an array");
            };
            let (mut path, mut out) = (Vec::new(), Vec::new());
            json_array_read(
                element,
                py,
                items,
                &mut Frame::new(&mut path, &mut out, ctx),
            )
        };
        assert_eq!(read(&Schema::Int, "[1, 2]"), Some(true));
        assert_eq!(read(&Schema::Int, r#"[1, "x"]"#), Some(false));
        assert_eq!(read(&nullable, "[1, null]"), Some(true));
        assert_eq!(read(&nullable, r#"[1, "x"]"#), Some(false));
        assert_eq!(read(&record, r#"[{"id": 1}]"#), Some(true));
        assert_eq!(read(&record, r#"[{"id": "x"}]"#), Some(false));
        assert_eq!(read(&of_ints, "[[1]]"), None);
        state.depth.set(MAX_WALK_DEPTH);
        assert_eq!(read(&Schema::Int, "[1]"), None);
        assert_eq!(read(&nullable, "[1]"), None);
        state.depth.set(0);
        let explaining = Ctx {
            mode: WalkMode::Explain,
            ..ctx
        };
        let parsed = JsonValue::parse(b"[1]", false).expect("the JSON parses");
        let JsonValue::Array(items) = &parsed else {
            panic!("an array");
        };
        let (mut path, mut out) = (Vec::new(), Vec::new());
        for element in [&Schema::Int, &nullable, &record] {
            let mut frame = Frame::new(&mut path, &mut out, explaining);
            assert_eq!(
                json_array_read(element, py, items, &mut frame),
                None,
                "an explaining walk reads a document through the general loop"
            );
        }
    });
}

/// A module holding a named tuple `Point(x: int, y: str)`, a subclass of it,
/// a second named tuple of the same fields, and instances of each the
/// named-tuple list tests read, under the name its test gives, for the reason
/// `union_classes` takes one.
fn named_tuples<'py>(py: Python<'py>, name: &std::ffi::CStr) -> Bound<'py, PyModule> {
    PyModule::from_code(
        py,
        c"from typing import NamedTuple\n\
          class Point(NamedTuple):\n\
          \x20   x: int\n\
          \x20   y: str\n\
          class Moved(Point):\n\
          \x20   pass\n\
          class Other(NamedTuple):\n\
          \x20   x: int\n\
          \x20   y: str\n\
          P, WRONG, SUB, ELSE = Point(1, 'a'), Point(1, 2), Moved(2, 'b'), Other(1, 'a')\n",
        c"named_tuples_listed.py",
        name,
    )
    .expect("the module compiles")
}

/// A named tuple as the frontend lowers one: the meet of its class, pooled at
/// slot 0, and the tuple its fields lay out.
fn named_tuple_schema(positions: impl IntoIterator<Item = Schema>) -> Schema {
    Schema::meet([
        Schema::Instance(ClassIx::new(0)),
        Schema::tuple(SeqShape::fixed(positions)),
    ])
}

/// A list whose element is a named tuple of scalar fields answers what the
/// walk answers in both modes: an instance of the class whose positions pass
/// is admitted, a subclass instance walked and admitted, a plain tuple or
/// another named tuple of the same fields refused, in place and through a
/// snapshot, and a refused position is named at its own index within its
/// element.
#[test]
fn a_list_of_named_tuples_answers_as_the_walk_does() {
    Python::attach(|py| {
        let module = named_tuples(py, c"named_tuples_answered");
        let pool = vec![module.getattr("Point").expect("the class").unbind()];
        let list = Schema::list(SeqShape::homogeneous(named_tuple_schema([
            Schema::Int,
            Schema::Str,
        ])));
        for (source, want) in [
            ("[P, P]", true),
            ("[Point(True, 'a')]", true),
            ("[P, SUB]", true),
            ("[]", true),
            ("[P, WRONG]", false),
            ("[P, (1, 'a')]", false),
            ("[P, ELSE]", false),
            ("[P, 1]", false),
            ("[P] * 40", true),
            ("[P] * 39 + [SUB]", true),
            ("[P] * 39 + [WRONG]", false),
        ] {
            assert_eq!(
                decide(py, &list, &evaluated(&module, source), &pool, &[]),
                want,
                "{source}"
            );
        }
        let refused = evaluated(&module, "[P, WRONG]");
        let (ok, violations) = explain(py, &list, &refused, &pool, &[]);
        let at: Vec<Vec<PathSegment>> = violations.into_iter().map(|v| v.path).collect();
        assert_eq!(
            (ok, at),
            (
                false,
                vec![vec![PathSegment::Index(1), PathSegment::Index(1)]]
            )
        );
    });
}

/// The named-tuple reader settles an element of exactly the class whose
/// positions pass and walks any other, in both modes. It declines behind a
/// fixed prefix, for a meet of other conjuncts, for a tuple with a tail or a
/// position that is not a scalar, and where the three levels below the list
/// are not free; the reader a list arm hands its tails to reaches it.
#[test]
fn a_list_of_named_tuples_is_read_by_a_test_of_each_element() {
    use super::sequence::{element_list_matches, named_tuple_list_matches};
    Python::attach(|py| {
        let module = named_tuples(py, c"named_tuples_read");
        let pool = vec![module.getattr("Point").expect("the class").unbind()];
        let element = named_tuple_schema([Schema::Int, Schema::Str]);
        let list = Schema::list(SeqShape::homogeneous(element.clone()));
        let index = build_index(py, &list, &[], &pool);
        let state = WalkState::new();
        let ctx = |mode| Ctx {
            pool: &pool,
            defs: &[],
            index: &index,
            state: &state,
            mode,
        };
        let read = |source: &str, prefix: &[Schema], element: &Schema, mode| {
            let Schema::Intersection(members) = element else {
                unreachable!("a meet")
            };
            let value = evaluated(&module, source);
            let listed = value.cast::<PyList>().expect("a list");
            let (mut path, mut out) = (Vec::new(), Vec::new());
            let mut frame = Frame::new(&mut path, &mut out, ctx(mode));
            let answer = named_tuple_list_matches(
                listed,
                prefix,
                element,
                members,
                &Value::Py(&value),
                &mut frame,
            );
            (answer, out.len())
        };
        let fast = WalkMode::Fast;
        assert_eq!(read("[P, SUB]", &[], &element, fast), (Some(true), 0));
        assert_eq!(read("[P, WRONG]", &[], &element, fast), (Some(false), 0));
        assert_eq!(read("[P, ELSE]", &[], &element, fast), (Some(false), 0));
        assert_eq!(
            read("[P, SUB]", &[], &element, WalkMode::Explain),
            (Some(true), 0)
        );
        assert_eq!(
            read("[P, WRONG]", &[], &element, WalkMode::Explain),
            (Some(false), 1)
        );
        assert_eq!(read("[P]", &[Schema::Int], &element, fast), (None, 0));
        let record = Schema::meet([
            Schema::Instance(ClassIx::new(0)),
            Schema::attr_record(vec![attribute("x", Schema::Int)]),
        ]);
        assert_eq!(read("[P]", &[], &record, fast), (None, 0));
        let tailed = Schema::meet([
            Schema::Instance(ClassIx::new(0)),
            Schema::tuple(SeqShape::homogeneous(Schema::Int)),
        ]);
        assert_eq!(read("[P]", &[], &tailed, fast), (None, 0));
        let nested = named_tuple_schema([
            Schema::Int,
            Schema::list(SeqShape::homogeneous(Schema::Str)),
        ]);
        assert_eq!(read("[P]", &[], &nested, fast), (None, 0));
        state.depth.set(MAX_WALK_DEPTH - 3);
        assert_eq!(read("[P]", &[], &element, fast), (Some(true), 0));
        state.depth.set(MAX_WALK_DEPTH - 2);
        assert_eq!(read("[P]", &[], &element, fast), (None, 0));
        state.depth.set(MAX_WALK_DEPTH - 1);
        assert_eq!(read("[P]", &[], &element, fast), (None, 0));
        state.depth.set(0);

        let value = evaluated(&module, "[P]");
        let listed = value.cast::<PyList>().expect("a list");
        let (mut path, mut out) = (Vec::new(), Vec::new());
        let mut frame = Frame::new(&mut path, &mut out, ctx(fast));
        assert_eq!(
            element_list_matches(listed, &[], &element, &Value::Py(&value), &mut frame),
            Some(true)
        );
    });
}

/// A list of each scalar kind or `None` answers alike in both modes through
/// the kind's own loop, read in place and wide enough for a snapshot: every
/// element passing, or the last failing, which the report names at its index.
#[test]
fn a_list_of_each_scalar_kind_or_none_is_read_by_its_own_loop() {
    Python::attach(|py| {
        for (kind, good, bad) in scalar_kinds().into_iter().take(5) {
            let (Some(good), Some(bad)) = (good, bad) else {
                unreachable!("the first five kinds have a value each way")
            };
            let list = Schema::list(SeqShape::homogeneous(Schema::union([
                kind,
                Schema::NoneType,
            ])));
            for width in [2, 40] {
                let value = evaluate(py, &format!("[{good}, None] * {}", width / 2));
                assert!(decide(py, &list, &value, &[], &[]), "{good} x{width}");
                let source = format!("[{good}, None] * {} + [{bad}]", width / 2);
                let value = evaluate(py, &source);
                assert!(!decide(py, &list, &value, &[], &[]), "{source}");
                let (_, violations) = explain(py, &list, &value, &[], &[]);
                assert_eq!(
                    violations[0].path,
                    vec![PathSegment::Index(width)],
                    "{source}"
                );
            }
        }
    });
}

/// The nullable reader answers a list of each scalar kind or `None` in both
/// modes through that kind's loop, and declines for a kind it has no loop of
/// its own for.
#[test]
fn a_list_of_a_scalar_or_none_is_answered_by_its_reader() {
    use super::sequence::nullable_list_matches;
    Python::attach(|py| {
        let index = build_index(py, &Schema::NoneType, &[], &[]);
        let state = WalkState::new();
        let read = |source: &str, kind: &Schema, mode| {
            let union = Schema::union([kind.clone(), Schema::NoneType]);
            let value = evaluate(py, source);
            let listed = value.cast::<PyList>().expect("a list");
            let ctx = Ctx {
                pool: &[],
                defs: &[],
                index: &index,
                state: &state,
                mode,
            };
            let (mut path, mut out) = (Vec::new(), Vec::new());
            let mut frame = Frame::new(&mut path, &mut out, ctx);
            let answer =
                nullable_list_matches(listed, &union, kind, &Value::Py(&value), &mut frame);
            (answer, out.len())
        };
        for mode in [WalkMode::Fast, WalkMode::Explain] {
            let recorded = usize::from(mode.explains());
            for (kind, good, bad) in scalar_kinds().into_iter().take(5) {
                let (Some(good), Some(bad)) = (good, bad) else {
                    unreachable!("the first five kinds have a value each way")
                };
                assert_eq!(
                    read(&format!("[{good}, None]"), &kind, mode),
                    (Some(true), 0),
                    "{good}"
                );
                assert_eq!(
                    read(&format!("[{good}, None, {bad}]"), &kind, mode),
                    (Some(false), recorded),
                    "{bad}"
                );
            }
            assert_eq!(read("[None]", &Schema::NoneType, mode), (None, 0));
        }
    });
}

/// A homogeneous tuple of each scalar kind answers alike in both modes, the
/// explaining walk through the kind's own test: every element passing, or the
/// last failing, which the report names at its index.
#[test]
fn a_tuple_of_each_scalar_kind_is_explained_by_its_own_test() {
    Python::attach(|py| {
        for (kind, good, bad) in scalar_kinds() {
            let tuple = Schema::tuple(SeqShape::homogeneous(kind));
            if let Some(good) = good {
                let value = evaluate(py, &format!("({good},) * 3"));
                assert!(decide(py, &tuple, &value, &[], &[]), "{good} x3");
            }
            let Some(bad) = bad else {
                continue;
            };
            let source = match good {
                Some(good) => format!("({good},) * 2 + ({bad},)"),
                None => format!("({bad},)"),
            };
            let value = evaluate(py, &source);
            assert!(!decide(py, &tuple, &value, &[], &[]), "{source}");
            let (_, violations) = explain(py, &tuple, &value, &[], &[]);
            let refused_at = if good.is_some() { 2 } else { 0 };
            assert_eq!(
                violations[0].path,
                vec![PathSegment::Index(refused_at)],
                "{source}"
            );
        }
    });
}

/// A module holding a dataclass `Pair(x: int, y: str)`, a subclass of it, a
/// second dataclass of the same fields, and instances of each the
/// dataclass-list tests read, under the name its test gives, for the reason
/// `union_classes` takes one.
///
/// It imports `typing` before its first dataclass, as every module these tests
/// build a dataclass in does: `dataclasses` reads `typing` out of `sys.modules`
/// without the import lock, so a test thread still importing it leaves a
/// module without `ClassVar` for the decorator to read, where the import waits
/// for the one under way.
fn dataclasses_listed<'py>(py: Python<'py>, name: &std::ffi::CStr) -> Bound<'py, PyModule> {
    PyModule::from_code(
        py,
        c"import dataclasses, typing\n\
          @dataclasses.dataclass\n\
          class Pair:\n\
          \x20   x: int\n\
          \x20   y: str\n\
          class Moved(Pair):\n\
          \x20   pass\n\
          @dataclasses.dataclass\n\
          class Other:\n\
          \x20   x: int\n\
          \x20   y: str\n\
          P, WRONG, SUB, ELSE = Pair(1, 'a'), Pair(1, 2), Moved(2, 'b'), Other(1, 'a')\n",
        c"dataclasses_listed.py",
        name,
    )
    .expect("the module compiles")
}

/// A dataclass as the frontend lowers one: the meet of its class, pooled at
/// slot 0, and the record of its fields.
fn class_record_schema() -> Schema {
    Schema::meet([
        Schema::Instance(ClassIx::new(0)),
        Schema::attr_record(vec![
            attribute("x", Schema::Int),
            attribute("y", Schema::Str),
        ]),
    ])
}

/// A list whose element is a dataclass answers what the walk answers in both
/// modes -- an instance of the class whose fields pass, a subclass instance
/// walked and admitted, another class of the same fields refused -- and a
/// refused field is named at its element's index.
#[test]
fn a_list_of_dataclasses_answers_as_the_walk_does() {
    Python::attach(|py| {
        let module = dataclasses_listed(py, c"dataclasses_answered");
        let pool = vec![module.getattr("Pair").expect("the class").unbind()];
        let list = Schema::list(SeqShape::homogeneous(class_record_schema()));
        for (source, want) in [
            ("[P, P]", true),
            ("[P, SUB]", true),
            ("[]", true),
            ("[P, WRONG]", false),
            ("[P, ELSE]", false),
            ("[P, 1]", false),
        ] {
            assert_eq!(
                decide(py, &list, &evaluated(&module, source), &pool, &[]),
                want,
                "{source}"
            );
        }
        let refused = evaluated(&module, "[P, WRONG]");
        let (ok, violations) = explain(py, &list, &refused, &pool, &[]);
        let at: Vec<Vec<PathSegment>> = violations.into_iter().map(|v| v.path).collect();
        assert_eq!(
            (ok, at),
            (
                false,
                vec![vec![PathSegment::Index(1), PathSegment::Key("y".into())]]
            )
        );
    });
}

/// The dataclass-list reader walks an element of exactly the class as its
/// record and any other element whole, in both modes. It declines behind a
/// fixed prefix; an element is walked whole where the two levels below the
/// list are not free, which refuses at the bound as the walk does; and the
/// reader a list arm hands its tails to reaches it.
#[test]
fn a_list_of_dataclasses_is_read_as_its_records() {
    use super::sequence::{class_record_list_matches, element_list_matches};
    Python::attach(|py| {
        let module = dataclasses_listed(py, c"dataclasses_read");
        let pool = vec![module.getattr("Pair").expect("the class").unbind()];
        let element = class_record_schema();
        let Schema::Intersection(members) = &element else {
            unreachable!("a meet")
        };
        let [_, Schema::AttrRecord { fields }] = &members[..] else {
            unreachable!("a class and its record")
        };
        let list = Schema::list(SeqShape::homogeneous(element.clone()));
        let index = build_index(py, &list, &[], &pool);
        let state = WalkState::new();
        let ctx = |mode| Ctx {
            pool: &pool,
            defs: &[],
            index: &index,
            state: &state,
            mode,
        };
        let read = |source: &str, prefix: &[Schema], mode| {
            let value = evaluated(&module, source);
            let listed = value.cast::<PyList>().expect("a list");
            let (mut path, mut out) = (Vec::new(), Vec::new());
            let mut frame = Frame::new(&mut path, &mut out, ctx(mode));
            let answer = class_record_list_matches(
                listed,
                prefix,
                &element,
                ClassIx::new(0),
                fields,
                &Value::Py(&value),
                &mut frame,
            );
            (answer, out.len())
        };
        let fast = WalkMode::Fast;
        assert_eq!(read("[P, SUB]", &[], fast), (Some(true), 0));
        assert_eq!(read("[P, WRONG]", &[], fast), (Some(false), 0));
        assert_eq!(read("[P, ELSE]", &[], fast), (Some(false), 0));
        assert_eq!(read("[P, SUB]", &[], WalkMode::Explain), (Some(true), 0));
        assert_eq!(read("[P, WRONG]", &[], WalkMode::Explain), (Some(false), 1));
        assert_eq!(read("[P]", &[Schema::Int], fast), (None, 0));
        state.depth.set(MAX_WALK_DEPTH - 3);
        assert_eq!(read("[P]", &[], fast), (Some(true), 0));
        // Each field's level is past the bound: the record reports both, as
        // the walk through the meet does.
        state.depth.set(MAX_WALK_DEPTH - 2);
        assert_eq!(read("[P]", &[], fast), (Some(false), 0));
        assert_eq!(read("[P]", &[], WalkMode::Explain), (Some(false), 2));
        state.depth.set(MAX_WALK_DEPTH - 1);
        assert_eq!(read("[P]", &[], fast), (Some(false), 0));
        state.depth.set(0);

        let value = evaluated(&module, "[P]");
        let listed = value.cast::<PyList>().expect("a list");
        let (mut path, mut out) = (Vec::new(), Vec::new());
        let mut frame = Frame::new(&mut path, &mut out, ctx(fast));
        assert_eq!(
            element_list_matches(listed, &[], &element, &Value::Py(&value), &mut frame),
            Some(true)
        );
    });
}

/// The dataclass-list reader reads no element's attributes once a fatal
/// signal is recorded: an explaining walk goes on past the element that
/// raised it, and every later element is refused at once, as the walk refuses
/// it, without running the class's code.
#[test]
fn a_list_of_dataclasses_reads_nothing_past_a_fatal_signal() {
    Python::attach(|py| {
        let module = PyModule::from_code(
            py,
            c"class Probe:\n\
              \x20   reads = 0\n\
              \x20   y = 'a'\n\
              \x20   def __init__(self, fatal):\n\
              \x20       self.fatal = fatal\n\
              \x20   @property\n\
              \x20   def x(self):\n\
              \x20       if self.fatal:\n\
              \x20           raise KeyboardInterrupt\n\
              \x20       Probe.reads += 1\n\
              \x20       return 1\n\
              VALUE = [Probe(True), Probe(False)]\n",
            c"fatal_records.py",
            c"fatal_records",
        )
        .expect("the module compiles");
        let class = module.getattr("Probe").expect("the class");
        let pool = vec![class.clone().unbind()];
        let list = Schema::list(SeqShape::homogeneous(class_record_schema()));
        let value = module.getattr("VALUE").expect("the list");
        let (ok, _) = explain(py, &list, &value, &pool, &[]);
        let reads: usize = class
            .getattr("reads")
            .and_then(|reads| reads.extract())
            .expect("a count");
        assert_eq!((ok, reads), (false, 0));
    });
}

/// A module of pooled helpers, under a name of its own.
fn helpers<'py>(py: Python<'py>, source: &str, name: &str) -> Bound<'py, PyModule> {
    let code = std::ffi::CString::new(source).expect("no interior nul");
    let file = std::ffi::CString::new(format!("{name}.py")).expect("no interior nul");
    let module = std::ffi::CString::new(name).expect("no interior nul");
    PyModule::from_code(py, &code, &file, &module).expect("the module compiles")
}

/// A value from a Python expression.
fn eval<'py>(py: Python<'py>, code: &str) -> Bound<'py, PyAny> {
    let code = std::ffi::CString::new(code).expect("no interior nul");
    py.eval(&code, None, None).expect("the value evaluates")
}

/// A predicate refinement of `int` that calls the pooled callable at `slot`.
/// A two-element list of the two values, in the order given.
fn pair<'py>(first: &Bound<'py, PyAny>, second: &Bound<'py, PyAny>) -> Bound<'py, PyAny> {
    PyList::new(first.py(), [first, second])
        .expect("a list")
        .into_any()
}

fn checked_by(slot: usize) -> Schema {
    Schema::Refine {
        base: Arc::new(Schema::Int),
        constraints: vec![Constraint::Predicate(PredIx::new(slot))].into(),
    }
}

// THEORY: membership-has-a-third-answer
/// A walk that stopped has not said the value is outside a set, so a
/// complement over it refuses the value with the stop's code: past the walk's
/// own bound, past the reference trail's, at a value inside itself and at a
/// predicate that raises. A stop beside a complement that decides is kept for
/// one above both.
#[test]
fn a_complement_refuses_a_value_its_inner_walk_stopped_on() {
    Python::attach(|py| {
        let module = helpers(
            py,
            "def raises(x):\n\
             \x20   raise ValueError('a predicate with a bug')\n",
            "stopped_under_a_complement",
        );
        let pool: Vec<Py<PyAny>> = vec![module.getattr("raises").expect("raises").unbind()];
        let reference = Schema::Ref(DefIx::new(0));
        let lists = |depth: usize| {
            (0..depth).fold(reference.clone(), |inner, _| {
                Schema::list(SeqShape::homogeneous(inner))
            })
        };
        let not = |inner: Schema| Schema::Complement(Arc::new(inner));
        let refuses = |schema: &Schema, value: &Bound<'_, PyAny>, defs: &[Schema], code: &str| {
            assert!(
                !holds(py, schema, value, &pool, defs),
                "{schema:?} admits it"
            );
            for mode in [WalkMode::Explain, WalkMode::ExplainFailFast] {
                let (admitted, report) = explain_in(py, schema, value, &pool, defs, mode);
                assert!(!admitted, "{schema:?} admits it in {mode:?}");
                assert_eq!(report.first().map(|v| v.code), Some(code), "{schema:?}");
            }
        };
        // One list a level: the reference trail stops first. Three: the walk.
        let trail = vec![Schema::Union(vec![Schema::Int, lists(1)].into())];
        let walk = vec![Schema::Union(vec![Schema::Int, lists(3)].into())];
        let deep = eval(
            py,
            "__import__('functools').reduce(lambda x, _: [x], range(1000), 0)",
        );
        refuses(&not(reference.clone()), &deep, &trail, "recursion_limit");
        refuses(&not(reference.clone()), &deep, &walk, "recursion_limit");
        let cyclic = eval(py, "(lambda x: (x.append(x), x)[1])([])");
        refuses(&not(reference.clone()), &cyclic, &trail, "recursion_loop");
        refuses(
            &not(checked_by(0)),
            &PyInt::new(py, 1i64).into_any(),
            &[],
            "predicate_error",
        );
        // The union stops in its list branch, then refuses in its complement;
        // the stop is what the complement above both reads.
        let beside = not(Schema::Union(
            vec![
                lists(1),
                not(Schema::list(SeqShape::homogeneous(Schema::ANYTHING))),
            ]
            .into(),
        ));
        refuses(&beside, &deep, &walk, "recursion_limit");
    });
}

/// A dict or a list that moves while it is read is not in the complement of
/// a set it was being checked against, on either walk.
#[test]
fn a_complement_refuses_a_value_that_moved_while_read() {
    Python::attach(|py| {
        let module = helpers(
            py,
            "moved = {}\n\
             def grow(x):\n\
             \x20   moved.setdefault('c', 3)\n\
             \x20   return True\n\
             grown = []\n\
             def append(x):\n\
             \x20   grown.append(3)\n\
             \x20   return True\n",
            "moved_under_a_complement",
        );
        let pool: Vec<Py<PyAny>> = ["grow", "append"]
            .into_iter()
            .map(|name| module.getattr(name).expect("the helper").unbind())
            .collect();
        let record = Schema::Complement(Arc::new(Schema::record(
            vec![
                field("a", checked_by(0), true),
                field("b", Schema::Int, true),
                field("c", Schema::Int, false),
            ],
            Openness::Closed,
        )));
        let list = Schema::Complement(Arc::new(Schema::list(SeqShape::homogeneous(checked_by(1)))));
        let moved = module.getattr("moved").expect("the dict");
        let grown = module.getattr("grown").expect("the list");
        let reset = || {
            moved.call_method0("clear").expect("clear");
            moved.set_item("a", 1i64).expect("a");
            moved.set_item("b", 2i64).expect("b");
            grown.call_method0("clear").expect("clear");
            grown
                .call_method1("extend", ((1i64, 2i64),))
                .expect("extend");
        };
        reset();
        assert!(!holds(py, &record, &moved, &pool, &[]), "a dict that moved");
        reset();
        assert!(!holds(py, &list, &grown, &pool, &[]), "a list that moved");
        for (schema, value) in [(&record, &moved), (&list, &grown)] {
            reset();
            let (admitted, report) = explain(py, schema, value, &pool, &[]);
            assert!(!admitted, "{schema:?} admits a value that moved");
            assert_eq!(
                report.first().map(|v| v.code),
                Some("mutated_during_validation")
            );
        }
    });
}

// THEORY: membership-has-a-third-answer
/// A value every branch of a union refused is refused, whatever a branch answers when it is
/// walked again for its report: one that admits it then has answered two ways, and reports
/// that where no other branch refuses it further in.
#[test]
fn a_value_a_union_refused_is_not_admitted_by_the_walk_that_explains_it() {
    Python::attach(|py| {
        let module = helpers(
            py,
            "left = 0\n\
             def late(x):\n\
             \x20   global left\n\
             \x20   left -= 1\n\
             \x20   return left < 0\n",
            "refuses_then_admits",
        );
        let pool: Vec<Py<PyAny>> = vec![module.getattr("late").expect("late").unbind()];
        let list = |element| Schema::list(SeqShape::homogeneous(element));
        let tuple = |element| Schema::tuple(SeqShape::homogeneous(element));
        // Read by the walk twice, and refused where the union stands and inside the value.
        let long = |base| refined_by(base, vec![Constraint::MinLen(5)]);
        let any = Schema::ANYTHING;
        for (late, stands, inside, value) in [
            (
                list(checked_by(0)),
                long(list(any.clone())),
                list(Schema::Str),
                c"[1]",
            ),
            (
                tuple(checked_by(0)),
                long(tuple(any.clone())),
                tuple(Schema::Str),
                c"(1,)",
            ),
            (
                Schema::Intersection(vec![list(any.clone()), list(checked_by(0))].into()),
                long(list(any.clone())),
                list(Schema::Str),
                c"[1]",
            ),
        ] {
            let value = py.eval(value, None, None).expect("the value");
            for mode in [WalkMode::Explain, WalkMode::ExplainFailFast] {
                for refusals in 0..4i64 {
                    for (other, moved) in [(&stands, true), (&inside, false)] {
                        let schema = Schema::Union(vec![late.clone(), other.clone()].into());
                        module.setattr("left", refusals).expect("left");
                        let (admitted, report) = explain_in(py, &schema, &value, &pool, &[], mode);
                        assert_eq!(admitted, refusals == 0, "{schema:?} after {refusals}");
                        let first = report.first().map(|v| (v.code, v.path.len()));
                        let expected = match refusals {
                            0 => None,
                            1 if moved => Some(("mutated_during_validation", 0)),
                            1 => Some(("string_type", 1)),
                            _ => Some(("predicate_failed", 1)),
                        };
                        assert_eq!(first, expected, "{schema:?} after {refusals}");
                    }
                }
            }
        }
    });
}

/// A complement reads its inner walk in Kleene's strong logic, where a stop
/// is the third value: a part that decides decides, whatever order the parts
/// are read in, and a stop beside a member or a refusal is dropped.
///
/// The fast scans stop at a conjunction's first refusal, so read through them a
/// stop met first would be the answer and a refusal met first would be too:
/// `~list[R]` would refuse `[deep, 'x']` and admit `['x', deep]`. A union
/// branch that stopped beside one that admitted would leave its stop for the
/// complement above to read. And a refusal the memo kept with a stop is no
/// refusal for a walk that reads past stops, so it is walked again.
#[test]
fn a_complement_reads_its_inner_walk_in_kleenes_strong_logic() {
    Python::attach(|py| {
        let reference = Schema::Ref(DefIx::new(0));
        let list_of = |element: Schema| Schema::list(SeqShape::homogeneous(element));
        let not = |inner: Schema| Schema::Complement(Arc::new(inner));
        // One list a level, so the reference trail stops the walk.
        let defs = vec![Schema::Union(
            vec![Schema::Int, list_of(reference.clone())].into(),
        )];
        let deep = eval(
            py,
            "__import__('functools').reduce(lambda x, _: [x], range(1000), 0)",
        );
        let word = PyString::new(py, "x").into_any();
        let answers = |schema: &Schema, value: &Bound<'_, PyAny>| {
            let fast = holds(py, schema, value, &[], &defs);
            let (explained, report) = explain(py, schema, value, &[], &defs);
            assert_eq!(fast, explained, "{schema:?}: the two walks disagree");
            (fast, report.first().map(|violation| violation.code))
        };

        // A refusal beside a stop decides the list, in either order, and the
        // complement admits it; two stops decide nothing.
        let not_lists = not(list_of(reference.clone()));
        assert_eq!(answers(&not_lists, &pair(&deep, &word)), (true, None));
        assert_eq!(answers(&not_lists, &pair(&word, &deep)), (true, None));
        assert_eq!(
            answers(&not_lists, &pair(&deep, &deep)),
            (false, Some("recursion_limit"))
        );
        // Every stop answers so: a value inside itself, and a predicate that
        // raises, which refuses nothing a list beside it decides.
        let cyclic = eval(py, "(lambda x: (x.append(x), x)[1])([])");
        assert_eq!(
            answers(&not_lists, &cyclic),
            (false, Some("recursion_loop"))
        );
        let module = helpers(
            py,
            "def raises(x):\n\
             \x20   raise ValueError('a predicate with a bug')\n",
            "kleene_under_a_complement",
        );
        let pool: Vec<Py<PyAny>> = vec![module.getattr("raises").expect("raises").unbind()];
        let not_checked = not(list_of(checked_by(0)));
        let one_then = |second: Bound<'_, PyAny>| {
            let value = pair(&PyInt::new(py, 1i64).into_any(), &second);
            let fast = holds(py, &not_checked, &value, &pool, &[]);
            let (explained, report) = explain(py, &not_checked, &value, &pool, &[]);
            assert_eq!(fast, explained, "the two walks disagree");
            (fast, report.first().map(|violation| violation.code))
        };
        assert_eq!(one_then(word.clone()), (true, None));
        assert_eq!(
            one_then(PyInt::new(py, 2i64).into_any()),
            (false, Some("predicate_error"))
        );
        // And a `recursive` placeholder met inside its builder: refused by a
        // set and its complement alike, decided by a refusal beside it, and
        // reported under a union rather than folded into its summary.
        let placeholder = Schema::SelfRef(0);
        let one = PyInt::new(py, 1i64).into_any();
        assert_eq!(
            answers(&placeholder, &one),
            (false, Some("unresolved_recursion"))
        );
        assert_eq!(
            answers(&not(placeholder.clone()), &one),
            (false, Some("unresolved_recursion"))
        );
        let not_placeholder_lists = not(list_of(placeholder.clone()));
        assert_eq!(
            answers(&not_placeholder_lists, &pair(&one, &one)),
            (false, Some("unresolved_recursion"))
        );
        assert_eq!(answers(&not_placeholder_lists, &word), (true, None));
        assert_eq!(
            answers(&Schema::Union(vec![Schema::Int, placeholder].into()), &word),
            (false, Some("unresolved_recursion"))
        );

        // A union a later branch admits is admitted, the stop beside it
        // dropped: `~list[~U]` admits `[deep]`, which `U` admits as a list.
        let stops_then_admits =
            Schema::Union(vec![list_of(reference.clone()), list_of(Schema::ANYTHING)].into());
        let one = PyList::new(py, [&deep]).expect("a list").into_any();
        assert_eq!(
            answers(&not(list_of(not(stops_then_admits.clone()))), &one),
            (true, None)
        );
        assert_eq!(
            answers(&not(stops_then_admits), &deep),
            (false, Some("unexpected_match"))
        );

        // The second member keeps a refusal with the stop it met at `deep`,
        // and the complement's walk meets it again: walked again, it stops,
        // and the meet refuses the list `list[R]` holds.
        let lists_or_anything = list_of(Schema::Union(
            vec![reference.clone(), Schema::ANYTHING].into(),
        ));
        let meet = Schema::Intersection(
            vec![
                lists_or_anything.clone(),
                lists_or_anything,
                not(list_of(reference.clone())),
            ]
            .into(),
        );
        assert_eq!(answers(&meet, &one), (false, Some("recursion_limit")));
    });
}

/// At the walk's depth bound the deciding and the explaining walk give one
/// answer: a union of literals answers from its table only where the level a
/// branch takes is free.
#[test]
fn both_walks_stop_at_one_depth_under_a_union_of_literals() {
    Python::attach(|py| {
        let pool: Vec<Py<PyAny>> = vec![
            PyString::new(py, "a").into_any().unbind(),
            PyString::new(py, "b").into_any().unbind(),
        ];
        let literals = Schema::Union(
            vec![
                Schema::Literal(ConstIx::new(0)),
                Schema::Literal(ConstIx::new(1)),
            ]
            .into(),
        );
        let reference = Schema::Ref(DefIx::new(0));
        let three = (0..3).fold(reference.clone(), |inner, _| {
            Schema::list(SeqShape::homogeneous(inner))
        });
        let leaf = Schema::tuple(SeqShape {
            prefix: vec![literals].into(),
            tail: None,
        });
        let defs = vec![Schema::Union(vec![three, leaf].into())];
        let nested = |depth: usize| {
            eval(
                py,
                &format!(
                    "__import__('functools').reduce(lambda x, _: [x], range({depth}), ('a',))"
                ),
            )
        };
        for outer in 0..3 {
            let schema = (0..outer).fold(reference.clone(), |inner, _| {
                Schema::list(SeqShape::homogeneous(inner))
            });
            // A member nests three lists a level, below the outer ones.
            let first = (1..200)
                .map(|level| 3 * level + outer)
                .find(|&depth| !holds(py, &schema, &nested(depth), &pool, &defs))
                .expect("a level the walk refuses");
            for depth in first - 6..first + 6 {
                // `decide` asserts the two walks agree.
                decide(py, &schema, &nested(depth), &pool, &defs);
            }
        }
    });
}

/// At the walk's depth bound the deciding and the explaining walk give one
/// answer for a parsed word, too: the table answers it only where the level a
/// branch takes is free, and at the bound the scan refuses it.
#[test]
fn both_walks_stop_at_one_depth_for_a_parsed_word() {
    Python::attach(|py| {
        let pool: Vec<Py<PyAny>> = vec![
            PyString::new(py, "a").into_any().unbind(),
            PyString::new(py, "b").into_any().unbind(),
        ];
        let literals = Schema::Union(
            vec![
                Schema::Literal(ConstIx::new(0)),
                Schema::Literal(ConstIx::new(1)),
            ]
            .into(),
        );
        let index = build_index(py, &literals, &[], &pool);
        let word = JsonValue::Str("a".into());
        let walked = |depth, mode| {
            let state = WalkState::new();
            state.depth.set(depth);
            let ctx = Ctx {
                pool: &pool,
                defs: &[],
                index: &index,
                state: &state,
                mode,
            };
            let mut out = Vec::new();
            let ok = member(
                &literals,
                &Value::Json(py, &word),
                &mut Frame::new(&mut Vec::new(), &mut out, ctx),
            );
            (ok, out.iter().map(|v| v.code).collect::<Vec<_>>())
        };
        for depth in MAX_WALK_DEPTH - 2..=MAX_WALK_DEPTH {
            let (fast, _) = walked(depth, WalkMode::Fast);
            let (explained, codes) = walked(depth, WalkMode::Explain);
            assert_eq!(fast, explained, "the two walks disagree at {depth}");
            assert_eq!(codes.is_empty(), fast, "at {depth}");
        }
        assert!(walked(MAX_WALK_DEPTH - 2, WalkMode::Fast).0);
        assert_eq!(
            walked(MAX_WALK_DEPTH, WalkMode::Explain),
            (false, vec!["recursion_limit"])
        );
    });
}

/// Each violation's code beside where it sits, for comparing a report.
fn codes_at(violations: &[Violation]) -> Vec<(&'static str, String)> {
    violations
        .iter()
        .map(|violation| (violation.code, violation.location()))
        .collect()
}

/// A module counting the calls to its predicate, under a name of its own.
fn counting<'py>(py: Python<'py>, name: &str) -> Bound<'py, PyModule> {
    helpers(
        py,
        "calls = 0\n\
         def count(x):\n\
         \x20   global calls\n\
         \x20   calls += 1\n\
         \x20   return True\n",
        name,
    )
}

/// How many times the counting module's predicate ran.
fn calls(module: &Bound<'_, PyModule>) -> i64 {
    module
        .getattr("calls")
        .and_then(|calls| calls.extract())
        .expect("calls")
}

/// A field decided by its own value and declared after one that is not is
/// read first, on both input paths, closed or open under a clause that reads
/// no value: the tag refuses the record before the field beside it runs its
/// predicate. The report keeps the declared order and names both failures.
#[test]
fn a_field_decided_by_its_own_value_is_read_first() {
    Python::attach(|py| {
        let module = counting(py, "read_first");
        let pool: Vec<Py<PyAny>> = vec![
            module.getattr("count").expect("count").unbind(),
            PyString::new(py, "x").into_any().unbind(),
            PyString::new(py, "y").into_any().unbind(),
        ];
        let tag = Schema::Union(
            vec![
                Schema::Literal(ConstIx::new(1)),
                Schema::Literal(ConstIx::new(2)),
            ]
            .into(),
        );
        let record = Schema::record(
            vec![
                field("a", checked_by(0), true),
                field("b", tag.clone(), true),
            ],
            Openness::Closed,
        );
        let value = eval(py, "{'a': 1, 'b': 'z'}");
        let document = json_object(vec![
            ("a", JsonValue::Int(1)),
            ("b", JsonValue::Str(Cow::Borrowed("z"))),
        ]);
        // Closed, open under a `TypedDict`'s clause, and open under the top.
        let open = |key: Schema| {
            Schema::keyed_map(
                vec![
                    field("a", checked_by(0), true),
                    field("b", tag.clone(), true),
                ],
                vec![MapClause {
                    key,
                    value: Schema::ANYTHING,
                }],
            )
        };
        for record in [record.clone(), open(Schema::Str), open(Schema::ANYTHING)] {
            assert!(!holds(py, &record, &value, &pool, &[]));
            assert_eq!(calls(&module), 0, "the tag refused {record:?} first");
            assert!(!holds_json_over(py, &record, &document, &pool));
            assert_eq!(calls(&module), 0, "and on the JSON path");
        }
        // Absent, a required early field refuses first and an optional one
        // admits, on both paths.
        let absent = json_object(vec![("a", JsonValue::Int(1))]);
        assert!(!holds(py, &record, &eval(py, "{'a': 1}"), &pool, &[]));
        assert!(!holds_json_over(py, &record, &absent, &pool));
        assert_eq!(
            calls(&module),
            0,
            "the missing tag refused the record first"
        );
        let optional = Schema::record(
            vec![
                field("a", checked_by(0), true),
                field("b", Schema::Literal(ConstIx::new(1)), false),
            ],
            Openness::Closed,
        );
        assert!(holds(py, &optional, &eval(py, "{'a': 1}"), &pool, &[]));
        assert!(holds_json_over(py, &optional, &absent, &pool));

        let ints = Schema::list(SeqShape::homogeneous(Schema::Int));
        let both = Schema::record(
            vec![
                field("a", ints, true),
                field("b", Schema::Literal(ConstIx::new(1)), true),
            ],
            Openness::Closed,
        );
        let (admitted, report) =
            explain(py, &both, &eval(py, "{'a': ['x'], 'b': 'y'}"), &pool, &[]);
        assert!(!admitted);
        let at: Vec<String> = report.iter().map(Violation::location).collect();
        assert_eq!(at, ["a[0]", "b"]);
    });
}

/// A tag declared after another field refuses a record nested in records as it does
/// one alone: no walk reads the field to decide, and the report reads it once,
/// however many records stand above.
#[test]
fn a_nested_record_is_refused_at_its_tag_and_explained_once() {
    Python::attach(|py| {
        let module = counting(py, "nested_tag");
        let pool: Vec<Py<PyAny>> = vec![
            module.getattr("count").expect("count").unbind(),
            PyString::new(py, "x").into_any().unbind(),
        ];
        let mut record = Schema::record(
            vec![
                field("a", checked_by(0), true),
                field("b", Schema::Literal(ConstIx::new(1)), true),
            ],
            Openness::Closed,
        );
        let mut value = "{'a': 1, 'b': 'y'}".to_owned();
        for depth in 0..4 {
            let refused = eval(py, &value);
            assert!(!holds(py, &record, &refused, &pool, &[]));
            assert_eq!(calls(&module), depth, "{depth} records above: decided");
            let (_, report) = explain(py, &record, &refused, &pool, &[]);
            assert_eq!(report.len(), 1, "{report:?}");
            assert_eq!(calls(&module), depth + 1, "{depth} records above: told");
            record = Schema::record(vec![field("n", record, true)], Openness::Closed);
            value = format!("{{'n': {value}}}");
        }
    });
}

/// The deciding walk reads the fields of a record read among alternatives
/// cheapest first: a field of a smaller schema before a larger one declared
/// ahead of it, on both input paths, and a field reaching a reference after
/// both, whose one node is a whole definition. A value the small field refuses
/// runs no predicate in the large one or in the definition, and the answer is
/// the record's whichever field refuses. The same record at the root reads its
/// declared order.
#[test]
fn a_record_read_among_alternatives_reads_its_smaller_fields_first() {
    Python::attach(|py| {
        let module = counting(py, "smaller_first");
        let pool: Vec<Py<PyAny>> = vec![module.getattr("count").expect("count").unbind()];
        let list = |element| Schema::list(SeqShape::homogeneous(element));
        let among = |record: &Schema| Schema::Union(vec![record.clone(), Schema::NoneType].into());
        let ints = list(Schema::Int);
        let large = Schema::record(
            vec![
                field("a", list(list(checked_by(0))), true),
                field("b", ints.clone(), true),
            ],
            Openness::Closed,
        );
        let refused = eval(py, "{'a': [[1]], 'b': ['x']}");
        assert!(!holds(py, &among(&large), &refused, &pool, &[]));
        let array = |items| JsonValue::Array(Arc::new(items));
        let document = json_object(vec![
            ("a", array(vec![array(vec![JsonValue::Int(1)])])),
            ("b", array(vec![JsonValue::Str(Cow::Borrowed("x"))])),
        ]);
        assert!(!holds_json_over(py, &among(&large), &document, &pool));
        assert_eq!(
            calls(&module),
            0,
            "the small field refused the branch first"
        );
        assert!(holds(
            py,
            &among(&large),
            &eval(py, "{'a': [[1]], 'b': [2]}"),
            &pool,
            &[]
        ));
        assert_eq!(calls(&module), 1, "an admitted record reads every field");
        assert!(!holds(py, &large, &refused, &pool, &[]));
        assert!(!holds_json_over(py, &large, &document, &pool));
        assert_eq!(
            calls(&module),
            3,
            "the record at the root read its declared order"
        );

        let defs = [checked_by(0)];
        let reference = among(&Schema::record(
            vec![
                field("a", Schema::Ref(DefIx::new(0)), true),
                field("b", ints, true),
            ],
            Openness::Closed,
        ));
        assert!(!holds(
            py,
            &reference,
            &eval(py, "{'a': 1, 'b': ['x']}"),
            &pool,
            &defs
        ));
        assert_eq!(calls(&module), 3, "the reference was read after the list");
        assert!(!holds(
            py,
            &reference,
            &eval(py, "{'a': 'x', 'b': [2]}"),
            &pool,
            &defs
        ));
    });
}

/// A record read among alternatives asks first for the key of a required field
/// its order reads last, one reaching a reference: a value without that key is
/// refused before the list read ahead of it runs its predicate, on both input
/// paths, and a value carrying it reads both fields.
#[test]
fn a_record_read_among_alternatives_asks_first_for_the_keys_it_reads_last() {
    Python::attach(|py| {
        let module = counting(py, "asked_first");
        let pool: Vec<Py<PyAny>> = vec![module.getattr("count").expect("count").unbind()];
        let branch = Schema::Union(
            vec![
                Schema::record(
                    vec![
                        field("a", Schema::Ref(DefIx::new(0)), true),
                        field(
                            "b",
                            Schema::list(SeqShape::homogeneous(checked_by(0))),
                            true,
                        ),
                    ],
                    Openness::Closed,
                ),
                Schema::NoneType,
            ]
            .into(),
        );
        let defs = [Schema::Int];
        assert!(!holds(py, &branch, &eval(py, "{'b': [1]}"), &pool, &defs));
        let document = json_object(vec![(
            "b",
            JsonValue::Array(Arc::new(vec![JsonValue::Int(1)])),
        )]);
        assert!(!holds_json_over(py, &branch, &document, &pool));
        assert_eq!(
            calls(&module),
            0,
            "the missing key refused the branch first"
        );
        assert!(holds(
            py,
            &branch,
            &eval(py, "{'a': 1, 'b': [1]}"),
            &pool,
            &defs
        ));
        assert_eq!(calls(&module), 1, "an admitted record reads every field");
    });
}

/// A closed record read among alternatives in its plan's order, the tag `b`
/// before the list `a`, counts the optional keys the value does not carry, and
/// holds nothing undeclared exactly where the keys it found are as many as the
/// value's entries. A value without the optional key holds, on both input
/// paths; one carrying an undeclared key in its place is refused and the key
/// reported, though it carries as many keys as the record declares fields. A
/// count that missed the absent field would refuse the first and admit the
/// second.
#[test]
fn a_record_read_in_its_order_counts_the_optional_keys_a_value_lacks() {
    Python::attach(|py| {
        let record = Schema::record(
            vec![
                field("a", Schema::list(SeqShape::homogeneous(Schema::Int)), false),
                field("b", Schema::Int, true),
            ],
            Openness::Closed,
        );
        let branch = Schema::Union(vec![record.clone(), Schema::NoneType].into());
        assert!(holds(py, &branch, &eval(py, "{'b': 1}"), &[], &[]));
        assert!(holds_json(
            py,
            &branch,
            &json_object(vec![("b", JsonValue::Int(1))])
        ));
        let undeclared = "{'b': 1, 'z': 1}";
        assert!(!holds(py, &branch, &eval(py, undeclared), &[], &[]));
        assert!(!holds_json(
            py,
            &branch,
            &json_object(vec![("b", JsonValue::Int(1)), ("z", JsonValue::Int(1))])
        ));
        assert_eq!(
            union_report(py, vec![record, Schema::NoneType], undeclared, &[]),
            [("extra_forbidden", "z".to_owned())]
        );
    });
}

/// The violations a union of `branches` reports on the value `value` spells,
/// each as its code and location, asserting the union refuses it.
fn union_report(
    py: Python<'_>,
    branches: Vec<Schema>,
    value: &str,
    pool: &[Py<PyAny>],
) -> Vec<(&'static str, String)> {
    let union = Schema::Union(branches.into());
    let (admitted, violations) = explain(py, &union, &eval(py, value), pool, &[]);
    assert!(!admitted, "{union:?} refuses {value}");
    codes_at(&violations)
}

/// Of a union's record branches, the one explained is the one whose deciding
/// walk got furthest: the most fields admitted in the order it read them, then
/// a refusal inside a nested value before one at a field.
#[test]
fn a_union_explains_the_record_branch_that_got_furthest() {
    Python::attach(|py| {
        let pool: Vec<Py<PyAny>> = vec![
            PyString::new(py, "x").into_any().unbind(),
            PyString::new(py, "y").into_any().unbind(),
        ];
        let record = |fields| Schema::record(fields, Openness::Closed);
        let x = Schema::Literal(ConstIx::new(0));
        let y = Schema::Literal(ConstIx::new(1));
        let ints = Schema::list(SeqShape::homogeneous(Schema::Int));
        let at = |code: &'static str, location: &str| (code, location.to_owned());
        // The tag the value carries.
        let tagged = vec![
            record(vec![
                field("t", x.clone(), true),
                field("z", Schema::Int, true),
            ]),
            record(vec![
                field("t", y.clone(), true),
                field("u", Schema::Int, true),
                field("z", Schema::Str, true),
            ]),
        ];
        assert_eq!(
            union_report(py, tagged, "{'t': 'y', 'z': 1.5, 'u': 1}", &pool),
            [at("string_type", "z")]
        );
        // A tag read before the declared order counts for its branch.
        let early = vec![
            record(vec![
                field("left", ints.clone(), true),
                field("type", x, true),
            ]),
            record(vec![field("left", ints, true), field("type", y, true)]),
        ];
        assert_eq!(
            union_report(py, early, "{'type': 'y'}", &pool),
            [at("missing_key", "left")]
        );
        // A refusal inside a nested value before one at a missing key.
        let nested = vec![
            record(vec![field("a", Schema::Int, true)]),
            record(vec![field(
                "zz",
                record(vec![field("b", Schema::Int, true)]),
                true,
            )]),
        ];
        assert_eq!(
            union_report(py, nested, "{'zz': {'b': 'x'}}", &pool).first(),
            Some(&at("int_type", "zz.b"))
        );
        // The same in a record read in its plan's order, the scalar `b` before
        // the list `a`, against a record read in its declared order that refuses
        // at a key after as many fields: the refusal inside the list is the
        // furthest, where the two would tie and the first would be explained.
        let ordered = vec![
            record(vec![
                field("b", Schema::Int, true),
                field("c", Schema::Int, true),
            ]),
            record(vec![
                field("a", Schema::list(SeqShape::homogeneous(Schema::Int)), true),
                field("b", Schema::Int, true),
            ]),
        ];
        assert_eq!(
            union_report(py, ordered, "{'a': ['x'], 'b': 1}", &pool),
            [at("int_type", "a[0]")]
        );
    });
}

/// A value whose tag one record of a union holds is reported against that record:
/// where the failing field is read before the tag, where another record admits
/// more of the value, beside a branch that is no record, and past the width of
/// the closest-branch probe. The tag is a key every record pins to constants, of
/// any type, required or not.
#[test]
fn a_union_reports_the_record_the_tag_names() {
    Python::attach(|py| {
        const WIDE: usize = 70;
        let mut pool: Vec<Py<PyAny>> = (0..WIDE)
            .map(|tag| PyInt::new(py, tag).into_any().unbind())
            .collect();
        pool.push(PyBool::new(py, true).to_owned().into_any().unbind());
        pool.push(PyBool::new(py, false).to_owned().into_any().unbind());
        let literal = |at: usize| Schema::Literal(ConstIx::new(at));
        let record = |fields| Schema::record(fields, Openness::Closed);
        // `a` sorts before the tag `t`, so it is read first.
        let tagged =
            |at: usize, a: Schema| record(vec![field("a", a, true), field("t", literal(at), true)]);
        let at = |code: &'static str, location: &str| (code, location.to_owned());

        let two = || vec![tagged(0, Schema::Int), tagged(1, Schema::Int)];
        let document = "{'a': 'x', 't': 1}";
        assert_eq!(
            union_report(py, two(), document, &pool),
            [at("int_type", "a")]
        );
        let mut beside = vec![Schema::NoneType];
        beside.extend(two());
        assert_eq!(
            union_report(py, beside, document, &pool),
            [at("int_type", "a")]
        );
        // The first record admits `a`, and the tag still names the second.
        let further = vec![tagged(0, Schema::Str), tagged(1, Schema::Int)];
        assert_eq!(
            union_report(py, further, document, &pool),
            [at("int_type", "a")]
        );
        // A tag of several constants, and one no table of tags holds.
        let several = |of: [usize; 2]| {
            let tag = Schema::Union(of.map(literal).to_vec().into());
            record(vec![field("a", Schema::Int, true), field("t", tag, true)])
        };
        assert_eq!(
            union_report(py, vec![several([0, 2]), several([1, 3])], document, &pool),
            [at("int_type", "a")]
        );
        assert_eq!(
            union_report(
                py,
                vec![tagged(WIDE, Schema::Int), tagged(WIDE + 1, Schema::Int)],
                "{'a': 'x', 't': False}",
                &pool
            ),
            [at("int_type", "a")]
        );
        // A key a record may leave out names it where the value carries it.
        let optional = |at: usize| {
            record(vec![
                field("a", Schema::Int, true),
                field("t", literal(at), false),
            ])
        };
        assert_eq!(
            union_report(
                py,
                vec![optional(0), optional(1)],
                "{'a': 'x', 't': 1}",
                &pool
            ),
            [at("int_type", "a")]
        );
        // The last branch the probe reads, and the first two past it.
        for named in [63, 64, 65] {
            let wide = (0..WIDE).map(|tag| tagged(tag, Schema::Int)).collect();
            assert_eq!(
                union_report(py, wide, &format!("{{'a': 'x', 't': {named}}}"), &pool),
                [at("int_type", "a")],
                "{named}"
            );
        }
    });
}

// THEORY: a-tag-no-record-holds
/// A key names a record only where every record pins it and one alone holds the
/// value's entry. Where two hold it, a record leaves it free, or one may leave out
/// the key the value leaves out, the record that admitted the most is reported,
/// the earliest on a tie. A later key that does name one is read.
#[test]
fn a_key_that_tells_no_record_apart_names_none() {
    Python::attach(|py| {
        let pool: Vec<Py<PyAny>> = (0..4)
            .map(|tag| PyInt::new(py, tag).into_any().unbind())
            .collect();
        let literal = |at: usize| Schema::Literal(ConstIx::new(at));
        let record = |fields| Schema::record(fields, Openness::Closed);
        let at = |code: &'static str, location: &str| (code, location.to_owned());
        let first = [at("int_type", "a"), at("literal_error", "t")];
        let tagged = |a: Schema, t: Schema| record(vec![field("a", a, true), field("t", t, true)]);

        // The value carries no tag, and one record may leave it out.
        let mut leaves_out = record(vec![
            field("a", Schema::Int, true),
            field("t", literal(1), false),
        ]);
        let absent = |second: &Schema| {
            let branches = vec![tagged(Schema::Int, literal(0)), second.clone()];
            union_report(py, branches, "{'a': 'x'}", &pool)
        };
        assert_eq!(
            absent(&leaves_out),
            [at("int_type", "a"), at("missing_key", "t")]
        );
        // So may both, and then the first admits as much as the second.
        let either = vec![
            leaves_out.clone(),
            record(vec![
                field("a", Schema::Int, true),
                field("t", literal(0), false),
            ]),
        ];
        assert_eq!(
            union_report(py, either, "{'a': 'x'}", &pool),
            [at("int_type", "a")]
        );
        // Every record requires it, so its absence is the failure.
        leaves_out = tagged(Schema::Int, literal(1));
        assert_eq!(absent(&leaves_out), [at("missing_key", "t")]);
        // One record reads the key as any integer, so it may be the one meant.
        let free = vec![
            tagged(Schema::Int, literal(0)),
            tagged(Schema::Int, Schema::Int),
        ];
        assert_eq!(union_report(py, free, "{'a': 'x', 't': 1}", &pool), first);
        // It may where another record holds the entry too, and here it admits the more.
        let further = record(vec![
            field("a", Schema::Str, true),
            field("t", Schema::Int, true),
            field("u", Schema::Int, true),
        ]);
        let holding = vec![tagged(Schema::Int, literal(1)), further];
        assert_eq!(
            union_report(py, holding, "{'a': 'x', 't': 1, 'u': 'x'}", &pool),
            [at("int_type", "u")]
        );
        // One reads it as a constant or any text, so it pins none.
        let partly = Schema::Union(vec![Schema::Str, literal(1)].into());
        let open_ended = vec![tagged(Schema::Int, literal(0)), tagged(Schema::Int, partly)];
        assert_eq!(
            union_report(py, open_ended, "{'a': 'x', 't': 'k'}", &pool),
            first
        );
        // Two records hold `t`, and `u` tells them apart.
        let twice = |u: usize| {
            record(vec![
                field("a", Schema::Int, true),
                field("t", literal(0), true),
                field("u", literal(u), true),
            ])
        };
        assert_eq!(
            union_report(
                py,
                vec![twice(0), twice(1)],
                "{'a': 'x', 't': 0, 'u': 1}",
                &pool
            ),
            [at("int_type", "a")]
        );
    });
}

// THEORY: a-tag-no-record-holds
/// A key every record pins and none holds the value's entry at is the report, in
/// place of a record's: one failure naming the constants of all, in the order a
/// union of them holds, each such key once, up to a limit. A key that names a
/// record is read before one no record holds.
#[test]
fn a_key_no_record_holds_is_the_report() {
    Python::attach(|py| {
        let pool: Vec<Py<PyAny>> = (0..4)
            .map(|tag| PyInt::new(py, tag).into_any().unbind())
            .collect();
        let literal = |at: usize| Schema::Literal(ConstIx::new(at));
        let of = |tags: &[usize]| Schema::union(tags.iter().map(|&at| literal(at)));
        let record = |fields| Schema::record(fields, Openness::Closed);
        let at = |code: &'static str, location: &str| (code, location.to_owned());
        let tagged = |tags: &[usize], extra: &str| {
            record(vec![
                field("t", of(tags), true),
                field(extra, Schema::Int, true),
            ])
        };
        let walked = |branches: Vec<Schema>, value: &str, mode| {
            let union = Schema::Union(branches.into());
            let (admitted, violations) = explain_in(py, &union, &eval(py, value), &pool, &[], mode);
            assert!(!admitted, "{union:?} refuses {value}");
            violations
        };

        // The second record admits `b`, and the tag refuses the value alone.
        let two = || vec![tagged(&[2, 0], "a"), tagged(&[1, 0], "b")];
        let report = walked(two(), "{'t': 3, 'b': 1}", WalkMode::Explain);
        assert_eq!(codes_at(&report), [at("union_error", "t")]);
        assert_eq!(
            report[0].expected,
            "one of: the literal 0, the literal 1, the literal 2"
        );
        assert_eq!(report[0].value_summary, "3");
        // One constant the records share is named as it names itself.
        let shared = || {
            record(vec![
                field("t", literal(0), true),
                field("u", literal(1), true),
            ])
        };
        let twice = vec![shared(), Schema::NoneType, shared()];
        let report = walked(twice.clone(), "{'t': 3, 'u': 2}", WalkMode::Explain);
        let both = [at("literal_error", "t"), at("literal_error", "u")];
        assert_eq!(codes_at(&report), both);
        assert_eq!(report[0].expected, "the literal 0");
        let first = walked(twice.clone(), "{'t': 3, 'u': 2}", WalkMode::ExplainFailFast);
        assert_eq!(codes_at(&first), both[..1]);
        // The first is all a limit of one reads, and no entry after it is written out.
        let module = helpers(
            py,
            "class Entry:\n\
             \x20   calls = 0\n\
             \x20   def __repr__(self):\n\
             \x20       Entry.calls += 1\n\
             \x20       return 'e'\n",
            "entries_told",
        );
        let class = module.getattr("Entry").expect("a class");
        let written = |mode| {
            let value = PyDict::new(py);
            for key in ["t", "u"] {
                let entry = class.call0().expect("an entry");
                value.set_item(key, entry).expect("a str key");
            }
            let union = Schema::Union(twice.clone().into());
            let before = count_of(&module, "Entry", "calls");
            assert!(!explain_in(py, &union, &value.into_any(), &pool, &[], mode).0);
            count_of(&module, "Entry", "calls") - before
        };
        let both = written(WalkMode::Explain);
        assert_eq!(written(WalkMode::ExplainFailFast) * 2, both);
        let absent = walked(twice, "{'t': 3}", WalkMode::Explain);
        assert_eq!(
            codes_at(&absent),
            [at("literal_error", "t"), at("missing_key", "u")]
        );
        // `u` names the second record, which refuses `t`.
        let telling = |u: usize| {
            record(vec![
                field("t", literal(0), true),
                field("u", literal(u), true),
            ])
        };
        let named = vec![telling(1), telling(2)];
        assert_eq!(
            codes_at(&walked(
                named,
                "{'t': 3, 'u': 2, 'w': 1}",
                WalkMode::Explain
            )),
            [at("literal_error", "t"), at("extra_forbidden", "w")]
        );
        // A meet of two records pins the key twice, and it is reported once.
        let open = Schema::record(vec![field("t", of(&[0, 1]), true)], Openness::Open);
        let meet = Schema::Intersection(vec![open, tagged(&[0], "a")].into());
        assert_eq!(
            codes_at(&walked(
                vec![meet, tagged(&[2], "a")],
                "{'t': 3, 'a': 1}",
                WalkMode::Explain
            )),
            [at("union_error", "t")]
        );
    });
}

// THEORY: a-tag-no-record-holds
/// A branch that stands for records -- a definition, a union inside the union, a rule or a
/// meet over one, a definition met inside its own body -- tells their tags as they would
/// tell them written in its place. A mapping keeps at a key the values of the clauses
/// that claim it, and is asked of the entry by its kind.
#[test]
fn a_tag_is_read_through_what_stands_for_records() {
    Python::attach(|py| {
        let pool = tag_pool(py, 5);
        let of = |members: Vec<Schema>| Schema::Union(members.into());
        let meet = |members: Vec<Schema>| Schema::Intersection(members.into());
        let named = |at: usize| Schema::Ref(DefIx::new(at));
        let ruled = |base: Schema, rule: Constraint| Schema::Refine {
            base: base.into(),
            constraints: vec![rule].into(),
        };
        // It may hold a dict of nine entries, whatever they are.
        let outside = || ruled(Schema::ANYTHING, Constraint::MinLen(9));
        let everything = || mapping(Schema::Str, Schema::ANYTHING);
        let two = || of(vec![tagged_by(1), tagged_by(2)]);
        // `D0 = 1 | 2`, `D1 = 1 | D1`, `D2 = D0 | 3`, `D3 = None | dict[str, D3]`.
        let defs = [
            two(),
            of(vec![tagged_by(1), named(1)]),
            of(vec![named(0), tagged_by(3)]),
            of(vec![Schema::NoneType, mapping(Schema::Str, named(3))]),
        ];
        let listed = |of: &[&str]| Some(format!("one of: {}", of.join(", ")));
        let tags = ["0", "1", "2", "3", "4"].map(|tag| format!("the literal {tag}"));
        let [zero, one, two_, three, four] = tags.each_ref().map(String::as_str);
        let both = || listed(&[zero, one, two_, four]);
        // Each beside the records of 0 and 4, with what every tag of the union is.
        let rows: Vec<(Schema, Option<String>)> = vec![
            (named(0), both()),
            (two(), both()),
            (named(1), listed(&[zero, one, four])),
            (named(2), listed(&[zero, one, two_, three, four])),
            (ruled(named(0), Constraint::MinLen(1)), both()),
            // The mapping pins no key, whichever side of the records it is met on.
            (meet(vec![everything(), named(0)]), both()),
            (meet(vec![named(0), everything()]), both()),
            // A meet is inside each of its members, so one that tells is enough, and one
            // that does not tells nothing.
            (meet(vec![of(vec![named(0), outside()]), named(0)]), both()),
            (
                meet(vec![of(vec![tagged_by(3), outside()]), named(0)]),
                both(),
            ),
            // A union that holds no dict beside its records.
            (
                of(vec![
                    Schema::NoneType,
                    tagged_by(1),
                    mapping(Schema::Int, Schema::Str),
                ]),
                listed(&[zero, one, four]),
            ),
            (
                mapping(Schema::Str, Schema::Str),
                listed(&["str", zero, four]),
            ),
            (
                mapping(Schema::Str, of(vec![Schema::NoneType, Schema::Str])),
                listed(&["None", "str", zero, four]),
            ),
            (named(3), listed(&[zero, four, "None", "dict"])),
            // A clause its kind does not answer for, of the value or of the key, and a
            // set that may hold a dict no record does.
            (
                mapping(
                    Schema::Str,
                    ruled(Schema::Int, Constraint::MultipleOf(OperandIx::new(4))),
                ),
                None,
            ),
            (
                mapping(ruled(Schema::Str, Constraint::MinLen(2)), Schema::Str),
                None,
            ),
            (of(vec![tagged_by(1), outside()]), None),
        ];
        for (beside, told) in rows {
            let records = [tagged_by(0), tagged_by(4)];
            let beside = std::slice::from_ref(&beside);
            let after = of([&records[..], beside].concat());
            let before = of([beside, &records[..]].concat());
            for union in [after, before] {
                let walked = |value: &str| {
                    let value = eval(py, value);
                    let (admitted, out) =
                        explain_in(py, &union, &value, &pool, &defs, WalkMode::Explain);
                    assert!(!admitted, "{union:?}");
                    out
                };
                let report = walked("{'a': 1, 't': 9}");
                let summary = (codes_at(&report), report[0].expected.clone());
                match &told {
                    Some(expected) => {
                        let outside = vec![("union_error", "t".to_owned())];
                        assert_eq!(summary, (outside, expected.clone()), "{union:?}");
                    }
                    None => assert_ne!(summary.0[0].0, "union_error", "{union:?}"),
                }
                // The tag of the record written alone names it beside every one of them.
                let inside = codes_at(&walked("{'a': 'x', 't': 0}"));
                assert_eq!(inside, [("int_type", "a".to_owned())], "{union:?}");
            }
        }
    });
}

// THEORY: a-tag-no-record-holds
/// The tag names the branch its record is in, which reads it again among its own, and one
/// that holds some dict outside its records tells their tags all the same. So does the
/// one branch of records there is, whose rule is then what refuses the value.
#[test]
fn a_branch_a_tag_names_reads_it_among_its_own() {
    Python::attach(|py| {
        let pool = tag_pool(py, 5);
        let of = |members: Vec<Schema>| Schema::Union(members.into());
        let long = |base: Schema| Schema::Refine {
            base: base.into(),
            constraints: vec![Constraint::MinLen(9)].into(),
        };
        let named = |at: usize| Schema::Ref(DefIx::new(at));
        let defs = [
            of(vec![tagged_by(1), tagged_by(2)]),
            of(vec![named(0), tagged_by(3)]),
        ];
        let report = |union: &Schema, value: &str| {
            let value = eval(py, value);
            let (admitted, out) = explain_in(py, union, &value, &pool, &defs, WalkMode::Explain);
            assert!(!admitted, "{union:?}");
            codes_at(&out)
        };
        let partly = [
            vec![named(1), long(Schema::ANYTHING)],
            vec![long(Schema::ANYTHING), named(1)],
        ];
        for around in [vec![named(1)]].into_iter().chain(partly) {
            let nested = of(vec![tagged_by(0), of(around), tagged_by(4)]);
            for tag in 0..5 {
                let told = report(&nested, &format!("{{'a': 'x', 't': {tag}}}"));
                assert_eq!(told, [("int_type", "a".to_owned())], "{tag}");
            }
        }
        for records in [tagged_by(1), named(0)] {
            let or_none = of(vec![Schema::NoneType, long(records)]);
            let told = report(&or_none, "{'a': 1, 't': 1}");
            assert_eq!(told, [("too_short", String::new())]);
        }
        // The one branch of records tells what else refuses the value beside their tag.
        for (records, code) in [(named(0), "union_error"), (tagged_by(1), "literal_error")] {
            let met = vec![records, mapping(Schema::Str, Schema::Int)];
            let or_none = of(vec![Schema::NoneType, Schema::Intersection(met.into())]);
            let mut told = report(&or_none, "{'a': 'x', 't': 9}");
            told.sort_unstable();
            let beside = [("int_type", "a".to_owned()), (code, "t".to_owned())];
            assert_eq!(told, beside);
        }
        // A tag that is none of a lone record's tells no branch, so the rule's refusal at
        // the union's own location leaves the union none to report.
        let or_none = of(vec![Schema::NoneType, long(tagged_by(1))]);
        let told = report(&or_none, "{'a': 'x', 't': 9}");
        assert_eq!(told, [("union_error", String::new())]);
    });
}

/// The first `width` integers, each the constant at its own position.
fn tag_pool(py: Python<'_>, width: usize) -> Vec<Py<PyAny>> {
    (0..width)
        .map(|tag| PyInt::new(py, tag).into_any().unbind())
        .collect()
}

/// A mapping of one clause.
fn mapping(key: Schema, value: Schema) -> Schema {
    Schema::keyed_map(Vec::new(), vec![MapClause { key, value }])
}

/// The record pinning `t` to the integer at `tag` beside an `a` of `int`.
fn tagged_by(tag: usize) -> Schema {
    tagged_with(tag, Vec::new(), Openness::Closed)
}

/// [`tagged_by`] with `more` fields, open or closed.
fn tagged_with(tag: usize, more: Vec<Field>, openness: Openness) -> Schema {
    let mut fields = vec![
        field("a", Schema::Int, true),
        field("t", Schema::Literal(ConstIx::new(tag)), true),
    ];
    fields.extend(more);
    Schema::record(fields, openness)
}

// THEORY: a-tag-no-record-holds
/// What one tag names, beside branches it does not. Two branches that name one definition
/// both hold its tags, so a tag of theirs names neither, and two records of one branch
/// that hold it name that branch. A mapping that holds the entry leaves the key telling
/// nothing, one that refuses it is not reported however far it goes, and one its kind
/// does not answer for stands beside the branch named.
#[test]
fn a_tag_names_one_branch_of_those_that_stand_for_records() {
    Python::attach(|py| {
        let pool = tag_pool(py, 5);
        let of = |members: Vec<Schema>| Schema::Union(members.into());
        let meet = |members: Vec<Schema>| Schema::Intersection(members.into());
        let open = |tag: usize| tagged_with(tag, Vec::new(), Openness::Open);
        let defs = [
            of(vec![open(1), open(2)]),
            of(vec![
                tagged_by(1),
                tagged_with(1, vec![field("b", Schema::Int, true)], Openness::Closed),
            ]),
        ];
        let named = |at: usize| Schema::Ref(DefIx::new(at));
        let at = |code: &'static str, location: &str| (code, location.to_owned());
        let report = |branches: Vec<Schema>, value: &str| {
            let union = of(branches);
            let value = eval(py, value);
            let (admitted, out) = explain_in(py, &union, &value, &pool, &defs, WalkMode::Explain);
            assert!(!admitted, "{union:?}");
            codes_at(&out)
        };
        let numbers = |leaf: Schema| mapping(Schema::Str, leaf);
        let within = Schema::record(vec![field("n", numbers(Schema::Int), true)], Openness::Open);
        let deeper = || meet(vec![within.clone(), named(0)]);
        let value = "{'n': {'m': 's'}, 'a': 'x', 't': 1}";
        let both = [at("int_type", "n.m"), at("int_type", "a")];
        for branches in [
            vec![open(3), named(0), deeper()],
            vec![open(3), deeper(), named(0)],
        ] {
            assert_eq!(report(branches, value), both);
        }
        let inside = [at("int_type", "a")];
        let twice = vec![tagged_by(0), named(1)];
        assert_eq!(report(twice, "{'a': 'x', 't': 1}"), inside);
        // A lone record is explained whole, whatever its tag says.
        let alone = vec![Schema::NoneType, tagged_by(0)];
        assert_eq!(
            report(alone, "{'a': 'x', 't': 9}"),
            [at("int_type", "a"), at("literal_error", "t")]
        );
        // No record is explained where the tag is outside them all, however far one goes.
        let far = tagged_with(
            3,
            vec![field("n", numbers(Schema::Int), true)],
            Openness::Open,
        );
        assert_eq!(
            report(vec![open(1), far], "{'a': 1, 't': 9, 'n': {'m': 's'}}"),
            [at("union_error", "t")]
        );

        let tree = |leaf: Schema| numbers(of(vec![numbers(Schema::Int), leaf]));
        let small = Schema::Refine {
            base: Schema::Int.into(),
            constraints: vec![Constraint::MultipleOf(OperandIx::new(4))].into(),
        };
        let two = |beside: Schema| vec![open(1), open(2), beside];
        assert_eq!(report(two(tree(Schema::Str)), value), inside);
        assert_eq!(report(two(tree(small)), value)[0], at("int_type", "n.m"));
        // One that holds the tag may be the one meant, and here it admits the most.
        let further = "{'t': 1, 'x': 1, 'y': 1, 'b': 's'}";
        let numbered = report(two(numbers(Schema::Int)), further);
        assert_eq!(numbered, [at("int_type", "b")]);
        let texts = report(two(numbers(Schema::Str)), further);
        assert_eq!(texts, [at("missing_key", "a")]);
        // It is the one named where no record holds the tag.
        let or_none = numbers(of(vec![Schema::NoneType, Schema::Int]));
        assert_eq!(
            report(two(or_none), "{'a': 's', 't': 4}"),
            [at("union_error", "a")]
        );
        // It requires no key, and a record requires its tag.
        let absent = "{'a': 'x'}";
        assert_eq!(
            report(two(numbers(Schema::Int)), absent),
            [at("int_type", "a"), at("missing_key", "t")]
        );
        assert_eq!(report(two(named(1)), absent), [at("missing_key", "t")]);
        // A record met with a mapping may leave the key free, and be the one meant.
        let free = Schema::record(vec![field("b", Schema::Str, true)], Openness::Open);
        for beside in [numbers(Schema::ANYTHING), Schema::ANYTHING] {
            let far = Schema::Refine {
                base: beside.into(),
                constraints: vec![Constraint::MinLen(1)].into(),
            };
            let free = meet(vec![free.clone(), far]);
            let beside = vec![free, tagged_by(1), tagged_by(2)];
            let told = report(beside, "{'a': 'x', 't': 1, 'b': 1}");
            assert_eq!(told, [at("string_type", "b")]);
        }
        // Two records that do leave it as free, so the one that admits the more is told.
        let texts = |name| Schema::record(vec![field(name, Schema::Str, true)], Openness::Open);
        let told = report(
            vec![tagged_by(0), meet(vec![texts("b"), texts("c")])],
            "{'a': 1, 't': 9, 'b': 1}",
        );
        assert_eq!(told[0], at("literal_error", "t"));
    });
}

/// What the failure of `value` by `union` is, and the set it names first.
fn told_by(union: &Schema, value: &str, defs: &[Schema]) -> (Vec<(&'static str, String)>, String) {
    Python::attach(|py| {
        let pool = tag_pool(py, 5);
        let value = eval(py, value);
        let (admitted, out) = explain_in(py, union, &value, &pool, defs, WalkMode::Explain);
        assert!(!admitted, "{union:?}");
        (codes_at(&out), out[0].expected.clone())
    })
}

// THEORY: a-tag-no-record-holds
/// A meet keeps at a key no more than each of its members does, so a tag one of them
/// refuses is refused by the meet, whichever it is, and the types named are that one's. A
/// member that tells nothing of the key leaves it to the others.
#[test]
fn a_meet_tells_what_one_of_its_members_refuses() {
    let of = |members: &[Schema]| Schema::Union(members.to_vec().into());
    let meet = |members: &[Schema]| Schema::Intersection(members.to_vec().into());
    let named = |at: usize| Schema::Ref(DefIx::new(at));
    let ruled = |base: Schema| Schema::Refine {
        base: base.into(),
        constraints: vec![Constraint::MinLen(1)].into(),
    };
    let texts = |value: Schema| mapping(Schema::Str, value);
    let open = |name: &str, schema: Schema| {
        Schema::record(vec![field(name, schema, true)], Openness::Open)
    };
    let below = |name: &str, value: Schema| {
        let clause = MapClause {
            key: Schema::Str,
            value,
        };
        Schema::keyed_map(vec![field(name, Schema::Int, false)], vec![clause])
    };
    let everything = || texts(Schema::ANYTHING);
    let integers = || texts(Schema::Int);
    let defs = [
        of(&[Schema::NoneType, integers()]),
        of(&[integers(), texts(Schema::Bytes)]),
        // `D2 = dict[str, bytes] | (D2 & dict[str, int])`, whose second branch adds none.
        of(&[texts(Schema::Bytes), meet(&[named(2), integers()])]),
    ];
    // Each beside the records of 0 and 4, with what the tags are beside those, for a text.
    let rows = [
        (meet(&[everything(), integers()]), Some("int")),
        (meet(&[ruled(everything()), named(0)]), Some("int")),
        (meet(&[everything(), named(1)]), Some("int, bytes")),
        (meet(&[named(1), texts(Schema::Str)]), Some("int, bytes")),
        (
            meet(&[texts(Schema::Str), texts(Schema::Float)]),
            Some("float"),
        ),
        (
            of(&[meet(&[everything(), integers()]), texts(Schema::Bytes)]),
            Some("int, bytes"),
        ),
        // Each member unfolds the definition it names, and so does the union after them.
        (meet(&[named(1), named(1)]), Some("int, bytes")),
        (
            meet(&[named(1), of(&[integers(), named(1)])]),
            Some("int, bytes"),
        ),
        (
            of(&[meet(&[named(1), integers()]), named(1)]),
            Some("int, bytes"),
        ),
        (named(2), Some("bytes")),
        // The empty dict alone holds no tag.
        (Schema::record(Vec::new(), Openness::Closed), Some("")),
        // A record that pins no key leaves this one to the mapping, and tells it by a clause.
        (meet(&[open("b", Schema::Str), integers()]), Some("int")),
        (meet(&[integers(), open("b", Schema::Str)]), Some("int")),
        (meet(&[everything(), below("b", Schema::Int)]), Some("int")),
        (below("b", Schema::Int), Some("int")),
        // None refuses it, or the record forbids the key or may hold any value there.
        (meet(&[everything(), texts(Schema::Str)]), None),
        (meet(&[everything(), texts(ruled(Schema::Str))]), None),
        (
            meet(&[open("b", Schema::Str), open("c", Schema::Str)]),
            None,
        ),
        (
            Schema::record(vec![field("b", Schema::Int, false)], Openness::Closed),
            None,
        ),
        (below("b", Schema::Str), None),
        (below("t", Schema::Int), None),
    ];
    let at_the_tag = [("union_error", "t".to_owned())];
    for ((beside, types), is_first) in rows.iter().flat_map(|row| [(row, false), (row, true)]) {
        let mut branches = vec![tagged_by(0), tagged_by(4)];
        branches.insert(if is_first { 0 } else { 2 }, beside.clone());
        let union = of(&branches);
        let (codes, expected) = told_by(&union, "{'a': 1, 't': 'x', 'b': 1.5}", &defs);
        let Some(types) = types else {
            assert!(
                codes != at_the_tag || !expected.contains("literal 4"),
                "{union:?}"
            );
            continue;
        };
        let mut told: Vec<_> = expected
            .trim_start_matches("one of: ")
            .split(", ")
            .collect();
        told.retain(|name| !["the literal 0", "the literal 4"].contains(name));
        assert_eq!(
            (&codes[..], told.join(", ")),
            (&at_the_tag[..], (*types).to_owned()),
            "{union:?}"
        );
        // The tag a record holds names it beside a meet that refuses it.
        if ["bytes", "float"].contains(types) {
            let named = told_by(&union, "{'a': 'x', 't': 4}", &defs).0;
            assert_eq!(named, [("int_type", "a".to_owned())], "{union:?}");
        }
    }
}

// THEORY: a-tag-no-record-holds
/// The records of a meet tell its tags, each those it pins, and a mapping beside them is
/// asked of none: it may refuse the entry at a key that is no tag of the meet, which would
/// name another branch. A class that refuses the value is told by the branch its record's
/// tag names, and holds no dict where no record is met with it.
#[test]
fn a_meet_is_told_by_its_records_before_its_mappings() {
    let of = |members: &[Schema]| Schema::Union(members.to_vec().into());
    let meet = |members: &[Schema]| Schema::Intersection(members.to_vec().into());
    let literal = |at: usize| Schema::Literal(ConstIx::new(at));
    let pinning = |pins: &[(&str, Schema)], openness| {
        let fields = pins.iter().map(|(name, to)| field(name, to.clone(), true));
        Schema::record(fields.collect(), openness)
    };
    let open = |pins: &[(&str, Schema)]| pinning(pins, Openness::Open);
    let texts = |value: Schema| mapping(Schema::Str, value);
    let either = |name: &str, one: usize, other: usize| {
        of(&[
            open(&[(name, literal(one))]),
            open(&[(name, literal(other))]),
        ])
    };
    let long = |base: Schema| Schema::Refine {
        base: base.into(),
        constraints: vec![Constraint::MinLen(9)].into(),
    };
    let at = |code: &'static str, location: &str| (code, location.to_owned());
    let told = |members: &[Schema], value: &str| told_by(&of(members), value, &[]);

    // `c` is a tag of the first record alone, and `t` is the one of both. The second is a
    // meet, a meet inside another, and the one record the meet is.
    let first = open(&[("c", literal(0)), ("t", literal(0))]);
    let kept = of(&[Schema::Str, literal(1)]);
    let (second, clause) = (open(&[("t", literal(1))]), texts(kept.clone()));
    let twice = meet(&[second.clone(), either("t", 1, 2)]);
    let one = Schema::keyed_map(
        vec![field("t", literal(1), true)],
        vec![MapClause {
            key: Schema::Str,
            value: kept,
        }],
    );
    for beside in [
        meet(&[clause.clone(), second.clone()]),
        meet(&[second, clause.clone()]),
        meet(&[twice.clone(), clause.clone()]),
        meet(&[clause, long(twice)]),
        one,
    ] {
        let (codes, _) = told(&[first.clone(), beside.clone()], "{'c': 0, 't': 1}");
        assert!(
            codes.contains(&at("union_error", "c")),
            "{beside:?} {codes:?}"
        );
    }
    // Two records of a meet pin a key each, and both are tags of the union, each told once
    // and in order.
    let tags = [at("union_error", "c"), at("union_error", "t")];
    let plain = |tag: usize| {
        meet(&[
            open(&[("t", literal(tag))]),
            open(&[("c", literal(tag + 2))]),
        ])
    };
    let (codes, _) = told(&[plain(0), plain(1)], "{'c': 0, 't': 2}");
    assert_eq!(codes, tags);
    let crossed = |tag: usize| meet(&[either("t", tag, tag), either("c", 3, 4)]);
    let both = [crossed(0), crossed(1)];
    assert_eq!(told(&both, "{'c': 0, 't': 2}").0, tags);
    assert_eq!(told(&both, "{'c': 3, 't': 2}").0, tags[1..]);
    assert_eq!(told(&both, "{'t': 2}").0[0], at("missing_key", "c"));
    // A tag one record of a meet holds and another refuses is none of the meet's.
    let narrowed = meet(&[either("t", 0, 1), open(&[("t", literal(0))])]);
    let (codes, expected) = told(&[narrowed, tagged_by(2)], "{'a': 1, 't': 1}");
    assert_eq!(codes, tags[1..]);
    assert_eq!(expected, "one of: the literal 0, the literal 2");
    // Records that may hold any dict beside them tell the tags a mapping refuses.
    let partly = meet(&[
        of(&[tagged_by(1), long(Schema::ANYTHING)]),
        texts(Schema::Int),
    ]);
    let (codes, expected) = told(&[tagged_by(0), partly], "{'a': 1, 't': 'x'}");
    assert_eq!(codes, tags[1..]);
    assert_eq!(expected, "one of: int, the literal 0");
    // A meet that may hold the entry stands beside the branch the tag names, though another
    // record admits more of the value: one of sets of any dict, and one of a mapping its
    // kind does not answer for with a mapping that holds every entry.
    let further = open(&[("b", Schema::Int), ("t", literal(1)), ("u", Schema::Int)]);
    let ruled = texts(Schema::Refine {
        base: Schema::Int.into(),
        constraints: vec![Constraint::MultipleOf(OperandIx::new(4))].into(),
    });
    let everything = texts(Schema::ANYTHING);
    for (one, other) in [
        (
            long(Schema::ANYTHING),
            long(everything.clone()).complement(),
        ),
        (everything.clone(), ruled.clone()),
        (ruled, everything),
    ] {
        let union = [tagged_by(0), further.clone(), meet(&[one, other])];
        let (codes, _) = told(&union, "{'a': 'x', 'b': 1, 't': 0, 'u': 1}");
        assert_eq!(codes[0], at("int_type", "a"), "{union:?}");
    }
    // Every dict of the first two has integer keys alone, so no set is there to name.
    let nowhere = |tag: usize| {
        let texts = texts(Schema::Str);
        meet(&[
            mapping(Schema::Int, Schema::Str),
            of(&[open(&[("t", literal(tag))]), texts]),
        ])
    };
    let (codes, _) = told(&[nowhere(0), nowhere(1)], "{'t': 0}");
    assert_eq!(codes[0], at("int_type", "t, key"));
}

/// A clause's value is asked by the kinds it is made of: a meet of them holds what each
/// does and refuses what one does, a complement refuses what its set holds, and a rule
/// refuses what its base does.
#[test]
fn a_clause_is_asked_by_the_kinds_its_value_is_made_of() {
    let of = |members: &[Schema]| Schema::Union(members.to_vec().into());
    let no_flag = Schema::Intersection(vec![Schema::Int, Schema::Bool.complement()].into());
    let ruled = Schema::Refine {
        base: of(&[Schema::Bytes, Schema::NoneType]).into(),
        constraints: vec![Constraint::MinLen(1)].into(),
    };
    let told = |kept: &Schema, value: &str| {
        let beside = mapping(Schema::Str, kept.clone());
        told_by(&of(&[tagged_by(0), tagged_by(4), beside]), value, &[])
    };
    let types = |of: &str| {
        let at_the_tag = vec![("union_error", "t".to_owned())];
        (
            at_the_tag,
            format!("one of: the literal 0, the literal 4, {of}"),
        )
    };
    for value in ["{'a': 1, 't': 'x'}", "{'a': 1, 't': True}"] {
        assert_eq!(told(&no_flag, value), types("int and not bool"));
    }
    let held = told(&no_flag, "{'a': 1, 't': 9, 'b': 1.5}");
    assert_eq!(held.0, [("int_type", "b".to_owned())]);
    let refused = told(&ruled, "{'a': 1, 't': 'x'}");
    assert_eq!(refused, types("(bytes or None) and length >= 1"));
    // A definition's complement: `J = int | list[J]` holds an `int` by its kind.
    let named = Schema::Ref(DefIx::new(0));
    let held = Schema::list(SeqShape::homogeneous(named.clone()));
    let beside = mapping(Schema::Str, named.complement());
    let (codes, _) = told_by(
        &of(&[tagged_by(0), tagged_by(4), beside]),
        "{'a': 'x', 't': 9}",
        &[of(&[Schema::Int, held])],
    );
    assert_eq!(codes, [("union_error", "t".to_owned())]);
}

/// The kinds a clause is made of are asked as deep as the walk goes and no deeper, so
/// definitions that nest past it take no more of the stack than a value does.
#[test]
fn a_clause_is_asked_by_its_kind_within_the_depth_bound() {
    let of = |members: &[Schema]| Schema::Union(members.to_vec().into());
    let defs: Vec<Schema> = (1..DEFINITIONS_UNFOLDED)
        .map(|next| {
            (0..100).fold(Schema::Ref(DefIx::new(next)), |inner, _| {
                Schema::Intersection(vec![of(&[inner, Schema::NoneType]), Schema::Int].into())
            })
        })
        .chain([Schema::Int])
        .collect();
    let nested = mapping(Schema::Str, Schema::Ref(DefIx::new(0)));
    let union = of(&[tagged_by(0), tagged_by(4), nested]);
    let (codes, _) = told_by(&union, "{'a': 1, 't': 9}", &defs);
    assert_eq!(codes, [("literal_error", "t".to_owned())]);
}

/// A report unfolds the definitions of a union up to a bound, counted over its
/// branches, and past it the tags tell only what the records already held do.
#[test]
fn the_definitions_a_report_unfolds_are_bounded() {
    Python::attach(|py| {
        let pool = tag_pool(py, DEFINITIONS_UNFOLDED + 1);
        let report = |width: usize, value: &str| {
            let defs: Vec<Schema> = (0..width).map(tagged_by).collect();
            let named = (0..width).map(|at| Schema::Ref(DefIx::new(at)));
            let union = Schema::Union(named.collect::<Vec<_>>().into());
            let value = eval(py, value);
            codes_at(&explain_in(py, &union, &value, &pool, &defs, WalkMode::Explain).1)
        };
        let at = |code: &'static str, location: &str| (code, location.to_owned());
        let unknown = "{'a': 1, 't': -1}";
        assert_eq!(
            report(DEFINITIONS_UNFOLDED, unknown),
            [at("union_error", "t")]
        );
        assert_eq!(
            report(DEFINITIONS_UNFOLDED + 1, unknown),
            [at("literal_error", "t")]
        );
        let known = "{'a': 'x', 't': 255}";
        assert_eq!(
            report(DEFINITIONS_UNFOLDED + 1, known),
            [at("int_type", "a")]
        );
    });
}

/// Reading the records of a union runs no instance test a metaclass answers with code:
/// the walk that decided the union has run it for the value. A class that refused the
/// value holds no tag, and one met with a record is the branch the record's tag names.
#[test]
fn reading_the_records_of_a_union_runs_no_instance_test() {
    Python::attach(|py| {
        let module = helpers(
            py,
            "class Counted(type):\n\
             \x20   calls = 0\n\
             \x20   def __instancecheck__(cls, value):\n\
             \x20       Counted.calls += 1\n\
             \x20       return False\n\
             class Kept(metaclass=Counted):\n\
             \x20   pass\n\
             class Own(dict):\n\
             \x20   pass\n",
            "counted_in_a_union",
        );
        let mut pool = tag_pool(py, 3);
        for class in ["Kept", "Own"] {
            pool.push(module.getattr(class).expect("the class").unbind());
        }
        let calls = || -> usize {
            module
                .getattr("Counted")
                .and_then(|class| class.getattr("calls"))
                .and_then(|calls| calls.extract())
                .expect("the count reads")
        };
        let of = |members: Vec<Schema>| Schema::Union(members.into());
        let kept = || Schema::Instance(ClassIx::new(3));
        let ran = |schema: &Schema, value: &str| {
            let before = calls();
            let value = eval(py, value);
            let (admitted, out) = explain_in(py, schema, &value, &pool, &[], WalkMode::Explain);
            assert!(!admitted);
            (codes_at(&out), calls() - before)
        };
        // `t` is pinned in the first pair, so its tags are read, and free in the second.
        let free = Schema::record(vec![field("a", Schema::Int, true)], Openness::Closed);
        let value = "{'a': 'x', 't': 9}";
        let tagged = of(vec![tagged_by(0), of(vec![kept(), tagged_by(1)])]);
        let untagged = of(vec![free.clone(), of(vec![kept(), free])]);
        assert_eq!(ran(&tagged, value).1, ran(&untagged, value).1);
        // Refused by its kind alone, it leaves the tags every one there is.
        let beside = of(vec![tagged_by(0), kept(), tagged_by(1)]);
        let at = |code: &'static str, location: &str| (code, location.to_owned());
        assert_eq!(ran(&beside, value), (vec![at("union_error", "t")], 1));
        // Nor does a mapping of its instances tell the tag, where one of a class `type`
        // made does: no code answers for it.
        let of_class = |class: usize| {
            let instances = mapping(Schema::Str, Schema::Instance(ClassIx::new(class)));
            of(vec![tagged_by(0), tagged_by(1), instances])
        };
        let one_record = [at("int_type", "a"), at("literal_error", "t")];
        assert_eq!(ran(&of_class(3), value).0, one_record);
        assert_eq!(ran(&of_class(4), value).0, [at("union_error", "t")]);
        let own =
            Schema::Intersection(vec![Schema::Instance(ClassIx::new(4)), tagged_by(1)].into());
        let narrowed = of(vec![tagged_by(0), own, tagged_by(2)]);
        assert_eq!(
            ran(&narrowed, "{'a': 1, 't': 1}").0,
            [at("instance_type", "")]
        );
    });
}

// THEORY: a-tag-no-record-holds
/// No constant is asked where no level is free under the record, so the tags tell
/// nothing there, and the record's own walk reports the bound. The records a definition
/// stands for are read where the walk has the levels it takes to reach them.
#[test]
fn a_tag_is_not_read_past_the_depth_bound() {
    Python::attach(|py| {
        let pool = tag_pool(py, 4);
        let tagged = |tag: usize| {
            let tag = Schema::Literal(ConstIx::new(tag));
            Schema::record(vec![field("t", tag, true)], Openness::Closed)
        };
        let union = |members: Vec<Schema>| Schema::Union(members.into());
        let defs = [union(vec![tagged(1), tagged(2)])];
        let two = union(vec![tagged(0), tagged(1)]);
        let through = union(vec![tagged(0), tagged(3), Schema::Ref(DefIx::new(0))]);
        // The union, its record and the constant each take a level, and so do a definition
        // and the union it is.
        for (schema, free, code) in [
            (&two, 3, "union_error"),
            (&two, 2, "recursion_limit"),
            (&through, 4, "union_error"),
            (&through, 3, "literal_error"),
        ] {
            let index = build_index(py, schema, &defs, &pool);
            let state = WalkState::new();
            let ctx = Ctx {
                pool: &pool,
                defs: &defs,
                index: &index,
                state: &state,
                mode: WalkMode::Explain,
            };
            let value = eval(py, "{'t': 9}");
            state.depth.set(MAX_WALK_DEPTH - free);
            let mut out = Vec::new();
            let mut path = Vec::new();
            let mut frame = Frame::new(&mut path, &mut out, ctx);
            assert!(!member(schema, &Value::Py(&value), &mut frame));
            assert_eq!(codes_at(&out), [(code, "t".to_owned())], "{free}");
            state.depth.set(0);
        }
    });
}

/// The tag is looked up to choose the report, after both records refused at `a`
/// with it unread. A fatal signal raised there is recorded, since the report's own
/// lookup would not see it raised again, and an ordinary error names no record.
/// Each key below raises once and then compares equal to the tag's name.
#[test]
fn a_signal_the_reports_tag_lookup_raises_is_recorded() {
    use pyo3::exceptions::{PyKeyboardInterrupt, PyValueError};
    Python::attach(|py| {
        let module = helpers(
            py,
            "class Once:\n\
             \x20   def __init__(self, error):\n\
             \x20       self.error = error\n\
             \x20   def __hash__(self):\n\
             \x20       return hash('t')\n\
             \x20   def __eq__(self, other):\n\
             \x20       error, self.error = self.error, None\n\
             \x20       if error is not None:\n\
             \x20           raise error\n\
             \x20       return other == 't'\n",
            "tag_raises_once",
        );
        let pool: Vec<Py<PyAny>> = (0..2)
            .map(|tag| PyInt::new(py, tag).into_any().unbind())
            .collect();
        let union = Schema::Union(
            (0..2)
                .map(|tag| {
                    Schema::record(
                        vec![
                            field("a", Schema::Int, true),
                            field("t", Schema::Literal(ConstIx::new(tag)), true),
                        ],
                        Openness::Closed,
                    )
                })
                .collect::<Vec<_>>()
                .into(),
        );
        let walked = |error: Bound<'_, PyAny>| {
            let key = module
                .getattr("Once")
                .and_then(|class| class.call1((error,)))
                .expect("a key");
            let value = PyDict::new(py);
            value.set_item("a", "x").expect("a str key");
            value.set_item(key, 1i64).expect("a key hashing as 't'");
            recorded(py, &union, &value.into_any(), &pool)
        };
        let (fatal, _) = walked(py.get_type::<PyKeyboardInterrupt>().into_any());
        assert!(fatal.is_some_and(|err| err.is_instance_of::<PyKeyboardInterrupt>(py)));
        let (fatal, violations) = walked(py.get_type::<PyValueError>().into_any());
        assert!(fatal.is_none(), "{fatal:?}");
        assert_eq!(violations[0].code, "int_type", "{violations:?}");
        // One raised at the second tag leaves the first unreported.
        let both = |tag: usize| {
            let pinned = |name| field(name, Schema::Literal(ConstIx::new(tag)), true);
            Schema::record(vec![pinned("s"), pinned("t")], Openness::Closed)
        };
        let union = Schema::Union(vec![both(0), both(1)].into());
        let raised = |error: Bound<'_, PyAny>| {
            let value = PyDict::new(py);
            value.set_item("s", 7i64).expect("a str key");
            let class = module.getattr("Once").expect("a class");
            let key = class.call1((error,)).expect("a key");
            value.set_item(key, 1i64).expect("a key hashing as 't'");
            codes_at(&recorded(py, &union, &value.into_any(), &pool).1)
        };
        let ordinary = raised(py.get_type::<PyValueError>().into_any());
        assert_eq!(ordinary, [("union_error", "s".to_owned())]);
        let signaled = raised(py.get_type::<PyKeyboardInterrupt>().into_any());
        assert_eq!(signaled, [("union_error", String::new())]);
    });
}

/// A record whose clause reads values ranks by the fields it admitted, as a
/// closed record does, and a record branch that is not chosen is not explained
/// at all: its later field would run the predicate.
#[test]
fn a_union_explains_no_record_branch_but_the_chosen_one() {
    Python::attach(|py| {
        let module = counting(py, "chosen_alone");
        let pool: Vec<Py<PyAny>> = vec![
            module.getattr("count").expect("count").unbind(),
            PyString::new(py, "x").into_any().unbind(),
            PyString::new(py, "y").into_any().unbind(),
        ];
        let record = |fields| Schema::record(fields, Openness::Closed);
        let open = Schema::keyed_map(
            vec![field("a", Schema::Int, true)],
            vec![MapClause {
                key: Schema::Str,
                value: Schema::Int,
            }],
        );
        let closed = record(vec![
            field("a", Schema::Int, true),
            field("b", Schema::Str, true),
        ]);
        assert_eq!(
            union_report(py, vec![open.clone(), closed], "{'a': 1, 'l': 'b'}", &pool).first(),
            Some(&("int_type", "l".to_owned()))
        );
        // A record refused inside a field's value, before one refused at a
        // missing field.
        let nested = Schema::keyed_map(
            vec![field(
                "zz",
                record(vec![field("b", Schema::Int, true)]),
                true,
            )],
            vec![MapClause {
                key: Schema::Str,
                value: Schema::Int,
            }],
        );
        assert_eq!(
            union_report(py, vec![open, nested], "{'zz': {'b': 'x'}}", &pool).first(),
            Some(&("int_type", "zz.b".to_owned()))
        );
        let x = Schema::Literal(ConstIx::new(1));
        let y = Schema::Literal(ConstIx::new(2));
        let branches = vec![
            record(vec![field("t", x, true), field("z", checked_by(0), true)]),
            record(vec![field("t", y, true), field("u", Schema::Str, true)]),
        ];
        union_report(py, branches, "{'t': 'y', 'z': 1}", &pool);
        assert_eq!(
            calls(&module),
            0,
            "the branch refused at its tag ran nothing"
        );
    });
}

/// A branch read by its entries ranks as one read by its keys: by the entries
/// it admitted, then by a refusal inside a field's value before one at a field.
/// A mapping whose clause holds a structured value is read by its entries, and
/// so is a record whose probe for a declared name raised: the key below hashes
/// as the optional `a` and raises the first time it is compared.
#[test]
fn a_branch_read_by_its_entries_ranks_by_how_far_it_got() {
    use pyo3::exceptions::PyValueError;
    Python::attach(|py| {
        let lists = |item| {
            Schema::keyed_map(
                vec![],
                vec![MapClause {
                    key: Schema::Str,
                    value: Schema::list(SeqShape::homogeneous(item)),
                }],
            )
        };
        assert_eq!(
            union_report(
                py,
                vec![lists(Schema::Str), lists(Schema::Int)],
                "{'a': [1], 'b': ['x']}",
                &[],
            )
            .first(),
            Some(&("int_type", "b[0]".to_owned()))
        );
        let module = helpers(
            py,
            "class Raising:\n\
             \x20   def __init__(self, error):\n\
             \x20       self.error = error\n\
             \x20   def __hash__(self):\n\
             \x20       return hash('a')\n\
             \x20   def __eq__(self, other):\n\
             \x20       error, self.error = self.error, None\n\
             \x20       if error is not None:\n\
             \x20           raise error\n\
             \x20       return False\n",
            "raising_probe",
        );
        let record = |fields| Schema::record(fields, Openness::Closed);
        let flat = record(vec![field("q", Schema::Int, true)]);
        let nested = record(vec![
            field("a", Schema::Int, false),
            field("zz", record(vec![field("b", Schema::Int, true)]), true),
        ]);
        let value = PyDict::new(py);
        value.set_item("zz", eval(py, "{'b': 'x'}")).expect("zz");
        let key = module
            .getattr("Raising")
            .and_then(|class| class.call1((py.get_type::<PyValueError>(),)))
            .expect("the key");
        value.set_item(key, 1i64).expect("a key hashing as 'a'");
        let union = Schema::Union(vec![flat, nested].into());
        let (admitted, report) = explain(py, &union, value.as_any(), &[], &[]);
        assert!(!admitted);
        assert_eq!(
            codes_at(&report).first(),
            Some(&("int_type", "zz.b".to_owned()))
        );
    });
}

/// A union no branch admits summarizes the value once, in the error that
/// stands for every branch: a branch refusing the value at the union's own
/// location -- a scalar kind, a literal, a container kind, a class, a class
/// met with its attributes, a bound, a meet or a complement of bounds -- is
/// decided without a report of its own, so its mismatch never renders it.
#[test]
fn a_refused_union_summarizes_the_value_once() {
    Python::attach(|py| {
        let module = helpers(
            py,
            "class Seen:\n\
             \x20   reprs = 0\n\
             \x20   def __len__(self):\n\
             \x20       return 2\n\
             \x20   def __repr__(self):\n\
             \x20       Seen.reprs += 1\n\
             \x20       return 'Seen()'\n\
             class Other:\n\
             \x20   pass\n\
             class Point:\n\
             \x20   x = 0\n",
            "summarized_once",
        );
        let seen = module.getattr("Seen").expect("the class");
        let longer = |n: usize| refined_by(Schema::ANYTHING, vec![Constraint::MinLen(n)]);
        let pool: Vec<Py<PyAny>> = vec![
            module.getattr("Other").expect("the class").unbind(),
            PyInt::new(py, 0i64).into_any().unbind(),
            module.getattr("Point").expect("the class").unbind(),
        ];
        let union = Schema::Union(
            vec![
                Schema::Int,
                Schema::Str,
                Schema::Literal(ConstIx::new(1)),
                Schema::list(SeqShape::homogeneous(Schema::Int)),
                Schema::Instance(ClassIx::new(0)),
                // A class met with the attributes it declares, a dataclass.
                Schema::meet([
                    Schema::Instance(ClassIx::new(2)),
                    Schema::AttrRecord {
                        fields: vec![attribute("x", Schema::Int)].into(),
                    },
                ]),
                longer(3),
                Schema::Intersection(
                    vec![longer(1), Schema::Complement(Arc::new(longer(2)))].into(),
                ),
                Schema::Complement(Arc::new(longer(1))),
            ]
            .into(),
        );
        let value = seen.call0().expect("an instance");
        for mode in [WalkMode::Explain, WalkMode::ExplainFailFast] {
            let before = count_of(&module, "Seen", "reprs");
            let (admitted, report) = explain_in(py, &union, &value, &pool, &[], mode);
            assert!(!admitted);
            assert_eq!(
                report.iter().map(|v| v.code).collect::<Vec<_>>(),
                ["union_error"]
            );
            assert_eq!(count_of(&module, "Seen", "reprs") - before, 1, "{mode:?}");
        }
    });
}

/// A branch decided without being explained answers as its walk does, and refuses where the
/// union does, with a mismatch: a report reads such a failure only as the union's label.
/// Read over the bounds, their meets and their complements, from starts near the depth
/// bound, where the branch is left to its walk.
#[test]
fn a_branch_decided_quietly_fails_where_its_union_does() {
    Python::attach(|py| {
        let (values, mut pool) = meet_values(py, c"meet_values_quietly");
        let at = OperandIx::new;
        let mut bounds = Vec::new();
        for base in [Schema::ANYTHING, Schema::Int, Schema::Float, Schema::Str] {
            bounds.extend([
                refined_by(base.clone(), vec![Constraint::Ge(at(1))]),
                refined_by(base.clone(), vec![Constraint::MultipleOf(at(1))]),
                refined_by(base.clone(), vec![Constraint::Regex("a+".into())]),
                refined_by(base, vec![Constraint::MinLen(1), Constraint::MaxLen(2)]),
            ]);
        }
        let complement = |test: &Schema| Schema::Complement(Arc::new(test.clone()));
        let complements: Vec<Schema> = bounds.iter().map(complement).collect();
        let not_a_literal = complement(&Schema::Literal(ConstIx::new(1)));
        let mut tests = bounded_meets();
        tests.extend([
            Schema::Intersection(complements.clone().into()),
            Schema::Intersection(vec![Schema::Int, not_a_literal.clone()].into()),
            not_a_literal,
        ]);
        tests.extend(bounds.into_iter().chain(complements));
        // A predicate may raise, which is reported: a refinement asking one is decided by
        // its base alone, and a complement and a meet of one are walked. A refinement of a
        // class asks the class again in its walk, so it is walked where the class admits.
        let raises = helpers(
            py,
            "def raises(x):\n    raise KeyError(x)\n",
            "raises_quietly",
        );
        pool.push(raises.getattr("raises").expect("the predicate").unbind());
        pool.push(py.get_type::<PyAny>().into_any().unbind());
        let object = Schema::Instance(ClassIx::new(pool.len() - 1));
        let asked = refined_by(
            Schema::Int,
            vec![Constraint::Predicate(PredIx::new(pool.len() - 2))],
        );
        let walked = [
            asked.clone(),
            refined_by(object, vec![Constraint::MinLen(1)]),
            Schema::Complement(Arc::new(asked.clone())),
            Schema::Intersection(vec![Schema::Int, asked].into()),
        ];
        let settled = tests.len();
        for (place, schema) in tests.iter().chain(&walked).enumerate() {
            let index = build_index(py, schema, &[], &pool);
            for value in &values {
                for depth in [
                    0,
                    MAX_WALK_DEPTH - 3,
                    MAX_WALK_DEPTH - 2,
                    MAX_WALK_DEPTH - 1,
                ] {
                    let state = WalkState::new();
                    state.depth.set(depth);
                    let ctx = Ctx {
                        pool: &pool,
                        defs: &[],
                        index: &index,
                        state: &state,
                        mode: WalkMode::Explain,
                    };
                    let quiet = decided_quietly(schema, &Value::Py(value), ctx);
                    let (mut path, mut out) = (Vec::new(), Vec::new());
                    let mut frame = Frame::new(&mut path, &mut out, ctx);
                    let admits = member(schema, &Value::Py(value), &mut frame);
                    let case = format!("{schema:?} of {value} from {depth}");
                    // Each is told by the union, wherever its walk did not stop.
                    assert!(fails_where_it_stands(schema, &mut 64), "{case}");
                    let stopped = state.signals.stopped.get().is_some();
                    let declined = out.iter().any(|v| walk_declined(v.code));
                    assert!(out.iter().all(|v| v.path.is_empty()), "{case}");
                    assert!(stopped || !declined, "{case}");
                    if depth == 0 {
                        let base_refuses = place == settled && !value.is_instance_of::<PyInt>();
                        assert_eq!(quiet.is_some(), place < settled || base_refuses, "{case}");
                    }
                    let Some(quiet) = quiet else { continue };
                    assert_eq!(quiet, admits, "{case}");
                    let there = |v: &Violation| v.path.is_empty() && !walk_declined(v.code);
                    assert!(out.iter().all(there) && out.is_empty() == admits, "{case}");
                }
            }
        }
    });
}

/// A union with one branch left to walk explains it once: a refused chain of
/// `checked | list[T]` runs the leaf's predicate once in every mode, where
/// deciding each level before explaining it would run it once a level.
#[test]
fn a_union_explains_a_lone_walked_branch_once() {
    Python::attach(|py| {
        let module = helpers(
            py,
            "calls = 0\n\
             def refuse(x):\n\
             \x20   global calls\n\
             \x20   calls += 1\n\
             \x20   return False\n",
            "explained_once",
        );
        let pool: Vec<Py<PyAny>> = vec![module.getattr("refuse").expect("refuse").unbind()];
        let defs = vec![Schema::Union(
            vec![
                checked_by(0),
                Schema::list(SeqShape::homogeneous(Schema::Ref(DefIx::new(0)))),
            ]
            .into(),
        )];
        let chain = eval(
            py,
            "__import__('functools').reduce(lambda x, _: [x], range(50), 1)",
        );
        let schema = Schema::Ref(DefIx::new(0));
        assert!(!holds(py, &schema, &chain, &pool, &defs));
        assert_eq!(calls(&module), 1, "the fast walk");
        for mode in [WalkMode::Explain, WalkMode::ExplainFailFast] {
            let before = calls(&module);
            let (admitted, report) = explain_in(py, &schema, &chain, &pool, &defs, mode);
            assert!(!admitted);
            // The leaf's union, refused at its own location, at the bottom.
            assert_eq!(
                report.first().map(|v| (v.code, v.path.len())),
                Some(("union_error", 50))
            );
            assert_eq!(calls(&module) - before, 1, "{mode:?}");
        }
    });
}

/// A dict whose one branch left to walk is a rule or a meet is admitted by the walk that
/// would explain it, with nothing reported and the rule asked once.
#[test]
fn a_lone_walked_branch_admits_a_dict_by_the_walk_that_explains_it() {
    Python::attach(|py| {
        let module = helpers(
            py,
            "calls = 0\n\
             def admit(x):\n\
             \x20   global calls\n\
             \x20   calls += 1\n\
             \x20   return True\n",
            "admitted_once",
        );
        let pool: Vec<Py<PyAny>> = vec![module.getattr("admit").expect("admit").unbind()];
        let open = Schema::mapping(MapClause::top());
        let ruled = refined_by(open.clone(), vec![Constraint::Predicate(PredIx::new(0))]);
        let met = Schema::Intersection(vec![open, ruled.clone()].into());
        let value = py.eval(c"{'x': 1}", None, None).expect("the dict");
        for branch in [ruled, met] {
            let schema = Schema::Union(vec![Schema::Int, branch].into());
            for mode in [WalkMode::Explain, WalkMode::ExplainFailFast] {
                let before = calls(&module);
                let (admitted, report) = explain_in(py, &schema, &value, &pool, &[], mode);
                assert!(admitted && report.is_empty(), "{schema:?} in {mode:?}");
                assert_eq!(calls(&module) - before, 1, "{schema:?} in {mode:?}");
            }
        }
    });
}

/// A branch the union's own error tells of is decided and not explained, so a predicate in it
/// that refuses is called once, however the branch holds it and whether or not it is the only
/// one. One that raises is called again for what it raised, which is reported, and one on an
/// element that a longer walk may name.
#[test]
fn a_branch_its_union_tells_of_is_asked_once() {
    Python::attach(|py| {
        let module = helpers(
            py,
            "calls = 0\n\
             def refuse(x):\n\
             \x20   global calls\n\
             \x20   calls += 1\n\
             \x20   return False\n\
             def raises(x):\n\
             \x20   global calls\n\
             \x20   calls += 1\n\
             \x20   raise KeyError(x)\n\
             def admit(x):\n\
             \x20   global calls\n\
             \x20   calls += 1\n\
             \x20   return True\n",
            "told_by_the_union",
        );
        let pool: Vec<Py<PyAny>> = ["refuse", "raises", "admit"]
            .map(|name| module.getattr(name).expect("a predicate").unbind())
            .into();
        let of = |base: Schema, at: usize| {
            refined_by(base, vec![Constraint::Predicate(PredIx::new(at))])
        };
        let asks = |at| of(Schema::Str, at);
        let any = |at| of(Schema::ANYTHING, at);
        let letters = refined_by(Schema::Str, vec![Constraint::Regex("[a-z]+".into())]);
        let digits = refined_by(Schema::Str, vec![Constraint::Regex("[0-9]+".into())]);
        let union = |members: Vec<Schema>| Schema::Union(members.into());
        let meet = |members: Vec<Schema>| Schema::Intersection(members.into());
        let list = |element| Schema::list(SeqShape::homogeneous(element));
        let (told, raised) = ("union_error", "predicate_error");
        for (branches, value, asked, code) in [
            (vec![asks(0)], c"'z'", 1, told),
            (vec![asks(0), any(0)], c"'z'", 2, told),
            (vec![asks(1)], c"'z'", 2, raised),
            (vec![asks(0), any(1)], c"'z'", 3, raised),
            (
                vec![meet(vec![letters, union(vec![digits, asks(0)])])],
                c"'z'",
                1,
                told,
            ),
            (vec![asks(2).complement()], c"'z'", 1, told),
            (vec![asks(1).complement()], c"'z'", 2, raised),
            (vec![any(0)], c"{}", 1, told),
            (vec![any(0), any(0)], c"{}", 2, told),
            (vec![any(2).complement(), any(0)], c"{}", 2, told),
            (
                vec![list(asks(0)), list(asks(0))],
                c"['z']",
                4,
                "predicate_failed",
            ),
            (vec![list(asks(0))], c"['z']", 1, "predicate_failed"),
        ] {
            let mut members = vec![Schema::Int];
            members.extend(branches);
            let schema = union(members);
            let value = py.eval(value, None, None).expect("the value");
            for mode in [WalkMode::Explain, WalkMode::ExplainFailFast] {
                let before = calls(&module);
                let (admitted, report) = explain_in(py, &schema, &value, &pool, &[], mode);
                assert!(!admitted, "{schema:?}");
                assert_eq!(report.len(), 1, "{schema:?}");
                assert_eq!(report.first().map(|v| v.code), Some(code), "{schema:?}");
                assert_eq!(calls(&module) - before, asked, "{schema:?} in {mode:?}");
            }
        }
    });
}

// THEORY: a-refinement-narrows-its-base
/// A predicate a branch asks of the value itself is asked after everything else the branch
/// holds, so a refusal by it is where the union stands and is asked for once: over a list, a
/// tuple, a set, a mapping and a record, by a refinement, a meet, or a refinement of either.
/// Beside it, a length the value misses asks no predicate, one that raises is asked for what
/// it raised, and a union inside a meet is walked again.
#[test]
fn a_rule_over_a_container_is_asked_once_by_a_refused_union() {
    Python::attach(|py| {
        let module = helpers(
            py,
            "calls = 0\n\
             def refuse(x):\n\
             \x20   global calls\n\
             \x20   calls += 1\n\
             \x20   return False\n\
             def raises(x):\n\
             \x20   global calls\n\
             \x20   calls += 1\n\
             \x20   raise KeyError(x)\n\
             def admit(x):\n\
             \x20   global calls\n\
             \x20   calls += 1\n\
             \x20   return True\n",
            "ruled_containers",
        );
        let pool: Vec<Py<PyAny>> = ["refuse", "raises", "admit"]
            .map(|name| module.getattr(name).expect("a predicate").unbind())
            .into();
        let rule = |at: usize| Constraint::Predicate(PredIx::new(at));
        let of = |base: &Schema, rules: Vec<Constraint>| refined_by(base.clone(), rules);
        let meet = |members: Vec<Schema>| Schema::Intersection(members.into());
        let ints = SeqShape::homogeneous(Schema::Int);
        let key = MapClause {
            key: Schema::Str,
            value: Schema::Int,
        };
        for (base, value) in [
            (Schema::list(ints.clone()), c"[1]"),
            (Schema::tuple(ints), c"(1,)"),
            (Schema::set(Schema::Int), c"{1}"),
            (Schema::mapping(key), c"{'x': 1}"),
            (
                Schema::record(vec![field("x", Schema::Int, true)], Openness::Closed),
                c"{'x': 1}",
            ),
        ] {
            let value = py.eval(value, None, None).expect("the value");
            let any = |at| refined_by(Schema::ANYTHING, vec![rule(at)]);
            let (told, raised) = ("union_error", "predicate_error");
            for (branch, asked, code) in [
                (of(&base, vec![rule(0)]), 1, told),
                (of(&base, vec![rule(2), rule(0)]), 2, told),
                (of(&base, vec![rule(0), rule(2)]), 1, told),
                (of(&base, vec![Constraint::MinLen(1), rule(0)]), 1, told),
                (of(&base, vec![Constraint::MinLen(2), rule(0)]), 0, told),
                (meet(vec![base.clone(), any(0)]), 1, told),
                (meet(vec![base.clone(), any(2), any(0)]), 2, told),
                (
                    of(&meet(vec![base.clone(), any(0)]), vec![rule(2)]),
                    1,
                    told,
                ),
                (of(&base, vec![rule(1)]), 2, raised),
                (meet(vec![base.clone(), any(1)]), 2, raised),
                (
                    meet(vec![
                        base.clone(),
                        Schema::Union(vec![any(0), any(0)].into()),
                    ]),
                    4,
                    told,
                ),
            ] {
                // A second branch a walk decides, which asks nothing.
                let other = of(&base, vec![Constraint::MinLen(9)]);
                let schema = Schema::Union(vec![other, branch].into());
                for mode in [WalkMode::Explain, WalkMode::ExplainFailFast] {
                    let before = calls(&module);
                    let (admitted, report) = explain_in(py, &schema, &value, &pool, &[], mode);
                    let codes: Vec<_> = report.iter().map(|v| (v.code, v.path.len())).collect();
                    assert!(!admitted, "{schema:?}");
                    assert_eq!(codes, vec![(code, 0)], "{schema:?}");
                    assert_eq!(calls(&module) - before, asked, "{schema:?} in {mode:?}");
                }
            }
        }
    });
}

/// The one branch a walk decides is explained as it stands and not decided first, which
/// protects no other branch: a container's, whose refusal may lie below the value, and any
/// a dict has. One of tests of the value itself is decided first, as two walked are.
#[test]
fn a_branch_walked_alone_is_not_decided_first() {
    Python::attach(|py| {
        let module = helpers(py, "def refuse(x): return False\n", "walked_alone");
        let pool = vec![module.getattr("refuse").expect("a predicate").unbind()];
        let ruled = |base| refined_by(base, vec![Constraint::Predicate(PredIx::new(0))]);
        let ints = Schema::list(SeqShape::homogeneous(Schema::Int));
        let record = Schema::record(vec![field("x", Schema::Int, true)], Openness::Closed);
        let [list, dict] = [c"['s']", c"{'x': 's'}"].map(|value| {
            let value = py.eval(value, None, None);
            value.expect("the value")
        });
        for (branches, value, explained) in [
            (vec![ints.clone()], &list, true),
            (vec![ruled(ints.clone())], &list, true),
            (vec![ruled(Schema::ANYTHING)], &list, false),
            (vec![ints.clone(), ruled(ints)], &list, false),
            (vec![record.clone()], &dict, true),
            (vec![ruled(Schema::ANYTHING)], &dict, true),
            (vec![record, ruled(Schema::ANYTHING)], &dict, false),
        ] {
            let members: Vec<_> = [Schema::Int].into_iter().chain(branches).collect();
            let union = Schema::Union(members.clone().into());
            let index = build_index(py, &union, &[], &pool);
            let state = WalkState::new();
            let ctx = Ctx {
                pool: &pool,
                defs: &[],
                index: &index,
                state: &state,
                mode: WalkMode::Explain,
            };
            let asked = &mut Asked::nothing(ctx);
            let refused = refused_branches(&members, &Value::Py(value), asked, ctx);
            let refused = refused.expect("every branch refuses the value");
            let alone = matches!(refused[..], [(1, Refused::Alone(_))]);
            assert_eq!(alone, explained, "{members:?}");
        }
    });
}

/// A rule asked by the walk that decides a refused union's branches is asked at the level the
/// branch's own walk asks it at, so the two walks admit a value to one depth; and it is asked
/// of nothing once a rule before it raised a signal.
#[test]
fn a_rule_a_union_decides_by_is_asked_where_its_branch_asks_it() {
    Python::attach(|py| {
        let module = helpers(
            py,
            "calls = 0\n\
             def admit(x):\n\
             \x20   global calls\n\
             \x20   calls += 1\n\
             \x20   return True\n\
             def interrupt(x):\n\
             \x20   raise KeyboardInterrupt\n",
            "asked_at_its_level",
        );
        let pool: Vec<Py<PyAny>> = ["admit", "interrupt"]
            .map(|name| module.getattr(name).expect("a predicate").unbind())
            .into();
        let ruled =
            |base: Schema, at| refined_by(base, vec![Constraint::Predicate(PredIx::new(at))]);
        let list = Schema::list(SeqShape::homogeneous(Schema::Int));
        let met = Schema::Intersection(vec![list.clone(), ruled(list.clone(), 0)].into());
        let value = py.eval(c"[1]", None, None).expect("the list");
        let walked = |schema: &Schema, value: &Bound<'_, PyAny>, mode, depth| {
            let index = build_index(py, schema, &[], &pool);
            let state = WalkState::new();
            state.depth.set(depth);
            let ctx = Ctx {
                pool: &pool,
                defs: &[],
                index: &index,
                state: &state,
                mode,
            };
            let (mut path, mut out) = (Vec::new(), Vec::new());
            let mut frame = Frame::new(&mut path, &mut out, ctx);
            let admitted = member(schema, &Value::Py(value), &mut frame);
            (admitted, state.signals.fatal_seen.get())
        };
        let mut answers = [0, 0];
        for branch in [ruled(list.clone(), 0), met] {
            let other = refined_by(list.clone(), vec![Constraint::MinLen(9)]);
            let schema = Schema::Union(vec![other, branch].into());
            for depth in MAX_WALK_DEPTH - 6..=MAX_WALK_DEPTH {
                let decided = walked(&schema, &value, WalkMode::Fast, depth);
                let explained = walked(&schema, &value, WalkMode::Explain, depth);
                assert_eq!(explained, decided, "{schema:?} at {depth}");
                answers[usize::from(decided.0)] += 1;
            }
        }
        assert!(answers.iter().all(|count| *count > 1), "{answers:?}");

        let one = PyString::new(py, "x").into_any();
        let bounds = vec![Constraint::MinLen(1), Constraint::Predicate(PredIx::new(0))];
        for after in [ruled(Schema::Str, 0), refined_by(Schema::Str, bounds)] {
            let signaled = Schema::Union(vec![ruled(Schema::Str, 1), after].into());
            let before = calls(&module);
            for mode in [WalkMode::Fast, WalkMode::Explain] {
                assert_eq!(walked(&signaled, &one, mode, 0), (false, true), "{mode:?}");
            }
            assert_eq!(calls(&module), before, "a rule asked past a signal");
        }
    });
}

/// The rule over the record a value's tag names is what the union reports of it, named by its
/// own refusal and asked for once, whether a table of tags names the record or the scan does.
#[test]
fn a_rule_over_the_record_a_tag_names_is_reported_and_asked_once() {
    Python::attach(|py| {
        let module = helpers(
            py,
            "calls = 0\n\
             def refuse(x):\n\
             \x20   global calls\n\
             \x20   calls += 1\n\
             \x20   return False\n",
            "ruled_records",
        );
        let mut pool: Vec<Py<PyAny>> = vec![module.getattr("refuse").expect("refuse").unbind()];
        let tag = |name: &str| PyString::new(py, name).into_any().unbind();
        pool.extend(["a", "b", "c"].map(tag));
        let record = |at: usize| {
            let kind = field("kind", Schema::Literal(ConstIx::new(at)), true);
            refined_by(
                Schema::record(vec![kind, field("x", Schema::Int, true)], Openness::Closed),
                vec![Constraint::Predicate(PredIx::new(0))],
            )
        };
        for width in [2, 3] {
            let schema = Schema::Union((1..=width).map(record).collect::<Vec<_>>().into());
            for (value, asked, code, depth) in [
                (c"{'kind': 'a', 'x': 1}", 1, "predicate_failed", 0),
                (c"{'kind': 'b', 'x': 1}", 1, "predicate_failed", 0),
                (c"{'kind': 'b', 'x': 's'}", 0, "int_type", 1),
            ] {
                let value = py.eval(value, None, None).expect("the value");
                for mode in [WalkMode::Explain, WalkMode::ExplainFailFast] {
                    let before = calls(&module);
                    let (admitted, report) = explain_in(py, &schema, &value, &pool, &[], mode);
                    let told: Vec<_> = report.iter().map(|v| (v.code, v.path.len())).collect();
                    assert!(!admitted, "{schema:?}");
                    assert_eq!(told, vec![(code, depth)], "{value} of {width}");
                    assert_eq!(calls(&module) - before, asked, "{value} of {width}");
                }
            }
        }
    });
}

/// Whether a union tells of a branch is read of sixty-four parts of it at most, and of no
/// part a value holds: an element, a field, an attribute or what a definition names.
#[test]
fn a_branch_told_by_its_union_is_read_to_a_bound() {
    let told = |schema: &Schema| fails_where_it_stands(schema, &mut { CLOSEST_BRANCH_PROBE_LIMIT });
    let of = |parts: usize| {
        let at = |place| Schema::Literal(ConstIx::new(place));
        Schema::Union((0..parts).map(at).collect::<Vec<_>>().into())
    };
    // The union is a part, and each of its members.
    assert!(told(&of(CLOSEST_BRANCH_PROBE_LIMIT - 1)));
    assert!(!told(&of(CLOSEST_BRANCH_PROBE_LIMIT)));
    let list = Schema::list(SeqShape::homogeneous(Schema::Int));
    let within = |schema: &Schema| Schema::Intersection(vec![Schema::Int, schema.clone()].into());
    for part in [list, Schema::Ref(DefIx::new(0))] {
        assert!(!told(&part) && !told(&within(&part)), "{part:?}");
        assert!(!told(&refined_by(
            part.clone(),
            vec![Constraint::MinLen(1)]
        )));
        assert!(told(&Schema::Complement(Arc::new(part))));
    }
    assert!(told(&within(&Schema::Instance(ClassIx::new(0)))));
}

/// A value a union admits builds no report whatever its earlier branches are:
/// a list, a set, a tuple of another element, a meet and a complement before
/// the matching branch, each refusing the value only below its kind, which an
/// explaining walk would summarize.
#[test]
fn a_union_decides_every_branch_before_it_explains_one() {
    Python::attach(|py| {
        let module = helpers(
            py,
            "class Seen:\n\
             \x20   reprs = 0\n\
             \x20   def __repr__(self):\n\
             \x20       Seen.reprs += 1\n\
             \x20       return 'Seen()'\n",
            "decides_first",
        );
        let seen = module.getattr("Seen").expect("the class");
        let pool: Vec<Py<PyAny>> = vec![
            seen.clone().unbind(),
            PyInt::new(py, 0i64).into_any().unbind(),
        ];
        let instance = Schema::Instance(ClassIx::new(0));
        let of = |element: Schema| Schema::list(SeqShape::homogeneous(element));
        let cases = [
            (of(Schema::Int), of(instance.clone()), "[Seen()]"),
            (
                Schema::set(Schema::Int),
                Schema::set(instance.clone()),
                "{Seen()}",
            ),
            (
                Schema::tuple(SeqShape::homogeneous(Schema::Int)),
                Schema::tuple(SeqShape::homogeneous(instance.clone())),
                "(Seen(),)",
            ),
            (
                Schema::Intersection(
                    vec![
                        of(Schema::Int),
                        Schema::Complement(Arc::new(of(Schema::Literal(ConstIx::new(1))))),
                    ]
                    .into(),
                ),
                of(instance.clone()),
                "[Seen()]",
            ),
            (
                Schema::Complement(Arc::new(instance.clone())),
                instance,
                "Seen()",
            ),
        ];
        let globals = PyDict::new(py);
        globals.set_item("Seen", &seen).expect("Seen");
        for (earlier, matching, value) in cases {
            let union = Schema::Union(vec![earlier, matching].into());
            let code = std::ffi::CString::new(value).expect("no interior nul");
            let value = py.eval(&code, Some(&globals), None).expect("the value");
            for mode in [WalkMode::Explain, WalkMode::ExplainFailFast] {
                let (admitted, violations) = explain_in(py, &union, &value, &pool, &[], mode);
                assert!(
                    admitted && violations.is_empty(),
                    "{union:?} admits {value}"
                );
            }
        }
        assert_eq!(
            count_of(&module, "Seen", "reprs"),
            0,
            "no branch summarized a value the union admits"
        );
    });
}

/// The smallest recursive body is walked to the unfolding bound: a reference,
/// the union beside its base case and the list around the back edge open three
/// levels an unfolding, and the walk holds three for every unfolding the trail
/// allows, so every value the trail admits is walked and the first past it is
/// refused.
#[test]
fn the_smallest_recursive_body_is_walked_to_the_unfolding_bound() {
    Python::attach(|py| {
        let defs = vec![Schema::Union(
            vec![
                Schema::Int,
                Schema::list(SeqShape::homogeneous(Schema::Ref(DefIx::new(0)))),
            ]
            .into(),
        )];
        let schema = Schema::Ref(DefIx::new(0));
        let nested = |unfoldings: usize| {
            eval(
                py,
                &format!(
                    "__import__('functools').reduce(lambda x, _: [x], range({unfoldings}), 0)"
                ),
            )
        };
        // The outermost list is an unfolding of its own, so the deepest member
        // nests one fewer than the trail's height.
        assert!(decide(
            py,
            &schema,
            &nested(MAX_RECURSION_DEPTH - 1),
            &[],
            &defs
        ));
        assert!(!decide(
            py,
            &schema,
            &nested(MAX_RECURSION_DEPTH),
            &[],
            &defs
        ));
        let (_, report) = explain(py, &schema, &nested(MAX_RECURSION_DEPTH), &[], &defs);
        assert_eq!(report.first().map(|v| v.code), Some("recursion_limit"));
    });
}

/// A union of records reports what it reports alone wherever it sits: as a
/// list's element, a set's member, a meet's attribute, an attribute, and a
/// refinement's base.
///
/// Which record branch a refused union explains is the one whose deciding pass
/// got furthest (`chosen_record`), and how far a pass gets depends on how the
/// record is read: a closed record by its keys, in the declared order, and one
/// the index holds no plan for by its entries, in the dict's order
/// (`docs/guides/error-model.md`). So the index owes a plan to every record it can
/// reach, and the value here tells the two readings apart: by its keys the
/// `str` branch admits `a` and is explained, by its entries the `int` branch
/// admits `b` and is. The union alone is the premise, read by its keys.
#[test]
fn a_union_of_records_reports_alike_wherever_it_sits() {
    Python::attach(|py| {
        let module = helpers(
            py,
            "class Hashed(dict):\n\
             \x20   __hash__ = object.__hash__\n\
             class Box:\n\
             \x20   def __init__(self, x):\n\
             \x20       self.x = x\n",
            "reports_alike",
        );
        let pool: Vec<Py<PyAny>> = vec![module.getattr("Box").expect("Box").unbind()];
        let record = |kind: Schema| {
            Schema::record(
                vec![field("a", kind.clone(), true), field("b", kind, true)],
                Openness::Closed,
            )
        };
        let union = Schema::union([record(Schema::Int), record(Schema::Str)]);
        let (admitted, alone) = explain(
            py,
            &union,
            &evaluated(&module, "dict(b=1, a='s')"),
            &pool,
            &[],
        );
        assert!(!admitted);
        let alone = codes_at(&alone);
        assert_eq!(alone, [("string_type", "b".to_owned())], "read by its keys");
        let attributes = Schema::attr_record(vec![attribute("x", union.clone())]);
        let carriers = [
            (
                "a list's element",
                Schema::list(SeqShape::homogeneous(union.clone())),
                "[dict(b=1, a='s')]",
                "[0].",
            ),
            (
                "a set's member",
                Schema::set(union.clone()),
                "{Hashed(b=1, a='s')}",
                "",
            ),
            (
                "a meet's attribute",
                Schema::Intersection(
                    vec![Schema::Instance(ClassIx::new(0)), attributes.clone()].into(),
                ),
                "Box(dict(b=1, a='s'))",
                "x.",
            ),
            ("an attribute", attributes, "Box(dict(b=1, a='s'))", "x."),
            (
                "a refinement's base",
                Schema::refine(union, vec![Constraint::MinLen(1)]),
                "dict(b=1, a='s')",
                "",
            ),
        ];
        for (carrier, schema, source, prefix) in carriers {
            let (admitted, report) = explain(py, &schema, &evaluated(&module, source), &pool, &[]);
            assert!(!admitted, "{carrier}");
            let wanted: Vec<_> = alone
                .iter()
                .map(|(code, at)| (*code, format!("{prefix}{at}")))
                .collect();
            assert_eq!(codes_at(&report), wanted, "{carrier}");
        }
    });
}

/// A record whose catch-all clause reads its values is read by its keys, then
/// its undeclared keys by the clause: the explaining pass resumes at the field
/// the first pass refused, or past the fields where an undeclared key refused,
/// so a predicate on a field before it runs once, and a field is read once in a
/// record its clause admits whatever keys it holds (`docs/guides/refinements.md`).
#[test]
fn a_record_whose_clause_reads_values_reads_each_field_once() {
    Python::attach(|py| {
        let record = Schema::keyed_map(
            vec![
                field("a", checked_by(0), true),
                field("b", Schema::Int, true),
            ],
            vec![MapClause {
                key: Schema::Str,
                value: Schema::Str,
            }],
        );
        let cases = [
            (
                "{'a': 1, 'b': 'x'}",
                false,
                vec![("int_type", "b".to_owned())],
            ),
            (
                "{'a': 1, 'b': 2, 'c': 3}",
                false,
                vec![("string_type", "c".to_owned())],
            ),
            // The clause refuses the fields' values: a declared key is no
            // question of the clause.
            ("{'a': 1, 'b': 2, 'c': 'x'}", true, vec![]),
        ];
        for (source, member, codes) in cases {
            let module = counting(py, "reads_each_field_once");
            let pool: Vec<Py<PyAny>> = vec![module.getattr("count").expect("count").unbind()];
            let (admitted, report) = explain(py, &record, &eval(py, source), &pool, &[]);
            assert_eq!(admitted, member, "{source}");
            assert_eq!(codes_at(&report), codes, "{source}");
            assert_eq!(calls(&module), 1, "{source}: the field's predicate");
        }
    });
}

/// The trees of scalars the reading is held to, each a definitions table whose
/// one definition reads as one, over the operands of [`TREE_VALUES`]: the JSON
/// values; `int | list[t]`; a mapping with no list, its floats in `[0, 1]`;
/// `bool` beside every float, with no `int` and no mapping; floats in `(0, 1)`
/// beside a list and a mapping; the JSON values whose numbers are a meet,
/// `(int | float) & ~bool`, as the universes page spells them; and an `int`
/// from 1 beside a list and a mapping.
fn trees() -> Vec<Schema> {
    let itself = || Schema::Ref(DefIx::new(0));
    let list = || Schema::list(SeqShape::homogeneous(itself()));
    let map = || Schema::KeyedMap {
        fields: Vec::new().into(),
        defaults: vec![MapClause {
            key: Schema::Str,
            value: itself(),
        }]
        .into(),
    };
    let bounded = |constraints: Vec<Constraint>| Schema::Refine {
        base: Arc::new(Schema::Float),
        constraints: constraints.into(),
    };
    let at = OperandIx::new;
    vec![
        Schema::Union(
            vec![
                Schema::NoneType,
                Schema::Bool,
                Schema::Int,
                Schema::Str,
                list(),
                map(),
                bounded(vec![Constraint::Ge(at(0))]),
            ]
            .into(),
        ),
        Schema::Union(vec![Schema::Int, list()].into()),
        Schema::Union(
            vec![
                Schema::Str,
                Schema::Bytes,
                map(),
                bounded(vec![Constraint::Ge(at(1)), Constraint::Le(at(2))]),
            ]
            .into(),
        ),
        Schema::Union(vec![Schema::NoneType, Schema::Bool, Schema::Float, list()].into()),
        Schema::Union(
            vec![
                list(),
                map(),
                bounded(vec![Constraint::Gt(at(1)), Constraint::Lt(at(2))]),
            ]
            .into(),
        ),
        Schema::Union(
            vec![
                Schema::NoneType,
                Schema::Bool,
                Schema::Intersection(
                    vec![
                        Schema::Union(vec![Schema::Int, Schema::Float].into()),
                        Schema::Complement(Arc::new(Schema::Bool)),
                    ]
                    .into(),
                ),
                Schema::Str,
                list(),
                map(),
            ]
            .into(),
        ),
        Schema::Union(
            vec![
                list(),
                map(),
                Schema::Refine {
                    base: Arc::new(Schema::Int),
                    constraints: vec![Constraint::Ge(at(2))].into(),
                },
            ]
            .into(),
        ),
    ]
}

/// The values the reading of a tree of scalars is held to the walk over: one of
/// every exact builtin type the reading settles, at the root and in each
/// container; a subclass of each, which the walk reads; values outside every
/// tree; containers inside themselves; and chains around the walk's bounds.
const TREE_VALUES: &std::ffi::CStr = c"import math\n\
OPERANDS = [-math.inf, 0.0, 1]\n\
class F(float):\n\
\x20   def __ge__(self, other):\n\
\x20       return True\n\
\x20   __gt__ = __le__ = __lt__ = __ge__\n\
class Halt(float):\n\
\x20   def __ge__(self, other):\n\
\x20       raise KeyboardInterrupt\n\
class L(list): pass\n\
class D(dict): pass\n\
class S(str): pass\n\
class I(int): pass\n\
class B(bytes): pass\n\
def nest(n, leaf, wrap):\n\
\x20   for _ in range(n):\n\
\x20       leaf = wrap(leaf)\n\
\x20   return leaf\n\
cycle = [1]\n\
cycle.append(cycle)\n\
loop = {}\n\
loop['k'] = loop\n\
LEAVES = [None, True, False, 0, 7, 2 ** 80, -0.0, 0.5, 1.5, math.inf, -math.inf, math.nan,\n\
\x20         '', 'x', '\\ud800', b'y', (), set(), object(), F(0.5), Halt(0.5), I(1), S('s'),\n\
\x20         B(b'b'), L([1]), D(k=1), [], {}]\n\
VALUES = [*LEAVES, *([leaf] for leaf in LEAVES), *({'k': leaf} for leaf in LEAVES),\n\
\x20         [1, [0.5, [None, ['x']]]], {'a': [1, {'b': None}], 'c': 0.25}, [1, (2,)],\n\
\x20         {1: 2}, {S('k'): 1}, {b'k': 1}, [[], {}, [{}]], cycle, loop, [cycle],\n\
\x20         {'k': loop}, [1, 'x', [cycle]]]\n\
DEEP = [nest(n, leaf, wrap) for n in (124, 125, 126, 127, 128) for leaf in (1, 0.5, 'x', [], {})\n\
\x20       for wrap in (lambda v: [v], lambda v: {'k': v})]\n\
class Grow(float):\n\
\x20   def __ge__(self, other):\n\
\x20       self.into[len(self.into)] = 0 if isinstance(self.into, dict) else self.into.append(0)\n\
\x20       return True\n\
def moving(wrap):\n\
\x20   grow = Grow(0.5)\n\
\x20   grow.into = wrap(grow)\n\
\x20   return [1, grow.into]\n\
MOVING = [lambda: moving(lambda v: [v, 1]), lambda: moving(lambda v: {'a': v, 'b': 1})]\n\
CANARY = [nest(8, object(), wrap) for wrap in (lambda v: [v], lambda v: {'k': v})]\n";

/// What a walk of `schema` at `value` answers and leaves, begun at a depth and
/// a trail height: the verdict, the stop, the moves, the fatal signal, where
/// the levels and the trail stand after it, the definitions it entered, and
/// the code and path of each violation it reported.
type Walked = (
    bool,
    Option<Code>,
    u32,
    bool,
    usize,
    usize,
    usize,
    Vec<(&'static str, Vec<PathSegment>)>,
);

/// [`Walked`] for one fast walk, over `index`.
fn walked_from(
    index: &ValidatorIndex,
    tree: (&Schema, &[Schema], &[Py<PyAny>]),
    value: &Bound<'_, PyAny>,
    start: (usize, usize),
) -> Walked {
    walked_in(index, tree, value, start, WalkMode::Fast)
}

/// [`Walked`] for one walk in `mode`, over `index`.
fn walked_in(
    index: &ValidatorIndex,
    (schema, defs, pool): (&Schema, &[Schema], &[Py<PyAny>]),
    value: &Bound<'_, PyAny>,
    (depth, height): (usize, usize),
    mode: WalkMode,
) -> Walked {
    let state = WalkState::new();
    state.depth.set(depth);
    for below in 0..height {
        let _ = state
            .guard
            .borrow_mut()
            .enter((usize::MAX - below, usize::MAX));
    }
    let ctx = Ctx {
        pool,
        defs,
        index,
        state: &state,
        mode,
    };
    let mut out = Vec::new();
    let admitted = member(
        schema,
        &Value::Py(value),
        &mut Frame::new(&mut Vec::new(), &mut out, ctx),
    );
    let height = state.guard.borrow().height();
    (
        admitted,
        state.signals.stopped.get(),
        state.moves(),
        state.take_fatal().is_some(),
        state.depth.get(),
        height,
        state.memo.count(),
        out.into_iter().map(|v| (v.code, v.path)).collect(),
    )
}

/// The index of `schema` over `defs` with its tree plans, and without them.
fn read_and_walked(
    py: Python<'_>,
    schema: &Schema,
    defs: &[Schema],
    pool: &[Py<PyAny>],
) -> (ValidatorIndex, ValidatorIndex) {
    let read = build_index(py, schema, defs, pool);
    let mut walked = build_index(py, schema, defs, pool);
    walked.forget_readings();
    (read, walked)
}

/// A tree of scalars read by the value's types answers as the general walk
/// does: the verdict, the stop, the moves and the fatal signal, for every
/// value, from every start the walk's two bounds allow near either bound.
#[test]
fn a_tree_of_scalars_is_read_as_the_walk_reads_it() {
    Python::attach(|py| {
        let module = PyModule::from_code(py, TREE_VALUES, c"tree_values.py", c"tree_values")
            .expect("the corpus compiles");
        let listed = |name: &str| -> Vec<Bound<'_, PyAny>> {
            module
                .getattr(name)
                .expect("the corpus")
                .try_iter()
                .expect("a list")
                .map(|item| item.expect("an element"))
                .collect()
        };
        let pool: Vec<Py<PyAny>> = listed("OPERANDS").into_iter().map(Bound::unbind).collect();
        let root = Schema::Ref(DefIx::new(0));
        let mut starts = vec![(0, 0)];
        starts.extend((0..9).map(|below| (MAX_WALK_DEPTH - below, 0)));
        starts.extend((0..4).map(|below| (0, MAX_RECURSION_DEPTH - below)));
        for body in trees() {
            let defs = [body];
            let tree = (&root, &defs[..], &pool[..]);
            let (read, walked) = read_and_walked(py, &root, &defs, &pool);
            assert!(read.tree(DefIx::new(0)).is_some(), "{:?}", defs[0]);
            // An explaining walk asks a union's branches on the fast path, so a
            // value refused eight levels down enters its definitions at most
            // the square of its nine levels times. Branches asked in the
            // explaining mode would walk each level twice, doubling at every
            // level: this fails in a few hundred entries where the values below,
            // cycles and the deep ones, would not finish.
            for value in &listed("CANARY") {
                let entered = walked_in(&walked, tree, value, (0, 0), WalkMode::Explain).6;
                assert!(entered <= 9 * 9, "{:?}: {entered} entered", defs[0]);
            }
            // The definitions entered are the reading's own: one, where the
            // walk enters one at every value, and an explaining walk decides a
            // union's branches on the fast path. Every other part is the walk's,
            // and a walk that explains or settles reports what it reports.
            let agree_in = |value: &Bound<'_, PyAny>, start: (usize, usize), modes: &[WalkMode]| {
                for &mode in modes {
                    let (mut by_type, mut by_walk) = (
                        walked_in(&read, tree, value, start, mode),
                        walked_in(&walked, tree, value, start, mode),
                    );
                    (by_type.6, by_walk.6) = (0, 0);
                    assert_eq!(
                        by_type, by_walk,
                        "{:?} at {value:?} from {start:?} in {mode:?}",
                        defs[0]
                    );
                }
            };
            let every = [WalkMode::Fast, WalkMode::Explain, WalkMode::Settle];
            for value in &listed("VALUES") {
                for &start in &starts {
                    agree_in(value, start, &every);
                }
            }
            // The deep values in the two modes that reach the reading: one that
            // explains reads it only in a union's trials, on the fast path the
            // first mode walks from the root, and reports a refused mapping at
            // every level above it, a cost the square of the depth.
            for value in &listed("DEEP") {
                agree_in(value, (0, 0), &[WalkMode::Fast, WalkMode::Settle]);
            }
            for make in listed("MOVING") {
                agree_in(&make.call0().expect("a value that moves"), (0, 0), &every);
            }
            // The reading is what reads a container it settles.
            if read
                .tree(DefIx::new(0))
                .is_some_and(|plan| plan.reads(Exact::List))
            {
                let two = PyList::new(py, [PyList::empty(py), PyList::empty(py)])
                    .expect("a list")
                    .into_any();
                assert_eq!(
                    (
                        walked_from(&read, tree, &two, (0, 0)).6,
                        walked_from(&walked, tree, &two, (0, 0)).6
                    ),
                    (1, 3),
                    "{:?}",
                    defs[0]
                );
            }
            // And a mapping it settles, which it enters once whether its
            // entries are read here or the mapping is refused by its type.
            let two = evaluate(py, "{'a': {}, 'b': {}}");
            assert_eq!(walked_from(&read, tree, &two, (0, 0)).6, 1, "{:?}", defs[0]);
        }
    });
}

/// A definition is no tree of scalars where a member is any other node, a
/// container holds another definition, a mapping is keyed by another set, a
/// leaf admits a container, or no member is a container.
#[test]
fn a_tree_of_scalars_is_only_a_union_of_its_members() {
    Python::attach(|py| {
        let pool = vec![
            evaluate(py, "0.5").unbind(),
            evaluate(py, "10 ** 30").unbind(),
        ];
        let itself = || Schema::Ref(DefIx::new(0));
        let other = || Schema::Ref(DefIx::new(1));
        let map = |key: Schema, value: Schema| Schema::KeyedMap {
            fields: Vec::new().into(),
            defaults: vec![MapClause { key, value }].into(),
        };
        let refined = |base: Schema, constraint: Constraint| Schema::Refine {
            base: Arc::new(base),
            constraints: vec![constraint].into(),
        };
        let at = OperandIx::new;
        let list = Schema::list(SeqShape::homogeneous(itself()));
        let led = Schema::list(SeqShape {
            prefix: vec![Schema::Int].into(),
            tail: Some(Arc::new(itself())),
        });
        let fielded = Schema::KeyedMap {
            fields: vec![field("a", Schema::Int, true)].into(),
            defaults: vec![MapClause {
                key: Schema::Str,
                value: itself(),
            }]
            .into(),
        };
        let none: [Schema; 13] = [
            list.clone(),
            Schema::Union(vec![Schema::Int, Schema::Str].into()),
            Schema::Union(vec![Schema::Int, Schema::list(SeqShape::homogeneous(other()))].into()),
            Schema::Union(vec![Schema::Int, Schema::tuple(SeqShape::homogeneous(itself()))].into()),
            Schema::Union(vec![Schema::Int, map(Schema::Int, itself())].into()),
            Schema::Union(vec![Schema::Int, map(Schema::Str, other())].into()),
            Schema::Union(vec![list.clone(), refined(Schema::Int, Constraint::Ge(at(0)))].into()),
            Schema::Union(vec![list.clone(), refined(Schema::Float, Constraint::Ge(at(1)))].into()),
            Schema::Union(vec![list.clone(), refined(Schema::Str, Constraint::MinLen(1))].into()),
            Schema::Union(vec![Schema::Int, led].into()),
            Schema::Union(vec![Schema::Int, fielded].into()),
            // A leaf admitting a list or a dict decides the container without
            // reading it, which the tree's reading would read.
            Schema::Union(vec![list.clone(), Schema::Complement(Arc::new(Schema::Bool))].into()),
            Schema::Union(vec![map(Schema::Str, itself()), Schema::ANY].into()),
        ];
        for body in none {
            let defs = [body, Schema::Int];
            let index = build_index(py, &itself(), &defs, &pool);
            assert!(index.tree(DefIx::new(0)).is_none(), "{:?}", defs[0]);
            assert!(!index.has_readings(), "{:?}", defs[0]);
        }
        let defs = [
            Schema::Union(
                vec![
                    list,
                    refined(Schema::Float, Constraint::Ge(at(0))),
                    refined(Schema::Float, Constraint::MultipleOf(at(0))),
                ]
                .into(),
            ),
            Schema::Int,
        ];
        let index = build_index(py, &itself(), &defs, &pool);
        assert!(index.has_readings());
        assert!(index.tree(DefIx::new(0)).is_some());
        assert!(index.tree(DefIx::new(1)).is_none());
    });
}

/// A tree of scalars is read as far down a chain as the walk's levels and its
/// trail let the deepest type test stand, and no further: the reading enters
/// the definition once where it settles the whole chain, and every value it
/// hands to the walk enters it again. A chain of `n` lists from a start at a
/// depth and a trail height holds its leaf's reference one level below the
/// start and [`TO_AN_ELEMENT`] more a list, the leaves' levels above its
/// deepest type test, and its innermost list `n - 1` pairs above the start's
/// on the trail, below the element's own. The JSON values' leaves stand three
/// levels below a reference, the union, a float refinement and its base, and
/// `int | list[t]`'s two.
#[test]
fn a_tree_of_scalars_is_read_as_far_as_the_bounds_let_it() {
    Python::attach(|py| {
        let root = Schema::Ref(DefIx::new(0));
        let pool = vec![evaluate(py, "float('-inf')").unbind()];
        let list = Schema::list(SeqShape::homogeneous(root.clone()));
        let below = Schema::Refine {
            base: Arc::new(Schema::Float),
            constraints: vec![Constraint::Ge(OperandIx::new(0))].into(),
        };
        for (body, levels) in [
            (Schema::Union(vec![Schema::Int, list.clone()].into()), 2),
            (Schema::Union(vec![Schema::Int, list, below].into()), 3),
        ] {
            let defs = [body];
            let (read, _) = read_and_walked(py, &root, &defs, &pool);
            let tree = (&root, &defs[..], &pool[..]);
            for (depth, height) in [(0, 0), (2, 0), (300, 0), (302, 0), (0, 90), (40, 60)] {
                let mut chain = 1_i64.into_pyobject(py).expect("an int").into_any();
                for nesting in 1..130_usize {
                    chain = PyList::new(py, [chain]).expect("a list").into_any();
                    let leaf = depth + 1 + TO_AN_ELEMENT * nesting;
                    let settled =
                        leaf + levels <= MAX_WALK_DEPTH && height + nesting < MAX_RECURSION_DEPTH;
                    assert_eq!(
                        walked_from(&read, tree, &chain, (depth, height)).6 == 1,
                        settled,
                        "{:?}: a chain of {nesting} from {:?}",
                        defs[0],
                        (depth, height)
                    );
                }
            }
        }
    });
}

/// A list of a tree's definition, `list[J]`, read by each element's type
/// answers as the general loop does: the verdict, the stop, the moves, the
/// fatal signal and the report, for a list of each value and of all of them,
/// from every start the two bounds allow near either bound, in every mode.
#[test]
fn a_list_of_a_tree_is_read_as_the_walk_reads_it() {
    Python::attach(|py| {
        let module = PyModule::from_code(py, TREE_VALUES, c"tree_lists.py", c"tree_lists")
            .expect("the corpus compiles");
        let listed = |name: &str| -> Vec<Bound<'_, PyAny>> {
            module
                .getattr(name)
                .expect("the corpus")
                .try_iter()
                .expect("a list")
                .map(|item| item.expect("an element"))
                .collect()
        };
        let pool: Vec<Py<PyAny>> = listed("OPERANDS").into_iter().map(Bound::unbind).collect();
        let values = listed("VALUES");
        let mut lists: Vec<Bound<'_, PyAny>> = values
            .iter()
            .map(|value| PyList::new(py, [value]).expect("a list").into_any())
            .collect();
        lists.push(PyList::new(py, &values).expect("a list").into_any());
        let root = Schema::list(SeqShape::homogeneous(Schema::Ref(DefIx::new(0))));
        let mut starts = vec![(0, 0)];
        starts.extend((0..9).map(|below| (MAX_WALK_DEPTH - below, 0)));
        starts.extend((0..4).map(|below| (0, MAX_RECURSION_DEPTH - below)));
        for body in trees() {
            let defs = [body];
            let tree = (&root, &defs[..], &pool[..]);
            let (read, walked) = read_and_walked(py, &root, &defs, &pool);
            let agree = |value: &Bound<'_, PyAny>, start: (usize, usize)| {
                for mode in [WalkMode::Fast, WalkMode::Explain, WalkMode::Settle] {
                    let (mut by_type, mut by_walk) = (
                        walked_in(&read, tree, value, start, mode),
                        walked_in(&walked, tree, value, start, mode),
                    );
                    (by_type.6, by_walk.6) = (0, 0);
                    assert_eq!(
                        by_type, by_walk,
                        "{:?} at {value:?} from {start:?} in {mode:?}",
                        defs[0]
                    );
                }
            };
            for value in &lists {
                for &start in &starts {
                    agree(value, start);
                }
            }
            for make in listed("MOVING") {
                agree(&make.call0().expect("a list that moves"), (0, 0));
            }
        }
    });
}

/// The reader of a list of a tree's definition reads in the fast walk with
/// no prefix and no memo armed, where each element's reference would have its
/// level and its pair below the bounds, and declines elsewhere; it enters the
/// definition once for each element it reads, as the element's reference does.
#[test]
fn a_list_of_a_tree_is_read_where_each_element_would_be() {
    use super::tree::tree_list_read;
    Python::attach(|py| {
        let element = Schema::Ref(DefIx::new(0));
        let root = Schema::list(SeqShape::homogeneous(element.clone()));
        let defs = [trees().remove(0)];
        let index = build_index(py, &root, &defs, &[evaluate(py, "0").unbind()]);
        let pool = vec![evaluate(py, "0").unbind()];
        let levels = index.tree(DefIx::new(0)).expect("a tree").leaf.levels;
        let nested = evaluate(py, "[1, [2], 'x']");
        let flat = evaluate(py, "[1, 2, 'x']");
        let read_at = |value: &Bound<'_, PyAny>,
                       (depth, height): (usize, usize),
                       mode: WalkMode,
                       prefix: &[Schema]| {
            let list = value.cast::<PyList>().expect("a list");
            let state = WalkState::new();
            state.depth.set(depth);
            for below in 0..height {
                let _ = state
                    .guard
                    .borrow_mut()
                    .enter((usize::MAX - below, usize::MAX));
            }
            let ctx = Ctx {
                pool: &pool,
                defs: &defs,
                index: &index,
                state: &state,
                mode,
            };
            let (mut path, mut out) = (Vec::new(), Vec::new());
            let mut frame = Frame::new(&mut path, &mut out, ctx);
            let read = tree_list_read(
                DefIx::new(0),
                &element,
                prefix,
                list,
                &Value::Py(value),
                &mut frame,
            );
            (read, state.memo.count(), state.depth.get())
        };
        // Three elements, three entries: the walk enters the nested list's
        // definition again for its item, where the reading reads the list whole.
        assert_eq!(
            read_at(&nested, (0, 0), WalkMode::Fast, &[]),
            (Some(true), 3, 0)
        );
        assert_eq!(read_at(&flat, (0, 0), WalkMode::Explain, &[]).0, None);
        assert_eq!(read_at(&flat, (0, 0), WalkMode::Settle, &[]).0, None);
        assert_eq!(
            read_at(&flat, (0, 0), WalkMode::Fast, &[Schema::Int]).0,
            None
        );
        let edge = MAX_WALK_DEPTH - 1 - levels;
        assert_eq!(read_at(&flat, (edge, 0), WalkMode::Fast, &[]).0, Some(true));
        assert_eq!(read_at(&flat, (edge + 1, 0), WalkMode::Fast, &[]).0, None);
        // And the walk takes it: one entry an element of the list, where the
        // general loop enters the nested list's definition again for its item.
        let mut walked = build_index(py, &root, &defs, &pool);
        walked.forget_readings();
        let walk = (&root, &defs[..], &pool[..]);
        assert_eq!(
            (
                walked_from(&index, walk, &nested, (0, 0)).6,
                walked_from(&walked, walk, &nested, (0, 0)).6
            ),
            (3, 4)
        );
        let full = MAX_RECURSION_DEPTH;
        assert_eq!(
            read_at(&flat, (0, full - 1), WalkMode::Fast, &[]).0,
            Some(true)
        );
        assert_eq!(read_at(&flat, (0, full), WalkMode::Fast, &[]).0, None);
        // In a walk kept for the memo the scalars are read and the nested list
        // is walked, entering its definition and reading its item: four. Its
        // elements' references stand where the plain reading's would.
        let kept_at = |value: &Bound<'_, PyAny>, depth: usize| {
            let state = WalkState::new();
            state.depth.set(depth);
            let ctx = Ctx {
                pool: &pool,
                defs: &defs,
                index: &index,
                state: &state,
                mode: WalkMode::Fast,
            };
            let (mut path, mut out) = (Vec::new(), Vec::new());
            let mut frame = Frame::new(&mut path, &mut out, ctx);
            let list = value.cast::<PyList>().expect("a list");
            let read = state.memo.armed(|| {
                tree_list_read(
                    DefIx::new(0),
                    &element,
                    &[],
                    list,
                    &Value::Py(value),
                    &mut frame,
                )
            });
            (read, state.memo.count())
        };
        assert_eq!(kept_at(&nested, 0), (Some(true), 4));
        assert_eq!(kept_at(&flat, edge).0, Some(true));
        assert_eq!(kept_at(&flat, edge + 1).0, None);
    });
}

/// A mapping of `str` keys to a tree's definition, `dict[str, J]`, read by
/// each value's type answers as the general scan does: the verdict, the stop,
/// the moves, the fatal signal and the report, for a mapping of each value, a
/// mapping of all of them, every value of the corpus itself, keys of other
/// types among them, and a mapping that moves, from every start the two bounds
/// allow near either bound, in every mode.
#[test]
fn a_mapping_of_a_tree_is_read_as_the_walk_reads_it() {
    Python::attach(|py| {
        let module = PyModule::from_code(py, TREE_VALUES, c"tree_maps.py", c"tree_maps")
            .expect("the corpus compiles");
        let listed = |name: &str| -> Vec<Bound<'_, PyAny>> {
            module
                .getattr(name)
                .expect("the corpus")
                .try_iter()
                .expect("a list")
                .map(|item| item.expect("an element"))
                .collect()
        };
        let pool: Vec<Py<PyAny>> = listed("OPERANDS").into_iter().map(Bound::unbind).collect();
        let values = listed("VALUES");
        let mut maps: Vec<Bound<'_, PyAny>> = values
            .iter()
            .map(|value| {
                let map = PyDict::new(py);
                map.set_item("k", value).expect("a key");
                map.into_any()
            })
            .collect();
        let every = PyDict::new(py);
        for (at, value) in values.iter().enumerate() {
            every.set_item(format!("k{at}"), value).expect("a key");
        }
        maps.push(every.into_any());
        maps.extend(values.iter().cloned());
        // The mapping each moving list holds, which its float grows as it is
        // compared.
        for make in listed("MOVING") {
            let moving = make.call0().expect("a list that moves");
            maps.push(moving.get_item(1).expect("its second item"));
        }
        let root = Schema::keyed_map(
            Vec::new(),
            vec![MapClause {
                key: Schema::Str,
                value: Schema::Ref(DefIx::new(0)),
            }],
        );
        let mut starts = vec![(0, 0)];
        starts.extend((0..9).map(|below| (MAX_WALK_DEPTH - below, 0)));
        starts.extend((0..4).map(|below| (0, MAX_RECURSION_DEPTH - below)));
        for body in trees() {
            let defs = [body];
            let tree = (&root, &defs[..], &pool[..]);
            let (read, walked) = read_and_walked(py, &root, &defs, &pool);
            for value in &maps {
                for &start in &starts {
                    for mode in [WalkMode::Fast, WalkMode::Explain, WalkMode::Settle] {
                        let (mut by_type, mut by_walk) = (
                            walked_in(&read, tree, value, start, mode),
                            walked_in(&walked, tree, value, start, mode),
                        );
                        (by_type.6, by_walk.6) = (0, 0);
                        assert_eq!(
                            by_type, by_walk,
                            "{:?} at {value:?} from {start:?} in {mode:?}",
                            defs[0]
                        );
                    }
                }
            }
        }
    });
}

/// The reader of a mapping of a tree's definition reads in the fast walk with
/// no memo armed, where each value's reference would have its level and its
/// pair below the bounds, and declines elsewhere; it enters the definition
/// once for each value it reads, and the walk takes it.
#[test]
fn a_mapping_of_a_tree_is_read_where_each_value_would_be() {
    use super::tree::tree_dict_read;
    Python::attach(|py| {
        let element = Schema::Ref(DefIx::new(0));
        let root = Schema::keyed_map(
            Vec::new(),
            vec![MapClause {
                key: Schema::Str,
                value: element.clone(),
            }],
        );
        let defs = [trees().remove(0)];
        let pool = vec![evaluate(py, "0").unbind()];
        let index = build_index(py, &root, &defs, &pool);
        let levels = index.tree(DefIx::new(0)).expect("a tree").leaf.levels;
        let nested = evaluate(py, "{'a': 1, 'b': [2], 'c': 'x'}");
        let flat = evaluate(py, "{'a': 1, 'b': 2, 'c': 'x'}");
        let read_at =
            |value: &Bound<'_, PyAny>, (depth, height): (usize, usize), mode: WalkMode| {
                let dict = value.cast::<PyDict>().expect("a dict");
                let state = WalkState::new();
                state.depth.set(depth);
                for below in 0..height {
                    let _ = state
                        .guard
                        .borrow_mut()
                        .enter((usize::MAX - below, usize::MAX));
                }
                let ctx = Ctx {
                    pool: &pool,
                    defs: &defs,
                    index: &index,
                    state: &state,
                    mode,
                };
                let (mut path, mut out) = (Vec::new(), Vec::new());
                let mut frame = Frame::new(&mut path, &mut out, ctx);
                let read = tree_dict_read::<false>(DefIx::new(0), &element, dict, &mut frame);
                (read, state.memo.count(), state.depth.get())
            };
        assert_eq!(read_at(&nested, (0, 0), WalkMode::Fast), (Some(true), 3, 0));
        assert_eq!(read_at(&flat, (0, 0), WalkMode::Explain).0, None);
        assert_eq!(read_at(&flat, (0, 0), WalkMode::Settle).0, None);
        let edge = MAX_WALK_DEPTH - 1 - levels;
        assert_eq!(read_at(&flat, (edge, 0), WalkMode::Fast).0, Some(true));
        assert_eq!(read_at(&flat, (edge + 1, 0), WalkMode::Fast).0, None);
        let full = MAX_RECURSION_DEPTH;
        assert_eq!(read_at(&flat, (0, full - 1), WalkMode::Fast).0, Some(true));
        assert_eq!(read_at(&flat, (0, full), WalkMode::Fast).0, None);
        let keyed = evaluate(py, "{1: 1}");
        assert_eq!(read_at(&keyed, (0, 0), WalkMode::Fast).0, Some(false));
        // In a walk kept for the memo the scalars are read and the nested
        // mapping is walked, entering its definition and reading its value.
        // Its values' references stand where the plain reading's would.
        let kept_at = |value: &Bound<'_, PyAny>, depth: usize| {
            let state = WalkState::new();
            state.depth.set(depth);
            let ctx = Ctx {
                pool: &pool,
                defs: &defs,
                index: &index,
                state: &state,
                mode: WalkMode::Fast,
            };
            let (mut path, mut out) = (Vec::new(), Vec::new());
            let mut frame = Frame::new(&mut path, &mut out, ctx);
            let dict = value.cast::<PyDict>().expect("a mapping");
            let read = state
                .memo
                .armed(|| tree_dict_read::<false>(DefIx::new(0), &element, dict, &mut frame));
            // The reading kept for the memo reads `str` keys alone, so an open
            // mapping is left to its loop there.
            let opened = state
                .memo
                .armed(|| tree_dict_read::<true>(DefIx::new(0), &element, dict, &mut frame));
            assert_eq!(opened, None);
            (read, state.memo.count())
        };
        assert_eq!(kept_at(&nested, 0), (Some(true), 4));
        assert_eq!(kept_at(&flat, edge).0, Some(true));
        assert_eq!(kept_at(&flat, edge + 1).0, None);
        let mut walked = build_index(py, &root, &defs, &pool);
        walked.forget_readings();
        let walk = (&root, &defs[..], &pool[..]);
        assert_eq!(
            (
                walked_from(&index, walk, &nested, (0, 0)).6,
                walked_from(&walked, walk, &nested, (0, 0)).6
            ),
            (3, 4)
        );
    });
}

/// A container's scan admits a value by its type alone where the tree's leaf
/// decides that type whatever the number, and keeps the type for the next
/// value; a `float` is answered by the leaf's interval, a container and a type
/// the leaf refuses are named for the reading, and a value of no exact builtin
/// type for the walk.
#[test]
fn a_scan_admits_a_value_by_its_type_where_the_leaf_decides_it() {
    use super::tree::{Named, Seen};
    Python::attach(|py| {
        let root = Schema::Ref(DefIx::new(0));
        let defs = [trees().remove(0)];
        let pool = vec![evaluate(py, "0").unbind()];
        let index = build_index(py, &root, &defs, &pool);
        let plan = index.tree(DefIx::new(0)).expect("a tree");
        let mut seen = Seen::default();
        for (source, want) in [
            ("1", Named::Kept),
            ("2", Named::Kept),
            ("'x'", Named::Kept),
            ("None", Named::Kept),
            ("1.5", Named::Answered(true)),
            ("-1.5", Named::Answered(false)),
            ("float('nan')", Named::Answered(false)),
            ("[1]", Named::Exact(Exact::List)),
            ("{}", Named::Exact(Exact::Dict)),
            ("b'y'", Named::Exact(Exact::Bytes)),
            ("object()", Named::Other),
            ("3", Named::Kept),
        ] {
            assert_eq!(seen.name(plan, &evaluate(py, source)), want, "{source}");
        }
    });
}

/// Where a memo is armed a container of the definition is walked, and a scalar
/// read with the reach its walk would note, since a kept walk reads how deep
/// the walks inside it reached. The second branch keeps the definition at a
/// container subclass, which the reading leaves to the walk, around a chain
/// whose lists or mappings the readers read in the kept walk; it meets the
/// subclass again deeper, where the walk stops once the chain is long enough,
/// and a kept walk that noted no reach, or too little, would answer there.
#[test]
fn an_armed_memo_reads_a_tree_of_scalars_as_the_walk_does() {
    Python::attach(|py| {
        let root = Schema::Ref(DefIx::new(0));
        let list = Schema::list(SeqShape::homogeneous(root.clone()));
        let map = Schema::mapping(MapClause {
            key: Schema::Str,
            value: root.clone(),
        });
        for (container, wrap_in) in [(list, "[INNER]"), (map, "{'k': INNER}")] {
            let defs = [Schema::Union(vec![Schema::Int, container].into())];
            let union = Schema::Union(
                vec![
                    Schema::list(SeqShape::homogeneous(root.clone())),
                    Schema::list(SeqShape::homogeneous(Schema::Union(
                        vec![root.clone(), Schema::Bytes].into(),
                    ))),
                ]
                .into(),
            );
            let (read, walked) = read_and_walked(py, &union, &defs, &[]);
            let walk = (&union, &defs[..], &[][..]);
            let wrapped = |inner: &str| wrap_in.replace("INNER", inner);
            for (length, wrap) in (40..=126)
                .step_by(2)
                .flat_map(|n| [1, 10, 40].map(move |m| (n, m)))
            {
                let value = PyModule::from_code(
                    py,
                    &std::ffi::CString::new(format!(
                        "class L(list): pass\n\
                         class D(dict): pass\n\
                         def wrap(inner):\n\
                         \x20   return {}\n\
                         chain = 1\n\
                         for _ in range({length}):\n\
                         \x20   chain = wrap(chain)\n\
                         held = {}\n\
                         deeper = held\n\
                         for _ in range({wrap}):\n\
                         \x20   deeper = wrap(deeper)\n\
                         VALUE = [b'x', held, deeper]\n",
                        wrapped("inner"),
                        if wrap_in.starts_with('[') {
                            "L([chain])"
                        } else {
                            "D(k=chain)"
                        },
                    ))
                    .expect("no nul"),
                    c"armed_chain.py",
                    c"armed_chain",
                )
                .and_then(|module| module.getattr("VALUE"))
                .expect("the chain builds");
                let (by_type, by_walk) = (
                    walked_from(&read, walk, &value, (0, 0)),
                    walked_from(&walked, walk, &value, (0, 0)),
                );
                assert_eq!(
                    (by_type.0, by_type.1),
                    (by_walk.0, by_walk.1),
                    "a chain of {length} in {wrap_in} met again {wrap} deeper"
                );
            }
        }
    });
}

/// In a walk a node armed, a reading leaves kept exactly what the walk keeps,
/// the reach of each scalar it read counted: for a list and a mapping tree,
/// over values whose containers hold scalars at several depths, the two walks
/// keep one answer for each pair, its deepest room included, and neither keeps
/// the tree's answer at a scalar.
#[test]
fn an_armed_memo_keeps_what_the_walk_keeps_where_the_readers_read() {
    Python::attach(|py| {
        let root = Schema::Ref(DefIx::new(0));
        let list = Schema::list(SeqShape::homogeneous(root.clone()));
        let map = Schema::mapping(MapClause {
            key: Schema::Str,
            value: root.clone(),
        });
        // The second branch's element: the tree beside `bytes`, or a
        // definition that is that union, whose kept walk reaches the tree at
        // a scalar through the reference's own arm.
        let beside = Schema::Union(vec![root.clone(), Schema::Bytes].into());
        let through = Schema::Ref(DefIx::new(1));
        let sources = [
            (&list, &beside, "[b'x', [1, [2, 3], [[4]]], [[[5, [6]]]]]"),
            (&list, &beside, "[b'x', [[[[[[[7]]]]]]], [8, 9]]"),
            (&list, &through, "[b'x', 1, [2, [3]], b'y', 4]"),
            (
                &map,
                &beside,
                "[b'x', {'a': 1, 'b': {'c': 2, 'd': {'e': 3}}}, {'f': {'g': {'h': 4}}}]",
            ),
            (
                &map,
                &beside,
                "[b'x', {'a': {'b': {'c': {'d': {'e': 5}}}}}, {'f': 6}]",
            ),
            (&map, &through, "[b'x', 1, {'a': 2, 'b': {'c': 3}}, 4]"),
        ];
        for (container, element, source) in sources {
            let defs = [
                Schema::Union(vec![Schema::Int, container.clone()].into()),
                beside.clone(),
            ];
            let union = Schema::Union(
                vec![
                    Schema::list(SeqShape::homogeneous(root.clone())),
                    Schema::list(SeqShape::homogeneous(element.clone())),
                ]
                .into(),
            );
            let (read, walked) = read_and_walked(py, &union, &defs, &[]);
            let value = evaluate(py, source);
            let kept = |index: &ValidatorIndex| {
                let state = WalkState::new();
                let ctx = Ctx {
                    pool: &[],
                    defs: &defs,
                    index,
                    state: &state,
                    mode: WalkMode::Fast,
                };
                let admitted = member(
                    &union,
                    &Value::Py(&value),
                    &mut Frame::new(&mut Vec::new(), &mut Vec::new(), ctx),
                );
                assert!(admitted, "{source}");
                assert!(state.memo.in_use(), "{source}: the memo was not armed");
                state
                    .recall(|kept| Some(kept.answers()))
                    .unwrap_or_default()
            };
            let (by_type, by_walk) = (kept(&read), kept(&walked));
            assert!(!by_type.is_empty(), "{source}: the reading kept nothing");
            let scalars: Vec<usize> = py
                .eval(
                    c"lambda v: [id(x) for x in (lambda f: f(f, v))(lambda f, x: \
                      [y for z in (x.values() if isinstance(x, dict) else x) \
                      for y in f(f, z)] if isinstance(x, (list, dict)) else [x])]",
                    None,
                    None,
                )
                .and_then(|scalars| scalars.call1((&value,)))
                .and_then(|ids| ids.extract())
                .expect("the scalars' ids");
            for at in &scalars {
                assert!(!by_walk.contains_key(&(*at, 0)), "{source}: a scalar kept");
            }
            assert_eq!(by_type, by_walk, "{source}");
        }
    });
}

/// The values a list of leaves is held to the walk over: every exact type, a
/// subclass of the numeric ones, and numbers at the edges of a machine word,
/// of the floats and of a step.
const LEAF_VALUES: &std::ffi::CStr = c"import math\n\
OPERANDS = [1, -math.inf, 0, 10 ** 6, -5, 5, 0.25]\n\
class I(int): pass\n\
class F(float):\n\
\x20   def __ge__(self, other):\n\
\x20       return True\n\
\x20   def __mod__(self, other):\n\
\x20       return 0.0\n\
class Halt(float):\n\
\x20   def __mod__(self, other):\n\
\x20       raise KeyboardInterrupt\n\
\x20   def __ge__(self, other):\n\
\x20       raise KeyboardInterrupt\n\
TOP = 2 ** 63 - 1\n\
VALUES = [None, True, False, 0, 1, -1, 4, 5, -5, -6, 10 ** 6, 10 ** 6 + 1, TOP, TOP + 1, -TOP - 1,\n\
\x20         -TOP - 2, 2 ** 100, 0.0, -0.0, 1.0, 1.5, 0.25, 0.5, -3.0, 1e300, 5e-324, math.inf,\n\
\x20         -math.inf, math.nan, float(2 ** 53), 1e6, 1e6 + 0.5, '', 'x', b'y', [], {}, (), set(),\n\
\x20         object(), I(3), F(1.5), Halt(2.0)]\n\
class Grow(float):\n\
\x20   def __mod__(self, other):\n\
\x20       self.into.append(0)\n\
\x20       return 0.0\n\
\x20   def __ge__(self, other):\n\
\x20       self.into.append(0)\n\
\x20       return True\n\
def moving():\n\
\x20   grow = Grow(1.0)\n\
\x20   grow.into = [1, grow, 2]\n\
\x20   return grow.into\n\
class Spread(float):\n\
\x20   def __mod__(self, other):\n\
\x20       self.into[len(self.into)] = 0\n\
\x20       return 0.0\n\
\x20   def __ge__(self, other):\n\
\x20       self.into[len(self.into)] = 0\n\
\x20       return True\n\
def moving_map():\n\
\x20   spread = Spread(1.0)\n\
\x20   spread.into = {'a': 1, 'b': spread, 'c': 2}\n\
\x20   return spread.into\n";

/// The leaves a list is read through, over the operands of [`LEAF_VALUES`]:
/// JSON Schema's `integer` and `number`, an `integer` from 0 to a million, the
/// complement of `int | str`, `int` in `(-5, 5)` or `None`, `int` from 1 or
/// `None`, which a `bool` meets on both sides, a float below 0 or above 1, a
/// float the bound `>= 0` refuses, `nan` among them, and three over the top's
/// refinement by order bounds, which holds the numbers inside them whatever
/// their type: met with `int`, met with `int | float`, and its complement.
fn leaves() -> Vec<Schema> {
    let at = OperandIx::new;
    let refined = |base: Schema, constraints: Vec<Constraint>| Schema::Refine {
        base: Arc::new(base),
        constraints: constraints.into(),
    };
    let not_bool = || Schema::Complement(Arc::new(Schema::Bool));
    let integer = Schema::Intersection(
        vec![
            Schema::Union(
                vec![
                    Schema::Int,
                    refined(Schema::Float, vec![Constraint::MultipleOf(at(0))]),
                ]
                .into(),
            ),
            not_bool(),
        ]
        .into(),
    );
    let number = Schema::Intersection(
        vec![
            Schema::Union(
                vec![
                    Schema::Int,
                    refined(Schema::Float, vec![Constraint::Ge(at(1))]),
                ]
                .into(),
            ),
            not_bool(),
        ]
        .into(),
    );
    let range = vec![Constraint::Ge(at(2)), Constraint::Le(at(3))];
    let bounded = Schema::Intersection(
        vec![
            integer.clone(),
            Schema::Union(
                vec![
                    refined(Schema::Int, range.clone()),
                    refined(Schema::Float, range),
                ]
                .into(),
            ),
        ]
        .into(),
    );
    vec![
        integer,
        number,
        bounded,
        Schema::Complement(Arc::new(Schema::Union(
            vec![Schema::Int, Schema::Str].into(),
        ))),
        Schema::Union(
            vec![
                Schema::NoneType,
                refined(
                    Schema::Int,
                    vec![Constraint::Gt(at(4)), Constraint::Lt(at(5))],
                ),
            ]
            .into(),
        ),
        Schema::Union(
            vec![
                Schema::NoneType,
                refined(Schema::Int, vec![Constraint::Ge(at(0))]),
            ]
            .into(),
        ),
        Schema::Union(
            vec![
                refined(Schema::Float, vec![Constraint::Lt(at(2))]),
                refined(Schema::Float, vec![Constraint::Gt(at(0))]),
            ]
            .into(),
        ),
        Schema::Intersection(
            vec![
                Schema::Float,
                Schema::Complement(Arc::new(refined(
                    Schema::Float,
                    vec![Constraint::Ge(at(2))],
                ))),
            ]
            .into(),
        ),
    ]
    .into_iter()
    .chain(top_leaves())
    .chain(built_leaves())
    .collect()
}

/// The leaves [`leaves`] holds over the top's refinement by order bounds.
fn top_leaves() -> [Schema; 3] {
    let at = OperandIx::new;
    let top = |constraints: Vec<Constraint>| Schema::Refine {
        base: Arc::new(Schema::ANYTHING),
        constraints: constraints.into(),
    };
    let range = || top(vec![Constraint::Ge(at(2)), Constraint::Le(at(3))]);
    let numbers = Schema::Union(vec![Schema::Int, Schema::Float].into());
    [
        Schema::Intersection(vec![Schema::Int, range()].into()),
        Schema::Intersection(vec![numbers, top(vec![Constraint::Gt(at(4))])].into()),
        Schema::Complement(Arc::new(range())),
    ]
}

/// The leaves [`leaves`] holds beside the numbers of the JSON values: a float in an interval,
/// which order bounds alone make two comparisons, and the top and the bottom as parts of a
/// leaf and as the meet of no set, which construction folds away and a term built by hand
/// keeps.
fn built_leaves() -> [Schema; 4] {
    let not_bool = || Schema::Complement(Arc::new(Schema::Bool));
    [
        Schema::Union(
            vec![
                Schema::NoneType,
                Schema::Refine {
                    base: Arc::new(Schema::Float),
                    constraints: vec![
                        Constraint::Ge(OperandIx::new(2)),
                        Constraint::Lt(OperandIx::new(3)),
                    ]
                    .into(),
                },
            ]
            .into(),
        ),
        Schema::Intersection(
            vec![Schema::Anything(valgebra_core::Spelling::Any), not_bool()].into(),
        ),
        Schema::Union(vec![Schema::Nothing, Schema::Complement(Arc::new(Schema::Str))].into()),
        Schema::Intersection(Vec::new().into()),
    ]
}

/// Where the index holds a reading, the list arm hands each element to its
/// reader: a union of scalar kinds, a named tuple and a dataclass to their
/// own, a leaf -- a union, a meet or a complement -- to the leaf's, and a
/// reference to a tree of scalars to the tree's, each answering for the list.
#[test]
fn a_list_arm_hands_each_element_to_its_reader_where_the_index_reads() {
    use super::sequence::element_list_matches;
    Python::attach(|py| {
        let named = named_tuples(py, c"named_tuples_handed");
        let records = dataclasses_listed(py, c"dataclasses_handed");
        let not = |schema: Schema| Schema::Complement(Arc::new(schema));
        let point = named_tuple_schema([Schema::Int, Schema::Str]);
        let kinds = Schema::Union(vec![Schema::Int, Schema::NoneType].into());
        let union = Schema::Union(vec![Schema::NoneType, not(Schema::Str)].into());
        let meet = Schema::Intersection(vec![not(Schema::Bool), not(Schema::Str)].into());
        let complement = not(Schema::Union(vec![Schema::Int, Schema::Str].into()));
        let tree = Schema::Ref(DefIx::new(0));
        let defs = [Schema::Union(
            vec![
                Schema::Int,
                Schema::Str,
                Schema::list(SeqShape::homogeneous(tree.clone())),
            ]
            .into(),
        )];
        for (module, class, element, source, want) in [
            (&named, "Point", point, "[P, WRONG]", false),
            (&records, "Pair", class_record_schema(), "[P, SUB]", true),
            (&named, "Point", kinds, "[1, None]", true),
            (&named, "Point", union, "[None, 1]", true),
            (&named, "Point", meet, "[1, True]", false),
            (&named, "Point", complement, "[None, 0.5]", true),
            (&named, "Point", tree, "[1, [2, 'x']]", true),
        ] {
            let pool = vec![module.getattr(class).expect("the class").unbind()];
            // Beside a list of a leaf, so the index holds a reading whatever
            // the element is.
            let schema = Schema::tuple(SeqShape::fixed([
                Schema::list(SeqShape::homogeneous(element)),
                Schema::list(SeqShape::homogeneous(not(Schema::Bytes))),
            ]));
            let index = build_index(py, &schema, &defs, &pool);
            assert!(index.has_readings());
            let Schema::Seq { shape, .. } = &schema else {
                unreachable!("a tuple")
            };
            let Some(Schema::Seq { shape: listed, .. }) = shape.prefix.first() else {
                unreachable!("a list")
            };
            let element = listed.tail.as_deref().expect("a tail");
            let state = WalkState::new();
            let ctx = Ctx {
                pool: &pool,
                defs: &defs,
                index: &index,
                state: &state,
                mode: WalkMode::Fast,
            };
            let value = evaluated(module, source);
            let list = value.cast::<PyList>().expect("a list");
            let (mut path, mut out) = (Vec::new(), Vec::new());
            let mut frame = Frame::new(&mut path, &mut out, ctx);
            assert_eq!(
                element_list_matches(list, &[], element, &Value::Py(&value), &mut frame),
                Some(want),
                "{element:?} at {source}"
            );
        }
    });
}

/// A list of leaves read by each element's type and number answers as the
/// general loop does, in every mode: the verdict, the stop, the moves, the
/// fatal signal and the report, for a list of each value alone and of all of
/// them, and an element the leaf decides is read without its walk.
#[test]
fn a_list_of_leaves_is_read_as_the_walk_reads_it() {
    Python::attach(|py| {
        let module = PyModule::from_code(py, LEAF_VALUES, c"leaf_values.py", c"leaf_values")
            .expect("the corpus compiles");
        let listed = |name: &str| -> Vec<Bound<'_, PyAny>> {
            module
                .getattr(name)
                .expect("the corpus")
                .try_iter()
                .expect("a list")
                .map(|item| item.expect("an element"))
                .collect()
        };
        let pool: Vec<Py<PyAny>> = listed("OPERANDS").into_iter().map(Bound::unbind).collect();
        let values = listed("VALUES");
        let mut lists: Vec<Bound<'_, PyAny>> = values
            .iter()
            .map(|value| PyList::new(py, [value]).expect("a list").into_any())
            .collect();
        lists.push(PyList::new(py, &values).expect("a list").into_any());
        lists.push(PyList::new(py, [1, 2, 3]).expect("a list").into_any());
        for leaf in leaves() {
            let list = Schema::list(SeqShape::homogeneous(leaf));
            let (read, walked) = read_and_walked(py, &list, &[], &pool);
            let Schema::Seq { shape, .. } = &list else {
                unreachable!("a list")
            };
            let element = shape.tail.as_deref().expect("a tail");
            assert!(read.leaf(element).is_some(), "{element:?} is a leaf");
            assert!(walked.leaf(element).is_none());
            assert!(read.has_readings() && !walked.has_readings());
            let moving = module.getattr("moving").expect("the corpus");
            let made = (0..2).map(|_| moving.call0().expect("a list that moves"));
            for value in lists.iter().cloned().chain(made) {
                for mode in [WalkMode::Fast, WalkMode::Explain, WalkMode::Settle] {
                    let tree = (&list, &[][..], &pool[..]);
                    let (by_type, by_walk) = (
                        walked_in(&read, tree, &value, (0, 0), mode),
                        walked_in(&walked, tree, &value, (0, 0), mode),
                    );
                    assert_eq!(by_type, by_walk, "{element:?} at {value:?} in {mode:?}");
                }
            }
        }
    });
}

/// Unions of ranges of numbers, over the operands of [`LEAF_VALUES`]: of `int` apart,
/// touching, one inside another and written out of order; of `float` with open ends, one
/// ending where it starts; and of both beside a step and `None`.
fn unions_of_ranges() -> Vec<Schema> {
    let refined = |base: &Schema, constraints: &[Constraint]| Schema::Refine {
        base: Arc::new(base.clone()),
        constraints: constraints.into(),
    };
    let union = |members: Vec<Schema>| Schema::Union(members.into());
    let at = OperandIx::new;
    let (int, float) = (Schema::Int, Schema::Float);
    let point =
        |base: &Schema, n: usize| refined(base, &[Constraint::Ge(at(n)), Constraint::Le(at(n))]);
    let apart = |base: &Schema| {
        vec![
            refined(base, &[Constraint::Ge(at(5)), Constraint::Lt(at(3))]),
            refined(base, &[Constraint::Lt(at(4))]),
            point(base, 2),
        ]
    };
    let whole = Schema::Refine {
        base: Arc::new(Schema::Float),
        constraints: [Constraint::MultipleOf(at(0))].into(),
    };
    let mut every = apart(&int);
    every.extend(apart(&float));
    every.extend([whole, Schema::NoneType]);
    vec![
        union(apart(&int)),
        union(vec![point(&int, 0), point(&int, 2)]),
        union(vec![
            refined(&int, &[Constraint::Ge(at(4)), Constraint::Le(at(3))]),
            point(&int, 0),
        ]),
        union(apart(&float)),
        union(vec![
            refined(&float, &[Constraint::Gt(at(2)), Constraint::Lt(at(0))]),
            refined(&float, &[Constraint::Gt(at(0))]),
            refined(&float, &[Constraint::Lt(at(2))]),
        ]),
        // What no float is above, and what none is below.
        union(vec![
            refined(&float, &[Constraint::Lt(at(1))]),
            point(&float, 6),
            point(&float, 1),
        ]),
        union(every),
    ]
}

/// Where `leaf` stands alone: at the root, in a record's field, required and optional, in
/// the records of a union told by a tag, and in an attribute, with the source of the
/// function that puts a value there.
fn where_a_leaf_stands(leaf: &Schema) -> [(Schema, &'static str); 4] {
    let field = |name: &str, schema: &Schema, required| Field {
        name: name.into(),
        schema: schema.clone(),
        required,
    };
    let record = |fields: Vec<Field>| Schema::record(fields, valgebra_core::Openness::Closed);
    let tagged = |tag: &Schema| record(vec![field("a", leaf, true), field("t", tag, true)]);
    let attribute = Schema::AttrRecord {
        fields: [Attribute {
            name: "a".into(),
            schema: leaf.clone(),
        }]
        .into(),
    };
    [
        (leaf.clone(), "lambda v: v"),
        (
            record(vec![field("a", leaf, true), field("b", leaf, false)]),
            "lambda v: {'a': v, 'b': v}",
        ),
        (
            Schema::Union(vec![tagged(&Schema::Str), tagged(&Schema::Bytes)].into()),
            "lambda v: {'a': v, 't': 'tag'}",
        ),
        (
            attribute,
            "lambda v: __import__('types').SimpleNamespace(a=v)",
        ),
    ]
}

/// A leaf standing alone is read by the value's type and number where the walk stands, and
/// answers as the walk does wherever it stands ([`where_a_leaf_stands`]), for every value
/// and mode, from starts near the walk's bound: the verdict, the stop, the moves, the fatal
/// signal and the report. A parsed value's answer is the walk's too.
#[test]
fn a_leaf_standing_alone_is_read_as_the_walk_reads_it() {
    Python::attach(|py| {
        let module = PyModule::from_code(py, LEAF_VALUES, c"leaf_alone.py", c"leaf_alone")
            .expect("the corpus compiles");
        let listed = |name: &str| -> Vec<Bound<'_, PyAny>> {
            let held = module.getattr(name).expect("the corpus");
            let items = held.try_iter().expect("a list");
            items.map(|item| item.expect("an element")).collect()
        };
        let pool: Vec<Py<PyAny>> = listed("OPERANDS").into_iter().map(Bound::unbind).collect();
        let values = listed("VALUES");
        let dumps = evaluate(py, "__import__('json').dumps");
        let refined = |constraint: Constraint| Schema::Refine {
            base: Arc::new(Schema::Int),
            constraints: [constraint].into(),
        };
        let every = leaves()
            .into_iter()
            .chain(built_leaves())
            .chain(unions_of_ranges())
            .chain([
                refined(Constraint::Ge(OperandIx::new(4))),
                refined(Constraint::MultipleOf(OperandIx::new(0))),
            ]);
        for (schema, holding) in every.flat_map(|leaf| where_a_leaf_stands(&leaf)) {
            let (read, walked) = read_and_walked(py, &schema, &[], &pool);
            let tree = (&schema, &[][..], &pool[..]);
            let holding = evaluate(py, holding);
            for value in &values {
                let object = holding.call1((value,)).expect("a value");
                for (below, mode) in [0, 1, 3, 5].into_iter().flat_map(|below| {
                    [WalkMode::Fast, WalkMode::Explain, WalkMode::Settle].map(|mode| (below, mode))
                }) {
                    // From the root, and from `below` levels above the walk's bound.
                    let depth = if below == 0 {
                        0
                    } else {
                        MAX_WALK_DEPTH - below
                    };
                    let (by_type, by_walk) = (
                        walked_in(&read, tree, &object, (depth, 0), mode),
                        walked_in(&walked, tree, &object, (depth, 0), mode),
                    );
                    assert_eq!(by_type, by_walk, "{schema:?} at {object:?} in {mode:?}");
                }
                // The values a document writes, `nan` and the infinities among them.
                if let Ok(document) = dumps.call1((&object,)) {
                    let text: String = document.extract().expect("a document");
                    let parsed = JsonValue::parse(text.as_bytes(), true).expect("a document");
                    let admitted = |index| parsed_admitted(index, tree, &Value::Json(py, &parsed));
                    assert_eq!(admitted(&read), admitted(&walked), "{schema:?} at {text}");
                }
            }
        }
    });
}

/// Whether the walk over `index` admits a parsed value.
fn parsed_admitted(
    index: &ValidatorIndex,
    (schema, defs, pool): (&Schema, &[Schema], &[Py<PyAny>]),
    value: &Value<'_, '_>,
) -> bool {
    let state = WalkState::new();
    let ctx = Ctx {
        pool,
        defs,
        index,
        state: &state,
        mode: WalkMode::Fast,
    };
    let (mut path, mut out) = (Vec::new(), Vec::new());
    member(schema, value, &mut Frame::new(&mut path, &mut out, ctx))
}

/// The reader of a list of leaves reads where the levels to the leaf's
/// deepest type test are free below the list's, and declines one level past,
/// where the walk reads the list and may stop on an element: `integer`'s type
/// tests stand four levels below the list, the meet's, the union's, the
/// refinement's and its base's, and a complement of a kind's two.
#[test]
fn a_list_of_leaves_is_read_where_its_levels_are_free() {
    Python::attach(|py| {
        let pool = vec![evaluate(py, "1").unbind()];
        let list = PyList::new(py, [1, 2]).expect("a list");
        let leaves = leaves();
        // A union of scalar kinds is the reader of its own's, and holds no plan.
        let nullable = Schema::list(SeqShape::homogeneous(Schema::Union(
            vec![Schema::Int, Schema::NoneType].into(),
        )));
        assert!(!build_index(py, &nullable, &[], &pool).has_readings());
        for (leaf, levels) in [(&leaves[0], 4), (&leaves[3], 3)] {
            let schema = Schema::list(SeqShape::homogeneous(leaf.clone()));
            let index = build_index(py, &schema, &[], &pool);
            let Schema::Seq { shape, .. } = &schema else {
                unreachable!("a list")
            };
            let leaf = shape.tail.as_deref().expect("a tail");
            for depth in MAX_WALK_DEPTH - levels - 2..=MAX_WALK_DEPTH {
                let state = WalkState::new();
                state.depth.set(depth);
                let ctx = Ctx {
                    pool: &pool,
                    defs: &[],
                    index: &index,
                    state: &state,
                    mode: WalkMode::Fast,
                };
                let read = leaf_list_read(
                    &list,
                    &[],
                    leaf,
                    &Value::Py(list.as_any()),
                    &mut Frame::new(&mut Vec::new(), &mut Vec::new(), ctx),
                );
                assert_eq!(
                    read.is_some(),
                    depth + levels <= MAX_WALK_DEPTH,
                    "{leaf:?} from {depth}"
                );
                let items = [JsonValue::Int(1), JsonValue::Int(2)];
                let parsed = leaf_array_read(
                    leaf,
                    py,
                    &items,
                    &mut Frame::new(&mut Vec::new(), &mut Vec::new(), ctx),
                );
                assert_eq!(
                    parsed.is_some(),
                    depth + levels <= MAX_WALK_DEPTH,
                    "{leaf:?} parsed from {depth}"
                );
            }
        }
    });
}

/// The leaves holding a reference to the JSON values ([`trees`]' first, at
/// definition 0), over the operands of [`TREE_VALUES`], as JSON Schema means
/// them: `if: integer, then: minimum 1`, `not: string`, `minimum: 1` with no
/// `type`, and a union and a complement of the tree.
fn leaves_holding_a_tree() -> Vec<Schema> {
    let at = OperandIx::new;
    let tree = || Schema::Ref(DefIx::new(0));
    let not = |schema: Schema| Schema::Complement(Arc::new(schema));
    let refined = |base: Schema, constraints: Vec<Constraint>| Schema::Refine {
        base: Arc::new(base),
        constraints: constraints.into(),
    };
    let meet = |members: Vec<Schema>| Schema::Intersection(members.into());
    let union = |members: Vec<Schema>| Schema::Union(members.into());
    let integer = || {
        meet(vec![
            union(vec![
                Schema::Int,
                refined(Schema::Float, vec![Constraint::MultipleOf(at(2))]),
            ]),
            not(Schema::Bool),
        ])
    };
    let number = || {
        meet(vec![
            union(vec![
                Schema::Int,
                refined(Schema::Float, vec![Constraint::Ge(at(0))]),
            ]),
            not(Schema::Bool),
        ])
    };
    let at_least = || {
        meet(vec![
            union(vec![
                refined(Schema::Int, vec![Constraint::Ge(at(2))]),
                refined(Schema::Float, vec![Constraint::Ge(at(1))]),
            ]),
            not(Schema::Bool),
        ])
    };
    vec![
        union(vec![
            meet(vec![not(integer()), tree()]),
            meet(vec![
                integer(),
                union(vec![at_least(), not(number())]),
                not(Schema::Bool),
                tree(),
            ]),
        ]),
        meet(vec![tree(), not(Schema::Str)]),
        meet(vec![union(vec![not(number()), at_least()]), tree()]),
        union(vec![tree(), Schema::Bytes]),
        not(tree()),
    ]
}

/// A list of leaves holding a reference to a tree of scalars, read by each
/// element's type and number, answers as the general loop does: the verdict,
/// the stop, the moves, the fatal signal, the levels and the trail after it,
/// and the report, for a list of each value alone and of all of them, from
/// starts near the walk's bound and the trail's, in every mode. A list or a
/// dict the tree reads on is walked. The definitions entered are the walk's
/// alone: the reading enters none, and that count decides only which later
/// member a walk keeps.
#[test]
fn a_list_of_leaves_holding_a_tree_is_read_as_the_walk_reads_it() {
    Python::attach(|py| {
        let module = PyModule::from_code(py, TREE_VALUES, c"tree_leaves.py", c"tree_leaves")
            .expect("the corpus compiles");
        let listed = |name: &str| -> Vec<Bound<'_, PyAny>> {
            module
                .getattr(name)
                .expect("the corpus")
                .try_iter()
                .expect("a list")
                .map(|item| item.expect("an element"))
                .collect()
        };
        let pool: Vec<Py<PyAny>> = listed("OPERANDS").into_iter().map(Bound::unbind).collect();
        let defs = [trees().swap_remove(0)];
        let values = listed("VALUES");
        let mut lists: Vec<Bound<'_, PyAny>> = values
            .iter()
            .map(|value| PyList::new(py, [value]).expect("a list").into_any())
            .collect();
        lists.push(PyList::new(py, &values).expect("a list").into_any());
        let mut starts = vec![(0, 0)];
        starts.extend((0..8).map(|below| (MAX_WALK_DEPTH - below, 0)));
        starts.extend((0..3).map(|below| (0, MAX_RECURSION_DEPTH - below)));
        let every = [WalkMode::Fast, WalkMode::Explain, WalkMode::Settle];
        for leaf in leaves_holding_a_tree() {
            let list = Schema::list(SeqShape::homogeneous(leaf));
            let (read, walked) = read_and_walked(py, &list, &defs, &pool);
            let Schema::Seq { shape, .. } = &list else {
                unreachable!("a list")
            };
            let element = shape.tail.as_deref().expect("a tail");
            assert!(
                read.leaf(element).is_some_and(|plan| plan.trees),
                "{element:?} is a leaf holding a tree"
            );
            let tree = (&list, &defs[..], &pool[..]);
            let agree_in = |value: &Bound<'_, PyAny>, start: (usize, usize), modes: &[WalkMode]| {
                for &mode in modes {
                    let (mut by_type, mut by_walk) = (
                        walked_in(&read, tree, value, start, mode),
                        walked_in(&walked, tree, value, start, mode),
                    );
                    (by_type.6, by_walk.6) = (0, 0);
                    assert_eq!(
                        by_type, by_walk,
                        "{element:?} at {value:?} from {start:?} in {mode:?}"
                    );
                }
            };
            for value in &lists {
                for &start in &starts {
                    agree_in(value, start, &every);
                }
            }
            for value in &listed("DEEP") {
                let value = PyList::new(py, [value]).expect("a list").into_any();
                agree_in(&value, (0, 0), &[WalkMode::Fast, WalkMode::Settle]);
            }
            for make in listed("MOVING") {
                agree_in(&make.call0().expect("a value that moves"), (0, 0), &every);
            }
            mapping_of_leaves_agrees(py, element, &values, (&defs, &pool));
            // The reading is what reads a scalar: the walk enters the tree at each
            // element whose walk reaches the reference, and the reading at none,
            // a list's or a parsed array's.
            let ints = PyList::new(py, [1, 2, 3]).expect("a list").into_any();
            assert_eq!(walked_from(&read, tree, &ints, (0, 0)).6, 0, "{element:?}");
            assert!(
                walked_from(&walked, tree, &ints, (0, 0)).6 > 0,
                "{element:?}"
            );
            let items = JsonValue::parse(b"[1, 2, 3]", false).expect("a document");
            assert_eq!(
                parsed_in(&read, tree, py, &items, WalkMode::Fast).6,
                0,
                "{element:?}"
            );
            // A parsed array, each item read by its tag.
            for text in [
                "[1, -1, 2.5, 1e400, null, true, \"x\", [], {}]",
                "[[1, [2.5, null]], {\"a\": [true, \"x\"]}, 3]",
                "[1.0, -0.0, 18446744073709551616]",
            ] {
                let document = JsonValue::parse(text.as_bytes(), false).expect("a document");
                for mode in [WalkMode::Fast, WalkMode::Settle] {
                    let (mut by_tag, mut by_walk) = (
                        parsed_in(&read, tree, py, &document, mode),
                        parsed_in(&walked, tree, py, &document, mode),
                    );
                    (by_tag.6, by_walk.6) = (0, 0);
                    assert_eq!(by_tag, by_walk, "{element:?} at {text} in {mode:?}");
                }
            }
        }
    });
}

/// A mapping of `str` keys to `element`, a leaf, read by each value's type,
/// answers as the scan does over a mapping of each of `values` alone and of all
/// of them, in every mode: everything but the definitions entered, as
/// [`a_list_of_leaves_holding_a_tree_is_read_as_the_walk_reads_it`] reads it;
/// and reading a mapping of integers enters no definition.
fn mapping_of_leaves_agrees(
    py: Python<'_>,
    element: &Schema,
    values: &[Bound<'_, PyAny>],
    (defs, pool): (&[Schema], &[Py<PyAny>]),
) {
    let mapping = Schema::KeyedMap {
        fields: Vec::new().into(),
        defaults: vec![MapClause {
            key: Schema::Str,
            value: element.clone(),
        }]
        .into(),
    };
    let (read, walked) = read_and_walked(py, &mapping, defs, pool);
    let tree = (&mapping, defs, pool);
    let all = PyDict::new(py);
    for (at, value) in values.iter().enumerate() {
        all.set_item(format!("k{at}"), value).expect("a key");
        let one = PyDict::new(py);
        one.set_item("k", value).expect("a key");
        for value in [one.into_any(), all.clone().into_any()] {
            for mode in [WalkMode::Fast, WalkMode::Explain, WalkMode::Settle] {
                let (mut by_type, mut by_walk) = (
                    walked_in(&read, tree, &value, (0, 0), mode),
                    walked_in(&walked, tree, &value, (0, 0), mode),
                );
                (by_type.6, by_walk.6) = (0, 0);
                assert_eq!(by_type, by_walk, "{element:?} at {value:?} in {mode:?}");
            }
        }
    }
    let keyed = evaluate(py, "{'a': 1, 'b': 2}");
    assert_eq!(walked_from(&read, tree, &keyed, (0, 0)).6, 0, "{element:?}");
}

/// A leaf holding a reference to a tree is read where the walk could not stop
/// on the tree's reference -- its levels free and the trail below its bound --
/// and where no memo is armed, which keeps the tree's walk; a leaf of scalars
/// alone is read whatever the trail and the memo, as it enters no definition.
/// Each of the three readers -- a list's, a mapping's and a parsed array's --
/// asks it.
#[test]
fn a_leaf_holding_a_tree_is_read_where_its_walk_could_not_stop() {
    use super::record::leaf_dict_read;
    Python::attach(|py| {
        let pool: Vec<Py<PyAny>> = [f64::NEG_INFINITY, 0.0]
            .map(|operand| PyFloat::new(py, operand).into_any().unbind())
            .into_iter()
            .chain([evaluate(py, "1").unbind()])
            .collect();
        let defs = [trees().swap_remove(0)];
        let holding = leaves_holding_a_tree().swap_remove(1);
        let scalars = leaves().swap_remove(3);
        let list = PyList::new(py, [1, 2]).expect("a list");
        let one = &list.get_item(0).expect("an element");
        let dict = evaluate(py, "{'a': 1, 'b': 2}");
        let dict = dict.cast::<PyDict>().expect("a dict");
        let items = [JsonValue::Int(1), JsonValue::Int(2)];
        // `tree & ~str`: the meet's level, the reference's, the tree's union's,
        // its member's and a float refinement's base.
        for (leaf, levels, trees) in [(holding, 5, true), (scalars, 3, false)] {
            let schema = Schema::tuple(SeqShape::fixed([
                Schema::list(SeqShape::homogeneous(leaf.clone())),
                Schema::KeyedMap {
                    fields: Vec::new().into(),
                    defaults: vec![MapClause {
                        key: Schema::Str,
                        value: leaf,
                    }]
                    .into(),
                },
            ]));
            let index = build_index(py, &schema, &defs, &pool);
            let Schema::Seq { shape, .. } = &schema else {
                unreachable!("a tuple")
            };
            let (Some(Schema::Seq { shape: listed, .. }), Some(Schema::KeyedMap { defaults, .. })) =
                (shape.prefix.first(), shape.prefix.get(1))
            else {
                unreachable!("a list and a mapping")
            };
            let element = listed.tail.as_deref().expect("a tail");
            let plan = index.leaf(element).expect("a leaf");
            assert_eq!(plan.trees, trees);
            let starts = [
                (MAX_WALK_DEPTH - levels, MAX_RECURSION_DEPTH - 1, false),
                (MAX_WALK_DEPTH - levels + 1, 0, false),
                (0, MAX_RECURSION_DEPTH, false),
                (0, 0, true),
            ];
            for (depth, height, armed) in starts {
                let state = WalkState::new();
                state.depth.set(depth);
                for below in 0..height {
                    let _ = state
                        .guard
                        .borrow_mut()
                        .enter((usize::MAX - below, usize::MAX));
                }
                let ctx = Ctx {
                    pool: &pool,
                    defs: &defs,
                    index: &index,
                    state: &state,
                    mode: WalkMode::Fast,
                };
                let read = || {
                    let (mut path, mut out) = (Vec::new(), Vec::new());
                    let frame = &mut Frame::new(&mut path, &mut out, ctx);
                    let listed = [
                        leaf_list_read(&list, &[], element, &Value::Py(list.as_any()), frame)
                            .is_some(),
                        leaf_dict_read(defaults, dict, frame).is_some(),
                        leaf_array_read(element, py, &items, frame).is_some(),
                    ];
                    // One standing alone is asked with its own level open.
                    state.depth.set(depth + 1);
                    let alone = [Value::Py(one), Value::Json(py, &items[0])]
                        .map(|value| leaf_alone(plan, &value, ctx).is_some());
                    state.depth.set(depth);
                    (listed, alone)
                };
                let answered = if armed {
                    state.memo.armed(read)
                } else {
                    read()
                };
                let free = depth + levels <= MAX_WALK_DEPTH;
                let reads = free && (!trees || (height < MAX_RECURSION_DEPTH && !armed));
                assert_eq!(
                    answered,
                    ([reads; 3], [reads; 2]),
                    "{element:?} from {depth} at {height}, armed {armed}"
                );
            }
        }
    });
}

/// Where the index holds a reading, a parsed array of a leaf -- a union, a
/// meet or a complement -- is answered by the leaf's reader, asked as the
/// array arm asks it.
#[test]
fn a_parsed_array_hands_a_leaf_to_its_reader_where_the_index_reads() {
    use super::sequence::json_array_read;
    Python::attach(|py| {
        let not = |schema: Schema| Schema::Complement(Arc::new(schema));
        let union = Schema::Union(vec![Schema::NoneType, not(Schema::Str)].into());
        let meet = Schema::Intersection(vec![not(Schema::Bool), not(Schema::Str)].into());
        let complement = not(Schema::Union(vec![Schema::Int, Schema::Str].into()));
        for (element, items, want) in [
            (union, [JsonValue::Null, JsonValue::Int(1)], true),
            (meet, [JsonValue::Int(1), JsonValue::Bool(true)], false),
            (complement, [JsonValue::Null, JsonValue::Float(0.5)], true),
        ] {
            let list = Schema::list(SeqShape::homogeneous(element));
            let index = build_index(py, &list, &[], &[]);
            let Schema::Seq { shape, .. } = &list else {
                unreachable!("a list")
            };
            let element = shape.tail.as_deref().expect("a tail");
            let state = WalkState::new();
            let ctx = Ctx {
                pool: &[],
                defs: &[],
                index: &index,
                state: &state,
                mode: WalkMode::Fast,
            };
            let (mut path, mut out) = (Vec::new(), Vec::new());
            let mut frame = Frame::new(&mut path, &mut out, ctx);
            assert_eq!(
                json_array_read(element, py, &items, &mut frame),
                Some(want),
                "{element:?}"
            );
        }
    });
}

/// A mapping of `str` keys to a leaf read by each value's type and number
/// answers as the general scan does: the verdict, the stop, the moves, the
/// fatal signal and the report, for a mapping of each value alone, of all of
/// them, keyed by a value that is no `str`, and one that moves, in every mode.
#[test]
fn a_mapping_of_leaves_is_read_as_the_walk_reads_it() {
    Python::attach(|py| {
        let module = PyModule::from_code(py, LEAF_VALUES, c"leaf_maps.py", c"leaf_maps")
            .expect("the corpus compiles");
        let listed = |name: &str| -> Vec<Bound<'_, PyAny>> {
            module
                .getattr(name)
                .expect("the corpus")
                .try_iter()
                .expect("a list")
                .map(|item| item.expect("an element"))
                .collect()
        };
        let pool: Vec<Py<PyAny>> = listed("OPERANDS").into_iter().map(Bound::unbind).collect();
        let values = listed("VALUES");
        let mut maps: Vec<Bound<'_, PyAny>> = values
            .iter()
            .map(|value| {
                let map = PyDict::new(py);
                map.set_item("k", value).expect("a key");
                map.into_any()
            })
            .collect();
        let every = PyDict::new(py);
        for (at, value) in values.iter().enumerate() {
            every.set_item(format!("k{at}"), value).expect("a key");
        }
        maps.push(every.into_any());
        let keyed = PyDict::new(py);
        keyed.set_item(1, 1).expect("a key");
        maps.push(keyed.into_any());
        for leaf in leaves() {
            let root = Schema::keyed_map(
                Vec::new(),
                vec![MapClause {
                    key: Schema::Str,
                    value: leaf,
                }],
            );
            let (read, walked) = read_and_walked(py, &root, &[], &pool);
            let Schema::KeyedMap { defaults, .. } = &root else {
                unreachable!("a mapping")
            };
            let value = defaults
                .first()
                .map(|clause| &clause.value)
                .expect("a clause");
            assert!(read.leaf(value).is_some(), "{value:?} is a leaf");
            let moving = module.getattr("moving_map").expect("the corpus");
            let made = (0..2).map(|_| moving.call0().expect("a mapping that moves"));
            for map in maps.iter().cloned().chain(made) {
                for mode in [WalkMode::Fast, WalkMode::Explain, WalkMode::Settle] {
                    let tree = (&root, &[][..], &pool[..]);
                    assert_eq!(
                        walked_in(&read, tree, &map, (0, 0), mode),
                        walked_in(&walked, tree, &map, (0, 0), mode),
                        "{value:?} at {map:?} in {mode:?}"
                    );
                }
            }
        }
    });
}

/// The reader of a mapping of leaves reads where the levels to the leaf's
/// deepest type test are free below the mapping's, in a walk that explains
/// nothing, and declines one level past and where the walk explains.
#[test]
fn a_mapping_of_leaves_is_read_where_its_levels_are_free() {
    use super::record::leaf_dict_read;
    Python::attach(|py| {
        let pool = vec![evaluate(py, "1").unbind()];
        let leaf = leaves().remove(0);
        let defaults = vec![MapClause {
            key: Schema::Str,
            value: leaf,
        }];
        let root = Schema::keyed_map(Vec::new(), defaults.clone());
        let index = build_index(py, &root, &[], &pool);
        let Schema::KeyedMap { defaults, .. } = &root else {
            unreachable!("a mapping")
        };
        let levels = index
            .leaf(&defaults.first().expect("a clause").value)
            .expect("a leaf")
            .levels;
        let map = evaluate(py, "{'a': 1, 'b': 2}");
        let dict = map.cast::<PyDict>().expect("a dict");
        let read_at = |depth: usize, mode: WalkMode| {
            let state = WalkState::new();
            state.depth.set(depth);
            let ctx = Ctx {
                pool: &pool,
                defs: &[],
                index: &index,
                state: &state,
                mode,
            };
            let (mut path, mut out) = (Vec::new(), Vec::new());
            leaf_dict_read(defaults, dict, &mut Frame::new(&mut path, &mut out, ctx))
        };
        assert_eq!(read_at(0, WalkMode::Fast), Some(true));
        assert_eq!(read_at(0, WalkMode::Settle), Some(true));
        assert_eq!(read_at(0, WalkMode::Explain), None);
        assert_eq!(read_at(MAX_WALK_DEPTH - levels, WalkMode::Fast), Some(true));
        assert_eq!(read_at(MAX_WALK_DEPTH - levels + 1, WalkMode::Fast), None);
        // The index plans the value of a mapping's one `str` clause and a
        // list's element behind no prefix, as the readers read them: a
        // record's clause and a prefixed list's tail hold no plan.
        let leaf = leaves().remove(0);
        let clause = MapClause {
            key: Schema::Str,
            value: leaf.clone(),
        };
        let record = Schema::keyed_map(vec![field("f", Schema::Int, true)], vec![clause]);
        let prefixed = Schema::list(SeqShape {
            prefix: vec![Schema::Int].into(),
            tail: Some(Arc::new(leaf)),
        });
        for unread in [record, prefixed] {
            let index = build_index(py, &unread, &[], &pool);
            assert!(!index.has_readings(), "{unread:?}");
        }
        // An open mapping's `str` clause is planned as the clause alone is, and
        // one whose other keys take a schema is the scan's, which plans none.
        for (rest, planned) in [(Schema::ANYTHING, true), (Schema::Int, false)] {
            let opened = Schema::keyed_map(
                Vec::new(),
                vec![
                    MapClause {
                        key: Schema::Str,
                        value: leaves().remove(0),
                    },
                    MapClause {
                        key: Schema::Str.complement(),
                        value: rest,
                    },
                ],
            );
            let index = build_index(py, &opened, &[], &pool);
            let Schema::KeyedMap { defaults, .. } = &opened else {
                unreachable!("a mapping")
            };
            let held = index.leaf(&defaults[0].value).is_some();
            assert_eq!(held, planned, "{opened:?}");
        }
    });
}

/// A mapping of `str` keys to a value no leaf reads -- a list, a record --
/// reads each key's type test and walks each value, and answers as the
/// scan does in both modes: a key that is no `str`, or a value the walk
/// refuses, refuses the mapping. It declines a reference, which the tree's
/// reader reads, a mapping with no level free under it, where the scan refuses
/// the key at the bound, and a mapping of another clause.
#[test]
fn a_mapping_of_str_keys_walks_each_value() {
    use super::record::str_keyed_dict_read;
    use super::taken::{Reading, counted};
    Python::attach(|py| {
        let mapping = |value: Schema| {
            Schema::keyed_map(
                Vec::new(),
                vec![MapClause {
                    key: Schema::Str,
                    value,
                }],
            )
        };
        let lists = mapping(Schema::list(SeqShape::homogeneous(Schema::Int)));
        let records = mapping(Schema::keyed_map(
            vec![field("id", Schema::Int, true)],
            Vec::new(),
        ));
        for (map, source, want) in [
            (&lists, "{}", true),
            (&lists, "{'a': [1, 2], 'b': []}", true),
            (&lists, "{'a': [1, 'x']}", false),
            (&lists, "{'a': [1], 1: [2]}", false),
            (&lists, "{'a': (1,)}", false),
            (&records, "{'a': {'id': 1}, 'b': {'id': 2}}", true),
            (&records, "{'a': {'id': 1}, 'b': {}}", false),
            (&records, "{'a': {'id': 1}, 'b': {'id': 1, 'x': 2}}", false),
        ] {
            let value = evaluate(py, source);
            let (answer, taken) =
                counted(Reading::StrKeyedMap, || decide(py, map, &value, &[], &[]));
            assert_eq!((answer, taken > 0), (want, true), "{source}");
        }
        let refused = evaluate(py, "{'a': [1], 'b': [2, 'x']}");
        let (ok, violations) = explain(py, &lists, &refused, &[], &[]);
        let at: Vec<Vec<PathSegment>> = violations.into_iter().map(|v| v.path).collect();
        assert_eq!(
            (ok, at),
            (
                false,
                vec![vec![PathSegment::Key("b".into()), PathSegment::Index(1)]]
            )
        );

        let defs = [trees().swap_remove(0)];
        let tree = mapping(Schema::Ref(DefIx::new(0)));
        let int_keyed = Schema::keyed_map(
            Vec::new(),
            vec![MapClause {
                key: Schema::Int,
                value: Schema::list(SeqShape::homogeneous(Schema::Int)),
            }],
        );
        let map = evaluate(py, "{'a': [1, 2]}");
        let dict = map.cast::<PyDict>().expect("a dict");
        for (root, defs, depth, mode, want) in [
            (&lists, &[][..], 0, WalkMode::Fast, Some(true)),
            (&lists, &[], 0, WalkMode::Settle, Some(true)),
            (&lists, &[], MAX_WALK_DEPTH - 1, WalkMode::Fast, Some(false)),
            (&lists, &[], MAX_WALK_DEPTH, WalkMode::Fast, None),
            (&tree, &defs, 0, WalkMode::Fast, None),
            (&int_keyed, &[], 0, WalkMode::Fast, None),
        ] {
            let index = build_index(py, root, defs, &[]);
            let Schema::KeyedMap { defaults, .. } = root else {
                unreachable!("a mapping")
            };
            let state = WalkState::new();
            state.depth.set(depth);
            let ctx = Ctx {
                pool: &[],
                defs,
                index: &index,
                state: &state,
                mode,
            };
            let (mut path, mut out) = (Vec::new(), Vec::new());
            let mut frame = Frame::new(&mut path, &mut out, ctx);
            let read = str_keyed_dict_read(defaults, dict, &mut frame, None);
            assert_eq!(read, want, "{root:?} from {depth} in {mode:?}");
        }
    });
}

/// The values a meet of one scalar kind and its bounds is read over: strings of
/// every length around the bounds, two lone surrogates, numbers around them, at
/// the edges of a machine word and past it, `nan`, subclasses comparing by
/// methods of their own, and values of other types.
const MEET_VALUES: &std::ffi::CStr = c"class S(str): pass\n\
class I(int):\n\
\x20   def __ge__(self, other): return False\n\
\x20   __gt__ = __le__ = __lt__ = __ge__\n\
class F(float):\n\
\x20   def __ge__(self, other): return False\n\
\x20   __gt__ = __le__ = __lt__ = __ge__\n\
class Below(int): pass\n\
TOP = 2 ** 63 - 1\n\
OPERANDS = [0, 4, Below(4)]\n\
VALUES = ['', 'x', 'ab', 'abc', '\\ud800\\ud800', S('ab'), S(''), None, b'ab', ['ab'], 0, 1, 4, 5,\n\
\x20         -1, True, False, TOP, TOP + 1, -TOP - 1, -TOP - 2, I(3), I(9), 0.0, -0.0, 0.5, 2.5, 4.0,\n\
\x20         4.5, -0.5, float('inf'), float('nan'), F(2.5), F(9.5)]\n";

/// The meets of one scalar kind and its bounds a list reads by one range, over the
/// operands of [`MEET_VALUES`]: `str` and its length refinements, what JSON Schema means by
/// `minLength` beside `maxLength`; and each kind met with refinements of the top, of the
/// kind, and of both, each kind standing alone or by its refinements alone; and `str` met
/// with one pattern, beside lengths and alone.
fn bounded_meets() -> Vec<Schema> {
    let at = OperandIx::new;
    let refined = |base: Schema, constraint: Constraint| Schema::Refine {
        base: Arc::new(base),
        constraints: vec![constraint].into(),
    };
    let top = |constraint: Constraint| refined(Schema::ANYTHING, constraint);
    let mut meets = vec![
        vec![
            Schema::Str,
            refined(Schema::Str, Constraint::MaxLen(2)),
            refined(Schema::Str, Constraint::MinLen(1)),
        ],
        vec![Schema::Str, top(Constraint::MinLen(1))],
        vec![
            top(Constraint::MaxLen(2)),
            refined(Schema::Str, Constraint::MinLen(1)),
        ],
    ];
    for kind in [Schema::Int, Schema::Float] {
        meets.extend([
            vec![kind.clone(), top(Constraint::Ge(at(0)))],
            vec![
                kind.clone(),
                top(Constraint::Gt(at(0))),
                top(Constraint::Lt(at(1))),
            ],
            vec![
                refined(kind.clone(), Constraint::Ge(at(0))),
                refined(kind.clone(), Constraint::Le(at(1))),
            ],
            vec![
                top(Constraint::Le(at(1))),
                refined(kind, Constraint::Ge(at(0))),
            ],
        ]);
    }
    // A pattern beside lengths, and one alone, whose program the index holds.
    let word = || Constraint::Regex("[a-cx]+|é".into());
    meets.extend([
        vec![Schema::Str, top(Constraint::MinLen(2)), top(word())],
        vec![top(Constraint::MaxLen(2)), refined(Schema::Str, word())],
        vec![Schema::Str, refined(Schema::Str, word())],
    ]);
    let meet = |members: Vec<Schema>| Schema::Intersection(members.into());
    meets.into_iter().map(meet).collect()
}

/// The meets a list's reader leaves to the walk, or to a leaf's: a refinement of the top
/// beside no kind, kinds of two types, a kind with no such range, a bound no machine word or
/// float holds, and one of another sort.
fn unread_meets() -> Vec<Schema> {
    let at = OperandIx::new;
    let refined = |base: Schema, constraint: Constraint| Schema::Refine {
        base: Arc::new(base),
        constraints: vec![constraint].into(),
    };
    let top = |constraint: Constraint| refined(Schema::ANYTHING, constraint);
    let meet = |members: Vec<Schema>| Schema::Intersection(members.into());
    vec![
        meet(vec![top(Constraint::Ge(at(0))), top(Constraint::Le(at(1)))]),
        meet(vec![
            Schema::Str,
            refined(Schema::Bytes, Constraint::MinLen(1)),
        ]),
        meet(vec![
            Schema::Int,
            refined(Schema::Float, Constraint::Ge(at(0))),
        ]),
        meet(vec![Schema::Bytes, top(Constraint::MinLen(1))]),
        meet(vec![Schema::Int, top(Constraint::Ge(at(2)))]),
        meet(vec![Schema::Float, top(Constraint::Ge(at(2)))]),
        meet(vec![Schema::Int, top(Constraint::MultipleOf(at(1)))]),
        meet(vec![
            Schema::Int,
            top(Constraint::Ge(at(0))),
            Schema::Complement(Arc::new(Schema::Bool)),
        ]),
    ]
}

/// The values and the operands of [`MEET_VALUES`], in a module of this `name`.
fn meet_values<'py>(
    py: Python<'py>,
    name: &std::ffi::CStr,
) -> (Vec<Bound<'py, PyAny>>, Vec<Py<PyAny>>) {
    let module =
        PyModule::from_code(py, MEET_VALUES, c"meet_values.py", name).expect("the corpus compiles");
    let listed = |name: &str| -> Vec<Bound<'py, PyAny>> {
        let listed = module.getattr(name).expect("the corpus");
        listed.extract().expect("a list")
    };
    let pool = listed("OPERANDS").into_iter().map(Bound::unbind).collect();
    (listed("VALUES"), pool)
}

/// A list of a leaf, so a validator holding it beside another list has a reading.
fn list_of_a_leaf() -> Schema {
    let leaf = Schema::Complement(Arc::new(Schema::Bytes));
    Schema::list(SeqShape::homogeneous(leaf))
}

/// A tuple of one `element` or more, each in the same set, which no reader takes: the first
/// has a place of its own, so each is walked. The walk a reader's answers are held to.
fn walked_one_by_one(element: &Schema) -> SeqShape {
    SeqShape {
        prefix: SeqShape::fixed([element.clone()]).prefix,
        ..SeqShape::homogeneous(element.clone())
    }
}

// THEORY: a-refinement-narrows-its-base
/// A list of a meet of one scalar kind and its bounds, read by the one range they admit,
/// answers as the walk of a tuple of the same elements ([`walked_one_by_one`]): the
/// verdict, the stop, the moves, the fatal signal and the report, for a list of each value
/// and of all of them, from starts near the depth bound, in every mode. The list is read
/// alone, where the index may hold no reading, and beside a list of a leaf, where it holds
/// one. The meets the reader declines answer as the walk does too.
#[test]
fn a_list_of_a_meet_of_bounds_is_read_as_the_walk_reads_it() {
    Python::attach(|py| {
        let (values, pool) = meet_values(py, c"meet_values_walked");
        let empty = PyList::empty(py).into_any();
        let mut cases: Vec<Vec<&Bound<'_, PyAny>>> = values.iter().map(|v| vec![v]).collect();
        cases.push(values.iter().collect());
        let mut starts = vec![0];
        starts.extend((0..8).map(|below| MAX_WALK_DEPTH - below));
        for meet in bounded_meets().into_iter().chain(unread_meets()) {
            for beside in [false, true] {
                let root = |inner: Schema| {
                    if beside {
                        Schema::tuple(SeqShape::fixed([inner, list_of_a_leaf()]))
                    } else {
                        inner
                    }
                };
                let listed_root = root(Schema::list(SeqShape::homogeneous(meet.clone())));
                let tupled_root = root(Schema::tuple(walked_one_by_one(&meet)));
                let read = build_index(py, &listed_root, &[], &pool);
                let walked = build_index(py, &tupled_root, &[], &pool);
                assert_eq!(walked.has_readings(), beside);
                for case in &cases {
                    let listed = PyList::new(py, case).expect("a list").into_any();
                    let tupled = PyTuple::new(py, case).expect("a tuple").into_any();
                    let (listed, tupled) = if beside {
                        let pair =
                            |inner| PyTuple::new(py, [inner, empty.clone()]).expect("a tuple");
                        (pair(listed).into_any(), pair(tupled).into_any())
                    } else {
                        (listed, tupled)
                    };
                    for &depth in &starts {
                        for mode in [WalkMode::Fast, WalkMode::Explain, WalkMode::Settle] {
                            let start = (depth, 0);
                            assert_eq!(
                                walked_in(&read, (&listed_root, &[], &pool), &listed, start, mode),
                                walked_in(
                                    &walked,
                                    (&tupled_root, &[], &pool),
                                    &tupled,
                                    start,
                                    mode
                                ),
                                "{meet:?} at {listed:?} from {depth} in {mode:?}"
                            );
                        }
                    }
                }
            }
        }
    });
}

/// What the list arm's reader answers for `list` of `element` in `mode`, from `depth`
/// behind `prefix`, over `index`, with a fatal signal recorded before it or not.
fn list_read(
    (index, pool): (&ValidatorIndex, &[Py<PyAny>]),
    (prefix, element): (&[Schema], &Schema),
    list: &Bound<'_, PyList>,
    (depth, mode, fatal): (usize, WalkMode, bool),
) -> Option<bool> {
    let state = WalkState::new();
    state.depth.set(depth);
    state.signals.fatal_seen.set(fatal);
    let ctx = Ctx {
        pool,
        defs: &[],
        index,
        state: &state,
        mode,
    };
    let (mut path, mut out) = (Vec::new(), Vec::new());
    let mut frame = Frame::new(&mut path, &mut out, ctx);
    super::sequence::element_list_matches(
        list,
        prefix,
        element,
        &Value::Py(list.as_any()),
        &mut frame,
    )
}

/// The reader of a list of a meet of bounds reads where the three levels to its kind's type
/// test are free below the list's, with no prefix, in every mode, whether the index holds a
/// reading or not, and declines elsewhere, and a meet with no one range of one kind it
/// declines everywhere.
#[test]
fn a_list_of_a_meet_of_bounds_is_read_where_its_levels_are_free() {
    Python::attach(|py| {
        let (_, pool) = meet_values(py, c"meet_values_levels");
        let list = PyList::empty(py);
        let none = ValidatorIndex::default();
        for element in bounded_meets() {
            // The float operands and the programs are the index's.
            let alone = Schema::list(SeqShape::homogeneous(element.clone()));
            let alone = build_index(py, &alone, &[], &pool);
            let read_at = |depth: usize, mode: WalkMode, prefix: &[Schema]| {
                list_read(
                    (&alone, &pool),
                    (prefix, &element),
                    &list,
                    (depth, mode, false),
                )
            };
            for mode in [WalkMode::Fast, WalkMode::Settle, WalkMode::Explain] {
                assert_eq!(read_at(0, mode, &[]), Some(true), "{element:?}");
                assert_eq!(read_at(0, mode, &[Schema::Str]), None, "{element:?}");
                assert_eq!(read_at(MAX_WALK_DEPTH - 3, mode, &[]), Some(true));
                assert_eq!(read_at(MAX_WALK_DEPTH - 2, mode, &[]), None, "{element:?}");
            }
        }
        for element in unread_meets() {
            let read = list_read(
                (&none, &pool),
                (&[], &element),
                &list,
                (0, WalkMode::Fast, false),
            );
            assert_eq!(read, None, "{element:?}");
        }
    });
}

/// An explaining walk reads a list of a meet of bounds by its range, and reports what it
/// reports of a tuple of the same values, which it walks element by element: each value of
/// the corpus alone and all of them in one list, alone and beside a list of a leaf, in the
/// full report, the first failure and a count of two, with each failure's location, code,
/// expectation and summary.
#[test]
fn an_explained_list_of_a_meet_of_bounds_reports_as_the_walk_does() {
    Python::attach(|py| {
        let (values, pool) = meet_values(py, c"meet_values_explained");
        let report = |(schema, index): (&Schema, &ValidatorIndex),
                      value: &Bound<'_, PyAny>,
                      reported: usize| {
            let mode = WalkMode::explaining(reported);
            let mut state = WalkState::new();
            if mode == WalkMode::ExplainLimited {
                state.limit_to(NonZeroUsize::new(reported).expect("a limited walk counts two"));
            }
            let ctx = Ctx {
                pool: &pool,
                defs: &[],
                index,
                state: &state,
                mode,
            };
            let mut out = Vec::new();
            let ok = member(
                schema,
                &Value::Py(value),
                &mut Frame::new(&mut Vec::new(), &mut out, ctx),
            );
            let fields: Vec<_> = out
                .into_iter()
                .map(|v| (v.path, v.code, v.expected, v.value_summary))
                .collect();
            (ok, fields)
        };
        let empty = PyList::empty(py).into_any();
        let mut cases: Vec<Vec<&Bound<'_, PyAny>>> = values.iter().map(|v| vec![v]).collect();
        cases.push(values.iter().collect());
        for meet in bounded_meets() {
            for beside in [false, true] {
                let root = |inner: Schema| {
                    if beside {
                        Schema::tuple(SeqShape::fixed([inner, list_of_a_leaf()]))
                    } else {
                        inner
                    }
                };
                let listed_root = root(Schema::list(SeqShape::homogeneous(meet.clone())));
                let tupled_root = root(Schema::tuple(walked_one_by_one(&meet)));
                let read = build_index(py, &listed_root, &[], &pool);
                let walked = build_index(py, &tupled_root, &[], &pool);
                for case in &cases {
                    let listed = PyList::new(py, case).expect("a list").into_any();
                    let tupled = PyTuple::new(py, case).expect("a tuple").into_any();
                    let (listed, tupled) = if beside {
                        let pair =
                            |inner| PyTuple::new(py, [inner, empty.clone()]).expect("a tuple");
                        (pair(listed).into_any(), pair(tupled).into_any())
                    } else {
                        (listed, tupled)
                    };
                    for reported in [usize::MAX, 1, 2] {
                        assert_eq!(
                            report((&listed_root, &read), &listed, reported),
                            report((&tupled_root, &walked), &tupled, reported),
                            "{meet:?} at {listed:?}, reporting {reported}"
                        );
                    }
                }
            }
        }
    });
}

/// The reader of a list of a meet of bounds answers by the range alone. Read with a fatal
/// signal recorded, an element the range says nothing of is walked and refused at its base,
/// so the reader admits each value of the kind inside the range, its ends among them, and no
/// other: a difference the verdict cannot show, since the walk admits what the reader leaves
/// it. An `int` past a machine word is left to it.
#[test]
fn a_list_of_a_meet_of_bounds_is_read_by_its_range() {
    Python::attach(|py| {
        let (values, pool) = meet_values(py, c"meet_values_ranged");
        for element in bounded_meets() {
            let schema = Schema::list(SeqShape::homogeneous(element.clone()));
            let index = build_index(py, &schema, &[], &pool);
            let read = |items: &[&Bound<'_, PyAny>], mode: WalkMode| {
                let list = PyList::new(py, items).expect("a list");
                list_read((&index, &pool), (&[], &element), &list, (0, mode, true))
            };
            let mut admitted = Vec::new();
            for value in &values {
                let of_the_kind = value.is_exact_instance_of::<PyString>()
                    || value.is_exact_instance_of::<PyFloat>()
                    || value.extract::<i64>().is_ok();
                let inside = of_the_kind && decide(py, &element, value, &pool, &[]);
                for mode in [WalkMode::Fast, WalkMode::Settle, WalkMode::Explain] {
                    assert_eq!(
                        read(&[value], mode),
                        Some(inside),
                        "{element:?} at {value:?}"
                    );
                }
                if inside {
                    admitted.push(value);
                }
            }
            assert!(admitted.len() > 1, "{element:?} holds two values");
            assert_eq!(read(&admitted, WalkMode::Fast), Some(true), "{element:?}");
        }
        let past = evaluate(py, "[2 ** 63, 1]");
        let [past, one] = [0, 1].map(|at| past.get_item(at).expect("an item"));
        let integers = bounded_meets().swap_remove(3);
        let schema = Schema::list(SeqShape::homogeneous(integers.clone()));
        let index = build_index(py, &schema, &[], &pool);
        let list = PyList::new(py, [&one, &past, &one]).expect("a list");
        let read = |fatal| {
            let start = (0, WalkMode::Fast, fatal);
            list_read((&index, &pool), (&[], &integers), &list, start)
        };
        assert_eq!((read(false), read(true)), (Some(true), Some(false)));
    });
}

/// [`Walked`] for one walk of a parsed document in `mode`, over `index`.
fn parsed_in(
    index: &ValidatorIndex,
    (schema, defs, pool): (&Schema, &[Schema], &[Py<PyAny>]),
    py: Python<'_>,
    document: &JsonValue<'_>,
    mode: WalkMode,
) -> Walked {
    let state = WalkState::new();
    let ctx = Ctx {
        pool,
        defs,
        index,
        state: &state,
        mode,
    };
    let mut out = Vec::new();
    let admitted = member(
        schema,
        &Value::Json(py, document),
        &mut Frame::new(&mut Vec::new(), &mut out, ctx),
    );
    let height = state.guard.borrow().height();
    (
        admitted,
        state.signals.stopped.get(),
        state.moves(),
        state.take_fatal().is_some(),
        state.depth.get(),
        height,
        state.memo.count(),
        out.into_iter().map(|v| (v.code, v.path)).collect(),
    )
}

/// The documents the parsed reading of leaves is held to the walk over, each
/// an item of an array: every JSON value, at the root and in each container, a
/// key written twice, an integer past a machine word, a number past the floats,
/// and chains of arrays and of objects around the walk's bounds.
fn documents() -> Vec<String> {
    let leaves = [
        "null",
        "true",
        "false",
        "0",
        "7",
        "-5",
        "1",
        "2",
        "9223372036854775807",
        "9223372036854775808",
        "-9223372036854775809",
        "100000000000000000000000",
        "0.0",
        "-0.0",
        "0.5",
        "1.5",
        "2.0",
        "1e400",
        "-1e400",
        "1e300",
        "\"\"",
        "\"x\"",
        "[]",
        "{}",
    ];
    let mut documents: Vec<String> = leaves.iter().map(|leaf| (*leaf).to_owned()).collect();
    for leaf in leaves {
        documents.push(format!("[{leaf}]"));
        documents.push(format!("{{\"k\": {leaf}}}"));
        documents.push(format!("{{\"k\": {leaf}, \"k\": 1}}"));
        documents.push(format!("{{\"k\": 1, \"k\": {leaf}}}"));
        documents.push(format!("[1, {{\"a\": [{leaf}, 0.5]}}, \"x\"]"));
    }
    let wide: Vec<String> = (0..12).map(|at| format!("\"k{}\": {at}", at % 9)).collect();
    documents.push(format!("{{{}}}", wide.join(", ")));
    documents.push(format!("{{{}, \"k3\": \"x\"}}", wide.join(", ")));
    for depth in 124..=128 {
        for leaf in ["1", "0.5", "\"x\"", "[]", "{}"] {
            documents.push(format!("{}{leaf}{}", "[".repeat(depth), "]".repeat(depth)));
            documents.push(format!(
                "{}{leaf}{}",
                "{\"k\": ".repeat(depth),
                "}".repeat(depth)
            ));
        }
    }
    documents
}

/// A parsed array of leaves is read by each item's tag and number as the
/// general loop reads it, in the fast and the settling walk.
#[test]
fn a_parsed_array_of_leaves_is_read_as_the_walk_reads_it() {
    Python::attach(|py| {
        let module = PyModule::from_code(py, LEAF_VALUES, c"leaf_values.py", c"leaf_values")
            .expect("the corpus compiles");
        let pool: Vec<Py<PyAny>> = module
            .getattr("OPERANDS")
            .expect("the operands")
            .try_iter()
            .expect("a list")
            .map(|operand| operand.expect("an operand").unbind())
            .collect();
        let items = documents();
        for leaf in leaves() {
            let list = Schema::list(SeqShape::homogeneous(leaf));
            let walk = (&list, &[][..], &pool[..]);
            let (read, walked) = read_and_walked(py, &list, &[], &pool);
            let all = format!("[{}]", items.join(", "));
            for text in items.iter().map(|item| format!("[{item}]")).chain([all]) {
                let document = JsonValue::parse(text.as_bytes(), false).expect("a document");
                for mode in [WalkMode::Fast, WalkMode::Settle] {
                    assert_eq!(
                        parsed_in(&read, walk, py, &document, mode),
                        parsed_in(&walked, walk, py, &document, mode),
                        "{list:?} at {text} in {mode:?}"
                    );
                }
            }
        }
    });
}

/// Every element [`Bounded`] reads: the meets of [`bounded_meets`], and one refinement of
/// each kind by its bounds, a pattern among them.
fn bounded_elements() -> Vec<Schema> {
    let at = OperandIx::new;
    let word = || Constraint::Regex("[a-cx]+|é".into());
    let mut elements = bounded_meets();
    elements.extend([
        refined_by(Schema::Int, vec![Constraint::Ge(at(0))]),
        refined_by(
            Schema::Int,
            vec![Constraint::Gt(at(0)), Constraint::Lt(at(1))],
        ),
        refined_by(
            Schema::Float,
            vec![Constraint::Ge(at(0)), Constraint::Le(at(1))],
        ),
        refined_by(
            Schema::Str,
            vec![Constraint::MinLen(1), Constraint::MaxLen(2)],
        ),
        refined_by(Schema::Str, vec![word()]),
        refined_by(Schema::Str, vec![Constraint::MaxLen(2), word()]),
    ]);
    elements
}

/// A mapping of `str` keys to one scalar kind under bounds, read once for the mapping,
/// answers as the walk of a tuple of the same values ([`walked_one_by_one`]): the verdict,
/// the stop and the fatal signal, for a mapping of each value and of all of them, from
/// starts near the depth bound. A key that is no `str` refuses it.
#[test]
fn a_mapping_of_bounds_is_read_as_the_walk_reads_it() {
    Python::attach(|py| {
        let (values, pool) = meet_values(py, c"meet_values_mapped");
        let mut cases: Vec<Vec<&Bound<'_, PyAny>>> = values.iter().map(|v| vec![v]).collect();
        cases.push(values.iter().collect());
        for element in bounded_elements() {
            let clause = MapClause {
                key: Schema::Str,
                value: element.clone(),
            };
            let mapping = Schema::keyed_map(Vec::new(), vec![clause]);
            let tuple = Schema::tuple(walked_one_by_one(&element));
            let read = build_index(py, &mapping, &[], &pool);
            let walked = build_index(py, &tuple, &[], &pool);
            let keyed = evaluate(py, "{1: 1}");
            for mode in [WalkMode::Fast, WalkMode::Settle] {
                let answer = |index: &ValidatorIndex,
                              schema: &Schema,
                              value: &Bound<'_, PyAny>,
                              depth: usize| {
                    let walk = walked_in(index, (schema, &[], &pool), value, (depth, 0), mode);
                    (walk.0, walk.1, walk.3, walk.4)
                };
                assert!(
                    !answer(&read, &mapping, &keyed, 0).0,
                    "{element:?} by an int"
                );
                for case in &cases {
                    let map = PyDict::new(py);
                    for (at, value) in case.iter().enumerate() {
                        map.set_item(format!("k{at}"), value).expect("a key");
                    }
                    let held = PyTuple::new(py, case).expect("a tuple").into_any();
                    for depth in std::iter::once(0).chain(MAX_WALK_DEPTH - 5..=MAX_WALK_DEPTH) {
                        assert_eq!(
                            answer(&read, &mapping, map.as_any(), depth),
                            answer(&walked, &tuple, &held, depth),
                            "{element:?} at {map:?} from {depth} in {mode:?}"
                        );
                    }
                }
            }
        }
    });
}

/// An object past `SMALL_OBJECT`, whose every key holds `first` but `k0`, repeated to hold
/// `last`: the document's value there is the last alone.
fn repeating(first: &str, last: &str) -> String {
    let keys = (0..SMALL_OBJECT).map(|at| format!("\"k{at}\": {first}"));
    let keys: Vec<String> = keys.collect();
    format!("{{{}, \"k0\": {last}}}", keys.join(", "))
}

/// A parsed number or text is compared with its bounds where it lies, and answers as the
/// object `json.loads` builds from it: alone, in an array, in an object, and with every
/// other one, for the bounds one range holds and for those it does not.
#[test]
fn a_parsed_value_under_bounds_answers_as_the_object_it_loads_to() {
    Python::attach(|py| {
        let (_, pool) = meet_values(py, c"meet_values_parsed");
        let at = OperandIx::new;
        let mut elements = bounded_elements();
        elements.extend([
            refined_by(Schema::ANYTHING, vec![Constraint::Ge(at(0))]),
            refined_by(Schema::ANYTHING, vec![Constraint::MinLen(1)]),
            // A bound with a subclass's operand, and a step, are asked of the object.
            refined_by(Schema::Int, vec![Constraint::Le(at(2))]),
            refined_by(
                Schema::Int,
                vec![Constraint::Ge(at(0)), Constraint::MultipleOf(at(1))],
            ),
            Schema::Union(
                vec![
                    refined_by(Schema::Int, vec![Constraint::Lt(at(1))]),
                    refined_by(Schema::Str, vec![Constraint::MaxLen(1)]),
                ]
                .into(),
            ),
        ]);
        let mut items = documents();
        items.extend(
            [
                "\"é\"",
                "\"ab\"",
                "\"abc\"",
                "\"𝄞𝄞\"",
                "4",
                "4.0",
                "4.5",
                "-1",
            ]
            .map(String::from),
        );
        let loads = py
            .import("json")
            .and_then(|json| json.getattr("loads"))
            .expect("loads");
        for element in &elements {
            let array = Schema::list(SeqShape::homogeneous(element.clone()));
            let object = Schema::keyed_map(
                Vec::new(),
                vec![MapClause {
                    key: Schema::Str,
                    value: element.clone(),
                }],
            );
            // One index a schema: each builds the pattern's program.
            let index = |schema: &Schema| build_index(py, schema, &[], &pool);
            let indexes = [index(element), index(&array), index(&object)];
            let [alone, listed, mapped] = &indexes;
            let holds = |value: &Bound<'_, PyAny>| {
                walk_over((element, alone), &Value::Py(value), &pool, WalkMode::Fast).0
            };
            for item in &items {
                let expected = loads
                    .call1((item,))
                    .map(|value| holds(&value))
                    .expect("a document");
                let of_all = |others: &str| {
                    let other = loads.call1((others,)).expect("a document");
                    expected && holds(&other)
                };
                let mut texts = vec![
                    ((element, alone), item.clone(), expected),
                    ((&array, listed), format!("[{item}]"), expected),
                    ((&object, mapped), format!("{{\"k\": {item}}}"), expected),
                    ((&object, mapped), repeating(item, item), expected),
                ];
                for other in ["1", "0.5", "\"ab\""] {
                    let replaced = format!("{{\"k0\": {item}, {}", &repeating(other, other)[1..]);
                    let other_holds = loads
                        .call1((other,))
                        .map(|value| holds(&value))
                        .expect("a document");
                    texts.push(((&object, mapped), replaced, other_holds));
                    texts.push(((&object, mapped), repeating(other, item), of_all(other)));
                    texts.push((
                        (&array, listed),
                        format!("[{other}, {item}]"),
                        of_all(other),
                    ));
                }
                for (schema, text, expected) in &texts {
                    let document = JsonValue::parse(text.as_bytes(), false).expect("a document");
                    for mode in [WalkMode::Fast, WalkMode::Explain] {
                        let document = Value::Json(py, &document);
                        let (admitted, report) = walk_over(*schema, &document, &pool, mode);
                        let case = format!("{:?} at {text} in {mode:?}", schema.0);
                        assert_eq!(admitted, *expected, "{case}");
                        // A refusal is reported where the walk explains.
                        let is_reported = mode == WalkMode::Explain && !admitted;
                        assert_eq!(!report.is_empty(), is_reported, "{case}");
                    }
                }
            }
        }
    });
}

/// A number or a text the bounds' one range answers builds no object, and an array and a
/// mapping are read by it where the three levels to the kind's type test are free below
/// them.
#[test]
fn bounds_are_read_once_where_their_levels_are_free() {
    use super::scalar::Bounded;
    Python::attach(|py| {
        let (_, pool) = meet_values(py, c"meet_values_once");
        for element in bounded_elements() {
            let index = build_index(py, &element, &[], &pool);
            let state = WalkState::new();
            let ctx = Ctx {
                pool: &pool,
                defs: &[],
                index: &index,
                state: &state,
                mode: WalkMode::Fast,
            };
            for depth in [0, MAX_WALK_DEPTH - 3, MAX_WALK_DEPTH - 2] {
                state.depth.set(depth);
                let read = Bounded::of_element(&element, ctx, py);
                assert_eq!(
                    read.is_some(),
                    depth < MAX_WALK_DEPTH - 2,
                    "{element:?} from {depth}"
                );
                let Some(read) = read else { continue };
                let answered = [
                    JsonValue::Int(1),
                    JsonValue::Float(0.5),
                    JsonValue::Str("ab".into()),
                ]
                .iter()
                .filter(|item| read.admits_parsed(item).is_some())
                .count();
                assert_eq!(answered, 1, "{element:?} reads its own kind");
                let answered = ["1", "0.5", "'ab'"]
                    .iter()
                    .filter(|source| read.admits(&evaluate(py, source)).is_some())
                    .count();
                assert_eq!(answered, 1, "{element:?} reads an object of its kind");
            }
        }
        // A kind no range reads, and a refinement of no one kind.
        let bytes = refined_by(Schema::Bytes, vec![Constraint::MinLen(1)]);
        let top = refined_by(Schema::ANYTHING, vec![Constraint::MinLen(1)]);
        let index = ValidatorIndex::default();
        let state = WalkState::new();
        let ctx = Ctx {
            pool: &pool,
            defs: &[],
            index: &index,
            state: &state,
            mode: WalkMode::Fast,
        };
        for element in [bytes, top, Schema::Int] {
            assert!(
                Bounded::of_element(&element, ctx, py).is_none(),
                "{element:?}"
            );
        }
    });
}

/// A list of strings under length bounds alone reads each exact `str`'s length
/// against the bounds' range, and answers as the walk of a tuple of the same
/// elements does, element by element: every pair of bounds around the lengths
/// of the corpus, a lone surrogate and a character past the basic plane, which
/// count one each, a subclass whose `__len__` lies, which the walk counts by
/// its storage, and values of other types.
#[test]
fn a_list_of_bounded_strings_reads_as_the_bounds_read_it() {
    Python::attach(|py| {
        let module = PyModule::from_code(
            py,
            c"class Lying(str):\n\
              \x20   def __len__(self):\n\
              \x20       return 99\n\
              VALUES = ['', 'a', 'ab', 'abc', 'abcd', '\\ud800', '\\U0001F600', 'e\\u0301',\n\
              \x20         Lying('ab'), Lying(''), b'ab', 2, None, ['ab']]\n",
            c"bounded_strings.py",
            c"bounded_strings",
        )
        .expect("the corpus compiles");
        let values: Vec<Bound<'_, PyAny>> = module
            .getattr("VALUES")
            .expect("the corpus")
            .try_iter()
            .expect("a list")
            .map(|item| item.expect("an element"))
            .collect();
        let mut read = vec![vec![Constraint::Regex(".*".into())]];
        for least in 0..4 {
            read.push(vec![Constraint::MinLen(least)]);
            read.push(vec![Constraint::MaxLen(least)]);
            for most in 0..4 {
                read.push(vec![Constraint::MinLen(least), Constraint::MaxLen(most)]);
            }
        }
        for constraints in read {
            let element = Schema::Refine {
                base: Arc::new(Schema::Str),
                constraints: constraints.into(),
            };
            let list = Schema::list(SeqShape::homogeneous(element.clone()));
            let tuple = Schema::tuple(SeqShape::homogeneous(element));
            for value in &values {
                let listed = PyList::new(py, [value]).expect("a list").into_any();
                let tupled = PyTuple::new(py, [value]).expect("a tuple").into_any();
                assert_eq!(
                    decide(py, &list, &listed, &[], &[]),
                    decide(py, &tuple, &tupled, &[], &[]),
                    "{list:?} and {tuple:?} part over {value:?}"
                );
            }
            let mixed = PyList::new(py, &values).expect("a list").into_any();
            let tupled = PyTuple::new(py, &values).expect("a tuple").into_any();
            assert_eq!(
                decide(py, &list, &mixed, &[], &[]),
                decide(py, &tuple, &tupled, &[], &[]),
                "{list:?} and {tuple:?} part over the corpus"
            );
        }
    });
}

/// A list of strings under one pattern and length bounds reads each exact
/// `str`'s text against the pattern its index compiled, and answers as the walk
/// of a tuple of the same elements does, element by element: a pattern alone and
/// beside every pair of bounds around the corpus's lengths, a lone surrogate,
/// which has no text to match, a character past the basic plane, a subclass
/// whose `__len__` lies, and values of other types; and two patterns, or a
/// pattern beside a bound of another kind, which the element's own check reads.
#[test]
fn a_list_of_patterned_strings_reads_as_its_constraints_read_it() {
    Python::attach(|py| {
        let module = PyModule::from_code(
            py,
            c"class Lying(str):\n\
              \x20   def __len__(self):\n\
              \x20       return 99\n\
              VALUES = ['', 'a', 'ab', 'abc', 'abd', 'b', '\\ud800', '\\U0001F600', 'a\\U0001F600',\n\
              \x20         Lying('ab'), Lying('x'), b'ab', 2, None, ['ab']]\n",
            c"patterned_strings.py",
            c"patterned_strings",
        )
        .expect("the corpus compiles");
        let values: Vec<Bound<'_, PyAny>> = module
            .getattr("VALUES")
            .expect("the corpus")
            .try_iter()
            .expect("a list")
            .map(|item| item.expect("an element"))
            .collect();
        let mut read = vec![
            vec![
                Constraint::Regex("a.*".into()),
                Constraint::Regex(".*b".into()),
            ],
            vec![
                Constraint::Regex("a.*".into()),
                Constraint::Ge(OperandIx::new(0)),
            ],
        ];
        for pattern in ["a.*", "[ab]+", ".", "", "\\p{Emoji}*a?"] {
            read.push(vec![Constraint::Regex(pattern.into())]);
            for least in 0..4 {
                read.push(vec![
                    Constraint::MinLen(least),
                    Constraint::Regex(pattern.into()),
                ]);
                read.push(vec![
                    Constraint::Regex(pattern.into()),
                    Constraint::MaxLen(least),
                ]);
                for most in 0..4 {
                    read.push(vec![
                        Constraint::MinLen(least),
                        Constraint::Regex(pattern.into()),
                        Constraint::MaxLen(most),
                    ]);
                }
            }
        }
        let pool = [PyString::new(py, "a").into_any().unbind()];
        for constraints in read {
            let element = Schema::Refine {
                base: Arc::new(Schema::Str),
                constraints: constraints.into(),
            };
            let list = Schema::list(SeqShape::homogeneous(element.clone()));
            let tuple = Schema::tuple(SeqShape::homogeneous(element));
            for value in &values {
                let listed = PyList::new(py, [value]).expect("a list").into_any();
                let tupled = PyTuple::new(py, [value]).expect("a tuple").into_any();
                assert_eq!(
                    decide(py, &list, &listed, &pool, &[]),
                    decide(py, &tuple, &tupled, &pool, &[]),
                    "{list:?} and {tuple:?} part over {value:?}"
                );
            }
            let mixed = PyList::new(py, &values).expect("a list").into_any();
            let tupled = PyTuple::new(py, &values).expect("a tuple").into_any();
            assert_eq!(
                decide(py, &list, &mixed, &pool, &[]),
                decide(py, &tuple, &tupled, &pool, &[]),
                "{list:?} and {tuple:?} part over the corpus"
            );
        }
    });
}

/// A mapping whose keys a pattern narrows reads an exact `str` key's text
/// against the program its index compiled, and answers as the scan does, which
/// the explaining walk's verdict is, since the reading declines a walk that
/// explains: each key of the patterned list's corpus that a dict can hold,
/// under a pattern alone and beside bounds around the corpus's lengths, with a
/// value its type test admits and one it refuses, alone and all in one dict;
/// and two patterns, or a pattern beside a bound of another kind, which the
/// scan reads. A key belongs exactly where the list's element reading admits
/// it.
#[test]
fn a_mapping_of_patterned_keys_reads_as_its_scan_reads_it() {
    Python::attach(|py| {
        let module = PyModule::from_code(
            py,
            c"class Lying(str):\n\
              \x20   def __len__(self):\n\
              \x20       return 99\n\
              KEYS = ['', 'a', 'ab', 'abc', 'abd', 'b', '\\ud800', '\\U0001F600', 'a\\U0001F600',\n\
              \x20       Lying('ab'), Lying('x'), b'ab', 2, None]\n",
            c"patterned_keys.py",
            c"patterned_keys",
        )
        .expect("the corpus compiles");
        let keys: Vec<Bound<'_, PyAny>> = module
            .getattr("KEYS")
            .expect("the corpus")
            .try_iter()
            .expect("a list")
            .map(|item| item.expect("a key"))
            .collect();
        let mut read = vec![
            vec![
                Constraint::Regex("a.*".into()),
                Constraint::Regex(".*b".into()),
            ],
            vec![
                Constraint::Regex("a.*".into()),
                Constraint::Ge(OperandIx::new(0)),
            ],
        ];
        for pattern in ["a.*", "[ab]+", "", "\\p{Emoji}*a?"] {
            read.push(vec![Constraint::Regex(pattern.into())]);
            for least in 0..3 {
                for most in 1..4 {
                    read.push(vec![
                        Constraint::MinLen(least),
                        Constraint::Regex(pattern.into()),
                        Constraint::MaxLen(most),
                    ]);
                }
            }
        }
        let pool = [PyString::new(py, "a").into_any().unbind()];
        let one = PyInt::new(py, 1i64).into_any();
        let text = PyString::new(py, "x").into_any();
        for constraints in read {
            let narrowed = Schema::Refine {
                base: Arc::new(Schema::Str),
                constraints: constraints.into(),
            };
            let list = Schema::list(SeqShape::homogeneous(narrowed.clone()));
            let mapping = Schema::mapping(MapClause {
                key: narrowed,
                value: Schema::Int,
            });
            let whole = PyDict::new(py);
            for key in &keys {
                let listed = PyList::new(py, [key]).expect("a list").into_any();
                let admitted = decide(py, &list, &listed, &pool, &[]);
                for (value, held) in [(&one, admitted), (&text, false)] {
                    let dict = PyDict::new(py);
                    dict.set_item(key, value).expect("every key hashes");
                    assert_eq!(
                        decide(py, &mapping, dict.as_any(), &pool, &[]),
                        held,
                        "{mapping:?} over {key:?}: {value:?}"
                    );
                }
                whole.set_item(key, &one).expect("every key hashes");
            }
            let every = keys.iter().all(|key| {
                let listed = PyList::new(py, [key]).expect("a list").into_any();
                decide(py, &list, &listed, &pool, &[])
            });
            assert_eq!(
                decide(py, &mapping, whole.as_any(), &pool, &[]),
                every,
                "{mapping:?} over the corpus"
            );
        }
    });
}

/// A mapping whose keys a pattern narrows is read apart only where the two
/// levels a key's check takes are free, and at the walk's bound the fast walk
/// refuses it where the scan does: the mapping at each depth from three levels
/// short of the bound, which leaves a key its two, to the bound itself, read
/// fast and explaining.
#[test]
fn a_mapping_of_patterned_keys_is_refused_at_the_bound_as_its_scan_is() {
    Python::attach(|py| {
        let pool = [PyString::new(py, "a").into_any().unbind()];
        let mapping = Schema::mapping(MapClause {
            key: Schema::Refine {
                base: Arc::new(Schema::Str),
                constraints: vec![Constraint::Regex("a.*".into())].into(),
            },
            value: Schema::Int,
        });
        let index = build_index(py, &mapping, &[], &pool);
        let dict = PyDict::new(py);
        dict.set_item("ab", 1).expect("a str key hashes");
        for depth in MAX_WALK_DEPTH - 3..=MAX_WALK_DEPTH {
            let verdict = |mode| {
                let state = WalkState::new();
                state.depth.set(depth);
                let ctx = Ctx {
                    pool: &pool,
                    defs: &[],
                    index: &index,
                    state: &state,
                    mode,
                };
                member(
                    &mapping,
                    &Value::Py(dict.as_any()),
                    &mut Frame::new(&mut Vec::new(), &mut Vec::new(), ctx),
                )
            };
            assert_eq!(
                verdict(WalkMode::Fast),
                verdict(WalkMode::Explain),
                "at {depth}"
            );
            assert_eq!(
                verdict(WalkMode::Fast),
                depth + 3 <= MAX_WALK_DEPTH,
                "at {depth}"
            );
        }
    });
}

/// The pattern's reading takes one pattern its index holds and length bounds,
/// and a string's text is read off an exact `str` holding no lone surrogate.
#[test]
fn a_pattern_range_is_the_one_pattern_and_the_lengths() {
    use super::scalar::{exact_text, pattern_range};
    Python::attach(|py| {
        // Each refinement read with the index its own schema builds, or with
        // none, the index the relation oracle walks with.
        let range = |constraints: Vec<Constraint>, indexed: bool| {
            let element = Schema::Refine {
                base: Arc::new(Schema::Str),
                constraints: constraints.into(),
            };
            let index = build_index(py, if indexed { &element } else { &Schema::Str }, &[], &[]);
            let state = WalkState::new();
            let ctx = Ctx {
                pool: &[],
                defs: &[],
                index: &index,
                state: &state,
                mode: WalkMode::Fast,
            };
            let Schema::Refine { constraints, .. } = &element else {
                unreachable!("a refinement")
            };
            pattern_range(constraints, &ctx).map(|(program, range)| (program.is_match("aa"), range))
        };
        let pattern = |text: &str| Constraint::Regex(text.into());
        assert_eq!(
            range(vec![pattern("a+")], true),
            Some((true, (0, usize::MAX)))
        );
        assert_eq!(
            range(vec![pattern("b+")], true),
            Some((false, (0, usize::MAX)))
        );
        assert_eq!(
            range(
                vec![
                    Constraint::MinLen(2),
                    pattern("a+"),
                    Constraint::MaxLen(4),
                    Constraint::MinLen(3)
                ],
                true
            ),
            Some((true, (3, 4)))
        );
        assert_eq!(range(vec![pattern("a+"), pattern("b+")], true), None);
        assert_eq!(
            range(vec![pattern("a+"), Constraint::Ge(OperandIx::new(0))], true),
            None
        );
        assert_eq!(range(vec![Constraint::MinLen(1)], true), None);
        assert_eq!(range(vec![pattern("a+")], false), None);
        let text = |source: &str| exact_text(&evaluate(py, source)).map(str::to_owned);
        assert_eq!(text("'abc'").as_deref(), Some("abc"));
        assert_eq!(text("'\\U0001F600'").as_deref(), Some("\u{1F600}"));
        assert_eq!(text("'\\ud800'"), None);
        assert_eq!(text("type('S', (str,), {})('ab')"), None);
        assert_eq!(text("b'ab'"), None);
        assert_eq!(text("2"), None);
    });
}

/// The range takes length bounds alone, and a string's length is read off an
/// exact `str` alone, a code point a unit.
#[test]
fn a_length_range_is_the_bounds_a_string_holds() {
    use super::scalar::{exact_text_length, length_range};
    Python::attach(|py| {
        assert_eq!(length_range(&[]), Some((0, usize::MAX)));
        assert_eq!(
            length_range(&[
                Constraint::MinLen(2),
                Constraint::MaxLen(5),
                Constraint::MinLen(3)
            ]),
            Some((3, 5))
        );
        assert_eq!(
            length_range(&[Constraint::MaxLen(5), Constraint::MaxLen(4)]),
            Some((0, 4))
        );
        assert_eq!(length_range(&[Constraint::Regex(".*".into())]), None);
        assert_eq!(
            length_range(&[Constraint::MinLen(1), Constraint::Ge(OperandIx::new(0))]),
            None
        );
        let length = |source: &str| exact_text_length(&evaluate(py, source));
        assert_eq!(length("'abc'"), Some(3));
        assert_eq!(length("'\\ud800'"), Some(1));
        assert_eq!(length("'\\U0001F600'"), Some(1));
        assert_eq!(length("type('S', (str,), {})('ab')"), None);
        assert_eq!(length("b'ab'"), None);
        assert_eq!(length("2"), None);
    });
}

/// A value's exact type is read off its type alone, a subclass being none, and
/// a leaf's plan decides each type the leaf does not read the number of and
/// leaves the number's test for the rest: JSON Schema's `integer` admits every
/// `int`, no `bool`, and a `float` with no fraction, read alike off a value and
/// off a parsed one, and an integer past a word is the walk's where a bound
/// reads it.
#[test]
fn a_leaf_is_decided_by_its_type_and_its_number() {
    use super::scalar::{exact_of, json_leaf_admits, leaf_admits};
    Python::attach(|py| {
        let module = PyModule::from_code(py, LEAF_VALUES, c"leaf_values.py", c"leaf_values")
            .expect("the corpus compiles");
        let pool: Vec<Py<PyAny>> = module
            .getattr("OPERANDS")
            .expect("the operands")
            .try_iter()
            .expect("a list")
            .map(|operand| operand.expect("an operand").unbind())
            .collect();
        let exact = |source: &str| exact_of(&evaluate(py, source));
        for (source, want) in [
            ("None", Some(Exact::None)),
            ("True", Some(Exact::Bool)),
            ("1", Some(Exact::Int)),
            ("1.5", Some(Exact::Float)),
            ("'x'", Some(Exact::Str)),
            ("b'x'", Some(Exact::Bytes)),
            ("[1]", Some(Exact::List)),
            ("{1: 2}", Some(Exact::Dict)),
            ("(1,)", None),
            ("type('I', (int,), {})(1)", None),
        ] {
            assert_eq!(exact(source), want, "{source}");
        }
        let leaves = leaves();
        let plan_of = |leaf: &Schema| {
            let list = Schema::list(SeqShape::homogeneous(leaf.clone()));
            let index = build_index(py, &list, &[], &pool);
            let Schema::Seq { shape, .. } = &list else {
                unreachable!("a list")
            };
            let element = shape.tail.as_deref().expect("a tail");
            let decided =
                Exact::ALL.map(|exact| index.leaf(element).expect("a leaf").decided(exact));
            let read = |source: &str| {
                let value = evaluate(py, source);
                let plan = index.leaf(element).expect("a leaf");
                leaf_admits(plan, &value, exact_of(&value).expect("an exact type"))
            };
            let parsed = |text: &str| {
                let document = JsonValue::parse(text.as_bytes(), false).expect("a document");
                json_leaf_admits(index.leaf(element).expect("a leaf"), &document)
            };
            (
                decided,
                ["1", "True", "2.0", "2.5", "None", "2 ** 70"].map(read),
                ["1", "true", "2.0", "2.5", "null", "1180591620717411303424"].map(parsed),
            )
        };
        let (decided, read, parsed) = plan_of(&leaves[0]);
        assert_eq!(
            decided,
            [
                Some(false),
                Some(false),
                Some(true),
                None,
                Some(false),
                Some(false),
                Some(false),
                Some(false)
            ]
        );
        let integer = [
            Some(true),
            Some(false),
            Some(true),
            Some(false),
            Some(false),
            Some(true),
        ];
        assert_eq!((read, parsed), (integer, integer));
        // An `int` from 1 or `None` reads an `int`'s number, and a `bool`'s, and
        // leaves an integer past a word to the walk.
        let (decided, read, parsed) = plan_of(&leaves[5]);
        assert_eq!(decided[2], None);
        let from_one = [
            Some(true),
            Some(true),
            Some(false),
            Some(false),
            Some(true),
            None,
        ];
        assert_eq!((read, parsed), (from_one, from_one));
    });
}

/// A float meets the standard library's `Decimal` bound as the `Decimal` it
/// equals, so a `FloatOperation` trap in the thread's context moves no answer:
/// through a built index, which marks the operand, and through the empty index
/// a transient probe walks with, which asks the operand itself.
#[test]
fn a_float_meets_a_decimal_bound_as_the_decimal_it_equals() {
    Python::attach(|py| {
        let decimal = py.import("decimal").unwrap();
        let quarter = decimal
            .getattr("Decimal")
            .unwrap()
            .call1(("0.25",))
            .unwrap()
            .unbind();
        let pool = vec![quarter];
        let schema = Schema::Refine {
            base: Arc::new(Schema::Float),
            constraints: vec![Constraint::Ge(OperandIx::new(0))].into(),
        };
        let unindexed = |value: &Bound<'_, PyAny>| {
            let index = ValidatorIndex::default();
            let state = WalkState::new();
            let ctx = Ctx {
                pool: &pool,
                defs: &[],
                index: &index,
                state: &state,
                mode: WalkMode::Fast,
            };
            member(
                &schema,
                &Value::Py(value),
                &mut Frame::new(&mut Vec::new(), &mut Vec::new(), ctx),
            )
        };
        let context = decimal.call_method0("localcontext").unwrap();
        let trapped = context.call_method0("__enter__").unwrap();
        trapped
            .getattr("traps")
            .unwrap()
            .set_item(decimal.getattr("FloatOperation").unwrap(), true)
            .unwrap();
        for (value, expected) in [(0.75, true), (0.25, true), (0.1, false)] {
            let float = PyFloat::new(py, value).into_any();
            assert_eq!(
                holds(py, &schema, &float, &pool, &[]),
                expected,
                "{value}, indexed"
            );
            assert_eq!(unindexed(&float), expected, "{value}, unindexed");
        }
        context
            .call_method1("__exit__", (py.None(), py.None(), py.None()))
            .unwrap();
    });
}

/// The index marks an order bound's operand as the standard library's `Decimal`
/// exactly where it is one, as derived where its class derives from any builtin
/// kind, and as plain otherwise, and holds nothing of a slot past the last an
/// order bound reads, which the walk asks itself.
#[test]
fn an_order_bounds_operand_is_marked_by_what_its_class_is() {
    Python::attach(|py| {
        let pool = vec![
            evaluate(py, "__import__('decimal').Decimal('0.25')").unbind(),
            evaluate(py, "__import__('fractions').Fraction(1, 4)").unbind(),
            evaluate(py, "2 ** 64").unbind(),
            evaluate(py, "1.0").unbind(),
            evaluate(py, "'unread'").unbind(),
        ];
        let at = OperandIx::new;
        let schema = Schema::Refine {
            base: Arc::new(Schema::Float),
            constraints: vec![
                Constraint::Ge(at(0)),
                Constraint::Gt(at(1)),
                Constraint::Le(at(2)),
                Constraint::Lt(at(3)),
            ]
            .into(),
        };
        let index = build_index(py, &schema, &[], &pool);
        assert_eq!(index.operand(0), Some(BoundOperand::Decimal));
        assert_eq!(index.operand(1), Some(BoundOperand::Plain));
        assert_eq!(index.operand(2), Some(BoundOperand::Plain));
        assert_eq!(index.operand(3), Some(BoundOperand::Plain));
        assert_eq!(index.operand(4), None);
        assert_eq!(index.float_operand(3), Some(1.0));
        assert_eq!(index.float_operand(0), None);
        // A float under each bound compares as Python compares it outside any
        // context: the `Fraction` and the integer past `2 ** 53` as they stand.
        for (value, expected) in [(0.5, true), (0.25, false), (2.0_f64.powi(65), false)] {
            let float = PyFloat::new(py, value).into_any();
            assert_eq!(holds(py, &schema, &float, &pool, &[]), expected, "{value}");
        }
    });
}

/// A bound's operand is marked derived for a subclass of every builtin kind, and
/// plain for a value of each builtin itself, `bool` and `None` among them, and
/// for a class deriving from none.
#[test]
fn an_operand_of_a_builtins_subclass_is_marked_derived() {
    Python::attach(|py| {
        let marked = |source: &str| {
            let pool = vec![evaluate(py, source).unbind()];
            let schema = refined_by(Schema::ANYTHING, vec![Constraint::Ge(OperandIx::new(0))]);
            build_index(py, &schema, &[], &pool).operand(0)
        };
        for (builtin, value) in [
            ("int", "5"),
            ("float", "1.5"),
            ("str", "'a'"),
            ("bytes", "b'a'"),
            ("list", "[1]"),
            ("tuple", "(1,)"),
            ("set", "{1}"),
            ("frozenset", "frozenset({1})"),
            ("dict", "{'a': 1}"),
        ] {
            assert_eq!(marked(value), Some(BoundOperand::Plain), "{value}");
            let own = format!("type('Own', ({builtin},), {{}})({value})");
            assert_eq!(marked(&own), Some(BoundOperand::Derived), "{own}");
        }
        for value in ["True", "None", "1j", "type('Own', (), {})()"] {
            assert_eq!(marked(value), Some(BoundOperand::Plain), "{value}");
        }
    });
}

/// A level refused at the walk's own bound says how deep the bound is, and how
/// deep into the value it ran out, in the report an explaining walk writes: two
/// levels of the value under a key entered, which is no level.
#[test]
fn a_level_refused_at_the_bound_names_the_bound() {
    Python::attach(|py| {
        let index = build_index(py, &Schema::Int, &[], &[]);
        let state = WalkState::new();
        let ctx = Ctx {
            pool: &[],
            defs: &[],
            index: &index,
            state: &state,
            mode: WalkMode::explaining(usize::MAX),
        };
        state.depth.set(MAX_WALK_DEPTH);
        let value = PyInt::new(py, 1).into_any();
        let mut path = vec![
            PathSegment::Index(0),
            PathSegment::Entered,
            PathSegment::Index(1),
        ];
        let mut out = Vec::new();
        let admitted = member(
            &Schema::Int,
            &Value::Py(&value),
            &mut Frame::new(&mut path, &mut out, ctx),
        );
        assert!(!admitted);
        let labels: Vec<_> = out.iter().map(|v| (v.code, v.expected.as_str())).collect();
        assert_eq!(
            labels,
            [(
                "recursion_limit",
                "a value the walk checks within 384 levels of descent, which run out 2 \
                 levels into the value"
            )]
        );
    });
}

/// A list of floats under order bounds reads each element as the element read
/// alone does: the range the bounds make, open or closed at each end, answers
/// what each bound's comparison answers, over every pair of bounds -- two at one
/// operand among them, where one end is open and the other closed -- and every
/// value of the corpus, alone in a list and all together.
#[test]
fn a_list_of_floats_under_bounds_reads_as_each_element_reads() {
    Python::attach(|py| {
        let module = PyModule::from_code(
            py,
            c"TOP = 2 ** 53\n\
              NAN = float('nan')\n\
              INF = float('inf')\n\
              OPERANDS = [0.0, -0.0, 1.5, -1.5, INF, -INF, 0, 2, TOP, TOP + 1]\n\
              VALUES = [0.0, -0.0, 1.0, 1.5, 2.0, -1.5, NAN, INF, -INF, 5e-324,\n\
              \x20         float(TOP), 1, True, 'x']\n",
            c"float_ranges.py",
            c"float_ranges",
        )
        .expect("the corpus compiles");
        let list_of = |name: &str| -> Vec<Bound<'_, PyAny>> {
            module
                .getattr(name)
                .expect("the corpus")
                .try_iter()
                .expect("a list")
                .map(|item| item.expect("an element"))
                .collect()
        };
        let operands = list_of("OPERANDS");
        let values = list_of("VALUES");
        let pool: Vec<Py<PyAny>> = operands.iter().map(|o| o.clone().unbind()).collect();
        let bounds: Vec<Constraint> = (0..operands.len())
            .flat_map(|at| {
                let at = OperandIx::new(at);
                [
                    Constraint::Ge(at),
                    Constraint::Gt(at),
                    Constraint::Le(at),
                    Constraint::Lt(at),
                ]
            })
            .collect();
        for first in &bounds {
            for second in &bounds {
                let element = Schema::Refine {
                    base: Arc::new(Schema::Float),
                    constraints: vec![first.clone(), second.clone()].into(),
                };
                let listed = Schema::list(SeqShape::homogeneous(element.clone()));
                let mut every = true;
                for value in &values {
                    let alone = decide(py, &element, value, &pool, &[]);
                    every &= alone;
                    let one = PyList::new(py, [value]).expect("a list").into_any();
                    assert_eq!(
                        decide(py, &listed, &one, &pool, &[]),
                        alone,
                        "[{value:?}] under {first:?} and {second:?}"
                    );
                }
                let all = PyList::new(py, &values).expect("a list").into_any();
                assert_eq!(
                    decide(py, &listed, &all, &pool, &[]),
                    every,
                    "the corpus under {first:?} and {second:?}"
                );
            }
        }
    });
}

/// Order bounds whose operands the index holds as floats are one interval of
/// floats, each end open or closed, read once for a list; a bound it holds no
/// float for, and any other constraint, decline the interval to the comparisons.
#[test]
fn order_bounds_the_index_holds_as_floats_are_one_interval() {
    Python::attach(|py| {
        let pool = vec![
            PyFloat::new(py, 1.5).into_any().unbind(),
            evaluate(py, "2").unbind(),
            evaluate(py, "__import__('decimal').Decimal('0.5')").unbind(),
        ];
        let at = OperandIx::new;
        let schema = Schema::Refine {
            base: Arc::new(Schema::Float),
            constraints: vec![
                Constraint::Ge(at(0)),
                Constraint::Lt(at(1)),
                Constraint::Gt(at(2)),
            ]
            .into(),
        };
        let index = build_index(py, &schema, &[], &pool);
        let state = WalkState::new();
        let ctx = Ctx {
            pool: &pool,
            defs: &[],
            index: &index,
            state: &state,
            mode: WalkMode::Fast,
        };
        let holds = |constraints: &[Constraint], number: f64| {
            float_range(constraints, ctx).map(|range| range.holds(number))
        };
        assert_eq!(holds(&[Constraint::Ge(at(0))], 1.5), Some(true));
        assert_eq!(holds(&[Constraint::Ge(at(0))], 1.25), Some(false));
        assert_eq!(holds(&[Constraint::Gt(at(0))], 1.5), Some(false));
        assert_eq!(holds(&[Constraint::Gt(at(0))], 1.75), Some(true));
        assert_eq!(holds(&[Constraint::Le(at(1))], 2.0), Some(true));
        assert_eq!(holds(&[Constraint::Le(at(1))], 2.5), Some(false));
        assert_eq!(holds(&[Constraint::Lt(at(1))], 2.0), Some(false));
        assert_eq!(holds(&[Constraint::Lt(at(1))], 1.75), Some(true));
        let between = [Constraint::Ge(at(0)), Constraint::Lt(at(1))];
        assert_eq!(holds(&between, 1.5), Some(true));
        assert_eq!(holds(&between, 2.0), Some(false));
        assert_eq!(holds(&between, f64::NAN), Some(false));
        let open_and_closed = [Constraint::Ge(at(0)), Constraint::Gt(at(0))];
        assert_eq!(holds(&open_and_closed, 1.5), Some(false));
        assert_eq!(
            holds(&[Constraint::Gt(at(2))], 1.0),
            None,
            "a Decimal operand"
        );
        assert_eq!(holds(&[Constraint::MinLen(1)], 1.0), None, "a length bound");
    });
}
