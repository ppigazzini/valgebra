//! The walk's memo, driven through the real walk: it changes no answer and no
//! report, it walks a shared definition once per level, one that calls a
//! predicate too, it keeps no scalar its definition alone reads, and a value
//! nested past the bounds is refused by its stop, at a cost the bounds fix.

use std::sync::Arc;

use jiter::JsonValue;
use pyo3::types::{PyDict, PyList, PyModule, PyTuple};
use valgebra_core::{ClassIx, ConstIx, Constraint, DefIx, MapClause, PredIx, SeqShape};

use super::*;
use crate::check::memo::{
    Answer, Body, Memo, MemoPlan, PLANNED_DEFINITIONS, Room, UNARMED_MEETS, for_each_child, plan,
};
use crate::check::{WalkState, build_index};
use crate::codes::{RECURSION_LIMIT, RECURSION_LOOP};

/// A start no walk is deeper than: an answer kept with it is found by any.
const ANY_DEPTH: Room = Room {
    levels: usize::MAX,
    unfolded: usize::MAX,
};

/// What one walk answered, reported and met.
struct Walked {
    admitted: bool,
    violations: Vec<Violation>,
    entered: usize,
    stopped: Option<Code>,
    used: bool,
}

/// Walk `value` against `schema` in `mode`, with the memo the validator plans
/// or, where `remember` is false, with none.
fn walk(
    py: Python<'_>,
    schema: &Schema,
    value: &Bound<'_, PyAny>,
    at: (&[Py<PyAny>], &[Schema]),
    mode: WalkMode,
    remember: bool,
) -> Walked {
    let state = WalkState::new();
    walk_in(py, &state, schema, value, at, mode, remember)
}

/// [`walk`] in a state a test has placed: one whose trail holds definitions
/// already, so a shallow value meets the unfolding bound.
fn walk_in(
    py: Python<'_>,
    state: &WalkState,
    schema: &Schema,
    value: &Bound<'_, PyAny>,
    (pool, defs): (&[Py<PyAny>], &[Schema]),
    mode: WalkMode,
    remember: bool,
) -> Walked {
    let mut index = build_index(py, schema, defs, pool);
    if !remember {
        index.memo = MemoPlan::default();
    }
    let ctx = Ctx {
        pool,
        defs,
        index: &index,
        state,
        mode,
    };
    let mut violations = Vec::new();
    let admitted = member(
        schema,
        &Value::Py(value),
        &mut Frame::new(&mut Vec::new(), &mut violations, ctx),
    );
    Walked {
        admitted,
        violations,
        entered: state.memo.count(),
        stopped: state.signals.stopped.get(),
        used: state.memo.in_use(),
    }
}

/// A state whose walk begins with `levels` open and `unfolded` definitions on its trail.
fn begun_at((levels, unfolded): (usize, usize)) -> WalkState {
    let state = WalkState::new();
    state.depth.set(levels);
    for below in 0..unfolded {
        let _ = state
            .guard
            .borrow_mut()
            .enter((usize::MAX - below, usize::MAX));
    }
    state
}

fn reference() -> Schema {
    Schema::Ref(DefIx::new(0))
}

fn list_of(element: Schema) -> Schema {
    Schema::list(SeqShape::homogeneous(element))
}

fn union_of(members: Vec<Schema>) -> Schema {
    Schema::Union(members.into())
}

/// `T = int | list[str | T] | list[T]`, in the order the constructors write
/// it: two list branches read a list's element as `T`, and the first reaches
/// it a walk level deeper than the second.
fn two_lists() -> Vec<Schema> {
    vec![union_of(vec![
        Schema::Int,
        list_of(union_of(vec![Schema::Str, reference()])),
        list_of(reference()),
    ])]
}

/// `T = int | tuple[T, int] | tuple[T, str]`: two tuple branches read the
/// first element as `T`, and a value the second admits is walked by both.
fn two_tuples() -> Vec<Schema> {
    vec![union_of(vec![
        Schema::Int,
        Schema::tuple(SeqShape::fixed([reference(), Schema::Int])),
        Schema::tuple(SeqShape::fixed([reference(), Schema::Str])),
    ])]
}

/// `T = int | (list[T] & list[T | str])`: a meet's two members read one
/// element as `T`.
fn a_meet() -> Vec<Schema> {
    vec![union_of(vec![
        Schema::Int,
        Schema::Intersection(
            vec![
                list_of(reference()),
                list_of(union_of(vec![reference(), Schema::Str])),
            ]
            .into(),
        ),
    ])]
}

/// `T = int | {str: T, ~int: T | bytes}`: two clauses read one entry's value
/// as `T`.
fn two_clauses() -> Vec<Schema> {
    vec![union_of(vec![
        Schema::Int,
        Schema::KeyedMap {
            fields: Vec::new().into(),
            defaults: vec![
                MapClause {
                    key: Schema::Str,
                    value: reference(),
                },
                MapClause {
                    key: Schema::Int.complement(),
                    value: union_of(vec![reference(), Schema::Bytes]),
                },
            ]
            .into(),
        },
    ])]
}

/// `T = {~int: U, str: T | bytes}` with `U = T`: two clauses read a string
/// key's value as `T`, the first through a second definition.
fn through_an_alias() -> Vec<Schema> {
    vec![
        Schema::KeyedMap {
            fields: Vec::new().into(),
            defaults: vec![
                MapClause {
                    key: Schema::Int.complement(),
                    value: Schema::Ref(DefIx::new(1)),
                },
                MapClause {
                    key: Schema::Str,
                    value: union_of(vec![Schema::Bytes, reference()]),
                },
            ]
            .into(),
        },
        reference(),
    ]
}

/// `leaf` nested `depth` times by `wrap`.
fn nested<'py>(
    leaf: Bound<'py, PyAny>,
    depth: usize,
    wrap: impl Fn(Bound<'py, PyAny>) -> Bound<'py, PyAny>,
) -> Bound<'py, PyAny> {
    (0..depth).fold(leaf, |inner, _| wrap(inner))
}

fn in_a_list(inner: Bound<'_, PyAny>) -> Bound<'_, PyAny> {
    PyList::new(inner.py(), [inner]).expect("a list").into_any()
}

fn beside_text(inner: Bound<'_, PyAny>) -> Bound<'_, PyAny> {
    let text = "x".into_pyobject(inner.py()).expect("a str").into_any();
    PyTuple::new(inner.py(), [inner, text])
        .expect("a tuple")
        .into_any()
}

fn under_a_key(inner: Bound<'_, PyAny>) -> Bound<'_, PyAny> {
    let dict = PyDict::new(inner.py());
    dict.set_item("k", inner).expect("set_item");
    dict.into_any()
}

/// One way of nesting a value a level deeper.
type Wrap<'py> = fn(Bound<'py, PyAny>) -> Bound<'py, PyAny>;

/// Each shape, by name, with the way its value nests.
fn shapes(py: Python<'_>) -> Vec<(&'static str, Vec<Schema>, Wrap<'_>)> {
    let _ = py;
    vec![
        ("two lists", two_lists(), in_a_list),
        ("two tuples", two_tuples(), beside_text),
        ("a meet", a_meet(), in_a_list),
        ("two clauses", two_clauses(), under_a_key),
        (
            "two clauses, one through an alias",
            through_an_alias(),
            under_a_key,
        ),
    ]
}

/// The memo answers what the walk without it answers, and reports what it
/// reports, path for path, in every mode, at depths inside the bounds, where
/// that walk decides every value.
///
/// The claim the memo rests on is that a definition walked at a value answers
/// the same wherever the walk reaches it, which the comparison reads off the
/// walk itself: a violation reported at another path, a report from one mode
/// found by another, or an answer kept from a walk that stopped would each
/// show here as a difference.
#[test]
fn the_memo_changes_no_answer_and_no_report() {
    Python::attach(|py| {
        assert_linear_in_the_depth(py);
        assert_a_stop_is_found_again(py);
        assert_a_settling_walk_costs_what_a_deciding_walk_does(py);
        let leaves = [
            0i64.into_pyobject(py).expect("an int").into_any(),
            py.None().into_bound(py),
        ];
        for (name, defs, wrap) in shapes(py) {
            for depth in 0..=7 {
                for leaf in &leaves {
                    let chain = nested(leaf.clone(), depth, wrap);
                    // One object at two paths: a report the memo found at the
                    // first is said again at the second.
                    let twice = PyList::new(py, [chain.clone(), chain.clone()])
                        .expect("a list")
                        .into_any();
                    for value in [chain, wrap(twice)] {
                        for mode in [
                            WalkMode::Fast,
                            WalkMode::Explain,
                            WalkMode::ExplainFailFast,
                            WalkMode::Settle,
                        ] {
                            let at = (&[][..], &defs[..]);
                            let kept = walk(py, &reference(), &value, at, mode, true);
                            let plain = walk(py, &reference(), &value, at, mode, false);
                            let case = format!("{name}, depth {depth}, {leaf}, {mode:?}");
                            assert_eq!(kept.admitted, plain.admitted, "{case}");
                            assert_eq!(kept.stopped, plain.stopped, "{case}");
                            assert_eq!(kept.violations.len(), plain.violations.len(), "{case}");
                            for (one, other) in kept.violations.iter().zip(&plain.violations) {
                                assert_eq!(one.code, other.code, "{case}");
                                assert_eq!(one.path, other.path, "{case}");
                                assert_eq!(one.expected, other.expected, "{case}");
                                assert_eq!(one.value_summary, other.value_summary, "{case}");
                            }
                        }
                    }
                }
            }
        }
    });
}

/// A definition two branches read at one value is walked once per level of
/// the value: twice the depth gives twice the entries and a few more, where a
/// walk that grew with the square of the depth would give four times, and the
/// walk without the memo doubles with each level.
///
/// Small depths, so a walk without its memo fails here rather than runs
/// for ever: the tests below that read a deep value call this first.
fn assert_linear_in_the_depth(py: Python<'_>) {
    let none = py.None().into_bound(py);
    let zero = 0i64.into_pyobject(py).expect("an int").into_any();
    for (name, defs, wrap) in shapes(py) {
        for leaf in [&none, &zero] {
            for mode in [
                WalkMode::Fast,
                WalkMode::Explain,
                WalkMode::ExplainFailFast,
                WalkMode::Settle,
            ] {
                // A meet's full report holds each member's failures, and both
                // members' hold the element's: the report itself doubles with
                // each level, which no memo can shrink.
                if name == "a meet" && mode == WalkMode::Explain && leaf.is_none() {
                    continue;
                }
                let walked = |depth: usize| {
                    let value = nested(leaf.clone(), depth, wrap);
                    let at = (&[][..], &defs[..]);
                    walk(py, &reference(), &value, at, mode, true)
                };
                let (shallow, deep) = (walked(6), walked(12));
                let case = format!("{name}, {leaf}, {mode:?}");
                // A walk enters a definition at each level at least, so a count
                // below the depth is one that stopped counting.
                assert!(shallow.entered >= 6, "{case}: {} entries", shallow.entered);
                assert!(
                    deep.entered <= 2 * shallow.entered + 16,
                    "{case}: {} entries at 6, {} at 12",
                    shallow.entered,
                    deep.entered
                );
            }
        }
    }
}

/// A walk that stopped is kept with the room it had, and a walk with no more
/// room finds it: a chain ending in a list that holds itself stops at the
/// loop on every path, and is walked a bounded number of times a level where
/// a walk that kept no stop would double with each.
///
/// Shallow too, so a memo that finds no stop fails here: the tests below that
/// read a value at the bounds call this first.
fn assert_a_stop_is_found_again(py: Python<'_>) {
    let defs = two_lists();
    let at = (&[][..], &defs[..]);
    let looped = PyList::empty(py);
    looped.append(&looped).expect("append");
    let value = nested(looped.into_any(), 10, in_a_list);
    for mode in [WalkMode::Fast, WalkMode::Explain] {
        let walked = walk(py, &reference(), &value, at, mode, true);
        assert!(!walked.admitted);
        assert_eq!(walked.stopped, Some(RECURSION_LOOP), "{mode:?}");
        assert!(
            walked.entered < 1_000,
            "{mode:?}: {} entries",
            walked.entered
        );
    }
}

/// A settling walk -- a complement's -- that meets a bound enters a shared
/// definition as often as a deciding walk does: it takes the stops a settling
/// walk kept, so each pair is walked once for each room its paths reach it
/// with, where taking none would walk it once per path, doubling with each
/// level above the stop.
///
/// The trail is placed so the unfolding bound is a few levels down, so a memo
/// that keeps no settling stop fails here in a few thousand entries rather
/// than running for ever: the tests below that read a value past the bounds
/// call this first.
fn assert_a_settling_walk_costs_what_a_deciding_walk_does(py: Python<'_>) {
    let defs = two_lists();
    let at = (&[][..], &defs[..]);
    let none = py.None().into_bound(py);
    for room in [6, 12] {
        let value = nested(none.clone(), room + 4, in_a_list);
        let walked = |mode| {
            let state = WalkState::new();
            // Pairs no walk enters: no definition has that index.
            for open in 0..MAX_RECURSION_DEPTH - room {
                let opened = state.guard.borrow_mut().enter((open, usize::MAX));
                assert!(matches!(opened, Entered::Open));
            }
            walk_in(py, &state, &reference(), &value, at, mode, true)
        };
        let (settled, decided) = (walked(WalkMode::Settle), walked(WalkMode::Fast));
        // A stop answers `true` in a settling walk and refuses in a deciding
        // one, and both meet the bound.
        assert!(settled.admitted && !decided.admitted, "{room} unfoldings");
        assert_eq!(settled.stopped, Some(RECURSION_LIMIT), "{room} unfoldings");
        assert_eq!(decided.stopped, Some(RECURSION_LIMIT), "{room} unfoldings");
        assert_eq!(settled.entered, decided.entered, "{room} unfoldings");
    }
}

#[test]
fn a_shared_definition_is_entered_a_bounded_number_of_times_per_level() {
    Python::attach(|py| {
        assert_linear_in_the_depth(py);
        // And the shape is one the walk without the memo doubles on, so the
        // bound is the memo's. Eight levels show the doubling: a mutation that
        // makes the deciding walk explain doubles the plain walk again at each
        // level, and twelve would run past the sweep's timeout.
        let value = nested(py.None().into_bound(py), 8, in_a_list);
        let defs = two_lists();
        let at = (&[][..], &defs[..]);
        let plain = walk(py, &reference(), &value, at, WalkMode::Fast, false);
        assert!(plain.entered >= 1 << 8, "{} entries", plain.entered);
        // Every branch walks a leaf no branch admits, so a later one arms the
        // memo the plan gives it, and nothing arms one with no plan.
        assert!(walk(py, &reference(), &value, at, WalkMode::Fast, true).used);
        assert!(!plain.used);
    });
}

#[test]
fn a_value_that_holds_itself_is_refused_by_its_loop_at_a_bounded_cost() {
    Python::attach(|py| {
        // First, since a walk that keeps nothing is stopped there, and here only by its cost.
        assert_linear_in_the_depth(py);
        assert_a_stop_is_found_again(py);
    });
}

/// A stop is kept with the room its walk had, and answers only a walk with no
/// more: the constructors write the deeper branch first, so a chain the
/// shallower one admits, nested where the deeper one stops, is reached by a
/// walk that stopped before the one that admits it.
#[test]
fn a_value_one_branch_admits_where_another_stops_is_admitted() {
    Python::attach(|py| {
        assert_linear_in_the_depth(py);
        assert_a_stop_is_found_again(py);
        let defs = two_lists();
        let at = (&[][..], &defs[..]);
        let zero = 0i64.into_pyobject(py).expect("an int").into_any();
        let value = nested(zero, 110, in_a_list);
        for mode in [WalkMode::Fast, WalkMode::Explain] {
            let walked = walk(py, &reference(), &value, at, mode, true);
            assert!(walked.admitted, "{mode:?}");
            assert!(walked.violations.is_empty(), "{mode:?}");
        }
    });
}

/// A settling walk reads a stop as a third answer, and the memo keeps it so:
/// a walk that met a stop and admitted no other way is kept as the refusal it
/// is to every other walk, and a settling walk takes an answer it finds and a
/// stop only where a settling walk kept it, which read past every stop it met.
/// With the memo or without, a settling walk admits alike and meets the same
/// stop, at a loop and at the unfolding bound.
#[test]
fn a_settling_walk_meets_the_stop_the_walk_without_the_memo_meets() {
    Python::attach(|py| {
        assert_linear_in_the_depth(py);
        assert_a_stop_is_found_again(py);
        assert_a_settling_walk_costs_what_a_deciding_walk_does(py);
        let defs = two_lists();
        let at = (&[][..], &defs[..]);
        let looped = PyList::empty(py);
        looped.append(&looped).expect("append");
        for depth in 0..=6 {
            let value = nested(looped.clone().into_any(), depth, in_a_list);
            let kept = walk(py, &reference(), &value, at, WalkMode::Settle, true);
            let plain = walk(py, &reference(), &value, at, WalkMode::Settle, false);
            let case = format!("a loop {depth} deep");
            assert_eq!(plain.stopped, Some(RECURSION_LOOP), "{case}");
            assert_eq!(kept.admitted, plain.admitted, "{case}");
            assert_eq!(kept.stopped, plain.stopped, "{case}");
        }
        let defs = through_an_alias();
        let at = (&[][..], &defs[..]);
        for depth in [6, 9] {
            let value = nested(PyDict::new(py).into_any(), depth, under_a_key);
            let walked = |remember| {
                let state = WalkState::new();
                // Pairs no walk enters: no definition has that index.
                for open in 0..MAX_RECURSION_DEPTH - 9 {
                    let opened = state.guard.borrow_mut().enter((open, usize::MAX));
                    assert!(matches!(opened, Entered::Open));
                }
                walk_in(
                    py,
                    &state,
                    &reference(),
                    &value,
                    at,
                    WalkMode::Settle,
                    remember,
                )
            };
            let (kept, plain) = (walked(true), walked(false));
            let case = format!("a dict {depth} deep");
            assert_eq!(plain.stopped, Some(RECURSION_LIMIT), "{case}");
            assert_eq!(kept.admitted, plain.admitted, "{case}");
            assert_eq!(kept.stopped, plain.stopped, "{case}");
        }
    });
}

/// A room is two counts, and a walk with more of either can admit what one
/// with less refused: the levels open, and the definitions unfolded.
///
/// `T = {~int: U, str: T | bytes}` with `U = T`: both clauses read a string
/// key, and each costs a level of the value three walk levels, but the first
/// unfolds two definitions a level and the second one. With the trail nine
/// definitions short of its bound, a dict nested six deep is past the bound
/// along the first and inside it along the second, so the first clause's walk
/// of a level stops, and the second clause reaches the same pair with as many
/// levels and fewer definitions unfolded: a room that compared levels alone
/// found the stop there and refused the value. Nested nine deep, it is past
/// the bound along both. The memo answers as the walk without it does.
#[test]
fn a_value_one_path_admits_with_definitions_to_spare_is_admitted() {
    Python::attach(|py| {
        assert_linear_in_the_depth(py);
        assert_a_stop_is_found_again(py);
        let defs = through_an_alias();
        let at = (&[][..], &defs[..]);
        for (depth, admitted) in [(6, true), (9, false)] {
            let value = nested(PyDict::new(py).into_any(), depth, under_a_key);
            for mode in [WalkMode::Fast, WalkMode::Explain] {
                for remember in [true, false] {
                    let state = WalkState::new();
                    // Pairs no walk enters: no definition has that index.
                    for open in 0..MAX_RECURSION_DEPTH - 9 {
                        let opened = state.guard.borrow_mut().enter((open, usize::MAX));
                        assert!(matches!(opened, Entered::Open));
                    }
                    let walked = walk_in(py, &state, &reference(), &value, at, mode, remember);
                    let case = format!("depth {depth}, {mode:?}, memo {remember}");
                    assert_eq!(walked.admitted, admitted, "{case}");
                    assert_eq!(walked.stopped, Some(RECURSION_LIMIT), "{case}");
                }
            }
        }
    });
}

/// A walk that admits beside a stop is kept as the member it is, and answers a
/// later walk of the same pair with less room: kept as the stop it met beside
/// the member, it would refuse a walk that admits on its own.
///
/// `T = {~int: U, str: T | bytes}` with `U = T`, the trail nine definitions
/// short of its bound, and a dict nested six deep: the first clause's walk
/// stops and the second admits. With one definition less to spare the second
/// clause still admits, which the walk without the memo shows.
#[test]
fn a_member_kept_beside_a_stop_answers_a_walk_with_less_room() {
    Python::attach(|py| {
        assert_linear_in_the_depth(py);
        assert_a_stop_is_found_again(py);
        let defs = through_an_alias();
        let at = (&[][..], &defs[..]);
        let value = nested(PyDict::new(py).into_any(), 6, under_a_key);
        let short = |state: &WalkState, by: usize| {
            for open in 0..MAX_RECURSION_DEPTH - by {
                let opened = state.guard.borrow_mut().enter((open, usize::MAX));
                assert!(matches!(opened, Entered::Open));
            }
        };
        for mode in [WalkMode::Fast, WalkMode::Explain] {
            let plain = WalkState::new();
            short(&plain, 8);
            assert!(walk_in(py, &plain, &reference(), &value, at, mode, false).admitted);

            let state = WalkState::new();
            short(&state, 9);
            let first = state
                .memo
                .armed(|| walk_in(py, &state, &reference(), &value, at, mode, true));
            assert!(first.admitted, "{mode:?}");
            assert_eq!(first.stopped, Some(RECURSION_LIMIT), "{mode:?}");
            let opened = state
                .guard
                .borrow_mut()
                .enter((MAX_RECURSION_DEPTH - 9, usize::MAX));
            assert!(matches!(opened, Entered::Open));
            let second = state
                .memo
                .armed(|| walk_in(py, &state, &reference(), &value, at, mode, true));
            assert!(second.admitted, "{mode:?}");
        }
    });
}

/// A node whose members reach no definition in common arms nothing, though a
/// member before the one walked entered a definition and a node elsewhere in
/// the schema does share one: what one member kept no other could find.
#[test]
fn a_union_whose_branches_share_no_definition_arms_nothing() {
    Python::attach(|py| {
        assert_linear_in_the_depth(py);
        assert_a_stop_is_found_again(py);
        assert_a_settling_walk_costs_what_a_deciding_walk_does(py);
        // `A = int | list[A] | list[str | A]`, which shares `A` between its
        // list branches, and `B = None | dict[str, B]`; the root is
        // `list[A] | list[B]`, whose branches share nothing.
        let a = Schema::Ref(DefIx::new(0));
        let b = Schema::Ref(DefIx::new(1));
        let defs = vec![
            union_of(vec![
                Schema::Int,
                list_of(union_of(vec![Schema::Str, a.clone()])),
                list_of(a.clone()),
            ]),
            union_of(vec![
                Schema::NoneType,
                Schema::mapping(MapClause {
                    key: Schema::Str,
                    value: b.clone(),
                }),
            ]),
        ];
        let root = union_of(vec![list_of(a), list_of(b)]);
        let index = build_index(py, &root, &defs, &[]);
        let Schema::Union(members) = &root else {
            unreachable!("the root is a union");
        };
        assert!(!index.memo.shares(members.as_ptr() as usize));
        let tree = nested(py.None().into_bound(py), 3, under_a_key);
        let value = PyList::new(py, [tree]).expect("a list").into_any();
        for mode in [
            WalkMode::Fast,
            WalkMode::Explain,
            WalkMode::ExplainFailFast,
            WalkMode::Settle,
        ] {
            let walked = walk(py, &root, &value, (&[], &defs), mode, true);
            assert!(walked.admitted, "{mode:?}");
            assert!(
                !walked.used,
                "{mode:?}: a union sharing nothing armed the memo"
            );
        }
    });
}

/// A value nested past the bounds meets the bound in every mode -- a refusal,
/// and a stop in a settling walk, which answers `true` -- and the entries its
/// walk makes stop growing with its depth.
///
/// Past the bounds every walk stops, and each is kept with its room; a value
/// is reached with a different room by each path to it, and walked once for
/// each, which the bounds cap. An explaining walk says a stopped report again
/// where its deciding walk stops too, rather than explaining the levels below
/// once per room, and a settling walk, which a stop does not refuse, takes the
/// stops a settling walk kept.
#[test]
fn a_value_past_the_bounds_is_refused_by_its_stop_at_a_bounded_cost() {
    Python::attach(|py| {
        assert_linear_in_the_depth(py);
        assert_a_stop_is_found_again(py);
        assert_a_settling_walk_costs_what_a_deciding_walk_does(py);
        let defs = two_lists();
        let none = py.None().into_bound(py);
        let mut entries = Vec::new();
        for depth in [300, 1_000] {
            let value = nested(none.clone(), depth, in_a_list);
            let at = (&[][..], &defs[..]);
            let mut at_depth = Vec::new();
            for mode in [
                WalkMode::Fast,
                WalkMode::Explain,
                WalkMode::ExplainFailFast,
                WalkMode::Settle,
            ] {
                let walked = walk(py, &reference(), &value, at, mode, true);
                assert_eq!(walked.admitted, mode == WalkMode::Settle, "{mode:?}");
                assert_eq!(walked.stopped, Some(RECURSION_LIMIT), "{mode:?}");
                if mode.explains() {
                    assert_eq!(
                        walked.violations.first().map(|v| v.code),
                        Some(RECURSION_LIMIT.as_str()),
                        "{mode:?}"
                    );
                }
                assert!(
                    walked.entered < 20_000,
                    "{mode:?}: {} entries",
                    walked.entered
                );
                at_depth.push(walked.entered);
            }
            entries.push(at_depth);
        }
        assert_eq!(entries[0], entries[1], "the cost grew past the bounds");
    });
}

/// An answer the memo finds is said again with the stop its walk met, so a
/// complement or a kept walk above reads it as that walk did; and a report it
/// finds is said again at the path the walk finding it is at.
#[test]
fn an_answer_found_carries_its_stop_and_a_report_its_own_path() {
    Python::attach(|py| {
        let defs = two_lists();
        let index = build_index(py, &reference(), &defs, &[]);
        let value = PyList::empty(py).into_any();
        let key = (value.as_ptr() as usize, 0);
        let anywhere = Room {
            levels: 0,
            unfolded: 0,
        };
        let stopped = Answer {
            admitted: false,
            stopped: Some((RECURSION_LIMIT, anywhere)),
            deepest: ANY_DEPTH,
        };
        let find = |mode: WalkMode, state: &WalkState, path: &mut Vec<PathSegment>| {
            let ctx = Ctx {
                pool: &[],
                defs: &defs,
                index: &index,
                state,
                mode,
            };
            let mut out = Vec::new();
            let admitted = member(
                &reference(),
                &Value::Py(&value),
                &mut Frame::new(path, &mut out, ctx),
            );
            (admitted, out)
        };

        let state = WalkState::new();
        state.keep(|kept| kept.keep_decided(key, &Value::Py(&value), stopped, false));
        state.memo.armed(|| ());
        let (admitted, _) = find(WalkMode::Fast, &state, &mut Vec::new());
        assert!(!admitted);
        assert_eq!(state.signals.stopped.get(), Some(RECURSION_LIMIT));

        let state = WalkState::new();
        let kept = Violation {
            code: RECURSION_LIMIT.as_str(),
            path: vec![PathSegment::Index(7), PathSegment::Index(0)],
            expected: "a shallower value".to_owned(),
            value_summary: "[]".to_owned(),
        };
        state.keep(|memo| memo.keep_explained(key, &Value::Py(&value), stopped, 1, &[kept]));
        state.memo.armed(|| ());
        let mut path = vec![PathSegment::Index(3), PathSegment::Index(4)];
        let (admitted, out) = find(WalkMode::Explain, &state, &mut path);
        assert!(!admitted);
        assert_eq!(state.signals.stopped.get(), Some(RECURSION_LIMIT));
        let paths: Vec<_> = out.iter().map(|v| v.path.clone()).collect();
        assert_eq!(
            paths,
            vec![vec![
                PathSegment::Index(3),
                PathSegment::Index(4),
                PathSegment::Index(0)
            ]]
        );
    });
}

/// A predicate that counts its calls, a class whose metaclass answers
/// `isinstance` and counts them, and a predicate that raises, in one pool.
fn user_code(py: Python<'_>) -> (Bound<'_, PyModule>, Vec<Py<PyAny>>) {
    let module = PyModule::from_code(
        py,
        c"calls = 0
def count(x):
    global calls
    calls += 1
    return x >= 0
class Meta(type):
    def __instancecheck__(cls, x):
        global calls
        calls += 1
        return type(x) is int
class Hooked(metaclass=Meta):
    pass
def fails(x):
    raise ValueError(x)
",
        c"memo_user_code.py",
        c"memo_user_code",
    )
    .expect("the module compiles");
    let pool = ["count", "Hooked", "fails"]
        .map(|name| module.getattr(name).expect("bound").unbind())
        .into();
    (module, pool)
}

/// `T = leaf | list[str | T] | list[T]`.
fn over_a_leaf(leaf: Schema) -> Vec<Schema> {
    vec![union_of(vec![
        leaf,
        list_of(union_of(vec![Schema::Str, reference()])),
        list_of(reference()),
    ])]
}

/// The integers the predicate at `at` in [`user_code`]'s pool admits.
fn asked(at: usize) -> Schema {
    Schema::Refine {
        base: Arc::new(Schema::Int),
        constraints: vec![Constraint::Predicate(PredIx::new(at))].into(),
    }
}

/// A definition reaching a predicate, or a class whose metaclass answers
/// `isinstance`, is walked once at a value: the calls grow by the same number
/// at each level of a refused value, where without the memo they double. Every
/// mode answers and reports as the walk that keeps nothing does, a predicate
/// that raises included.
#[test]
fn a_definition_that_calls_user_code_is_walked_once_at_a_value() {
    Python::attach(|py| {
        assert_linear_in_the_depth(py);
        assert_a_stop_is_found_again(py);
        let (module, pool) = user_code(py);
        let calls = || -> usize {
            module
                .getattr("calls")
                .and_then(|calls| calls.extract())
                .expect("calls")
        };
        let hooked = Schema::Instance(valgebra_core::ClassIx::new(1));
        for (leaf, counts) in [(asked(0), true), (hooked, true), (asked(2), false)] {
            let defs = over_a_leaf(leaf);
            let at = (&pool[..], &defs[..]);
            for inner in [1.5f64.into_pyobject(py).expect("a float").into_any(), {
                let refused = -1i64;
                refused.into_pyobject(py).expect("an int").into_any()
            }] {
                for mode in [
                    WalkMode::Fast,
                    WalkMode::Explain,
                    WalkMode::ExplainFailFast,
                    WalkMode::Settle,
                ] {
                    let mut spent = Vec::new();
                    for depth in [6, 7, 8] {
                        let value = nested(inner.clone(), depth, in_a_list);
                        let before = calls();
                        let kept = walk(py, &reference(), &value, at, mode, true);
                        spent.push(calls() - before);
                        let plain = walk(py, &reference(), &value, at, mode, false);
                        assert_eq!(kept.admitted, plain.admitted, "{mode:?} {depth}");
                        assert_eq!(kept.violations, plain.violations, "{mode:?} {depth}");
                        assert_eq!(kept.stopped, plain.stopped, "{mode:?} {depth}");
                    }
                    let grown = |at: usize| spent.get(at).copied().unwrap_or(0);
                    if counts {
                        assert_eq!(
                            grown(2) - grown(1),
                            grown(1) - grown(0),
                            "{mode:?}: {spent:?} calls"
                        );
                    }
                }
            }
        }
    });
}

/// Each container inside `value`, and `value`, by its address.
fn containers<'py>(
    value: &Bound<'py, PyAny>,
    found: &mut std::collections::BTreeMap<usize, Bound<'py, PyAny>>,
) {
    let parts = match value.cast::<PyDict>() {
        Ok(dict) => dict.values().into_any(),
        Err(_) => value.clone(),
    };
    if value.is_instance_of::<PyString>() || value.is_instance_of::<PyBytes>() {
        return;
    }
    if let Ok(parts) = parts.try_iter() {
        found.insert(value.as_ptr() as usize, value.clone());
        for part in parts {
            containers(&part.expect("a part"), found);
        }
    }
}

/// An answer is kept with a room it answers: a walk of the pair begun there meets no
/// stop and answers alike.
///
/// The walks are the ones without the memo, from each room the memo kept, over values
/// whose parts lie at several depths, so a reach counted short at a scalar, at a part
/// walked or at an answer found again leaves a room that stops.
#[test]
fn an_answer_is_kept_with_a_room_that_a_walk_of_it_fits() {
    Python::attach(|py| {
        assert_linear_in_the_depth(py);
        assert_a_stop_is_found_again(py);
        let (zero, none) = (
            0i64.into_pyobject(py).expect("an int").into_any(),
            py.None().into_bound(py),
        );
        for (name, defs, wrap) in shapes(py) {
            let index = build_index(py, &reference(), &defs, &[]);
            let mut walked = 0;
            for leaf in [&zero, &none] {
                for (depth, start) in [(1, (0, 0)), (4, (0, 0)), (7, (0, 0)), (4, (9, 5))] {
                    let value = nested(leaf.clone(), depth, wrap);
                    let state = begun_at(start);
                    let ctx = Ctx {
                        pool: &[],
                        defs: &defs,
                        index: &index,
                        state: &state,
                        mode: WalkMode::Fast,
                    };
                    let (mut path, mut out) = (Vec::new(), Vec::new());
                    let mut frame = Frame::new(&mut path, &mut out, ctx);
                    let _ = member(&reference(), &Value::Py(&value), &mut frame);
                    let kept = state
                        .recall(|kept| Some(kept.answers()))
                        .unwrap_or_default();
                    let mut held = std::collections::BTreeMap::new();
                    containers(&value, &mut held);
                    for ((at, id), (admitted, levels, unfolded)) in kept {
                        let Some(part) = held.get(&at) else { continue };
                        let named = Schema::Ref(DefIx::new(id));
                        let state = begun_at((levels, unfolded));
                        let plain = walk_in(
                            py,
                            &state,
                            &named,
                            part,
                            (&[], &defs),
                            WalkMode::Fast,
                            false,
                        );
                        let case = format!("{name}, {leaf}, {depth}, {start:?}: {part} at {id}");
                        assert_eq!(plain.stopped, None, "{case} from {levels}, {unfolded}");
                        assert_eq!(plain.admitted, admitted, "{case}");
                        walked += 1;
                    }
                }
            }
            assert!(walked > 0, "{name}: no answer was kept");
        }
    });
}

/// The keys the memo keeps of a walk of `value`, refused in its last element so
/// each list branch reads the rest.
fn keys_kept(py: Python<'_>, defs: &[Schema], value: &Value<'_, '_>) -> Vec<(usize, usize)> {
    let state = WalkState::new();
    let index = build_index(py, &reference(), defs, &[]);
    let ctx = Ctx {
        pool: &[],
        defs,
        index: &index,
        state: &state,
        mode: WalkMode::Fast,
    };
    let (mut path, mut out) = (Vec::new(), Vec::new());
    let mut frame = Frame::new(&mut path, &mut out, ctx);
    assert!(!member(&reference(), value, &mut frame));
    state
        .recall(|kept| Some(kept.answers().into_keys().collect()))
        .unwrap_or_default()
}

/// A scalar is not kept where its definition alone reads it, a list is, and so
/// is a scalar one definition hands to another, whose chain of names a value
/// with no part can still double along.
#[test]
fn a_scalar_is_kept_where_a_definition_hands_it_to_another() {
    Python::attach(|py| {
        let value = PyList::new(py, [1i64, 2]).expect("a list");
        value
            .append(PyList::new(py, [1.5f64]).expect("a list"))
            .expect("appended");
        let value = value.into_any();
        let scalars: Vec<usize> = (0..2)
            .map(|at| value.get_item(at).expect("an item").as_ptr() as usize)
            .collect();
        let lists = value.get_item(2).expect("an item").as_ptr() as usize;
        let alone = keys_kept(py, &two_lists(), &Value::Py(&value));
        assert!(alone.contains(&(lists, 0)), "{alone:?}");
        assert!(
            alone.iter().all(|(key, _)| !scalars.contains(key)),
            "{alone:?}"
        );
        // `T = U | list[str | T] | list[T]`, for `U` the integers.
        let mut handed = over_a_leaf(Schema::Ref(DefIx::new(1)));
        handed.push(Schema::Int);
        let named = keys_kept(py, &handed, &Value::Py(&value));
        for scalar in scalars {
            assert!(named.contains(&(scalar, 0)), "{named:?}");
            assert!(!named.contains(&(scalar, 1)), "{named:?}");
        }
        // Parsed from a document, the same list keeps the one list inside it,
        // and an object the one object.
        let parsed = |text: &'static [u8]| JsonValue::parse(text, false).expect("JSON");
        let list = parsed(b"[1, 2, [1.5]]");
        let kept = keys_kept(py, &two_lists(), &Value::Json(py, &list));
        assert_eq!(kept.len(), 1, "{kept:?}");
        let under = |value: Schema| {
            Schema::mapping(MapClause {
                key: Schema::Str,
                value,
            })
        };
        let defs = vec![union_of(vec![
            Schema::Int,
            under(union_of(vec![Schema::Str, reference()])),
            under(reference()),
        ])];
        let object = parsed(br#"{"a": 1, "b": {"c": 1.5}}"#);
        let kept = keys_kept(py, &defs, &Value::Json(py, &object));
        assert_eq!(kept.len(), 1, "{kept:?}");
    });
}

/// A body names a definition at the value itself through a union, a meet, a
/// complement, a refinement and an attribute, and not below a container.
#[test]
fn a_definition_is_alone_where_it_names_another_below_a_container() {
    let attribute = || Schema::AttrRecord {
        fields: vec![valgebra_core::Attribute {
            name: "real".into(),
            schema: reference(),
        }]
        .into(),
    };
    for (body, alone) in [
        (Schema::Int, true),
        (list_of(reference()), true),
        (Schema::tuple(SeqShape::fixed([reference()])), true),
        (
            Schema::mapping(MapClause {
                key: Schema::Str,
                value: reference(),
            }),
            true,
        ),
        (union_of(vec![Schema::Int, list_of(reference())]), true),
        (reference(), false),
        (union_of(vec![Schema::Int, reference()]), false),
        (
            Schema::Intersection(vec![reference(), Schema::Int].into()),
            false,
        ),
        (Schema::Complement(Arc::new(reference())), false),
        (
            Schema::Refine {
                base: Arc::new(reference()),
                constraints: vec![Constraint::Predicate(PredIx::new(0))].into(),
            },
            false,
        ),
        (attribute(), false),
    ] {
        let planned = plan(&reference(), std::slice::from_ref(&body));
        assert_eq!(planned.alone(DefIx::new(0)).is_some(), alone, "{body:?}");
        assert!(planned.alone(DefIx::new(1)).is_none());
    }
}

// THEORY: kinds-decompose-emptiness
/// A body tells a scalar by its exact type where no part of it takes the value: a kind
/// admits its own, `int` a `bool` too, a container refuses each, and a union, a meet and a
/// complement answer as their parts do. A part that takes the value leaves the body to it,
/// unless its base refuses the type before the value is asked anything.
#[test]
fn a_body_tells_a_scalar_by_its_type_where_no_part_takes_the_value() {
    let positive = |base: Schema| Schema::Refine {
        base: Arc::new(base),
        constraints: vec![Constraint::Predicate(PredIx::new(0))].into(),
    };
    let meet = |members: Vec<Schema>| Schema::Intersection(members.into());
    let but = |inner| Schema::Complement(Arc::new(inner));
    let one = || Schema::Literal(ConstIx::new(0));
    // The types each body admits and those it leaves to the value; it refuses the rest.
    let every = "none bool int float str bytes";
    for (body, admitted, left) in [
        (Schema::ANYTHING, every, ""),
        (Schema::Nothing, "", ""),
        (Schema::NoneType, "none", ""),
        (Schema::Bool, "bool", ""),
        (Schema::Int, "bool int", ""),
        (Schema::Float, "float", ""),
        (Schema::Str, "str", ""),
        (Schema::Bytes, "bytes", ""),
        (list_of(Schema::Int), "", ""),
        (Schema::set(Schema::Int), "", ""),
        (Schema::mapping(MapClause::top()), "", ""),
        (union_of(vec![Schema::Str, list_of(reference())]), "str", ""),
        (meet(vec![Schema::Int, but(Schema::Bool)]), "int", ""),
        (but(Schema::Int), "none float str bytes", ""),
        (one(), "", every),
        (Schema::Instance(ClassIx::new(0)), "", every),
        (
            Schema::AttrRecord {
                fields: vec![].into(),
            },
            "",
            every,
        ),
        (reference(), "", every),
        (positive(Schema::Int), "", "bool int"),
        (
            union_of(vec![Schema::Int, positive(Schema::Int)]),
            "",
            "bool int",
        ),
        (
            union_of(vec![Schema::Int, positive(Schema::Str)]),
            "bool int",
            "str",
        ),
        (meet(vec![Schema::Int, one()]), "", every),
        (
            but(positive(Schema::Str)),
            "none bool int float bytes",
            "str",
        ),
    ] {
        let planned = plan(&reference(), &[list_of(Schema::Int), body.clone()]);
        let told = Body::of(&body);
        for (exact, name) in Exact::SCALARS.into_iter().zip(every.split(' ')) {
            let holds = |names: &str| names.split(' ').any(|one| one == name);
            let expected = (!holds(left)).then(|| holds(admitted));
            assert_eq!(told.told(exact), expected, "{name} of {body:?}");
            if let Some(alone) = planned.alone(DefIx::new(1)) {
                assert_eq!(alone.told(exact), expected, "{name} of {body:?}");
            }
        }
    }
}

/// A definition's body opens twice its height in walk levels and two more,
/// counted from the body alone: `T = int | list[str | T] | list[T]` holds a
/// union, a list, a union and a reference on its longest path, so ten. A
/// definition past the table is read as opening any number.
#[test]
fn a_definition_opens_twice_its_height_and_two_levels() {
    let planned = plan(&reference(), &two_lists());
    assert!(planned.remembers(DefIx::new(0)));
    assert_eq!(planned.levels(DefIx::new(0)), 2 * 4 + 2);
    assert_eq!(planned.levels(DefIx::new(1)), usize::MAX);
}

/// Every definition a validator can hold has a bit in the plan
/// (`PLANNED_DEFINITIONS`): the last of a table at the validator's limit is
/// remembered as the first is, each naming the next.
#[test]
fn the_last_definition_a_validator_can_hold_is_planned() {
    Python::attach(|py| {
        let count = crate::validator::MAX_DEFINITIONS;
        assert!(count <= PLANNED_DEFINITIONS);
        let defs: Vec<Schema> = (0..count)
            .map(|at| {
                let next = Schema::Ref(DefIx::new((at + 1) % count));
                union_of(vec![
                    Schema::Int,
                    list_of(union_of(vec![Schema::Str, next.clone()])),
                    list_of(next),
                ])
            })
            .collect();
        let index = build_index(py, &reference(), &defs, &[]);
        assert!(index.memo.remembers(DefIx::new(0)));
        assert!(index.memo.remembers(DefIx::new(count - 1)));
        assert!(!index.memo.remembers(DefIx::new(PLANNED_DEFINITIONS)));
        // A table past the plan's is planned as holding nothing.
        let past = vec![list_of(reference()); PLANNED_DEFINITIONS + 1];
        assert!(!plan(&reference(), &past).remembers(DefIx::new(0)));
    });
}

/// What a definition reaches is closed under naming: two members share the
/// definition two names away from each, whichever of them names it.
#[test]
fn a_node_shares_what_its_members_reach_by_any_names() {
    let at = |ix: usize| Schema::Ref(DefIx::new(ix));
    // 0 names 1, 1 names 2; 3 names itself alone.
    let defs = vec![
        union_of(vec![Schema::Int, list_of(at(1))]),
        union_of(vec![Schema::Str, list_of(at(2))]),
        Schema::Int,
        union_of(vec![Schema::Int, list_of(at(3))]),
    ];
    for (one, other, shares) in [(0, 2, true), (0, 1, true), (0, 3, false), (3, 2, false)] {
        let root = union_of(vec![list_of(at(one)), list_of(at(other))]);
        let planned = plan(&root, &defs);
        let Schema::Union(members) = &root else {
            unreachable!("the root is a union");
        };
        assert_eq!(
            planned.shares(members.as_ptr() as usize),
            shares,
            "{one} {other}"
        );
    }
}

/// A branch refused by its kind enters no definition, so the branch after it
/// arms nothing: a JSON schema's list and object branches share their element
/// definition and never read one value twice.
#[test]
fn a_branch_refused_by_its_kind_arms_nothing() {
    Python::attach(|py| {
        assert_linear_in_the_depth(py);
        assert_a_stop_is_found_again(py);
        assert_a_settling_walk_costs_what_a_deciding_walk_does(py);
        let defs = vec![union_of(vec![
            Schema::NoneType,
            Schema::Int,
            Schema::Str,
            list_of(reference()),
            Schema::mapping(MapClause {
                key: Schema::Str,
                value: reference(),
            }),
        ])];
        let index = build_index(py, &reference(), &defs, &[]);
        let Schema::Union(members) = &defs[0] else {
            unreachable!("the definition is a union");
        };
        assert!(index.memo.shares(members.as_ptr() as usize));
        let at = (&[][..], &defs[..]);
        let refused = 1.5f64.into_pyobject(py).expect("a float").into_any();
        for (leaf, admits) in [(py.None().into_bound(py), true), (refused, false)] {
            let value = nested(leaf, 20, under_a_key);
            for mode in [
                WalkMode::Fast,
                WalkMode::Explain,
                WalkMode::ExplainFailFast,
                WalkMode::Settle,
            ] {
                let walked = walk(py, &reference(), &value, at, mode, true);
                assert_eq!(walked.admitted, admits, "{mode:?}");
                assert!(
                    !walked.used,
                    "{mode:?}: a branch refused by its kind armed the memo"
                );
            }
        }
    });
}

/// A branch that admits arms nothing where no branch before it entered a
/// definition, though the one after it reaches the definition too: no walk
/// would find what it kept.
#[test]
fn a_value_the_first_branch_admits_arms_nothing() {
    Python::attach(|py| {
        let (zero, defs) = (0i64.into_pyobject(py).expect("an int"), two_lists());
        for depth in [1, 6] {
            let value = nested(zero.clone().into_any(), depth, in_a_list);
            for mode in [
                WalkMode::Fast,
                WalkMode::Explain,
                WalkMode::ExplainFailFast,
                WalkMode::Settle,
            ] {
                let walked = walk(py, &reference(), &value, (&[], &defs), mode, true);
                assert!(walked.admitted, "{depth}, {mode:?}");
                assert!(!walked.used, "{depth}, {mode:?}: armed");
            }
        }
    });
}

/// A meet walks its first member unarmed: what that member would keep only a
/// later member could find, and a deciding walk the first member refuses ends
/// there.
#[test]
fn a_meet_refused_by_its_first_member_arms_nothing() {
    Python::attach(|py| {
        assert_linear_in_the_depth(py);
        assert_a_stop_is_found_again(py);
        let defs = a_meet();
        let value = nested(py.None().into_bound(py), 6, in_a_list);
        let walked = walk(py, &reference(), &value, (&[], &defs), WalkMode::Fast, true);
        assert!(!walked.admitted);
        assert!(!walked.used, "the meet's first member armed the memo");
    });
}

/// The shared nodes a plan records of `schema`'s meets, outermost first.
fn armed_meets(index: &MemoPlan, schema: &Schema) -> Vec<bool> {
    let mut armed = Vec::new();
    if let Schema::Intersection(members) = schema {
        armed.push(index.shares(members.as_ptr() as usize));
    }
    for_each_child(schema, &mut |child| {
        armed.extend(armed_meets(index, child));
    });
    armed
}

/// `J & list[J & list[... J]]`, `levels` meets one inside another.
fn meets_in_turn(levels: usize) -> Schema {
    (0..levels).fold(reference(), |inner, _| {
        Schema::Intersection(vec![reference(), list_of(inner)].into())
    })
}

/// A meet no definition holds, two of whose members reach one, arms nothing: no walk
/// comes back to what the second kept. One a definition holds arms, since each level of
/// the recursion walks the level below by both members, and so do a meet where a third
/// member finds what the second kept, a union, whose branches are explained after they
/// are decided, and every meet of a path holding more than `UNARMED_MEETS`, each of which would
/// read the levels below it again.
#[test]
fn a_meet_no_definition_holds_arms_nothing() {
    Python::attach(|py| {
        let defs = vec![union_of(vec![Schema::Int, list_of(reference())])];
        let planned = |schema: &Schema, defs: &[Schema]| build_index(py, schema, defs, &[]).memo;
        let armed = |schema: &Schema| armed_meets(&planned(schema, &defs), schema);
        for levels in 1..=UNARMED_MEETS {
            assert_eq!(armed(&meets_in_turn(levels)), vec![false; levels]);
        }
        for levels in [UNARMED_MEETS + 1, UNARMED_MEETS + 2] {
            assert_eq!(armed(&meets_in_turn(levels)), vec![true; levels]);
        }
        // The longest path through a meet is the one counted, whichever part holds it.
        for parts in [
            [meets_in_turn(3), meets_in_turn(1)],
            [meets_in_turn(1), meets_in_turn(3)],
        ] {
            let short = parts.iter().position(|part| *part == meets_in_turn(1));
            let inside = Schema::Intersection(
                vec![reference(), Schema::tuple(SeqShape::fixed(parts))].into(),
            );
            let expected = match short {
                Some(0) => [true, false, true, true, true],
                _ => [true, true, true, true, false],
            };
            assert_eq!(armed(&inside), expected);
        }
        let either = || union_of(vec![reference(), Schema::Str]);
        let three =
            Schema::Intersection(vec![reference(), list_of(either()), list_of(reference())].into());
        assert_eq!(armed(&three), [true]);
        // A member reaching no definition the others reach finds nothing they keep.
        let beside = Schema::Intersection(
            vec![
                list_of(reference()),
                list_of(Schema::Int),
                list_of(either()),
            ]
            .into(),
        );
        assert_eq!(armed(&beside), [false]);
        let lists = union_of(vec![list_of(reference()), list_of(either())]);
        let Schema::Union(members) = &lists else {
            unreachable!("two lists are a union");
        };
        assert!(planned(&lists, &defs).shares(members.as_ptr() as usize));
        let held = a_meet();
        let plan = planned(&reference(), &held);
        assert_eq!(armed_meets(&plan, &held[0]), [true]);

        // Walked, the meet outside enters what its two members enter alone.
        let value = nested(
            1i64.into_pyobject(py).expect("an int").into_any(),
            12,
            in_a_list,
        );
        let at = (&[][..], &defs[..]);
        let meet = meets_in_turn(1);
        let alone = walk(py, &reference(), &value, at, WalkMode::Explain, true).entered;
        let walked = walk(py, &meet, &value, at, WalkMode::Explain, true);
        assert!(walked.admitted && !walked.used);
        assert_eq!(walked.entered, 2 * alone - 1);
    });
}

/// The memo holds a reference to each Python value it keys, and gives it back
/// when the call's state is dropped: an element freed while the walk runs could otherwise
/// give its address to a value the memo would answer for.
#[test]
fn the_memo_holds_each_value_it_keys_for_the_length_of_the_call() {
    Python::attach(|py| {
        let value = PyList::empty(py).into_any();
        let held = || -> i64 {
            py.import("sys")
                .and_then(|sys| sys.getattr("getrefcount"))
                .and_then(|count| count.call1((&value,)))
                .and_then(|count| count.extract())
                .expect("a reference count")
        };
        let before = held();
        let state = WalkState::new();
        let answer = Answer {
            admitted: false,
            stopped: None,
            deepest: ANY_DEPTH,
        };
        let key = (value.as_ptr() as usize, 0);
        state.keep(|kept| kept.keep_decided(key, &Value::Py(&value), answer, false));
        assert_eq!(held(), before + 1);
        drop(state);
        assert_eq!(held(), before);
    });
}

/// The memo's word: a definition entered is counted, and answers whether a
/// node has armed the memo yet; and a member armed inside another leaves the
/// outer one armed when it ends.
#[test]
fn a_member_armed_inside_another_leaves_it_armed() {
    let memo = Memo::default();
    assert!(!memo.enter(), "nothing has armed the memo");
    assert!(!memo.is_armed());
    memo.armed(|| {
        assert!(memo.is_armed());
        memo.armed(|| assert!(memo.is_armed()));
        assert!(memo.is_armed(), "the inner member disarmed the outer");
    });
    assert!(!memo.is_armed());
    assert!(memo.enter(), "a node armed the memo");
    assert_eq!(memo.count(), 2);
}

/// A stop is kept with the room its walk began with, and answers a later walk
/// with no more room on either count. Two walks can each have more of one
/// count than the other, so the room of each is kept, and either answers.
#[test]
fn a_stop_answers_a_walk_with_no_more_room_on_either_count() {
    Python::attach(|py| {
        let value = PyList::empty(py).into_any();
        let key = (value.as_ptr() as usize, 0);
        let room = |levels, unfolded| Room { levels, unfolded };
        let state = WalkState::new();
        for kept_at in [room(10, 4), room(6, 8)] {
            let stopped = Answer {
                admitted: false,
                stopped: Some((RECURSION_LIMIT, kept_at)),
                deepest: ANY_DEPTH,
            };
            state.keep(|kept| kept.keep_decided(key, &Value::Py(&value), stopped, false));
        }
        for (levels, unfolded, answered) in [
            (10, 4, true),
            (6, 8, true),
            (11, 5, true),
            (8, 8, true),
            // More levels left than the first walk had, or more definitions
            // left than the second, or both.
            (9, 4, false),
            (10, 3, false),
            (7, 7, false),
        ] {
            let found = state.recall(|kept| kept.decided(key, room(levels, unfolded)));
            assert_eq!(
                found.and_then(|answer| answer.stop()),
                answered.then_some(RECURSION_LIMIT),
                "{levels} levels, {unfolded} unfolded"
            );
        }
    });
}

/// An explaining walk's answer is found as a deciding walk's is: a refusal
/// that stopped by a walk with no more room than it had, and an admission by
/// any, though its walk met a stop on the way. A refusal that stopped is the
/// one a walk with more room asks its deciding walk about.
#[test]
fn an_explanation_that_stopped_answers_a_walk_with_no_more_room() {
    Python::attach(|py| {
        let value = PyList::empty(py).into_any();
        let key = (value.as_ptr() as usize, 0);
        let kept_at = Room {
            levels: 10,
            unfolded: 4,
        };
        let deeper = Room {
            levels: 12,
            unfolded: 5,
        };
        let shallower = Room {
            levels: 9,
            unfolded: 4,
        };
        for (admitted, stopped, by_the_shallower, asked_about) in [
            (false, true, false, true),
            (true, true, true, false),
            (false, false, true, false),
        ] {
            let answer = Answer {
                admitted,
                stopped: stopped.then_some((RECURSION_LIMIT, kept_at)),
                deepest: ANY_DEPTH,
            };
            let state = WalkState::new();
            state.keep(|kept| kept.keep_explained(key, &Value::Py(&value), answer, 0, &[]));
            let found = |at: Room| {
                state
                    .recall(|kept| kept.explained(key, at, &[], &mut Vec::new()))
                    .is_some()
            };
            let case = format!("admitted {admitted}, stopped {stopped}");
            assert!(found(deeper), "{case}");
            assert_eq!(found(shallower), by_the_shallower, "{case}");
            let a_stop = state
                .recall(|kept| kept.explained_a_stop(key).then_some(()))
                .is_some();
            assert_eq!(a_stop, asked_about, "{case}");
        }
    });
}

/// An explaining walk with more room than one that stopped asks its deciding
/// walk, and says the kept stop again only where that walk refuses and stops
/// too: a value its deciding walk admits, though a branch of it stopped, is
/// admitted, and one its deciding walk refuses by its shape is reported by its
/// shape.
#[test]
fn an_explaining_walk_says_a_stop_again_only_where_its_deciding_walk_stops() {
    Python::attach(|py| {
        let defs = two_lists();
        let index = build_index(py, &reference(), &defs, &[]);
        let at_depth = |state: &WalkState, value: &Bound<'_, PyAny>, depth, mode| {
            state.depth.set(depth);
            let ctx = Ctx {
                pool: &[],
                defs: &defs,
                index: &index,
                state,
                mode,
            };
            let mut out = Vec::new();
            let admitted = member(
                &reference(),
                &Value::Py(value),
                &mut Frame::new(&mut Vec::new(), &mut out, ctx),
            );
            state.depth.set(0);
            (admitted, out)
        };
        let zero = 0i64.into_pyobject(py).expect("an int").into_any();
        // `[0]`, read where the first list branch reaches the depth bound and
        // the second, a level shallower, admits it.
        let admitted_past_a_stop = in_a_list(zero);
        let depth = (MAX_WALK_DEPTH - 8..MAX_WALK_DEPTH)
            .find(|&depth| {
                let state = WalkState::new();
                let (admitted, _) = at_depth(&state, &admitted_past_a_stop, depth, WalkMode::Fast);
                admitted && state.signals.stopped.get().is_some()
            })
            .expect("a depth one branch stops at and the other admits at");
        // `[None]`, which no branch admits, read where nothing stops.
        let refused_by_its_shape = in_a_list(py.None().into_bound(py));
        for (value, depth, deeper, admitted) in [
            (&admitted_past_a_stop, depth, depth + 1, true),
            (&refused_by_its_shape, 0, MAX_WALK_DEPTH - 1, false),
        ] {
            // An explaining walk begun deeper stops, and is kept.
            let state = WalkState::new();
            let (kept, report) = state
                .memo
                .armed(|| at_depth(&state, value, deeper, WalkMode::Explain));
            assert!(!kept, "{value}");
            assert!(
                report.iter().any(|v| v.code == RECURSION_LIMIT.as_str()),
                "{value}: the deeper walk did not stop"
            );
            let (found, out) = at_depth(&state, value, depth, WalkMode::Explain);
            assert_eq!(found, admitted, "{value}");
            assert!(
                out.iter().all(|v| v.code != RECURSION_LIMIT.as_str()),
                "{value}: the kept stop was said again"
            );
        }
    });
}

/// A clause reaches what its key names as well as what its value names: a map
/// whose first clause reads a definition as its key and as its value, and
/// whose second reads it as its value, has two clauses reaching it.
#[test]
fn a_clause_reaches_what_its_key_and_its_value_both_name() {
    Python::attach(|py| {
        let defs = vec![union_of(vec![
            Schema::Int,
            Schema::KeyedMap {
                fields: Vec::new().into(),
                defaults: vec![
                    MapClause {
                        key: reference(),
                        value: reference(),
                    },
                    MapClause {
                        key: Schema::Str,
                        value: reference(),
                    },
                ]
                .into(),
            },
        ])];
        let index = build_index(py, &reference(), &defs, &[]);
        let Some(Schema::Union(members)) = defs.first() else {
            unreachable!("the definition is a union");
        };
        let Some(Schema::KeyedMap { defaults, .. }) = members.get(1) else {
            unreachable!("the second member is a map");
        };
        assert!(index.memo.shares(defaults.as_ptr() as usize));
    });
}

/// A report that holds a violation already reads a shared definition once per
/// level too: the explaining walk of a list whose first element is refused
/// reaches the chain beside it with that violation in hand.
#[test]
fn a_report_holding_a_violation_walks_a_shared_definition_once_per_level() {
    Python::attach(|py| {
        assert_linear_in_the_depth(py);
        assert_a_stop_is_found_again(py);
        let defs = two_lists();
        let at = (&[][..], &defs[..]);
        let entries = |depth: usize| {
            let chain = nested(py.None().into_bound(py), depth, in_a_list);
            let refused = 1.5f64.into_pyobject(py).expect("a float").into_any();
            let value = PyList::new(py, [refused, chain])
                .expect("a list")
                .into_any();
            walk(py, &reference(), &value, at, WalkMode::Explain, true).entered
        };
        let (shallow, deep) = (entries(6), entries(12));
        assert!(
            deep <= 2 * shallow + 16,
            "{shallow} entries at 6, {deep} at 12"
        );
    });
}

/// Each key of a parsed object is its own value to the memo. The walk reads a
/// key through a node built where it is asked, at one stack address for every
/// key, so a memo keyed by that node answered `"0"` with what it kept for
/// `"b"`. `K = Annotated[str, Regex("b+")] | tuple[K, ...]`, read by both
/// clauses of `{K: int, ~K | bytes: str}`: the second clause's walk of `K` is
/// kept. Beside `~K` alone the walk asks `K` once, and keeps nothing.
#[test]
fn each_key_of_a_parsed_object_is_its_own_value() {
    Python::attach(|py| {
        let words = Schema::Refine {
            base: Arc::new(Schema::Str),
            constraints: vec![Constraint::Regex("b+".into())].into(),
        };
        let defs = vec![union_of(vec![
            words,
            Schema::tuple(SeqShape::homogeneous(reference())),
        ])];
        let schema = Schema::KeyedMap {
            fields: Vec::new().into(),
            defaults: vec![
                MapClause {
                    key: reference(),
                    value: Schema::Int,
                },
                MapClause {
                    key: union_of(vec![reference().complement(), Schema::Bytes]),
                    value: Schema::Str,
                },
            ]
            .into(),
        };
        let index = build_index(py, &schema, &defs, &[]);
        for (source, admitted) in [
            (r#"{"b": 0, "0": 0}"#, false),
            (r#"{"0": 0, "b": 0}"#, false),
            (r#"{"b": 0, "0": "x"}"#, true),
            (r#"{"0": "x", "b": 0}"#, true),
        ] {
            let parsed = JsonValue::parse(source.as_bytes(), false).expect("the JSON parses");
            let state = WalkState::new();
            let ctx = Ctx {
                pool: &[],
                defs: &defs,
                index: &index,
                state: &state,
                mode: WalkMode::Fast,
            };
            let found = member(
                &schema,
                &Value::Json(py, &parsed),
                &mut Frame::new(&mut Vec::new(), &mut Vec::new(), ctx),
            );
            assert_eq!(found, admitted, "{source}");
            assert!(state.memo.in_use(), "{source}: the memo was not armed");
        }
    });
}

/// A kept answer is found by a walk with what its walk used left of each
/// bound, and by no walk with less: that walk, on its own, stops where the
/// kept one did not.
#[test]
fn an_answer_is_found_by_a_walk_with_what_it_used_left() {
    Python::attach(|py| {
        let value = PyList::empty(py).into_any();
        let key = (value.as_ptr() as usize, 0);
        let room = |levels, unfolded| Room { levels, unfolded };
        for admitted in [true, false] {
            let state = WalkState::new();
            let answer = Answer {
                admitted,
                stopped: None,
                deepest: room(MAX_WALK_DEPTH - 10, MAX_RECURSION_DEPTH - 4),
            };
            state.keep(|kept| kept.keep_decided(key, &Value::Py(&value), answer, false));
            for (levels, unfolded, found) in [
                (0, 0, true),
                (MAX_WALK_DEPTH - 10, MAX_RECURSION_DEPTH - 4, true),
                (MAX_WALK_DEPTH - 9, 0, false),
                (0, MAX_RECURSION_DEPTH - 3, false),
            ] {
                let answered = state.recall(|kept| kept.decided(key, room(levels, unfolded)));
                assert_eq!(
                    answered.map(|answer| answer.admitted),
                    found.then_some(admitted),
                    "admitted {admitted}, {levels} levels, {unfolded} unfolded"
                );
            }
        }
    });
}

/// `[near, far, "s"]`.
fn pair<'py>(near: Bound<'py, PyAny>, far: Bound<'py, PyAny>) -> Bound<'py, PyAny> {
    let text = "s".into_pyobject(near.py()).expect("a str").into_any();
    PyList::new(near.py(), [near, far, text])
        .expect("a list")
        .into_any()
}

/// A value holding one sub-object at two depths answers as the same value
/// sharing nothing, near and past the bounds, in every mode. The first list
/// branch reads the sub-object near the root and the second branch finds it
/// kept; where it is met again a walk level from the bound, that walk has
/// less left than the kept one used, and walks it as the copy is walked.
#[test]
fn a_shared_value_answers_as_its_copy_past_the_bounds() {
    Python::attach(|py| {
        assert_linear_in_the_depth(py);
        assert_a_stop_is_found_again(py);
        assert_a_settling_walk_costs_what_a_deciding_walk_does(py);
        let defs = two_lists();
        let one = || 1i64.into_pyobject(py).expect("an int").into_any();
        for (inner, outer) in [(100, 60), (120, 10), (90, 40), (40, 40)] {
            let shared = nested(one(), inner, in_a_list);
            let shared = pair(shared.clone(), nested(shared, outer, in_a_list));
            let copy = pair(
                nested(one(), inner, in_a_list),
                nested(nested(one(), inner, in_a_list), outer, in_a_list),
            );
            for mode in [WalkMode::Fast, WalkMode::Explain, WalkMode::Settle] {
                let at = (&[][..], &defs[..]);
                let walked = walk(py, &reference(), &shared, at, mode, true);
                let alone = walk(py, &reference(), &copy, at, mode, true);
                assert_eq!(
                    (walked.admitted, walked.stopped),
                    (alone.admitted, alone.stopped),
                    "{inner} inside, {outer} more, {mode:?}"
                );
            }
        }
    });
}

/// [`a_shared_value_answers_as_its_copy_past_the_bounds`] with one bound
/// placed near and the other far, so the reach a kept answer is read with is
/// counted in that bound's count alone: the trail holds all but a few dozen
/// unfoldings, or the walk starts a few dozen levels from its depth bound. The
/// sub-object is met again at every depth around the bound, where a reach one
/// short reads a kept answer one level too far.
#[test]
fn a_shared_value_answers_as_its_copy_near_each_bound() {
    Python::attach(|py| {
        assert_linear_in_the_depth(py);
        assert_a_stop_is_found_again(py);
        assert_a_settling_walk_costs_what_a_deciding_walk_does(py);
        let defs = two_lists();
        // A fresh object at each call: a small `int` is one cached object, which
        // the copy would share with the value and read the same kept answer for.
        let one = || (1i128 << 100).into_pyobject(py).expect("an int").into_any();
        // All but a few dozen unfoldings held by the trail, with pairs no walk
        // enters (no definition has that index), or a walk started a few dozen
        // levels from its depth bound.
        let place = |state: &WalkState, near_unfoldings: bool| {
            if near_unfoldings {
                for open in 0..MAX_RECURSION_DEPTH - 28 {
                    let opened = state.guard.borrow_mut().enter((open, usize::MAX));
                    assert!(matches!(opened, Entered::Open));
                }
            } else {
                state.depth.set(MAX_WALK_DEPTH - 90);
            }
        };
        for (bound, near_unfoldings) in [("unfoldings", true), ("levels", false)] {
            for inner in [8, 14, 20, 24] {
                for outer in 1..=30 {
                    let shared = nested(one(), inner, in_a_list);
                    let shared = pair(shared.clone(), nested(shared, outer, in_a_list));
                    let copy = pair(
                        nested(one(), inner, in_a_list),
                        nested(nested(one(), inner, in_a_list), outer, in_a_list),
                    );
                    for mode in [WalkMode::Fast, WalkMode::Explain, WalkMode::Settle] {
                        let walked = |value: &Bound<'_, PyAny>| {
                            let state = WalkState::new();
                            place(&state, near_unfoldings);
                            let at = (&[][..], &defs[..]);
                            walk_in(py, &state, &reference(), value, at, mode, true)
                        };
                        let (shared, alone) = (walked(&shared), walked(&copy));
                        assert_eq!(
                            (shared.admitted, shared.stopped),
                            (alone.admitted, alone.stopped),
                            "{bound} near, {inner} inside, {outer} more, {mode:?}"
                        );
                    }
                }
            }
        }
    });
}
