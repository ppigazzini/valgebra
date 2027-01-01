//! What a value is asked without descending into it.
//!
//! A scalar kind, a literal and a constraint are the walk's leaves: each is
//! decided by the value in hand, and none of them opens the value up and asks
//! about a part. A container's length belongs here too, for the same reason --
//! `MinLen` counts what a value holds without reading any of it, which is why
//! it is answered beside the kinds rather than beside the sequence walk.
//!
//! The dispatcher keeps its own scalar arms, and this module states the same
//! rules a second time in [`scalar_of`] and [`scalar_admits`], deliberately:
//! see the note there for what routing the arms through here costs and what
//! test holds the two statements together.

use std::cell::Cell;
use std::cmp::Ordering;
use std::ops::ControlFlow;

use jiter::JsonValue;
use pyo3::basic::CompareOp;
use pyo3::exceptions::PyBaseException;
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{
    PyBool, PyBytes, PyDict, PyFloat, PyFrozenSet, PyInt, PyIterator, PyList, PySet, PyString,
    PyTuple, PyType,
};
use valgebra_core::{
    CollKind, ConstIx, Constraint, Kind, OperandIx, PredIx, Schema, SeqKind, Violation, quoted,
};

use super::record::distinct_keys;
use super::{
    Base, Frame, Naming, child_stops, class_at, const_at, fold, held_iter, held_len, is_exactly_a,
    is_fatal, made_by_type, may_hold_a_table, member, operand_at, predicate_at, reads_its_length,
    record_fatal, record_if_fatal, record_stop, stop, stopped,
};
use crate::check::ctx::{Ctx, MAX_RECURSION_DEPTH, MAX_WALK_DEPTH, WalkState};
use crate::check::index::{
    BoundOperand, LeafPlan, Number, UnionPlan, is_the_constant, matches_unindexed, ordered,
};
use crate::check::pattern::Regex;
use crate::check::violation::{mismatch, summarize_in, summarize_value};
use crate::codes::{
    Code, GREATER_THAN, GREATER_THAN_EQUAL, LESS_THAN, LESS_THAN_EQUAL, LITERAL_ERROR, MULTIPLE_OF,
    PREDICATE_ERROR, PREDICATE_FAILED, STRING_PATTERN_MISMATCH, TOO_LONG, TOO_SHORT,
};
use crate::errors::{qualname_of, stored};
use crate::input::{Exact, Value};
use crate::oracle::{is_the_decimal_class, kind_beneath, writes};

/// A schema whose membership is decided by the value alone.
///
/// Named as a kind rather than answered as a test, so a caller that asks the
/// same schema about many values -- a homogeneous sequence -- reads the schema
/// once and tests many times.
///
/// This *is* a second statement of the scalar rules, beside the arms of
/// [`member`], and it is one deliberately: routing those arms through here cost
/// the call boundary 2.8% and the record walk 2.4%, because a match the
/// compiler can see through is worth more there than the sharing is. The two
/// are held together by a test rather than by construction --
/// `the_scalar_loop_and_the_walk_admit_the_same_values` asks both about every
/// scalar schema and every kind of value, so a rule changed in one place and
/// not the other fails rather than deciding one value two ways.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Scalar {
    /// The top and the bottom, which admit everything and nothing.
    Everything,
    Nothing,
    NoneType,
    Bool,
    Int,
    Float,
    Str,
    Bytes,
}

/// The scalar kind of a schema, or `None` for one the walk must descend into.
#[inline]
pub(super) fn scalar_of(schema: &Schema) -> Option<Scalar> {
    Some(match schema {
        Schema::Anything(_) => Scalar::Everything,
        Schema::Nothing => Scalar::Nothing,
        Schema::NoneType => Scalar::NoneType,
        Schema::Bool => Scalar::Bool,
        Schema::Int => Scalar::Int,
        Schema::Float => Scalar::Float,
        Schema::Str => Scalar::Str,
        Schema::Bytes => Scalar::Bytes,
        _ => return None,
    })
}

/// Whether a scalar kind admits a value.
#[inline]
pub(super) fn scalar_admits(kind: Scalar, value: &Value<'_, '_>) -> bool {
    match kind {
        Scalar::Everything => true,
        Scalar::Nothing => false,
        Scalar::NoneType => value.is_none(),
        Scalar::Bool => value.is_bool(),
        // bool subclasses int, so True/False are ints: Bool is a subset of Int.
        Scalar::Int => value.is_int(),
        Scalar::Float => value.is_float(),
        Scalar::Str => value.is_str(),
        Scalar::Bytes => value.is_bytes(),
    }
}

/// What [`member`] answers for a scalar schema in a fast walk, or `None` for a
/// schema that is not one, or where no level is free.
///
/// A scalar is one type test, and `member` spends a dispatch around it: the
/// fatal-signal flag, a level of descent, the match. The answer is the same
/// with the three read here -- `room` is whether a level is free, read once by
/// a caller asking several branches -- and the flag is read at each call,
/// because a branch asked before this one may have run Python. Only a walk
/// that records nothing may ask: an explaining one reports where a scalar
/// failed.
///
/// **Without a level this declines rather than refusing.** `member` refuses a
/// scalar at the walk's bound as a *stop*, which a complement reads as no
/// answer; a plain `false` here would be a decided refusal, and a complement
/// over it would admit the value -- `complement(recursive(lambda t: {"a?":
/// {"x": {"y": t}}, "b": int | str}))` a value the schema admits, once its
/// union of scalars sits at the bound. Declined, the caller walks the scalar,
/// and `member` refuses at the bound and records why.
#[inline]
pub(super) fn scalar_member(
    schema: &Schema,
    value: &Value<'_, '_>,
    ctx: Ctx<'_>,
    room: bool,
) -> Option<bool> {
    let kind = scalar_of(schema)?;
    room.then(|| !ctx.state.signals.fatal_seen.get() && scalar_admits(kind, value))
}

/// The exact builtin type of `value`, where it is one a reading of leaves and
/// trees of scalars settles: a subclass, and any other type, is the walk's.
#[inline]
pub(super) fn exact_of(value: &Bound<'_, PyAny>) -> Option<Exact> {
    Some(if value.is_exact_instance_of::<PyString>() {
        Exact::Str
    } else if value.is_exact_instance_of::<PyInt>() {
        Exact::Int
    } else if value.is_exact_instance_of::<PyFloat>() {
        Exact::Float
    } else if value.is_exact_instance_of::<PyDict>() {
        Exact::Dict
    } else if value.is_exact_instance_of::<PyList>() {
        Exact::List
    } else if value.is_exact_instance_of::<PyBool>() {
        Exact::Bool
    } else if value.is_none() {
        Exact::None
    } else if value.is_exact_instance_of::<PyBytes>() {
        Exact::Bytes
    } else {
        return None;
    })
}

/// Whether `plan` is read where the walk stands as the walk reads it: a leaf
/// holding a reference to a tree of scalars only where no memo is armed, which
/// keeps the tree's walk and the reach it notes, and where the trail is below
/// its bound, which the tree's walk would stop on. A leaf of scalars alone
/// enters no definition, and the walk's own count of those it enters is left
/// where it stands: it decides only which later member is walked armed, which
/// keeps answers and decides none.
#[inline]
pub(super) fn leaf_reads_here(plan: &LeafPlan, ctx: Ctx<'_>) -> bool {
    !plan.trees
        || (!ctx.state.memo.is_armed() && ctx.state.guard.borrow().height() < MAX_RECURSION_DEPTH)
}

/// What `plan` answers for `value`, whose exact type is `exact`, or `None`
/// where the walk must read it: an `int` past a machine word whose number the
/// leaf reads, which the comparison reads as the walk does. A plan holding a
/// tree is read by [`tree_leaf_admits`].
#[inline]
pub(super) fn leaf_admits(plan: &LeafPlan, value: &Bound<'_, PyAny>, exact: Exact) -> Option<bool> {
    if let Some(decided) = plan.decided(exact) {
        return Some(decided);
    }
    let number = match exact {
        Exact::Int => Number::Int(value.extract::<i64>().map_err(set_aside).ok()?),
        Exact::Bool => Number::Int(i64::from(value.is_truthy().map_err(set_aside).ok()?)),
        Exact::Float => {
            let number = value.cast_exact::<PyFloat>().ok()?.value();
            if let Some(range) = plan.floats() {
                return Some(range.holds(number));
            }
            Number::Float(number)
        }
        _ => Number::None,
    };
    Some(plan.holds(exact, number))
}

/// [`leaf_admits`] for a plan that may hold a reference to a tree: a list or
/// a dict the tree reads on, which no leaf settles, is the walk's
/// ([`Leaf::Walk`](crate::check::index::Leaf)). Over a plan of scalars alone
/// it answers as [`leaf_admits`] does, which decides every list and dict.
#[inline]
pub(super) fn tree_leaf_admits(
    plan: &LeafPlan,
    value: &Bound<'_, PyAny>,
    exact: Exact,
) -> Option<bool> {
    match exact {
        Exact::List | Exact::Dict => plan.decided(exact),
        _ => leaf_admits(plan, value, exact),
    }
}

/// What `plan` answers for a parsed value, read by its tag, or `None` where the
/// walk must read it: an integer past a machine word whose number the leaf
/// reads. A tag is a value's exact type, as `json.loads` builds it, and a
/// number's value is in hand. A plan holding a tree is read by
/// [`tree_json_leaf_admits`].
#[inline]
pub(super) fn json_leaf_admits(plan: &LeafPlan, value: &JsonValue<'_>) -> Option<bool> {
    let (exact, number) = match value {
        JsonValue::Null => (Exact::None, Number::None),
        JsonValue::Bool(truth) => (Exact::Bool, Number::Int(i64::from(*truth))),
        JsonValue::Int(number) => (Exact::Int, Number::Int(*number)),
        JsonValue::BigInt(_) => return plan.decided(Exact::Int),
        JsonValue::Float(number) => match plan.floats() {
            Some(range) => return Some(range.holds(*number)),
            None => (Exact::Float, Number::Float(*number)),
        },
        JsonValue::Str(_) => (Exact::Str, Number::None),
        JsonValue::Array(_) => (Exact::List, Number::None),
        JsonValue::Object(_) => (Exact::Dict, Number::None),
    };
    Some(
        plan.decided(exact)
            .unwrap_or_else(|| plan.holds(exact, number)),
    )
}

/// [`json_leaf_admits`] for a plan that may hold a reference to a tree: an
/// array or an object the tree reads on is the walk's, as
/// [`tree_leaf_admits`] reads a list or a dict.
#[inline]
pub(super) fn tree_json_leaf_admits(plan: &LeafPlan, value: &JsonValue<'_>) -> Option<bool> {
    match value {
        JsonValue::Array(_) => plan.decided(Exact::List),
        JsonValue::Object(_) => plan.decided(Exact::Dict),
        _ => json_leaf_admits(plan, value),
    }
}

/// What a leaf the walk stands at answers for `value`, by its type and number, or `None`
/// where the walk must read it: where the levels below the leaf's own are not free to its
/// deepest type test, the value is one no plan settles ([`exact_of`]), or the walk explains
/// and the leaf refuses, which the walk reports.
///
/// The walk of a leaf opens a level a node around tests the value's type answers, and a
/// complement in one is a settling walk of its own. A list's elements are read so by
/// [`leaf_list_read`](super::sequence::leaf_list_read), the plan found once for the list.
/// Out of line: the arms that ask it are walked by schemas that hold no leaf.
#[inline(never)]
pub(super) fn leaf_alone(plan: &LeafPlan, value: &Value<'_, '_>, ctx: Ctx<'_>) -> Option<bool> {
    // The leaf's own level is open.
    if !ctx.room_for(plan.levels.saturating_sub(1)) || !leaf_reads_here(plan, ctx) {
        return None;
    }
    let admitted = match value {
        Value::Py(value) => tree_leaf_admits(plan, value, exact_of(value)?),
        Value::Json(_, value) => tree_json_leaf_admits(plan, value),
    }?;
    let told = admitted || !ctx.mode.explains();
    #[cfg(test)]
    if told {
        super::taken::note(super::taken::Reading::LeafAlone);
    }
    told.then_some(admitted)
}

/// What [`member`] answers at the root of a walk for a schema that is one scalar
/// kind, or `None` for any other schema.
///
/// A walk that has not begun holds no signal and every level, so nothing the walk
/// reads around the type test can refuse, and a type test runs no Python and
/// reads no state: a validator of a scalar builds neither the walk's state nor
/// its context, and enters no frame of the walk. `is_valid` on an `int`, the
/// interpreter's own call included, reads 22% fewer instructions on the profiled
/// 3.15 wheel, and every other schema a load and a comparison more.
#[inline]
pub(crate) fn root_scalar(schema: &Schema, value: &Bound<'_, PyAny>) -> Option<bool> {
    Some(scalar_admits(scalar_of(schema)?, &Value::Py(value)))
}

/// The scalar kind every position of a sequence takes, with the schema it is
/// the kind of.
///
/// The shape a homogeneous list or tuple of a builtin type takes -- `list[int]`,
/// `tuple[str, ...]` -- and the one whose per-element cost is almost all
/// bookkeeping: a depth guard, a fatal-signal check and a dispatch around a
/// single type test. An explaining walk takes it too: an element that passes
/// its test records nothing, and a reader walks the schema at the position of
/// an element that fails, which is what the walk records.
///
/// **The depth is read, and the level is not held.** Every element sits one
/// level below the container, and the explaining walk reaches each through
/// [`member`], which takes that level and refuses at the bound. The two must
/// refuse together, so this declines to the general path wherever no level is
/// available and lets that path refuse. Holding one is what a caller that can
/// descend needs, and a scalar cannot.
#[inline]
pub(super) fn homogeneous_scalar<'s>(
    prefix: &[Schema],
    tail: Option<&'s Schema>,
    ctx: Ctx<'_>,
) -> Option<(Scalar, &'s Schema)> {
    if !prefix.is_empty() {
        return None;
    }
    let tail = tail?;
    let kind = scalar_of(tail)?;
    ctx.room_to_descend().then_some((kind, tail))
}

/// The branches of a union of scalars every position of a sequence takes:
/// [`homogeneous_scalar`] for `list[int | None]`, which
/// [`check_union`](super::check_union) answers a test per branch. An explaining
/// walk takes it too, and walks an element that fails.
///
/// A branch sits a level below the union, and the union a level below the
/// sequence, so two levels must be free: the union's is held while the
/// branch's is asked for, which is what the walk does with each element, and
/// both are refused together.
#[inline]
pub(super) fn homogeneous_scalar_union<'s>(
    prefix: &[Schema],
    members: &'s [Schema],
    ctx: Ctx<'_>,
) -> Option<&'s [Schema]> {
    if !prefix.is_empty() {
        return None;
    }
    let _union = ctx.descend()?;
    (ctx.room_to_descend() && members.iter().all(|m| scalar_of(m).is_some())).then_some(members)
}

/// Whether an explaining walk would admit `value` against `schema` and record
/// nothing, read without that walk: a scalar whose type test passes, or a union
/// of scalars one of whose tests does, where the levels the walk would take are
/// free and no fatal signal is recorded. `false` says only that the walk must
/// run.
///
/// `validate` explains as it decides, in one walk, so it is the mode a value
/// that belongs is read in. An admitted element of that walk leaves no
/// violation -- a scalar records only a mismatch, and a union returns at the
/// first branch that matches, keeping nothing of the branches before it -- so
/// a sequence of them costs the walk's dispatch and a location pushed and
/// popped at every element, around a test that answers alone.
#[inline]
pub(super) fn admitted_quietly(schema: &Schema, value: &Value<'_, '_>, ctx: Ctx<'_>) -> bool {
    match schema {
        Schema::Union(members) => {
            let Some(_union) = ctx.descend() else {
                return false;
            };
            ctx.room_to_descend()
                && !ctx.state.signals.fatal_seen.get()
                && members.iter().all(|m| scalar_of(m).is_some())
                && scalar_union_admits(members, value)
        }
        _ => scalar_member(schema, value, ctx, ctx.room_to_descend()) == Some(true),
    }
}

/// What admits the values of a container with no walk around each, read off their schema once
/// for the container, where the levels each walk would take are free: a set, a mapping, a
/// tuple of any length, and a list of a union no other reader takes.
///
/// A value it admits is one the walk admits, running no Python and recording nothing, and
/// `false` says only that the walk must run, as [`admitted_quietly`] answers for one value.
pub(super) enum Settled<'a, 'py> {
    /// A union of literals, by its table.
    Table(&'a UnionPlan),
    /// A class, by the type of a value it made ([`is_exactly_a`]).
    Class(&'a Bound<'py, PyAny>),
    /// The same, or `None`: `T | None`.
    ClassOrNone(&'a Bound<'py, PyAny>),
    /// A union of classes and scalar kinds, by each one's test.
    Branches(&'a [Schema], Ctx<'a>),
    /// One scalar kind under bounds.
    Bounds(Bounded<'a>),
}

impl<'a, 'py> Settled<'a, 'py> {
    /// The test of the values of `schema` a level below the walk, or `None` where only a
    /// walk decides them. A scalar kind has none here: each reader has a loop for one.
    ///
    /// The schema's node is told where this is asked and the rest read out of line, so a
    /// container of any other schema pays that one question.
    #[inline]
    pub(super) fn of(schema: &'a Schema, ctx: Ctx<'a>, py: Python<'py>) -> Option<Self> {
        let settled = match schema {
            Schema::Instance(index) if ctx.room_to_descend() => {
                Self::Class(class_at(ctx, *index, py)?)
            }
            Schema::Union(members) if Self::may_be_of(schema) => {
                Self::of_a_union(members, ctx, py)?
            }
            _ => Self::Bounds(Bounded::of_element(schema, ctx, py)?),
        };
        #[cfg(test)]
        super::taken::note(super::taken::Reading::SettledOnce);
        Some(settled)
    }

    /// Whether `schema` may have a test, by its node and one member. A union keeps its
    /// scalar kinds first and its classes past every record, so one of no other member ends
    /// in one of them, and a meet keeps the scalar kind it bounds first.
    #[inline]
    pub(super) fn may_be_of(schema: &Schema) -> bool {
        match schema {
            Schema::Instance(_) | Schema::Refine { .. } => true,
            Schema::Union(members) => {
                may_hold_a_table(members)
                    || ends_in_a_class(members)
                    || members.last().is_some_and(|m| scalar_of(m).is_some())
            }
            Schema::Intersection(members) => members
                .first()
                .is_some_and(|m| matches!(m, Schema::Refine { .. }) || scalar_of(m).is_some()),
            _ => false,
        }
    }

    /// [`Settled::of`] of a union, whose own level is held while a branch's is asked for.
    #[inline(never)]
    fn of_a_union(members: &'a [Schema], ctx: Ctx<'a>, py: Python<'py>) -> Option<Self> {
        #[cfg(test)]
        super::taken::note(super::taken::Reading::SettledUnion);
        if may_hold_a_table(members)
            && let Some(plan) = ctx.index.unions.get(&(members.as_ptr() as usize))
        {
            return ctx.room_for(1 + plan.levels).then_some(Self::Table(plan));
        }
        if !ctx.room_for(2) {
            return None;
        }
        if let [Schema::NoneType, Schema::Instance(index)] = members {
            return Some(Self::ClassOrNone(class_at(ctx, *index, py)?));
        }
        members
            .iter()
            .all(|member| matches!(member, Schema::Instance(_)) || scalar_of(member).is_some())
            .then_some(Self::Branches(members, ctx))
    }

    /// Whether the test admits `value`: `false` for one the walk must read.
    #[inline]
    pub(super) fn admits(&self, value: &Value<'_, '_>) -> bool {
        let Value::Py(object) = value else {
            return false;
        };
        let told = match self {
            Self::Table(plan) => plan.decide_object(object) == Some(true),
            Self::Class(class) => is_exactly_a(object, class),
            Self::ClassOrNone(class) => return made_or_none(value, class),
            Self::Branches(members, ctx) => branch_admits(members, value, object, *ctx),
            Self::Bounds(bounds) => bounds.admits(object) == Some(true),
        };
        #[cfg(test)]
        if told {
            super::taken::note(super::taken::Reading::SettledValue);
        }
        told
    }
}

/// Whether `value` is an instance `class` made, by its type, or `None`.
#[inline]
pub(super) fn made_or_none(value: &Value<'_, '_>, class: &Bound<'_, PyAny>) -> bool {
    let told = matches!(value, Value::Py(object)
        if is_exactly_a(object, class) || object.is_none());
    #[cfg(test)]
    if told {
        super::taken::note(super::taken::Reading::SettledValue);
    }
    told
}

/// Whether a branch of a union of classes and scalar kinds admits `value`, the `object`, by
/// its type, asked in the order the walk asks them. A class `type` did not make
/// ([`made_by_type`]) may answer for an instance of another by code of the caller's, which
/// the walk runs before it asks the branches past it, so past one the walk answers.
#[inline]
fn branch_admits(
    members: &[Schema],
    value: &Value<'_, '_>,
    object: &Bound<'_, PyAny>,
    ctx: Ctx<'_>,
) -> bool {
    for member in members {
        let Schema::Instance(index) = member else {
            if scalar_of(member).is_some_and(|kind| scalar_admits(kind, value)) {
                return true;
            }
            continue;
        };
        let Some(class) = class_at(ctx, *index, object.py()) else {
            return false;
        };
        if is_exactly_a(object, class) {
            return true;
        }
        if !made_by_type(class) {
            return false;
        }
    }
    false
}

/// Whether the last of a union's `members` is a class, as it is where the union holds one
/// beside scalar kinds alone.
#[inline]
pub(super) fn ends_in_a_class(members: &[Schema]) -> bool {
    matches!(members.last(), Some(Schema::Instance(_)))
}

/// Whether some member of a union of scalars admits `value`.
#[inline]
pub(super) fn scalar_union_admits(members: &[Schema], value: &Value<'_, '_>) -> bool {
    members
        .iter()
        .any(|m| scalar_of(m).is_some_and(|kind| scalar_admits(kind, value)))
}

/// A leaf decision: pass `ok` through, recording a type/value mismatch when it is
/// false in explain mode.
///
/// Inlined, and its recording half is not. Every scalar arm of the walk ends
/// here, so on a list of integers this is called once per element and does
/// nothing but return the bool it was handed: out of line, that is twenty-two
/// instructions of call and return around a single test, a fifth of the
/// per-element cost. Inlining leaves the test where the answer already is.
/// The other half is a `Vec` push and a value summary, which only a failing
/// element in explain mode reaches -- it is marked cold so the branch predicts
/// the accepting path and the code sits away from it.
#[inline]
pub(super) fn admit(
    ok: bool,
    schema: &Schema,
    value: &Value<'_, '_>,
    frame: &mut Frame<'_, '_>,
) -> bool {
    let ctx = frame.ctx;
    if !ok && ctx.mode.explains() {
        record_mismatch(schema, value, frame);
    }
    ok
}

/// Record a leaf's type or value mismatch. The half of [`admit`] that allocates.
#[cold]
#[inline(never)]
fn record_mismatch(schema: &Schema, value: &Value<'_, '_>, frame: &mut Frame<'_, '_>) {
    frame
        .out
        .push(mismatch(schema, value, frame.path, frame.ctx));
}

/// Whether `value` is a member of the literal at `index`, the model's singleton
/// [FCB08, §4.2] widened to the values `==` joins to its constant.
///
/// Out of line: a relation walks a literal's constant, so a profile reads this
/// as hot, and inlined into [`member`] its explaining half puts 300 instructions
/// and 48 bytes of frame in every node of every walk, which reads a list nested
/// twenty-five deep 4% dearer in cycles.
#[inline(never)]
pub(super) fn check_literal(
    index: ConstIx,
    value: &Value<'_, '_>,
    frame: &mut Frame<'_, '_>,
) -> bool {
    let ctx = frame.ctx;
    let Some(literal) = const_at(ctx, index, value.py()) else {
        return false;
    };
    // A Python value is compared where it lies, as a refinement's bound is: the
    // walk holds it, so a comparison writes no reference count on it. A parsed
    // value is read out of line ([`parsed_literal_check`]), so the arm a Python
    // value takes is the whole of this check's comparison.
    let ok = match value {
        Value::Py(obj) => fold(literal_matches(obj, literal), value.py(), ctx),
        Value::Json(_, json) => parsed_literal_check(json, literal, value, ctx),
    };
    if !ok && ctx.mode.explains() {
        frame.out.push(Violation {
            code: LITERAL_ERROR.as_str(),
            path: frame.path.clone(),
            expected: format!("the literal {}", summarize_in(literal, ctx)),
            value_summary: summarize_value(value, ctx),
        });
    }
    ok
}

/// Whether `value` is a member of the literal of `literal`: same type and
/// equal, which is the model's singleton [FCB08, §4.2] where `==` joins no
/// other value to the constant and a wider set where it does. The same-type
/// guard rules out Python's cross-type equality (`1 == True == 1.0`), so
/// `Literal[1]` denotes `{1}`, not `{1, True, 1.0}`; within the type it is
/// `==`, so `Literal[0.0]` admits `-0.0`.
/// Returns the comparison result so a raising `__eq__` is folded by the caller.
/// The three probe helpers below take the **value first** and the pooled object
/// second. All three arguments are `&Bound<'_, PyAny>`, so every transposition
/// typechecks, and a reader who has just read two of them carries a prior into
/// the third -- which is the condition under which a transposition gets written.
///
/// The constant itself is answered without the comparison where the answer is
/// fixed: see [`is_the_constant`].
///
/// Inlined at both its call sites, a Python value's in [`check_literal`] and a
/// built one's in [`parsed_literal_check`].
#[expect(
    clippy::inline_always,
    reason = "measured: left to the compiler, the build without a profile calls \
              it out of line from both sites, and a tagged union's walk reads \
              1.5% more instructions"
)]
#[inline(always)]
pub(crate) fn literal_matches(
    value: &Bound<'_, PyAny>,
    literal: &Bound<'_, PyAny>,
) -> PyResult<bool> {
    if is_the_constant(value, literal) {
        return Ok(true);
    }
    // The two types' addresses, read where each value lies: asked through
    // `get_type`, each is a handle made and dropped, a reference count written
    // twice on a type every thread sharing the validator reads.
    Ok(std::ptr::eq(value.get_type_ptr(), literal.get_type_ptr()) && value.eq(literal)?)
}

/// [`check_literal`]'s comparison for a parsed JSON value: a string, an
/// integer, a boolean or null compared where it lies
/// ([`parsed_literal_matches`]), and any other value built into the object
/// `json.loads` would have given and compared.
#[inline(never)]
fn parsed_literal_check(
    json: &JsonValue<'_>,
    literal: &Bound<'_, PyAny>,
    value: &Value<'_, '_>,
    ctx: Ctx<'_>,
) -> bool {
    if let Some(ok) = parsed_literal_matches(json, literal) {
        return ok;
    }
    let built = value.to_python();
    fold(
        built.and_then(|obj| literal_matches(&obj, literal)),
        value.py(),
        ctx,
    )
}

/// [`literal_matches`] for a parsed JSON value and the pooled `literal`,
/// answered from the parsed value where the object `json.loads` would build of
/// it has a builtin type whose equality is its content, or `None` where it is
/// built and compared.
///
/// A JSON string builds an exact `str`, an integer that fits a machine word an
/// exact `int`, a number with a fraction or an exponent an exact `float`, `true`
/// and `false` a `bool`, and `null` is `None`. So the literal's type is that type
/// or the value is not its member, and within the type `==` is the text, the
/// number, the truth or identity: no `__eq__` of the literal's runs, since an
/// exact `str`, `int`, `float` or `bool` has none of its own, and no object is
/// built to be compared and dropped. A literal `str` holding a lone surrogate has
/// no UTF-8 text and equals no parsed string, which is valid UTF-8. An integer
/// past a machine word, an array and an object are built.
pub(super) fn parsed_literal_matches(
    json: &JsonValue<'_>,
    literal: &Bound<'_, PyAny>,
) -> Option<bool> {
    Some(match json {
        JsonValue::Str(text) => literal
            .cast_exact::<PyString>()
            .is_ok_and(|constant| constant.to_str().is_ok_and(|own| own == text.as_ref())),
        JsonValue::Int(number) => {
            literal.is_exact_instance_of::<PyInt>()
                && literal.extract::<i64>().is_ok_and(|own| own == *number)
        }
        JsonValue::Bool(truth) => literal
            .cast_exact::<PyBool>()
            .is_ok_and(|constant| constant.is_true() == *truth),
        #[expect(
            clippy::float_cmp,
            reason = "a literal's equality is `==`, which joins the two zeros and no `nan`"
        )]
        JsonValue::Float(number) => literal
            .cast_exact::<PyFloat>()
            .is_ok_and(|constant| constant.value() == *number),
        JsonValue::Null => literal.is_none(),
        _ => return None,
    })
}

/// Whether `value % operand == 0`. Returns the result so a raising `%` is folded
/// by the caller (a non-numeric value whose modulo is not defined is then a
/// non-multiple).
///
/// The operator, not `__mod__` by name: the dunder is only half of what `%`
/// means. A type that does not know the operand answers `NotImplemented` and the
/// operand's `__rmod__` is asked next, which is how a `Fraction` or a `Decimal`
/// divides an `int` — and `NotImplemented` is truthy, so reading the dunder's
/// result directly reports every such pair a non-multiple.
fn is_multiple_of(value: &Bound<'_, PyAny>, operand: &Bound<'_, PyAny>) -> PyResult<bool> {
    // The remainder compared against zero, which is what the node denotes:
    // `value % operand == 0`. Reading the remainder's truthiness instead asks a
    // different question of any type whose `__bool__` and `__eq__` disagree --
    // `timedelta(0)` is falsy and does not equal `0` -- and the denotation is
    // the one a caller reads.
    if reads_as_itself(value) {
        return value.rem(operand)?.eq(0);
    }
    multiple_as_held(value, operand)
}

/// [`is_multiple_of`] of what a value of any other type holds ([`held`]).
#[inline(never)]
fn multiple_as_held(value: &Bound<'_, PyAny>, operand: &Bound<'_, PyAny>) -> PyResult<bool> {
    let held = held(value, intern!(value.py(), "__mod__"))?;
    held.as_ref().unwrap_or(value).rem(operand)?.eq(0)
}

/// What a predicate says of a value.
enum Said<'py> {
    /// Whether what it returned is true.
    Passes(bool),
    /// Nothing yet: it returned a computation that has still to run, which is
    /// carried here ([`has_still_to_run`]).
    Unfinished(Bound<'py, PyAny>),
}

/// Run a user predicate and read what it says off the truth of what it returned,
/// where the thread's stack has room for the Python it runs: before 3.14, off
/// musl, `WalkState::room_for_python` asks.
fn ask<'py>(
    value: &Bound<'py, PyAny>,
    predicate: &Bound<'py, PyAny>,
    state: &WalkState,
) -> PyResult<Said<'py>> {
    #[cfg(all(not(PyPy), not(Py_3_14), not(target_env = "musl")))]
    state.room_for_python()?;
    #[cfg(any(PyPy, Py_3_14, target_env = "musl"))]
    let _ = state;
    let returned = predicate.call1((value,))?;
    if let Ok(answer) = returned.cast_exact::<PyBool>() {
        return Ok(Said::Passes(answer.is_true()));
    }
    let passes = returned.is_truthy()?;
    if passes && has_still_to_run(&returned)? {
        return Ok(Said::Unfinished(returned));
    }
    Ok(Said::Passes(passes))
}

/// `types.AsyncGeneratorType`, resolved once per process.
static ASYNC_GENERATOR: PyOnceLock<Py<PyType>> = PyOnceLock::new();

/// Whether `returned`, a true value, is a computation that has still to run: a
/// generator, an async generator, or an awaitable with no truth of its own, as a
/// coroutine and a `Future` are. Each is true whatever it goes on to say, so its
/// truth is no answer, and a refinement is well formed where its predicate is a
/// proposition [JV20, Fig. 3.3].
///
/// A number, a text and a container each have a truth of their own, and are told
/// by a flag of their type before any name is looked up: asking a type for a name
/// it has not is a tenth of the call. A generator is told by its frame, the
/// attribute `inspect` documents, so one a compiled module makes is told too, and
/// only an iterator is asked for it. An iterator that is no generator, a file or a
/// `map`, is what the call computed, and its truth is read as any object's is.
#[inline(never)]
fn has_still_to_run(returned: &Bound<'_, PyAny>) -> PyResult<bool> {
    if returned.is_instance_of::<PyInt>()
        || returned.is_instance_of::<PyString>()
        || returned.is_instance_of::<PyList>()
        || returned.is_instance_of::<PyTuple>()
        || returned.is_instance_of::<PyDict>()
    {
        return Ok(false);
    }
    let py = returned.py();
    let ty = returned.get_type();
    if returned.cast::<PyIterator>().is_ok() {
        return ty.hasattr(intern!(py, "gi_frame"));
    }
    if ty.is(ASYNC_GENERATOR.import(py, "types", "AsyncGeneratorType")?) {
        return Ok(true);
    }
    Ok(ty.hasattr(intern!(py, "__await__"))?
        && !ty.hasattr(intern!(py, "__bool__"))?
        && !ty.hasattr(intern!(py, "__len__"))?)
}

/// Membership for a refinement: the base, and every constraint on a member of
/// it, a base type refined by predicates [JV20, §3.2].
///
/// Constraints narrow the base set, so they are asked only of a base member,
/// with one exception: a length bound on a container, which
/// [`lengths_before_elements`] asks before the elements. The loop below asks it
/// again, where it holds and records nothing unless the walk ran code that
/// changed the value; a parsed value runs none, so it is not asked again
/// ([`parsed_for_constraints`]).
///
/// A scalar base that admits the value is its type test ([`scalar_member`])
/// rather than a walk, and is told first: it has no elements, so a refinement
/// of one, asked once per element of a list of them, pays nothing for the
/// lengths, and a container's pays nothing for the type test. A scalar base
/// that refuses the value is walked, which records where. The loop is the one
/// place [`check_constraint`] is called, which is what keeps it inlined here: a
/// second call site moves it out of line and costs a list of refined elements
/// 7% of its instructions.
pub(super) fn check_refine(
    base: &Schema,
    constraints: &[Constraint],
    value: &Value<'_, '_>,
    frame: &mut Frame<'_, '_>,
) -> bool {
    let holds = if scalar_of(base).is_some() {
        scalar_member(base, value, frame.ctx, frame.ctx.room_to_descend()) == Some(true)
            || member(base, value, frame)
    } else {
        let has_elements = matches!(
            base,
            Schema::Seq { .. } | Schema::Coll { .. } | Schema::KeyedMap { .. }
        );
        (!has_elements || lengths_before_elements(base, constraints, value, frame))
            && member(base, value, frame)
    };
    if !holds {
        return false;
    }
    // A Python value is borrowed for the whole check, as the bound is: the walk
    // holds it, so a passing check writes no reference count on it.
    let built;
    let obj = match value {
        Value::Py(obj) => *obj,
        Value::Json(py, parsed) => {
            if !matches!(parsed, JsonValue::Object(_) | JsonValue::Array(_))
                && !frame.ctx.mode.explains()
                && let Some(answer) = parsed_bounds_hold(constraints, parsed, frame.ctx, *py)
            {
                return answer;
            }
            match parsed_for_constraints(base, constraints, value, &frame.ctx) {
                ControlFlow::Continue(obj) => {
                    built = obj;
                    &built
                }
                ControlFlow::Break(answer) => return answer,
            }
        }
    };
    constraints_hold(constraints, obj, frame)
}

/// Whether `obj`, a member of a refinement's base, satisfies every one of its
/// constraints, each recorded as it fails where the walk explains.
///
/// A refinement is the meet of its constraints, so a predicate is asked of no
/// value another constraint refused, as [`check_intersection`] asks a member
/// running one: the rule would read what that constraint was there to guarantee.
/// The constraints are held sorted and a predicate sorts last, so a failure
/// leaves the ones before the first predicate to ask.
///
/// [`check_intersection`]: crate::check::walk::check_intersection
///
/// The one caller of [`check_constraint`], which keeps it inlined here, and
/// inlined into each caller: a call per element costs a list of strings under a
/// pattern 2.3% of its instructions (`--binding-pattern`).
#[expect(
    clippy::inline_always,
    reason = "measured: a call per element read +2.3% on the pattern walk"
)]
#[inline(always)]
pub(super) fn constraints_hold(
    constraints: &[Constraint],
    obj: &Bound<'_, PyAny>,
    frame: &mut Frame<'_, '_>,
) -> bool {
    let mut ok = true;
    let mut left = constraints;
    while let [constraint, after @ ..] = left {
        left = after;
        if !check_constraint(constraint, obj, frame) {
            ok = false;
            if stop(frame.ctx.mode, frame) {
                return false;
            }
            left = before_the_predicates(left);
        }
    }
    ok
}

/// The constraints of `sorted` that run no caller's code: every one before the
/// first predicate.
#[cold]
fn before_the_predicates(sorted: &[Constraint]) -> &[Constraint] {
    at_the_predicates(sorted).0
}

/// The constraints of `sorted` that run no caller's code, and the predicates after them.
pub(super) fn at_the_predicates(sorted: &[Constraint]) -> (&[Constraint], &[Constraint]) {
    let predicates =
        sorted.partition_point(|constraint| !matches!(constraint, Constraint::Predicate(_)));
    sorted.split_at_checked(predicates).unwrap_or((sorted, &[]))
}

/// Whether `value` passes every one of `predicates`, asked in turn, or a break with the
/// first that refuses it.
pub(super) fn predicates_hold(
    predicates: &[Constraint],
    value: &Bound<'_, PyAny>,
    frame: &mut Frame<'_, '_>,
) -> ControlFlow<PredIx, bool> {
    for constraint in predicates {
        if let Constraint::Predicate(index) = constraint
            && !check_predicate(*index, value, frame)
        {
            return ControlFlow::Break(*index);
        }
    }
    ControlFlow::Continue(true)
}

/// The machine integers every one of `constraints` admits, as an inclusive range,
/// where each is an order bound whose operand is an exact `int` that fits a
/// machine word, and `None` elsewhere: a bound the rich comparison must read.
///
/// An exact `int` compared with an exact `int` is the two numbers compared, runs
/// no Python and reads nothing else, so for a value that fits a word the range
/// answers what the comparisons answer. Read once for a list
/// ([`refined_list_matches`](super::sequence)): the operand costs its read once,
/// where a read per comparison costs more than the comparison it replaces.
pub(super) fn machine_range<'c>(
    constraints: impl IntoIterator<Item = &'c Constraint>,
    ctx: Ctx<'_>,
    py: Python<'_>,
) -> Option<(i64, i64)> {
    let word = |index: OperandIx| {
        let operand = operand_at(ctx, index, py)?;
        operand
            .is_exact_instance_of::<PyInt>()
            .then(|| operand.extract::<i64>().map_err(set_aside).ok())?
    };
    let (mut least, mut most) = (i64::MIN, i64::MAX);
    for constraint in constraints {
        match constraint {
            Constraint::Ge(i) => least = least.max(word(*i)?),
            Constraint::Gt(i) => least = least.max(word(*i)?.checked_add(1)?),
            Constraint::Le(i) => most = most.min(word(*i)?),
            Constraint::Lt(i) => most = most.min(word(*i)?.checked_sub(1)?),
            _ => return None,
        }
    }
    Some((least, most))
}

/// The floats every one of `constraints` admits, where each is an order bound
/// whose operand the index holds as a float ([`float_operand`]), and `None`
/// elsewhere: a bound the rich comparison must read.
///
/// A `float` under such a bound is the two floats compared
/// ([`floats_compared`]), so the bounds together are an interval of floats,
/// each end open or closed. Read once for a list ([`float_range_list`]), as
/// [`machine_range`] is for integers: an element is then its two comparisons,
/// with no constraint's dispatch and no read of the index around them.
///
/// [`float_operand`]: crate::check::index::ValidatorIndex::float_operand
/// [`float_range_list`]: super::sequence
#[inline(never)]
pub(super) fn float_range<'c>(
    constraints: impl IntoIterator<Item = &'c Constraint>,
    ctx: Ctx<'_>,
) -> Option<FloatRange> {
    let float = |index: &OperandIx| {
        ctx.index
            .float_operand(index.get())
            .filter(|operand| !operand.is_nan())
    };
    let mut range = FloatRange::EVERY;
    for constraint in constraints {
        match constraint {
            Constraint::Ge(i) => range.raise_floor(float(i)?, false),
            Constraint::Gt(i) => range.raise_floor(float(i)?, true),
            Constraint::Le(i) => range.lower_ceiling(float(i)?, false),
            Constraint::Lt(i) => range.lower_ceiling(float(i)?, true),
            _ => return None,
        }
    }
    Some(range)
}

/// An interval of floats, each end open or closed ([`float_range`]).
#[derive(Clone, Copy)]
pub(super) struct FloatRange {
    floor: f64,
    floor_open: bool,
    ceiling: f64,
    ceiling_open: bool,
}

impl FloatRange {
    /// Every float but `nan`, which no order bound admits.
    const EVERY: Self = Self {
        floor: f64::NEG_INFINITY,
        floor_open: false,
        ceiling: f64::INFINITY,
        ceiling_open: false,
    };

    /// The range narrowed by a lower bound at `floor`, open where it is `>`.
    fn raise_floor(&mut self, floor: f64, open: bool) {
        match floor.partial_cmp(&self.floor) {
            Some(Ordering::Greater) => (self.floor, self.floor_open) = (floor, open),
            Some(Ordering::Equal) => self.floor_open |= open,
            _ => {}
        }
    }

    /// The range narrowed by an upper bound at `ceiling`, open where it is `<`.
    fn lower_ceiling(&mut self, ceiling: f64, open: bool) {
        match ceiling.partial_cmp(&self.ceiling) {
            Some(Ordering::Less) => (self.ceiling, self.ceiling_open) = (ceiling, open),
            Some(Ordering::Equal) => self.ceiling_open |= open,
            _ => {}
        }
    }

    /// Whether `number` lies in the range: each bound's comparison, so `nan`
    /// lies in none.
    #[inline]
    pub(super) fn holds(self, number: f64) -> bool {
        let above = if self.floor_open {
            number > self.floor
        } else {
            number >= self.floor
        };
        let below = if self.ceiling_open {
            number < self.ceiling
        } else {
            number <= self.ceiling
        };
        above && below
    }
}

/// The lengths every one of `constraints` admits, as an inclusive range, where
/// each is a length bound, and `None` elsewhere: a bound the range does not say.
///
/// The length of an exact `str` is its count of code points, which `len` reads
/// off the string and runs no Python for, so for a string of that type the
/// range answers what the bounds answer. Read once for a list
/// ([`length_range_list`](super::sequence)), as [`machine_range`] is.
pub(super) fn length_range<'c>(
    constraints: impl IntoIterator<Item = &'c Constraint>,
) -> Option<(usize, usize)> {
    let (mut least, mut most) = (0, usize::MAX);
    for constraint in constraints {
        match constraint {
            Constraint::MinLen(n) => least = least.max(*n),
            Constraint::MaxLen(n) => most = most.min(*n),
            _ => return None,
        }
    }
    Some((least, most))
}

/// The one scalar kind of `int`, `float` and `str` every member of a meet is or refines, a
/// refinement of the top beside one of the kind among them -- `int` met with
/// `Annotated[object, Ge(0)]`, whose bound is asked of an `int` alone -- or `None` where a
/// member is any other node.
///
/// `⟦b⟧ ∩ ⟦c1⟧ ∩ ⟦c2⟧` is one refinement of the kind [JV20, §3.2], so the bounds of every
/// member are read together. A reading of the meet and not a fold of it: the meet keeps its
/// members, which a rule reads one at a time.
pub(super) fn kind_of_a_meet(members: &[Schema]) -> Option<&Schema> {
    let mut kind: Option<&Schema> = None;
    for member in members {
        let base = match member {
            Schema::Refine { base, .. } => &**base,
            member => member,
        };
        match (base, kind) {
            (Schema::Anything(_), _)
            | (Schema::Int, Some(Schema::Int))
            | (Schema::Float, Some(Schema::Float))
            | (Schema::Str, Some(Schema::Str)) => {}
            (Schema::Int | Schema::Float | Schema::Str, None) => kind = Some(base),
            _ => return None,
        }
    }
    kind
}

/// How the values of one scalar kind under bounds are read: one range, and one pattern
/// beside it, held across the values of a list, a mapping or a parsed array.
///
/// Each kind reads a value by a function of its own, so a scan of a list chooses the kind
/// once for the list and not at each element.
pub(super) enum Bounded<'i> {
    /// Machine words between two.
    Words(Words),
    /// Floats in an interval.
    Floats(FloatRange),
    /// Texts of a length between two, which a program matches where there is one.
    Texts(Texts<'i>),
}

/// The machine words between two, until a value past the word is met: its read raises, and
/// no value after it is read here.
pub(super) struct Words {
    least: i64,
    most: i64,
    is_reading: Cell<bool>,
}

impl Words {
    fn between((least, most): (i64, i64)) -> Self {
        let is_reading = Cell::new(true);
        Self {
            least,
            most,
            is_reading,
        }
    }

    fn holds(&self, word: i64) -> bool {
        self.least <= word && word <= self.most
    }

    /// Whether the range holds `item`, where it is a machine word.
    #[inline]
    pub(super) fn admits(&self, item: &Bound<'_, PyAny>) -> Option<bool> {
        if !self.is_reading.get() {
            return None;
        }
        let word = machine_word(item).unwrap_or_else(|()| {
            self.is_reading.set(false);
            None
        });
        word.map(|word| self.holds(word))
    }
}

/// The texts of a length between two, which the program matches where there is one.
pub(super) struct Texts<'i> {
    least: usize,
    most: usize,
    pub(super) program: Option<&'i Regex>,
}

impl<'i> Texts<'i> {
    fn of((program, (least, most)): (Option<&'i Regex>, (usize, usize))) -> Self {
        Self {
            least,
            most,
            program,
        }
    }

    fn has_length(&self, length: usize) -> bool {
        self.least <= length && length <= self.most
    }

    /// Whether `item` has a length in the range, where it is an exact `str`.
    #[inline]
    pub(super) fn has_its_length(&self, item: &Bound<'_, PyAny>) -> Option<bool> {
        exact_text_length(item).map(|length| self.has_length(length))
    }

    /// Whether the bounds and the program admit `item`, where it is an exact `str`.
    #[inline]
    pub(super) fn admits(&self, item: &Bound<'_, PyAny>) -> Option<bool> {
        match (self.has_its_length(item)?, self.program) {
            (true, Some(program)) => Some(program.is_match(exact_text(item)?)),
            (held, _) => Some(held),
        }
    }

    /// Whether they admit a parsed text, counted only where a length is asked of it.
    #[inline]
    fn admits_text(&self, text: &str) -> bool {
        let is_bounded = (self.least, self.most) != (0, usize::MAX);
        (!is_bounded || self.has_length(text.chars().count()))
            && self.program.is_none_or(|program| program.is_match(text))
    }
}

impl FloatRange {
    /// Whether the interval holds `item`, where it is an exact `float`.
    #[inline]
    pub(super) fn admits(&self, item: &Bound<'_, PyAny>) -> Option<bool> {
        let float = item.cast_exact::<PyFloat>().ok()?;
        Some(self.holds(float.value()))
    }
}

impl<'i> Bounded<'i> {
    /// The reading of a meet of `kind` and the bounds of its `members`
    /// ([`kind_of_a_meet`]), or `None` where a bound has none.
    pub(super) fn of(
        kind: &Schema,
        members: &[Schema],
        ctx: Ctx<'i>,
        py: Python<'_>,
    ) -> Option<Self> {
        let bounds = members.iter().flat_map(|member| match member {
            Schema::Refine { constraints, .. } => &constraints[..],
            _ => &[],
        });
        let read = match kind {
            Schema::Int => Self::Words(Words::between(machine_range(bounds, ctx, py)?)),
            Schema::Float => Self::Floats(float_range(bounds, ctx)?),
            _ => Self::Texts(Texts::of(text_range(bounds, &ctx)?)),
        };
        #[cfg(test)]
        super::taken::note(super::taken::Reading::BoundsOnce);
        Some(read)
    }

    /// [`Bounded::of`] the one refinement or the meet that `element` is, where the three
    /// levels to its kind's type test are free below the level the walk is at.
    ///
    /// The element's node is told where this is asked, and the rest read out of line, so a
    /// mapping or a document of any other element pays the one test.
    #[inline]
    pub(super) fn of_element(element: &Schema, ctx: Ctx<'i>, py: Python<'_>) -> Option<Self> {
        match element {
            Schema::Intersection(members) => Self::of_members(members, ctx, py),
            Schema::Refine { .. } => Self::of_members(std::slice::from_ref(element), ctx, py),
            _ => None,
        }
    }

    /// [`Bounded::of_element`] of the element's `members`.
    #[inline(never)]
    fn of_members(members: &[Schema], ctx: Ctx<'i>, py: Python<'_>) -> Option<Self> {
        if ctx.state.depth.get() + 3 > MAX_WALK_DEPTH {
            return None;
        }
        Self::of(kind_of_a_meet(members)?, members, ctx, py)
    }

    /// Whether the bounds admit `item`, where it is a machine word, an exact `float` or an
    /// exact `str` of the kind, and `None` for any other value, which is walked.
    #[expect(
        clippy::inline_always,
        reason = "measured: left to `#[inline]` a mapping of integers under one bound reads 9% \
                  more instructions, a call at each value"
    )]
    #[inline(always)]
    pub(super) fn admits(&self, item: &Bound<'_, PyAny>) -> Option<bool> {
        match self {
            Self::Words(words) => words.admits(item),
            Self::Floats(range) => range.admits(item),
            Self::Texts(texts) => texts.admits(item),
        }
    }

    /// [`Bounded::admits`] of a parsed value, whose number or text is in hand.
    #[inline]
    pub(super) fn admits_parsed(&self, item: &JsonValue<'_>) -> Option<bool> {
        match (self, item) {
            (Self::Words(words), JsonValue::Int(word)) => Some(words.holds(*word)),
            (Self::Words(words), JsonValue::Bool(truth)) => Some(words.holds(i64::from(*truth))),
            (Self::Floats(range), JsonValue::Float(number)) => Some(range.holds(*number)),
            (Self::Texts(texts), JsonValue::Str(text)) => Some(texts.admits_text(text)),
            _ => None,
        }
    }
}

/// Whether `constraints` hold of a parsed number or text, compared where it lies, or
/// `None` where one of them reads the object `json.loads` would build.
#[inline(never)]
pub(super) fn parsed_bounds_hold(
    constraints: &[Constraint],
    value: &JsonValue<'_>,
    ctx: Ctx<'_>,
    py: Python<'_>,
) -> Option<bool> {
    #[cfg(test)]
    super::taken::note(super::taken::Reading::ParsedBounds);
    let read = match value {
        JsonValue::Int(_) | JsonValue::Bool(_) => {
            Bounded::Words(Words::between(machine_range(constraints, ctx, py)?))
        }
        JsonValue::Float(_) => Bounded::Floats(float_range(constraints, ctx)?),
        JsonValue::Str(_) => Bounded::Texts(Texts::of(text_range(constraints, &ctx)?)),
        _ => return None,
    };
    read.admits_parsed(value)
}

/// The one pattern among `constraints`, as the index compiled it, and the range
/// of lengths the rest admit, where every other constraint is a length bound;
/// `None` for two patterns, any other constraint, or a pattern the index does not
/// hold, which [`check_constraint`] compiles itself.
///
/// Read once for a list ([`pattern_list`](super::sequence)), as
/// [`length_range`] is: an element's check finds its pattern in the index by the
/// pattern's address at every element.
pub(super) fn pattern_range<'i>(
    constraints: &[Constraint],
    ctx: &Ctx<'i>,
) -> Option<(&'i Regex, (usize, usize))> {
    let (program, lengths) = text_range(constraints, ctx)?;
    Some((program?, lengths))
}

/// [`pattern_range`] of constraints that may hold no pattern.
fn text_range<'i, 'c>(
    constraints: impl IntoIterator<Item = &'c Constraint>,
    ctx: &Ctx<'i>,
) -> Option<(Option<&'i Regex>, (usize, usize))> {
    let (mut program, mut least, mut most) = (None, 0, usize::MAX);
    for constraint in constraints {
        match constraint {
            Constraint::Regex(pattern) if program.is_none() => {
                program = Some(&**ctx.index.regexes.get(&(pattern.as_ptr() as usize))?);
            }
            Constraint::MinLen(n) => least = least.max(*n),
            Constraint::MaxLen(n) => most = most.min(*n),
            _ => return None,
        }
    }
    Some((program, (least, most)))
}

/// `value`'s text, where it is an exact `str` that holds no lone surrogate, the
/// text a pattern matches.
#[inline]
pub(super) fn exact_text<'v>(value: &'v Bound<'_, PyAny>) -> Option<&'v str> {
    value
        .cast_exact::<PyString>()
        .ok()?
        .to_str()
        .map_err(set_aside)
        .ok()
}

/// The length of `value`, where it is an exact `str`.
#[inline]
pub(super) fn exact_text_length(value: &Bound<'_, PyAny>) -> Option<usize> {
    if !value.is_exact_instance_of::<PyString>() {
        return None;
    }
    value.len().map_err(set_aside).ok()
}

/// `value` as a machine word, where it is an `int` that fits one, a subclass's
/// read as the number it holds ([`held`]).
///
/// `Ok(None)` for a value that is no `int`, and `Err` for one past the word,
/// whose read raises and is dropped here: a caller reading a list stops asking,
/// so a list of such values pays that once. The exact type is asked first, a
/// comparison of two pointers where the subclass test reads the type's flags.
#[inline]
pub(super) fn machine_word(value: &Bound<'_, PyAny>) -> Result<Option<i64>, ()> {
    if !(value.is_exact_instance_of::<PyInt>() || value.is_instance_of::<PyInt>()) {
        return Ok(None);
    }
    value.extract::<i64>().map(Some).map_err(set_aside)
}

/// The object a refinement's constraints read off a parsed JSON value -- the
/// one `json.loads` would have given -- or the answer where none is built.
///
/// None is built where every constraint is a length bound its container was
/// asked before its elements: a document runs no code, so those hold as they
/// were asked. Out of line, so the reading of a Python value pays nothing for
/// it.
#[inline(never)]
fn parsed_for_constraints<'py>(
    base: &Schema,
    constraints: &[Constraint],
    value: &Value<'py, '_>,
    ctx: &Ctx<'_>,
) -> ControlFlow<bool, Bound<'py, PyAny>> {
    if constraints
        .iter()
        .all(|constraint| matches!(constraint, Constraint::MinLen(_) | Constraint::MaxLen(_)))
        && is_of_its_kind(base, value)
    {
        return ControlFlow::Break(true);
    }
    match value.to_python() {
        Ok(obj) => ControlFlow::Continue(obj),
        Err(err) => {
            record_if_fatal(err, value.py(), *ctx);
            ControlFlow::Break(false)
        }
    }
}

/// Ask a container's length bounds where a fixed shape asks its arity: after
/// the kind test the base makes first, and before any element.
///
/// `[int, int]` refuses five elements with `list_length` alone, and
/// `Annotated[list[int], MinLen(1)]` is decided equal to `[int, int, ...]`, so
/// the two spellings of one set are refused at the same step -- and a list too
/// long for its bound is refused without reading what it holds, as a wrong
/// length ends the walk of a fixed shape.
#[inline(never)]
fn lengths_before_elements(
    base: &Schema,
    constraints: &[Constraint],
    value: &Value<'_, '_>,
    frame: &mut Frame<'_, '_>,
) -> bool {
    let ctx = frame.ctx;
    if !is_of_its_kind(base, value) {
        return true;
    }
    // The length every bound reads, taken once and the way the constraint takes
    // it. A JSON array holds its items as the list built from it would, so its
    // count is read without building one; a JSON object may repeat a key, which
    // the dict built from it does not, so its distinct keys are counted where
    // it lies.
    let len = match value {
        Value::Json(_, JsonValue::Array(items)) => Some(items.len()),
        Value::Json(_, JsonValue::Object(entries)) => Some(distinct_keys(entries)),
        Value::Json(..) | Value::Py(_) => {
            match value.to_python().and_then(|obj| stored_len(&obj, &ctx)) {
                Ok(len) => Some(len),
                Err(err) => {
                    record_if_fatal(err, value.py(), ctx);
                    None
                }
            }
        }
    };
    let mut ok = true;
    for constraint in constraints {
        let held = length_holds(constraint, len, value, frame);
        if child_stops(held, &mut ok, frame) {
            return false;
        }
    }
    ok
}

/// Whether a length satisfies `constraint` where it bounds one, recorded as
/// [`check_constraint`] records it; any other constraint holds here. A length
/// that could not be read satisfies no bound.
fn length_holds(
    constraint: &Constraint,
    len: Option<usize>,
    value: &Value<'_, '_>,
    frame: &mut Frame<'_, '_>,
) -> bool {
    let ctx = frame.ctx;
    let (ok, code, expected) = match constraint {
        Constraint::MinLen(n) => (
            len.is_some_and(|len| len >= *n),
            TOO_SHORT,
            Expected::Length(">=", *n),
        ),
        Constraint::MaxLen(n) => (
            len.is_some_and(|len| len <= *n),
            TOO_LONG,
            Expected::Length("<=", *n),
        ),
        _ => return true,
    };
    if !ok && ctx.mode.explains() {
        record_failure(
            code,
            &expected,
            summarize_value(value, ctx),
            value.py(),
            frame,
        );
    }
    ok
}

/// Whether `value` passes the kind test a container base makes before reading
/// any element: a list or a JSON array, a tuple, a set, a frozenset, a dict or
/// a JSON object. The tests are the ones each container's walk makes first, and
/// they have to stay those: a union decides a branch refused here without
/// walking it, so a test refusing a value the walk admits would move a verdict.
pub(super) fn is_of_its_kind(base: &Schema, value: &Value<'_, '_>) -> bool {
    match (base, value) {
        (Schema::Seq { container, .. }, Value::Py(v)) => match container {
            SeqKind::List => v.is_instance_of::<PyList>(),
            SeqKind::Tuple => v.is_instance_of::<PyTuple>(),
        },
        (
            Schema::Seq {
                container: SeqKind::List,
                ..
            },
            Value::Json(_, JsonValue::Array(_)),
        )
        | (Schema::KeyedMap { .. }, Value::Json(_, JsonValue::Object(_))) => true,
        (Schema::Coll { container, .. }, Value::Py(v)) => match container {
            CollKind::Set => v.is_instance_of::<PySet>(),
            CollKind::FrozenSet => v.is_instance_of::<PyFrozenSet>(),
        },
        (Schema::KeyedMap { .. }, Value::Py(v)) => v.is_instance_of::<PyDict>(),
        _ => false,
    }
}

/// A builtin container the walk counts, with the tests that recognize one.
///
/// Two tests rather than one, and the first is what keeps the common reading
/// cheap: an exact container overrides nothing, so its own `__len__` *is* the
/// base's and asking its type for the slot buys a dictionary lookup per length
/// bound and learns nothing.
struct Sized {
    base: Base,
    is_exact: fn(&Bound<'_, PyAny>) -> bool,
    is_kind: fn(&Bound<'_, PyAny>) -> bool,
}

/// Every container whose length is the count of what it holds, most common
/// first: a length bound meets a string more often than a frozenset.
const SIZED: [Sized; 7] = [
    Sized {
        base: Base::Str,
        is_exact: |value| value.is_exact_instance_of::<PyString>(),
        is_kind: |value| value.is_instance_of::<PyString>(),
    },
    Sized {
        base: Base::List,
        is_exact: |value| value.is_exact_instance_of::<PyList>(),
        is_kind: |value| value.is_instance_of::<PyList>(),
    },
    Sized {
        base: Base::Dict,
        is_exact: |value| value.is_exact_instance_of::<PyDict>(),
        is_kind: |value| value.is_instance_of::<PyDict>(),
    },
    Sized {
        base: Base::Tuple,
        is_exact: |value| value.is_exact_instance_of::<PyTuple>(),
        is_kind: |value| value.is_instance_of::<PyTuple>(),
    },
    Sized {
        base: Base::Bytes,
        is_exact: |value| value.is_exact_instance_of::<PyBytes>(),
        is_kind: |value| value.is_instance_of::<PyBytes>(),
    },
    Sized {
        base: Base::Set,
        is_exact: |value| value.is_exact_instance_of::<PySet>(),
        is_kind: |value| value.is_instance_of::<PySet>(),
    },
    Sized {
        base: Base::FrozenSet,
        is_exact: |value| value.is_exact_instance_of::<PyFrozenSet>(),
        is_kind: |value| value.is_instance_of::<PyFrozenSet>(),
    },
];

/// The length of a value, read the way the rest of the walk reads it.
///
/// **One value has one length.** A container subclass may override `__len__`
/// and say anything; a `MinLen(5)` that believed it, beside a shape counting the
/// storage, would make the two constraints describe different sets, and a value
/// could satisfy each in a different sense. A length that two parts of one
/// schema disagree about is not a property of the value, and a set defined by
/// one is not a set.
///
/// **And a length has one source.** The C accessor is not it: `PyTuple_Size`
/// reads the storage on `CPython` and goes through the object's own `__len__`
/// on `PyPy`'s `cpyext`, which is the overridden answer again under another
/// name. An exact container overrides nothing and is asked directly; a subclass
/// that overrides is asked of the base type's slot, through [`held_len`].
///
/// An object that is none of these -- one with a `__len__` and no builtin
/// container behind it -- answers for itself, because there is no storage to
/// read past it and `__len__` is the whole of what it holds.
///
/// The context is lent rather than copied: only a subclass reads it, and a
/// refinement asks a length of every element it bounds.
pub(super) fn stored_len(value: &Bound<'_, PyAny>, ctx: &Ctx<'_>) -> PyResult<usize> {
    for sized in &SIZED {
        if (sized.is_exact)(value) {
            return value.len();
        }
        if (sized.is_kind)(value) {
            return if reads_its_length(value, sized.base, *ctx) {
                value.len()
            } else {
                held_len(value, sized.base)
            };
        }
    }
    value.len()
}

/// What a violation would say, carried unrendered until one is recorded.
///
/// Naming a bound takes the bound's `repr`, and a value that belongs produces no
/// violation to name it in. Rendering eagerly therefore makes accepting a value
/// cost the size of the schema's *operand* rather than the size of the value.
enum Expected<'py> {
    /// A comparison against a pool operand, as `symbol operand`.
    Order(&'static str, &'py Bound<'py, PyAny>),
    /// A length bound, as `length symbol n`.
    Length(&'static str, usize),
    /// A divisibility operand from the pool.
    Multiple(&'py Bound<'py, PyAny>),
    /// A pattern the whole string must match.
    Pattern(&'py str),
    /// A predicate the value did not pass, carrying the callable, named where a
    /// violation is recorded ([`predicate_name`]).
    Passing(&'py Bound<'py, PyAny>),
    /// A predicate that raised, carrying the callable and the exception it
    /// raised. Only ever built on the failing path, and rendered only where a
    /// violation is recorded: its text is the exception's own `__str__`, code
    /// the deciding walk has no reason to run.
    Raised(&'py Bound<'py, PyAny>, Bound<'py, PyBaseException>),
    /// A predicate that returned a computation still to run
    /// ([`has_still_to_run`]), carrying the callable and what it returned.
    Unfinished(&'py Bound<'py, PyAny>, Bound<'py, PyAny>),
}

impl Expected<'_> {
    /// Render the message. Called once per recorded violation, never per check.
    fn render(&self, ctx: Ctx<'_>, py: Python<'_>) -> String {
        match self {
            Self::Order(symbol, operand) => format!("{symbol} {}", summarize_in(operand, ctx)),
            Self::Length(symbol, n) => format!("length {symbol} {n}"),
            Self::Multiple(operand) => format!("a multiple of {}", summarize_in(operand, ctx)),
            Self::Pattern(pattern) => pattern_text(pattern, ctx, py),
            Self::Passing(predicate) => format!("a passing {}", predicate_name(predicate, ctx)),
            Self::Raised(predicate, error) => {
                format!(
                    "a passing {} (raised {})",
                    predicate_name(predicate, ctx),
                    raised_text(error, ctx)
                )
            }
            Self::Unfinished(predicate, returned) => {
                format!(
                    "a passing {} (returned an unfinished {}, which is no answer)",
                    predicate_name(predicate, ctx),
                    type_name(returned, ctx)
                )
            }
        }
    }
}

/// What a text `pattern` refuses is told to match, written at the pattern's first refusal and
/// copied at each one after ([`RefusalTexts`](crate::check::index::RefusalTexts)).
///
/// The address of the pattern's text is the key its program is held by, and it is no union's:
/// each is a live buffer of the schema's own, the one or the other.
fn pattern_text(pattern: &str, ctx: Ctx<'_>, py: Python<'_>) -> String {
    let node = pattern.as_ptr() as usize;
    ctx.index.texts.held(node, py).unwrap_or_else(|| {
        let text = ["a string matching ", &quoted(pattern)].concat();
        ctx.index.texts.keep(node, &text, py);
        text
    })
}

/// Check one order bound (`Ge`/`Gt`/`Le`/`Lt`) against `value`: resolve the pool
/// constant and run the rich comparison at the boundary, folding an ordinary
/// error to a non-match. A pool constant that is unavailable is a non-member,
/// recorded as nothing.
///
/// The operator is the comparison's own argument, so the four bounds are one
/// reading, and what a failure names is read off it where one is recorded.
///
/// An exact `float` under an operand the index holds as a float
/// ([`float_operand`](crate::check::index::float_operand)) is the two floats
/// compared where they lie, which is all the rich comparison reads of them: a
/// thousand floats under one bound read 69% fewer instructions on the profiled
/// 3.15 wheel, and `--binding-refined-float` 52% on the build without a profile.
/// Any other value pays a load and a comparison for the question.
fn order_bound(
    value: &Bound<'_, PyAny>,
    index: OperandIx,
    op: CompareOp,
    frame: &mut Frame<'_, '_>,
) -> bool {
    let py = value.py();
    let Some(bound) = operand_at(frame.ctx, index, py) else {
        return false;
    };
    let ok = match floats_compared(value, index, op, &frame.ctx) {
        Some(ok) => ok,
        None => decided(
            compared(value, bound, index, op, &frame.ctx),
            py,
            &frame.ctx,
        ),
    };
    // Borrowed from the pool for as long as the walk's context lives, so a
    // passing check -- every check, in fast mode -- takes no reference to the
    // bound; a free-threaded interpreter would make that an atomic on one
    // counter every thread sharing the validator touches.
    if !ok && frame.ctx.mode.explains() {
        order_refused(op, bound, value, frame);
    }
    ok
}

/// What the order bound `op` with `bound` makes of `value`, by Python's rich
/// comparison: of the value a builtin's subclass holds ([`held`]), of the value
/// itself otherwise, or, for a `float` under the standard library's `Decimal`,
/// of the `Decimal` it equals.
///
/// Python compares a float with a `Decimal` exactly, and through the thread's
/// `Decimal` context: a `FloatOperation` trap there makes the comparison raise,
/// and a raise refuses the value, so compared directly `0.75` would be outside
/// `Ge(Decimal("0.25"))` under the trap and inside it outside, and the report
/// would name `0.75` below `0.25`. `Decimal.from_float` is exact and silent
/// under the trap, and the two `Decimal`s compare as the float and the
/// `Decimal` do outside it, so the set is the one the bound writes whatever the
/// context. The index marks such an operand ([`BoundOperand::Decimal`]), and a slot
/// it does not hold asks the operand's class.
///
/// Out of line, with the index's marks in a table beside its floats:
/// inlined into [`order_bound`] over one table of both, the question reads the
/// refined-float shape 3.19% over its base, and out of line beside a table of
/// its own 0.80% under (`scripts/perf_gate.py --binding-refined-float`).
#[inline(never)]
fn compared(
    value: &Bound<'_, PyAny>,
    bound: &Bound<'_, PyAny>,
    index: OperandIx,
    op: CompareOp,
    ctx: &Ctx<'_>,
) -> PyResult<bool> {
    let operand = ctx.index.operand(index.get());
    let decimal = value.is_exact_instance_of::<PyFloat>()
        && match operand {
            Some(held) => held == BoundOperand::Decimal,
            None => is_the_decimal_class(&bound.get_type())?,
        };
    if decimal {
        let exact = bound
            .get_type()
            .call_method1(intern!(value.py(), "from_float"), (value,))?;
        return exact.rich_compare(bound, op)?.is_truthy();
    }
    if is_compared_as_it_stands(value, bound, operand) {
        return value.rich_compare(bound, op)?.is_truthy();
    }
    compared_as_held(value, bound, index, op, ctx)
}

/// Whether `value` is known to hold nothing but itself with no question of its class: one
/// of the builtin types a bound is asked of most, or of the type of the operand, which the
/// index marks as deriving from no builtin, a date under a date or a `Decimal` under a
/// `Decimal`.
#[inline]
pub(super) fn is_compared_as_it_stands(
    value: &Bound<'_, PyAny>,
    bound: &Bound<'_, PyAny>,
    operand: Option<BoundOperand>,
) -> bool {
    let of_its_type = || value.get_type_ptr() == bound.get_type_ptr();
    reads_as_itself(value)
        || (of_its_type() && matches!(operand, Some(BoundOperand::Plain | BoundOperand::Decimal)))
}

/// [`compared`] of what a value of any other type holds ([`held`]).
#[inline(never)]
fn compared_as_held(
    value: &Bound<'_, PyAny>,
    bound: &Bound<'_, PyAny>,
    index: OperandIx,
    op: CompareOp,
    ctx: &Ctx<'_>,
) -> PyResult<bool> {
    match held(value, order_method(value.py(), op))? {
        // Of a builtin's own type, so read no further.
        Some(held) => compared(&held, bound, index, op, ctx),
        None => value.rich_compare(bound, op)?.is_truthy(),
    }
}

/// Whether `value` is of one of the builtin types a bound or a step is asked of
/// most, which hold nothing but themselves.
#[inline]
fn reads_as_itself(value: &Bound<'_, PyAny>) -> bool {
    value.is_exact_instance_of::<PyInt>()
        || value.is_exact_instance_of::<PyFloat>()
        || value.is_exact_instance_of::<PyString>()
        || value.is_exact_instance_of::<PyBool>()
}

/// The method Python asks a value for the comparison `op`.
fn order_method(py: Python<'_>, op: CompareOp) -> &Bound<'_, PyString> {
    match op {
        CompareOp::Lt => intern!(py, "__lt__"),
        CompareOp::Le => intern!(py, "__le__"),
        CompareOp::Gt => intern!(py, "__gt__"),
        CompareOp::Ge => intern!(py, "__ge__"),
        CompareOp::Eq => intern!(py, "__eq__"),
        CompareOp::Ne => intern!(py, "__ne__"),
    }
}

/// What `value` holds, at the builtin it derives from, where an operator would
/// read it otherwise, and nothing where it is compared as it stands.
///
/// **One value has one order and one remainder**, as it has one length
/// ([`stored_len`]). A subclass may write any `>=` or `%`, and a bound that
/// believed it would hold of a value the kind, the literal, the pattern and the
/// length beside it read as another: `Annotated[int, Gt(0), Lt(1)]` holds no
/// integer, and would hold a subclass answering `True` to both.
///
/// A number or a text is read at its builtin whether or not its class writes
/// `method`, since the operand's reflected method reads the value through what
/// its class overrides: `Fraction` asks an `int` for its `numerator`. A
/// container is copied only where its class writes `method`, a copy costing what
/// it holds. A value of no builtin kind has nothing to read past its operator,
/// and answers for itself.
fn held<'py>(
    value: &Bound<'py, PyAny>,
    method: &Bound<'py, PyString>,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    let py = value.py();
    let base = match kind_beneath(value) {
        Some(Kind::Int) => return held_int(value).map(Some),
        Some(Kind::Float) => {
            let number = value.cast::<PyFloat>()?.value();
            return Ok(Some(PyFloat::new(py, number).into_any()));
        }
        Some(Kind::Str) => return held_text(value.cast()?).map(Some),
        Some(Kind::Bytes) => {
            let bytes = value.cast::<PyBytes>()?.as_bytes();
            return Ok(Some(PyBytes::new(py, bytes).into_any()));
        }
        Some(Kind::List) => Base::List,
        Some(Kind::Tuple) => Base::Tuple,
        Some(Kind::Set) => Base::Set,
        Some(Kind::FrozenSet) => Base::FrozenSet,
        Some(Kind::Dict) => Base::Dict,
        _ => return Ok(None),
    };
    let builtin = base.type_object(py);
    if !writes(&value.get_type(), &builtin, method)? {
        return Ok(None);
    }
    match base {
        Base::Dict => builtin.call_method1(intern!(py, "copy"), (value,)),
        _ => builtin.call1((held_iter(value, base)?,)),
    }
    .map(Some)
}

/// The `int` a subclass's instance holds: a machine word written again, and
/// past one `int`'s own `__int__`, which copies.
fn held_int<'py>(value: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let py = value.py();
    if let Ok(word) = value.extract::<i64>().map_err(set_aside) {
        return Ok(PyInt::new(py, word).into_any());
    }
    py.get_type::<PyInt>()
        .call_method1(intern!(py, "__int__"), (value,))
}

/// The `str` a subclass's instance holds: its text written again, and past a
/// lone surrogate, which no text holds, `str`'s own `__str__`, which copies.
fn held_text<'py>(value: &Bound<'py, PyString>) -> PyResult<Bound<'py, PyAny>> {
    let py = value.py();
    if let Ok(text) = value.to_str().map_err(set_aside) {
        return Ok(PyString::new(py, text).into_any());
    }
    py.get_type::<PyString>()
        .call_method1(intern!(py, "__str__"), (value,))
}

/// What the order bound `op` makes of `value` as two floats compared, where
/// `value` is an exact `float` and the index holds the operand as one.
#[inline]
pub(super) fn floats_compared(
    value: &Bound<'_, PyAny>,
    index: OperandIx,
    op: CompareOp,
    ctx: &Ctx<'_>,
) -> Option<bool> {
    let number = value.cast_exact::<PyFloat>().ok()?.value();
    let operand = ctx.index.float_operand(index.get())?;
    Some(ordered(number, op, operand))
}

/// Record that `value` fails the order bound `op` makes with `bound`.
#[cold]
#[inline(never)]
fn order_refused(
    op: CompareOp,
    bound: &Bound<'_, PyAny>,
    value: &Bound<'_, PyAny>,
    frame: &mut Frame<'_, '_>,
) {
    let (code, symbol) = match op {
        CompareOp::Ge => (GREATER_THAN_EQUAL, ">="),
        CompareOp::Gt => (GREATER_THAN, ">"),
        CompareOp::Le => (LESS_THAN_EQUAL, "<="),
        _ => (LESS_THAN, "<"),
    };
    explained(false, code, || Expected::Order(symbol, bound), value, frame);
}

/// Whether `value` (already a base member, materialized once) satisfies one
/// constraint, recording a violation on failure in explain mode.
///
/// The answer is reached without the message: a constraint reads its operand
/// and nothing it would name, and [`explained`] builds what a failure says only
/// once a walk that explains has one to record. The context is read through the
/// frame, never copied out of it: it is seven words, and a copy handed by value
/// to a function left out of line is written to the stack once per constraint,
/// on the path every passing value takes.
fn check_constraint(
    constraint: &Constraint,
    value: &Bound<'_, PyAny>,
    frame: &mut Frame<'_, '_>,
) -> bool {
    let py = value.py();
    let (index, op) = match constraint {
        Constraint::Ge(i) => (*i, CompareOp::Ge),
        Constraint::Gt(i) => (*i, CompareOp::Gt),
        Constraint::Le(i) => (*i, CompareOp::Le),
        Constraint::Lt(i) => (*i, CompareOp::Lt),
        Constraint::MinLen(n) => {
            let len = stored_len(value, &frame.ctx);
            let ok = decided(len.map(|len| len >= *n), py, &frame.ctx);
            return explained(ok, TOO_SHORT, || Expected::Length(">=", *n), value, frame);
        }
        Constraint::MaxLen(n) => {
            let len = stored_len(value, &frame.ctx);
            let ok = decided(len.map(|len| len <= *n), py, &frame.ctx);
            return explained(ok, TOO_LONG, || Expected::Length("<=", *n), value, frame);
        }
        Constraint::MultipleOf(i) => {
            let Some(operand) = operand_at(frame.ctx, *i, py) else {
                return false;
            };
            let ok = decided(is_multiple_of(value, operand), py, &frame.ctx);
            return explained(
                ok,
                MULTIPLE_OF,
                || Expected::Multiple(operand),
                value,
                frame,
            );
        }
        Constraint::Predicate(i) => return check_predicate(*i, value, frame),
        Constraint::Regex(pattern) => {
            // Native fast path: the precompiled, anchored pattern matches the
            // borrowed string UTF-8 in Rust. A non-string never matches (the base
            // of a pattern refinement is a string, so this is reached only after
            // a string base check, but stays defensive), and nor does a string
            // holding a lone surrogate, which has no UTF-8 to match.
            //
            // A pattern absent from the index is compiled here, once a query. A
            // validator's own walk never misses -- its index compiles every
            // pattern the schema holds -- but the relation oracle walks schemas
            // no validator owns, with an empty index, to ask whether a literal
            // belongs; answering "no match" there refutes an inclusion that
            // holds. `a_literal_is_asked_of_a_pattern_the_probe_compiles_itself`
            // holds the case.
            let regexes = &frame.ctx.index.regexes;
            let matched = value
                .cast::<PyString>()
                .ok()
                .and_then(|s| s.to_str().map_err(set_aside).ok())
                .is_some_and(|text| match regexes.get(&(pattern.as_ptr() as usize)) {
                    Some(compiled) => compiled.is_match(text),
                    None => matches_unindexed(pattern, text),
                });
            return explained(
                matched,
                STRING_PATTERN_MISMATCH,
                || Expected::Pattern(pattern),
                value,
                frame,
            );
        }
    };
    // A float under a bound the index holds as a float, which admits it, pays
    // no call: the two floats are compared here, and `order_bound` is asked
    // only where they decline or refuse, for the report.
    if floats_compared(value, index, op, &frame.ctx) == Some(true) {
        return true;
    }
    order_bound(value, index, op, frame)
}

/// What one constraint asks, as its own failure names it, for a label naming the
/// refinement it stands in: `>= 10`, `length <= 2`, `a passing is_slug`, the
/// operand or the callable read from the pool; `a predicate` where the pool holds
/// nothing at the constraint's slot.
pub(super) fn constraint_label(constraint: &Constraint, naming: &Naming<'_, '_>) -> String {
    let (ctx, py) = (naming.ctx, naming.py);
    let operand =
        |index: OperandIx| operand_at(ctx, index, py).inspect(|bound| naming.reads(bound));
    let expected = match constraint {
        Constraint::Ge(i) => operand(*i).map(|bound| Expected::Order(">=", bound)),
        Constraint::Gt(i) => operand(*i).map(|bound| Expected::Order(">", bound)),
        Constraint::Le(i) => operand(*i).map(|bound| Expected::Order("<=", bound)),
        Constraint::Lt(i) => operand(*i).map(|bound| Expected::Order("<", bound)),
        Constraint::MultipleOf(i) => operand(*i).map(Expected::Multiple),
        Constraint::MinLen(n) => Some(Expected::Length(">=", *n)),
        Constraint::MaxLen(n) => Some(Expected::Length("<=", *n)),
        Constraint::Regex(pattern) => Some(Expected::Pattern(pattern)),
        Constraint::Predicate(i) => predicate_at(ctx, *i, py)
            .inspect(|predicate| naming.calls(predicate))
            .map(Expected::Passing),
    };
    expected.map_or_else(
        || "a predicate".to_owned(),
        |expected| expected.render(ctx, py),
    )
}

/// `ok`, with the failure it is recorded where the walk explains one. What
/// the failure says is built past that test, so a passing value -- and every
/// value a walk that only decides reads -- names no operand.
fn explained<'e>(
    ok: bool,
    code: Code,
    expected: impl FnOnce() -> Expected<'e>,
    value: &Bound<'_, PyAny>,
    frame: &mut Frame<'_, '_>,
) -> bool {
    if !ok && frame.ctx.mode.explains() {
        record_failure(
            code,
            &expected(),
            summarize_in(value, frame.ctx),
            value.py(),
            frame,
        );
    }
    ok
}

/// [`fold`] for a caller that holds the context by reference: an error is
/// folded out of line, where the context is copied, and an answer copies
/// nothing.
fn decided(result: PyResult<bool>, py: Python<'_>, ctx: &Ctx<'_>) -> bool {
    result.unwrap_or_else(|err| refused(err, py, ctx))
}

/// The error a constraint's test raised, read as a non-match and recorded
/// where it is a fatal signal. Out of line and cold, for the reason
/// [`set_aside`] is.
#[cold]
#[inline(never)]
fn refused(err: PyErr, py: Python<'_>, ctx: &Ctx<'_>) -> bool {
    record_if_fatal(err, py, *ctx);
    false
}

/// A predicate constraint: the user's callable, run at the boundary -- the
/// slow path, out of line so the constraints the walk decides in Rust keep
/// the loop they share small. A predicate that raises, or returns a computation
/// still to run, is surfaced as a distinct `predicate_error` rather than masked
/// as an ordinary failed match.
///
/// What it returned is dropped as it is, neither run nor closed: a coroutine no
/// one awaited says so in the interpreter's own warning, which is the one account
/// `is_valid` leaves of it, and a `Future` is the caller's.
#[inline(never)]
fn check_predicate(index: PredIx, value: &Bound<'_, PyAny>, frame: &mut Frame<'_, '_>) -> bool {
    let ctx = frame.ctx;
    let py = value.py();
    let Some(predicate) = predicate_at(ctx, index, py) else {
        return false;
    };
    let (ok, code, expected) = match ask(value, predicate, ctx.state) {
        Ok(Said::Passes(passes)) => (passes, PREDICATE_FAILED, Expected::Passing(predicate)),
        Ok(Said::Unfinished(returned)) => {
            record_stop(PREDICATE_ERROR, ctx);
            let expected = Expected::Unfinished(predicate, returned);
            (stopped(ctx.mode), PREDICATE_ERROR, expected)
        }
        Err(err) => match predicate_raised(predicate, err, py, ctx) {
            Some(expected) => {
                record_stop(PREDICATE_ERROR, ctx);
                (stopped(ctx.mode), PREDICATE_ERROR, expected)
            }
            None => return false,
        },
    };
    explained(ok, code, || expected, value, frame)
}

/// Record that the predicate at `index` refused `value`, as [`check_predicate`] records it,
/// of a refusal it has made and is not asked for again.
pub(super) fn refused_by_predicate(
    index: PredIx,
    value: &Value<'_, '_>,
    frame: &mut Frame<'_, '_>,
) {
    if let Value::Py(object) = value
        && let Some(predicate) = predicate_at(frame.ctx, index, object.py())
    {
        let expected = || Expected::Passing(predicate);
        explained(false, PREDICATE_FAILED, expected, object, frame);
    }
}

/// What a predicate that raised `err` reports: the exception, or `None` where
/// it is a fatal signal, recorded for the walk to unwind on and the entry
/// point to raise again -- the interpreter unwinding, not a predicate that
/// merely errored.
///
/// Out of line and cold, for the reason [`set_aside`] is.
#[cold]
#[inline(never)]
fn predicate_raised<'e>(
    predicate: &'e Bound<'e, PyAny>,
    err: PyErr,
    py: Python<'e>,
    ctx: Ctx<'_>,
) -> Option<Expected<'e>> {
    if is_fatal(&err, py) {
        record_fatal(err, ctx);
        return None;
    }
    Some(Expected::Raised(
        predicate,
        err.into_value(py).into_bound(py),
    ))
}

/// The name a predicate's expectation calls it by: its `__qualname__`, as an
/// exception's class is named, so a rule written as a function reads as the
/// rule (`a passing total_games_must_match`) and a lambda as `<lambda>`; or its
/// type's where it carries none, as a `functools.partial` or an instance with
/// `__call__` does. Read on the failing path alone, and a signal the read raises
/// recorded as [`raised_text`] records one.
fn predicate_name(predicate: &Bound<'_, PyAny>, ctx: Ctx<'_>) -> String {
    let py = predicate.py();
    match predicate.getattr(intern!(py, "__qualname__")) {
        Ok(name) => {
            if let Ok(name) = name.cast::<PyString>() {
                return stored(name);
            }
        }
        Err(err) => record_if_fatal(err, py, ctx),
    }
    type_name(predicate, ctx)
}

/// The `__qualname__` of the class of `object`, a signal the read raises recorded
/// as [`raised_text`] records one.
fn type_name(object: &Bound<'_, PyAny>, ctx: Ctx<'_>) -> String {
    match qualname_of(&object.get_type()) {
        Ok(name) => stored(&name),
        Err(err) => {
            record_if_fatal(err, object.py(), ctx);
            "object".to_owned()
        }
    }
}

/// What a raised exception says of itself, as `Name: text`: its class's
/// qualified name and what its `str()` returns, both read from storage.
///
/// The spelling an error's own formatter gives, which drops a signal the
/// exception's `__str__` raises and prints `<exception str() failed>` in its
/// place: the interrupt is lost and the walk carries on. Here the signal is
/// recorded, so the walk unwinds and the entry point raises it, and an
/// ordinary exception keeps the placeholder. The text is kept whole: it is the
/// predicate's author's own message, written to say which numbers disagree,
/// where a value's `repr` is the caller's data and is cut at
/// [`SUMMARY_CHARS`](valgebra_core::SUMMARY_CHARS).
fn raised_text(error: &Bound<'_, PyBaseException>, ctx: Ctx<'_>) -> String {
    let py = error.py();
    let name = match qualname_of(&error.get_type()) {
        Ok(name) => stored(&name),
        Err(err) => {
            record_if_fatal(err, py, ctx);
            "<exception>".to_owned()
        }
    };
    let text = match error.str() {
        Ok(text) => stored(&text),
        Err(err) => {
            record_if_fatal(err, py, ctx);
            "<exception str() failed>".to_owned()
        }
    };
    format!("{name}: {text}")
}

/// Drop an error a constraint reads as its answer, out of line: the error is
/// moved in, and dropped where the function returns.
///
/// Dropping an error reads a thread-local -- whether the thread is attached to
/// the interpreter -- and inlined into [`check_refine`]'s loop over its
/// constraints, that read's address is taken once per check, ahead of the
/// loop, on the path where nothing raises: in the extension, a call into the
/// dynamic linker for every refined value, whatever its constraints. The
/// instruction gate's workload is an executable, which reads a thread-local
/// without that call, so `--binding-refined` cannot see the difference; a
/// probe of the extension can.
#[cold]
#[inline(never)]
fn set_aside(_err: PyErr) {}

/// Record a constraint's failure. The message is rendered here and nowhere
/// else: a check that passes never reads the operand it would have named, and
/// never calls this.
#[cold]
fn record_failure(
    code: Code,
    expected: &Expected<'_>,
    value_summary: String,
    py: Python<'_>,
    frame: &mut Frame<'_, '_>,
) {
    frame.out.push(Violation {
        code: code.as_str(),
        path: frame.path.clone(),
        expected: expected.render(frame.ctx, py),
        value_summary,
    });
}
