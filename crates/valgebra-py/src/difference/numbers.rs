//! The numbers a set of goals leaves, read of the goals once.
//!
//! A number is asked to miss each constant and each range the goals put it outside of. Read
//! a candidate at a time that is a question for each of them, and a list of `n` numbers has
//! `n` candidates at its marks, so a range beside a long list asked `n²`. Read once, what the
//! goals leave is one range with a sorted list of ranges out of it, the form an integer type
//! has [LN26, §6.1], and a candidate is looked up in it.
//!
//! **It decides which candidates are walked, and nothing else.** One it lets through is
//! asked of the goals it did not read, and the value the search builds is walked whole
//! before it refutes, so a goal read wrong here costs an answer and never gives one.

use std::cmp::Ordering;

use pyo3::prelude::*;
use pyo3::types::{PyBool, PyBytes, PyFloat, PyInt, PyString};
use valgebra_core::{Constraint, Schema};

use super::{Goal, Search, Side};

/// A number the search writes its candidates in: an `int` as an `i128`, a `float` as itself.
pub(super) trait Number: Copy + PartialOrd {
    /// The range holding every number but `nan`.
    const EVERY: (Self, Self);

    /// Whether every candidate is a value of `base`, the kind alone or a union holding it.
    fn is_kind(base: &Schema) -> bool;

    /// The number a constant of exactly this kind is, `None` where no candidate equals it.
    fn of(constant: &Bound<'_, PyAny>) -> Option<Self>;

    /// The least number at or above `bound`, or past it where `strict`, or `None` where no
    /// candidate says so exactly.
    fn at_or_above(bound: &Bound<'_, PyAny>, strict: bool) -> Option<Self>;

    /// The greatest number at or below `bound`, or before it where `strict`, or `None` where
    /// no candidate says so exactly.
    fn at_or_below(bound: &Bound<'_, PyAny>, strict: bool) -> Option<Self>;
}

/// The floats under which every integer is a float and every float's integer an `i128`.
const WHOLE: f64 = 9_007_199_254_740_992.0;

/// `bound` as an integer end, the float one rounded by `whole` to the integer its side holds.
fn integer_end(bound: &Bound<'_, PyAny>, whole: fn(f64) -> f64) -> Option<(i128, bool)> {
    if bound.is_instance_of::<PyInt>() {
        return Some((bound.extract().ok()?, true));
    }
    let bound = bound.cast_exact::<PyFloat>().ok()?.value();
    let end = whole(bound);
    #[expect(
        clippy::cast_possible_truncation,
        reason = "a whole float within 2**53 of zero is the integer it is cast to"
    )]
    #[expect(clippy::float_cmp, reason = "whether the bound is whole is exact")]
    (end.abs() <= WHOLE).then_some((end as i128, end == bound))
}

impl Number for i128 {
    const EVERY: (Self, Self) = (Self::MIN, Self::MAX);

    fn is_kind(base: &Schema) -> bool {
        match base {
            Schema::Int | Schema::Anything(_) => true,
            Schema::Union(members) => members.iter().any(Self::is_kind),
            _ => false,
        }
    }

    fn of(constant: &Bound<'_, PyAny>) -> Option<Self> {
        constant.cast_exact::<PyInt>().ok()?.extract().ok()
    }

    fn at_or_above(bound: &Bound<'_, PyAny>, strict: bool) -> Option<Self> {
        let (end, held) = integer_end(bound, f64::ceil)?;
        end.checked_add(i128::from(strict && held))
    }

    fn at_or_below(bound: &Bound<'_, PyAny>, strict: bool) -> Option<Self> {
        let (end, held) = integer_end(bound, f64::floor)?;
        end.checked_sub(i128::from(strict && held))
    }
}

/// `bound` as a float, where it is exactly one.
fn float_end(bound: &Bound<'_, PyAny>) -> Option<f64> {
    let end = bound.extract::<f64>().ok()?;
    let exact = bound.is_exact_instance_of::<PyFloat>()
        || bound.is_instance_of::<PyInt>() && end.abs() <= WHOLE;
    exact.then_some(end)
}

impl Number for f64 {
    const EVERY: (Self, Self) = (Self::NEG_INFINITY, Self::INFINITY);

    fn is_kind(base: &Schema) -> bool {
        match base {
            Schema::Float | Schema::Anything(_) => true,
            Schema::Union(members) => members.iter().any(Self::is_kind),
            _ => false,
        }
    }

    fn of(constant: &Bound<'_, PyAny>) -> Option<Self> {
        let value = constant.cast_exact::<PyFloat>().ok()?.value();
        (!value.is_nan()).then_some(value)
    }

    fn at_or_above(bound: &Bound<'_, PyAny>, strict: bool) -> Option<Self> {
        float_end(bound).map(|end| if strict { end.next_up() } else { end })
    }

    fn at_or_below(bound: &Bound<'_, PyAny>, strict: bool) -> Option<Self> {
        float_end(bound).map(|end| if strict { end.next_down() } else { end })
    }
}

/// What a set of goals leaves of the numbers of one kind.
pub(super) struct Numbers<'s, T> {
    /// The range every goal read keeps a number to, or `None` where none names one.
    kept: Option<(T, T)>,
    /// The ranges a number is outside of, in order, none reaching into the next. One that
    /// ends before it starts holds no number and is looked up as any other.
    left_out: Vec<(T, T)>,
    /// The goals not read here, which a candidate is asked of.
    pub(super) unread: Vec<Goal<'s>>,
}

impl<'s, T: Number> Numbers<'s, T> {
    pub(super) fn of(search: &Search<'s, '_, '_>, goals: &[Goal<'s>]) -> Self {
        let mut read = Self {
            kept: None,
            left_out: Vec::new(),
            unread: Vec::new(),
        };
        for goal in goals {
            if !read.reads(search, goal) {
                read.unread.push(*goal);
            }
        }
        let in_order = |left: &(T, T), right: &(T, T)| left.0.partial_cmp(&right.0);
        read.left_out
            .sort_unstable_by(|left, right| in_order(left, right).unwrap_or(Ordering::Equal));
        read.left_out.dedup_by(|next, held| {
            let reaches = next.0 <= held.1;
            if reaches {
                held.1 = larger(held.1, next.1);
            }
            reaches
        });
        read
    }

    /// Whether `goal` is one a range says, and what it says kept.
    fn reads(&mut self, search: &Search<'s, '_, '_>, goal: &Goal<'s>) -> bool {
        match (goal.schema, goal.side) {
            (Schema::Literal(_), Side::Outside) => {
                let Some(constant) = search.constant(goal.schema) else {
                    return false;
                };
                if let Some(value) = T::of(constant) {
                    self.left_out.push((value, value));
                    return true;
                }
                // A literal is the values of its constant's type equal to it, so one of
                // another builtin type leaves every number of this kind.
                constant.is_exact_instance_of::<PyInt>()
                    || constant.is_exact_instance_of::<PyFloat>()
                    || constant.is_exact_instance_of::<PyBool>()
                    || constant.is_exact_instance_of::<PyString>()
                    || constant.is_exact_instance_of::<PyBytes>()
            }
            (Schema::Refine { base, constraints }, side @ (Side::Inside | Side::Outside)) => {
                let range = T::is_kind(base)
                    .then(|| range(search, constraints))
                    .flatten();
                let Some((from, to)) = range else {
                    return false;
                };
                if side == Side::Outside {
                    self.left_out.push((from, to));
                } else {
                    let (least, most) = self.kept.unwrap_or(T::EVERY);
                    self.kept = Some((larger(least, from), smaller(most, to)));
                }
                true
            }
            _ => false,
        }
    }

    /// Whether the goals read leave `value`. A `nan` is in no range, so a range kept to
    /// refuses it and one left out does not.
    pub(super) fn leave(&self, value: T) -> bool {
        let kept = self
            .kept
            .is_none_or(|(least, most)| least <= value && value <= most);
        let before = self.left_out.partition_point(|(from, _)| *from <= value);
        let nearest = before.checked_sub(1).and_then(|at| self.left_out.get(at));
        kept && nearest.is_none_or(|(_, to)| *to < value)
    }
}

/// The range `constraints` bound a number to, or `None` where one of them is no bound or is
/// one no number of the kind says exactly.
fn range<T: Number>(search: &Search<'_, '_, '_>, constraints: &[Constraint]) -> Option<(T, T)> {
    let bound =
        |at: &valgebra_core::OperandIx| Some(search.literals.get(at.get())?.bind(search.py));
    let (mut least, mut most) = T::EVERY;
    for constraint in constraints {
        match constraint {
            Constraint::Ge(at) => least = larger(least, T::at_or_above(bound(at)?, false)?),
            Constraint::Gt(at) => least = larger(least, T::at_or_above(bound(at)?, true)?),
            Constraint::Le(at) => most = smaller(most, T::at_or_below(bound(at)?, false)?),
            Constraint::Lt(at) => most = smaller(most, T::at_or_below(bound(at)?, true)?),
            _ => return None,
        }
    }
    Some((least, most))
}

fn larger<T: Number>(left: T, right: T) -> T {
    match left.partial_cmp(&right) {
        Some(Ordering::Less) => right,
        _ => left,
    }
}

fn smaller<T: Number>(left: T, right: T) -> T {
    match left.partial_cmp(&right) {
        Some(Ordering::Greater) => right,
        _ => left,
    }
}
