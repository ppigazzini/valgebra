//! Whether a constraint can be asked of the kinds a base is written over.
//!
//! A refinement whose predicate is not well sorted over its base is no
//! well-formed type [JV20, Fig. 3.3], and a length is not well sorted over an
//! `int`: the builtin has none, `len(5)` raises, and the walk reads a raise as a
//! non-member. What `Annotated[int, MinLen(1)]` leaves is the values of classes
//! deriving from `int` that write a `__len__`, which a schema names by the
//! class, and it says nothing about why `5` is outside. The frontend refuses
//! such a constraint where it is written, and the laws' buildable fragment draws only the pairs the frontend
//! builds. Both read this module, so the rule is stated once and the two
//! cannot drift: a base the frontend refuses is one the generator never draws,
//! and a base it accepts is one the generator may.
//!
//! The rule reads the base's *node*. A literal's node says only "a literal",
//! so the frontend rewrites a literal to the kind of its constant before
//! asking; the generator has no pool and asks the node as it is, which answers
//! `Maybe` for a literal and so never draws a refinement over one.

use crate::ir::{Schema, SeqKind};

/// The three answers, because a refusal needs certainty.
///
/// A constraint is refused only where it can be asked of *no* kind the base is
/// written over: the marker was written to narrow those kinds, and it leaves no
/// exact value of any. Where the base is opaque -- a class, a literal, a
/// recursive reference -- the check stands aside.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Carries {
    /// The constraint can be asked of every value of the base.
    Yes,
    /// It can be asked of no builtin the base is written over, whose values it
    /// leaves out.
    No,
    /// The base does not say.
    Maybe,
}

impl Carries {
    /// The answer for a base that is a union of the two.
    ///
    /// A member that can answer makes the constraint a narrowing of the union
    /// rather than an emptying of it: `Annotated[int | str, MinLen(1)]` is the
    /// non-empty strings, which is a set a reader can mean.
    #[must_use]
    pub(crate) fn or(self, other: Carries) -> Carries {
        match (self, other) {
            (Carries::Yes, _) | (_, Carries::Yes) => Carries::Yes,
            (Carries::Maybe, _) | (_, Carries::Maybe) => Carries::Maybe,
            (Carries::No, Carries::No) => Carries::No,
        }
    }
}

/// The group Python orders a value within.
///
/// Python orders numbers with numbers, text with text, bytes with bytes, lists
/// with lists, tuples with tuples and sets with sets, and raises across the
/// groups. An order bound is a question about the pair, so the rule needs the
/// operand's group beside the base.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OrderGroup {
    /// Any `numbers.Number`, `bool` among them.
    Number,
    /// A `str`.
    Text,
    /// A `bytes`.
    Bytes,
    /// A `list`.
    List,
    /// A `tuple`.
    Tuple,
    /// A `set` or a `frozenset`: the two share inclusion as their order.
    Set,
}

/// The group a step divides within: which numbers Python takes a remainder of
/// against it.
///
/// Every number takes a remainder against a real one but for one pair: a
/// `float` and a `Decimal` refuse to mix, so `1.5 % Decimal("0.5")` raises
/// where `3 % Decimal("0.5")` is `Decimal("0.0")`. A complex step divides no
/// value at all, and the frontend refuses it before any base is asked.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StepGroup {
    /// Any number but a `Decimal`: an `int`, a `float`, a `Fraction`.
    Number,
    /// A `decimal.Decimal`.
    Decimal,
}

/// Fold `answer` over the members of a union, and stand aside elsewhere.
///
/// An intersection or a complement narrows a set this check does not compute,
/// and a refinement's answer is its own base's. A plain base answers `None`
/// here and is read by the caller's own table.
pub fn carries_through(base: &Schema, answer: &impl Fn(&Schema) -> Carries) -> Option<Carries> {
    match base {
        Schema::Union(members) => Some(members.iter().map(answer).fold(Carries::No, Carries::or)),
        Schema::Refine { base, .. } => Some(answer(base)),
        Schema::Intersection(_) | Schema::Complement(_) | Schema::Ref(_) | Schema::SelfRef(_) => {
            Some(Carries::Maybe)
        }
        _ => None,
    }
}

/// Whether the base's values have a length. An `int` and a `float` have none of
/// their own, whatever a class deriving from one writes.
#[must_use]
pub fn carries_length(base: &Schema) -> Carries {
    if let Some(answer) = carries_through(base, &carries_length) {
        return answer;
    }
    match base {
        Schema::Str
        | Schema::Bytes
        | Schema::Seq { .. }
        | Schema::Coll { .. }
        | Schema::KeyedMap { .. } => Carries::Yes,
        Schema::NoneType | Schema::Bool | Schema::Int | Schema::Float => Carries::No,
        _ => Carries::Maybe,
    }
}

/// Whether the base's values are text a pattern can be matched against.
#[must_use]
pub fn carries_pattern(base: &Schema) -> Carries {
    if let Some(answer) = carries_through(base, &carries_pattern) {
        return answer;
    }
    match base {
        Schema::Str => Carries::Yes,
        Schema::NoneType
        | Schema::Bool
        | Schema::Int
        | Schema::Float
        | Schema::Bytes
        | Schema::Seq { .. }
        | Schema::Coll { .. }
        | Schema::KeyedMap { .. } => Carries::No,
        _ => Carries::Maybe,
    }
}

/// Whether the base's values take a remainder against a step of `step`'s
/// group: the numbers do, but a float takes none against a `Decimal`.
#[must_use]
pub fn carries_division(base: &Schema, step: StepGroup) -> Carries {
    let by_step = |base: &Schema| carries_division(base, step);
    if let Some(answer) = carries_through(base, &by_step) {
        return answer;
    }
    match base {
        Schema::Float if step == StepGroup::Decimal => Carries::No,
        Schema::Bool | Schema::Int | Schema::Float => Carries::Yes,
        Schema::NoneType
        | Schema::Str
        | Schema::Bytes
        | Schema::Seq { .. }
        | Schema::Coll { .. }
        | Schema::KeyedMap { .. } => Carries::No,
        _ => Carries::Maybe,
    }
}

/// Whether the base's values are ordered against an operand of `group`, where
/// `None` is an operand of no group at all.
///
/// Two kinds order against *no* group: `None`, which has no comparison, and
/// `dict`, whose values are unordered however ordered their keys are. A bound
/// over either names the empty set whatever the operand is, which is why they
/// answer before the group is read.
///
/// The question is about the **pair**. A base with an order of its own says
/// nothing on its own: a set is ordered by inclusion and `{1} >= 0` raises all
/// the same, so a rule reading only the base admits every mismatched bound and
/// builds the schema that admits nothing.
#[must_use]
pub fn carries_order(base: &Schema, group: Option<OrderGroup>) -> Carries {
    let by_group = |base: &Schema| carries_order(base, group);
    if let Some(answer) = carries_through(base, &by_group) {
        return answer;
    }
    let matches = match base {
        Schema::Bool | Schema::Int | Schema::Float => group == Some(OrderGroup::Number),
        Schema::Str => group == Some(OrderGroup::Text),
        Schema::Bytes => group == Some(OrderGroup::Bytes),
        // A sequence orders against a sequence of its own container: a list and
        // a tuple are two kinds to Python's comparison as much as to this one.
        Schema::Seq { container, .. } => match container {
            SeqKind::List => group == Some(OrderGroup::List),
            SeqKind::Tuple => group == Some(OrderGroup::Tuple),
        },
        Schema::Coll { .. } => group == Some(OrderGroup::Set),
        Schema::NoneType | Schema::KeyedMap { .. } => return Carries::No,
        _ => return Carries::Maybe,
    };
    if matches { Carries::Yes } else { Carries::No }
}

#[cfg(test)]
mod tests;
