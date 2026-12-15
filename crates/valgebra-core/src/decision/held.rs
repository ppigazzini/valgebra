//! What a question holds of the goals it has answered, so a goal asked again is read back
//! for one step ([`GOALS`], [`EMPTINESS`]).
//!
//! **A goal repeats in a question that is large.** A union distributed asks each branch what
//! it asked the branch beside it, at every level, and a small question repeats next to none
//! ([`DECISION_BUDGET`](super::DECISION_BUDGET)). So a first asking holds its goals past its
//! first [`HELD_AFTER`] steps, and a second or further asking, made where the one before
//! declined, from its first.
//!
//! **What is held rests on no open hypothesis**, which is what a memo inside the
//! coinductive procedure owes (`docs/dev/theory.md`, "A cache under coinduction is
//! revertible or absent"). A goal is answered under three lists of them: the goals assumed
//! to hold while they are decided ([`Cx::trail`]), the definitions read as empty while
//! they are resolved ([`Cx::visiting`]) and the meets read as empty while they are unfolded
//! ([`OpenMeet`](super::emptiness::OpenMeet)). Each place that reads one says which
//! ([`Hypotheses::read`]), so an answer whose reading read none open before it began is a
//! node's definitive state, read back under any other [LN26, §5.1]. What it opened itself
//! and met again is closed within it.
//!
//! An answer that decided nothing is held whatever it read, where no bound stopped it. It
//! claims nothing, so it can make no answer false; asked under other hypotheses the goal
//! might decide, and the question loses that answer for the steps of asking it at every
//! place it stands. A reading that asks the sets of a goal's leaves decides what one that
//! does not declines ([`Schema::decided_by_its_leaves`]), and a query makes both, so a
//! decline is held with which it was, and one made without them is asked again with them.

use std::cell::{Cell, RefCell};
use std::hash::{Hash, Hasher};

use rustc_hash::FxHashMap;

use crate::ir::Schema;
use crate::kind::Regions;
use crate::verdict::{Relation, Verdict};

use super::{Cx, READINGS_HELD, bounds_met, spend};

/// The steps a question's first asking spends before it holds the goals it answers.
///
/// **This bound is cost.** A question answered within it asks next to no goal twice, and a
/// goal's key is two schemas hashed and kept: held from the first step, the goals of a
/// question of a few dozen steps cost three times the question. Four times or a quarter of
/// the figure moves no answer of 16,542 relations between real JSON Schemas and edits of
/// them, and their time by a fiftieth.
pub(super) const HELD_AFTER: u32 = 256;

/// A schema a memo is keyed by: equal where the schemas are, and hashed by its first
/// [`NODES_HASHED`] nodes.
///
/// A goal's schemas are hundreds of nodes deep, most of them shared with the goal it was
/// asked from, and equality ends at the first node the two share. A hash has no such end:
/// taken over the whole of each, it was over half of what a memo of goals spent.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Keyed(pub(super) Schema);

/// The nodes a key is hashed by, in the order they are written.
///
/// **This bound is cost.** Two schemas that differ past it share a slot, and are told apart
/// by comparing them.
const NODES_HASHED: u32 = 24;

impl Hash for Keyed {
    fn hash<H: Hasher>(&self, state: &mut H) {
        hash_the_head(&self.0, &mut NODES_HASHED.clone(), state);
    }
}

/// Hash the nodes of `schema` in the order they are written while `left` are left, each by
/// what it holds beside its children: a node past the last is hashed by its kind alone.
fn hash_the_head<H: Hasher>(schema: &Schema, left: &mut u32, state: &mut H) {
    let Some(fewer) = left.checked_sub(1) else {
        return std::mem::discriminant(schema).hash(state);
    };
    *left = fewer;
    if schema.is_made_of_others() {
        std::mem::discriminant(schema).hash(state);
    }
    match schema {
        Schema::Union(members) | Schema::Intersection(members) => {
            members.len().hash(state);
            for member in members.iter() {
                hash_the_head(member, left, state);
                if *left == 0 {
                    return;
                }
            }
        }
        Schema::Complement(inner) => hash_the_head(inner, left, state),
        Schema::Coll { container, element } => {
            container.hash(state);
            hash_the_head(element, left, state);
        }
        Schema::Seq { container, shape } => {
            container.hash(state);
            shape.prefix.len().hash(state);
            for element in shape.prefix.iter().chain(shape.tail.as_deref()) {
                hash_the_head(element, left, state);
                if *left == 0 {
                    return;
                }
            }
        }
        Schema::KeyedMap { fields, defaults } => {
            fields.len().hash(state);
            for field in fields.iter() {
                field.name.hash(state);
                field.required.hash(state);
                hash_the_head(&field.schema, left, state);
                if *left == 0 {
                    return;
                }
            }
            for clause in defaults.iter() {
                hash_the_head(&clause.key, left, state);
                hash_the_head(&clause.value, left, state);
                if *left == 0 {
                    return;
                }
            }
        }
        Schema::AttrRecord { fields } => {
            for field in fields.iter() {
                field.name.hash(state);
                hash_the_head(&field.schema, left, state);
                if *left == 0 {
                    return;
                }
            }
        }
        Schema::Refine { base, constraints } => {
            constraints.hash(state);
            hash_the_head(base, left, state);
        }
        leaf => leaf.hash(state),
    }
}

/// A place on each of the three lists of hypotheses a goal is answered under, the one
/// opened first at zero.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Hypotheses {
    /// The goals assumed ([`Cx::trail`]).
    pub(super) goals: usize,
    /// The definitions being resolved ([`Cx::visiting`]).
    pub(super) definitions: usize,
    /// The meets being unfolded ([`OpenMeet`](super::emptiness::OpenMeet)), every query's
    /// on the thread.
    pub(super) meets: usize,
}

thread_local! {
    /// The least place of each list at which a hypothesis was read since the reading under
    /// way began ([`Hypotheses::begin`]).
    static READ: Cell<Hypotheses> = const { Cell::new(Hypotheses::NONE) };
}

impl Hypotheses {
    /// Past every place: no hypothesis read.
    pub(super) const NONE: Self = Self {
        goals: usize::MAX,
        definitions: usize::MAX,
        meets: usize::MAX,
    };

    /// The places the next hypotheses opened take: each one open here is before its own.
    fn open(cx: &Cx<'_>) -> Self {
        Self {
            goals: cx.trail().len(),
            definitions: cx.visiting().len(),
            meets: super::emptiness::OpenMeet::open_now(),
        }
    }

    fn least(self, other: Self) -> Self {
        Self {
            goals: self.goals.min(other.goals),
            definitions: self.definitions.min(other.definitions),
            meets: self.meets.min(other.meets),
        }
    }

    /// Keep that the hypothesis at `place` was read.
    #[cold]
    pub(super) fn read(place: Self) {
        READ.with(|read| read.set(read.get().least(place)));
    }

    /// Begin a reading: what the one around it has read so far, to hand back to
    /// [`end`](Self::end).
    pub(super) fn begin() -> Self {
        READ.with(|read| read.replace(Self::NONE))
    }

    /// End a reading begun with `outer` read around it, and say what it read, which the
    /// reading around it has read too.
    pub(super) fn end(outer: Self) -> Self {
        READ.with(|read| read.replace(outer.least(read.get())))
    }

    /// Whether each place read was opened at `open` or after.
    fn is_within(self, open: Self) -> bool {
        self.goals >= open.goals && self.definitions >= open.definitions && self.meets >= open.meets
    }
}

/// The relations the queries on this thread answered, by query number and pair, and whether
/// the sets were asked of their leaves; each resting on no open hypothesis, so a failed
/// disjunct has nothing in them to roll back.
type Goals = FxHashMap<(u64, Keyed, Keyed), (Relation, bool)>;

/// The emptiness and the regions the queries on this thread read, by query number and
/// schema, and whether the sets were asked of their leaves.
type Emptiness = FxHashMap<(u64, Keyed), ((Verdict, Regions), bool)>;

thread_local! {
    /// The goals held, beside the query for the reason [`Readings`](super::Readings)
    /// is, and emptied at [`READINGS_HELD`] answers as that memo is.
    pub(super) static GOALS: RefCell<Goals> = RefCell::new(Goals::default());
    /// The emptiness held, as [`GOALS`] is.
    pub(super) static EMPTINESS: RefCell<Emptiness> = RefCell::new(Emptiness::default());
}

/// Keep `answer` under `key`, the memo started over where it holds [`READINGS_HELD`].
fn keep<K: Eq + Hash, A>(held: &mut FxHashMap<K, A>, key: K, answer: A) {
    if held.len() >= READINGS_HELD {
        held.clear();
    }
    held.insert(key, answer);
}

/// What `ask` answers a goal just looked up, and whether that rests on no hypothesis open
/// here and whether no bound was met on the way.
fn resting_on<T>(cx: &mut Cx<'_>, ask: impl FnOnce(&mut Cx<'_>) -> T) -> (T, bool, bool) {
    let (open, met) = (Hypotheses::open(cx), bounds_met());
    let outer = Hypotheses::begin();
    cx.was_looked_up = true;
    let answer = ask(cx);
    let read = Hypotheses::end(outer);
    (answer, read.is_within(open), bounds_met() == met)
}

impl Schema {
    /// Whether a query that holds its goals looks this schema's up before it answers it: one
    /// made of other schemas, whose reading asks theirs, that was not just looked up. An
    /// atom's answer is a comparison or two.
    ///
    /// The two entries a goal has ask this and go on into one body, which
    /// [`goal_held`](Self::goal_held) and [`emptiness_held`](Self::emptiness_held) enter
    /// again for a goal held nowhere: a second call of that body would keep the rules out
    /// of line in every asking, 2.2% of the instructions of the smallest questions.
    pub(super) fn is_looked_up(&self, cx: &mut Cx<'_>) -> bool {
        !std::mem::take(&mut cx.was_looked_up) && self.is_made_of_others()
    }

    fn is_made_of_others(&self) -> bool {
        matches!(
            self,
            Schema::Intersection(_)
                | Schema::Union(_)
                | Schema::Complement(_)
                | Schema::KeyedMap { .. }
                | Schema::Seq { .. }
                | Schema::Coll { .. }
                | Schema::Refine { .. }
                | Schema::Ref(_)
        )
    }

    /// This goal's answer read back, for the one step of asking it, or the answer it is
    /// given now, held where that is its definitive state [LN26, §5.1] or decides nothing
    /// ([`self`]).
    #[inline(never)]
    pub(super) fn goal_held(&self, other: &Schema, cx: &mut Cx<'_>) -> Relation {
        let key = (cx.query(), Keyed(self.clone()), Keyed(other.clone()));
        if let Some((answer, by_its_leaves)) = GOALS.with_borrow(|held| held.get(&key).copied())
            && (answer != Relation::Unknown || by_its_leaves >= cx.reads_leaves)
        {
            return if spend(cx.budget) {
                answer
            } else {
                Relation::Unknown
            };
        }
        let (answer, on_nothing, in_bounds) = resting_on(cx, |cx| self.is_subtype_rec(other, cx));
        let may_be_held = match answer {
            Relation::Unknown => in_bounds,
            Relation::Holds | Relation::Fails => on_nothing,
        };
        if may_be_held {
            GOALS.with_borrow_mut(|held| keep(held, key, (answer, cx.reads_leaves)));
        }
        answer
    }

    /// This schema's emptiness and regions read back, for the one step of asking them, or
    /// the ones read now, held where they are its definitive state [LN26, §5.1] or decide
    /// nothing ([`self`]): regions that are known settle the verdict, so none stand beside an
    /// undecided one.
    #[inline(never)]
    pub(super) fn emptiness_held(&self, cx: &mut Cx<'_>) -> (Verdict, Regions) {
        const UNREAD: (Verdict, Regions) = (Verdict::Unknown, Regions::Unknown);
        let key = (cx.query(), Keyed(self.clone()));
        if let Some((answer, by_its_leaves)) = EMPTINESS.with_borrow(|held| held.get(&key).copied())
            && (answer.0 != Verdict::Unknown || by_its_leaves >= cx.reads_leaves)
        {
            return if spend(cx.budget) { answer } else { UNREAD };
        }
        let (answer, on_nothing, in_bounds) = resting_on(cx, |cx| self.empty_and_region(cx));
        debug_assert!(
            answer.0 != Verdict::Unknown || matches!(answer.1, Regions::Unknown),
            "regions known settle the verdict"
        );
        let may_be_held = match answer.0 {
            Verdict::Unknown => in_bounds,
            Verdict::Empty | Verdict::Inhabited => on_nothing,
        };
        if may_be_held {
            EMPTINESS.with_borrow_mut(|held| keep(held, key, (answer, cx.reads_leaves)));
        }
        answer
    }
}

#[cfg(test)]
mod tests;
