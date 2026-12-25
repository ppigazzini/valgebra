//! A container under length bounds, read as itself at each of its lengths.
//!
//! A repetition with bounds is the union of its lengths, `list[T]` of one to three items
//! being `[T] | [T, T] | [T, T, T]`, and `T*` is empty or `T, T*` [HVP05, §2.4]. So a
//! container is below a union of its kind exactly where it is at each length it holds, and
//! a length is held by the branches between them: whole, by one branch whose items hold
//! the subject's at every index, the rule that relates two arrays [HSHP20, Fig. 10], or as
//! the product of that many items, by several.
//!
//! The rules read two containers under bounds by their shapes and one bound inside the
//! other, and the set representation cuts an item that is a fixpoint, so `list[J]` of one
//! to three items below the lists of one and those of two or three, `J` the JSON values, is
//! read by neither.

use crate::descr::interval::IntervalSet;
use crate::descr::wide::WideInt;
use crate::ir::{Constraint, Schema, SeqKind, SeqShape};
use crate::verdict::Relation;

use super::Cx;
use super::constraints::{longest, shortest};

/// The lengths a container is asked at one at a time, from zero up to this one.
///
/// **This bound is cost.** Each length is a goal, a sequence's of that many items; the
/// lengths left once the branches holding every item are set aside are one or two of a
/// pair, and a sequence written an item at a time is seldom longer.
pub(super) const LONGEST_ASKED: usize = 8;

/// A container and the lengths a term holds it at.
struct Counted<'a> {
    shape: &'a Schema,
    least: usize,
    most: Option<usize>,
    /// Whether the term writes a length: a bound, or an item at a position of its own.
    written: bool,
}

impl Schema {
    /// This container below the union of `branches`, read at each length it holds: `Holds`
    /// where every length is held, by one branch whose items hold this one's or by several
    /// between them, and `Fails` at a length of a value no branch holds. `Unknown` of any
    /// other schema, of a pair no term of which writes a length, and of one a length past
    /// [`LONGEST_ASKED`] is left of.
    #[inline(never)]
    pub(super) fn below_at_each_length(&self, branches: &[Schema], cx: &mut Cx<'_>) -> Relation {
        let Some(mine) = Counted::read(self) else {
            return Relation::Unknown;
        };
        let mut theirs = Vec::new();
        let mut every_branch_is_read = true;
        for branch in branches {
            match Counted::read(branch) {
                Some(held) if held.is_of_the_kind_of(&mine) => theirs.push(held),
                _ => every_branch_is_read &= self.disjoint_with(branch, cx.oracle),
            }
        }
        if !(mine.written || theirs.iter().any(|held| held.written))
            || mine.is_a_product() && theirs.iter().all(Counted::is_a_product)
        {
            return Relation::Unknown;
        }
        let mut left = lengths(mine.least, mine.most);
        for held in &theirs {
            let rest = left.intersect(&lengths(held.least, held.most).complement());
            if rest != left && mine.holds_only_items_of(held, cx) {
                left = rest;
            }
        }
        let asked = (0..=LONGEST_ASKED)
            .filter(|length| i64::try_from(*length).is_ok_and(|length| left.holds(length)));
        let answer = Relation::all(asked.map(|length| mine.at(length, &theirs, cx)));
        let past = left.intersect(&lengths(LONGEST_ASKED + 1, None));
        match answer {
            Relation::Fails if every_branch_is_read => Relation::Fails,
            Relation::Holds => Relation::proven(past.is_empty()),
            _ => Relation::Unknown,
        }
    }
}

impl<'a> Counted<'a> {
    /// The container `schema` is, or is under length bounds alone, with the lengths left of
    /// it: a sequence with no tail holds the one its items give it.
    fn read(schema: &'a Schema) -> Option<Self> {
        let (shape, constraints) = match schema {
            Schema::Refine { base, constraints } => (&**base, &constraints[..]),
            shape => (shape, &[][..]),
        };
        if !constraints
            .iter()
            .all(|bound| matches!(bound, Constraint::MinLen(_) | Constraint::MaxLen(_)))
        {
            return None;
        }
        let (least, most) = (shortest(constraints.iter()), longest(constraints.iter()));
        let (least, most, positions) = match shape {
            Schema::Seq { shape, .. } => {
                let items = shape.prefix.len();
                let own = shape.tail.is_none().then_some(items);
                let most = most.into_iter().chain(own).min();
                (least.max(items), most, items > 0)
            }
            Schema::Coll { .. } | Schema::KeyedMap { .. } => (least, most, false),
            _ => return None,
        };
        Some(Counted {
            shape,
            least,
            most,
            written: positions || !constraints.is_empty(),
        })
    }

    fn holds_length(&self, length: usize) -> bool {
        self.least <= length && self.most.is_none_or(|most| length <= most)
    }

    fn is_of_the_kind_of(&self, other: &Counted<'_>) -> bool {
        match (self.shape, other.shape) {
            (Schema::Seq { container: a, .. }, Schema::Seq { container: b, .. }) => a == b,
            (Schema::Coll { container: a, .. }, Schema::Coll { container: b, .. }) => a == b,
            (Schema::KeyedMap { .. }, Schema::KeyedMap { .. }) => true,
            _ => false,
        }
    }

    /// Whether this is a sequence of one length, which is a product of its items.
    fn is_a_product(&self) -> bool {
        matches!(self.shape, Schema::Seq { shape, .. } if shape.tail.is_none())
    }

    /// Whether a value of this at a length `other` holds is a value of `other`: at every
    /// index both have, this one's item is below the other's [HSHP20, Fig. 10], and a set or
    /// a mapping is below the other's whole.
    fn holds_only_items_of(&self, other: &Counted<'_>, cx: &mut Cx<'_>) -> bool {
        let (Schema::Seq { shape: mine, .. }, Schema::Seq { shape: theirs, .. }) =
            (self.shape, other.shape)
        else {
            return self.shape.is_subtype_rec(other.shape, cx).holds();
        };
        #[cfg(test)]
        let _crossing = super::goal_tests::goals::crossing();
        // One index past both prefixes is every index after it.
        let indices = 0..=mine.prefix.len().max(theirs.prefix.len());
        indices
            .filter_map(|at| item(mine, at).zip(item(theirs, at)))
            .all(|(mine, theirs)| mine.is_subtype_rec(theirs, cx).holds())
    }

    /// This container at `length`, below those of `others` that hold the length.
    ///
    /// A sequence is the product of its items. A set of one member is that member, and a
    /// mapping of one entry its key and its value, so a proof of them is one of the
    /// container, and a refutation none, a value no container can hold among them.
    fn at(&self, length: usize, others: &[Counted<'_>], cx: &mut Cx<'_>) -> Relation {
        let held = || others.iter().filter(|other| other.holds_length(length));
        if held().next().is_none() {
            return self.of(length).is_subtype_rec(&Schema::Nothing, cx);
        }
        if let Schema::Seq { .. } = self.shape {
            let union = Schema::union_within(held().map(|other| other.of(length)), cx.defs);
            return self.of(length).is_subtype_rec(&union, cx);
        }
        if length == 0 {
            let kind = self.shape.type_tag();
            let empty =
                |other: &Counted<'_>| kind.is_some_and(|kind| other.shape.admits_the_empty(kind));
            return Relation::proven(held().any(empty));
        }
        if length > 1 {
            return Relation::Unknown;
        }
        let (Some(mine), Some(theirs)) = (
            self.its_only_part(),
            held()
                .map(Counted::its_only_part)
                .collect::<Option<Vec<_>>>(),
        ) else {
            return Relation::Unknown;
        };
        #[cfg(test)]
        let _crossing = super::goal_tests::goals::crossing();
        mine.is_subtype_rec(&Schema::union_within(theirs, cx.defs), cx)
            .proof_only()
    }

    /// This container at one length: a sequence of that many items, or the container under
    /// both bounds.
    fn of(&self, length: usize) -> Schema {
        if let Schema::Seq { container, shape } = self.shape {
            let items = (0..length).filter_map(|at| item(shape, at).cloned());
            return Schema::Seq {
                container: *container,
                shape: SeqShape::fixed(items),
            };
        }
        Schema::refine(
            self.shape.clone(),
            vec![Constraint::MinLen(length), Constraint::MaxLen(length)],
        )
    }

    /// What a set or a mapping of one item holds: a set's element, or the pair of a key and
    /// its value where one clause reads every entry.
    fn its_only_part(&self) -> Option<Schema> {
        match self.shape {
            Schema::Coll { element, .. } => Some((**element).clone()),
            Schema::KeyedMap { fields, defaults } if fields.is_empty() => match &defaults[..] {
                [clause] => Some(Schema::Seq {
                    container: SeqKind::Tuple,
                    shape: SeqShape::fixed([clause.key.clone(), clause.value.clone()]),
                }),
                _ => None,
            },
            _ => None,
        }
    }
}

/// The item a sequence holds at an index, or `None` where it ends before it.
fn item(shape: &SeqShape, at: usize) -> Option<&Schema> {
    shape.prefix.get(at).or(shape.tail.as_deref())
}

/// The lengths from `least` to `most`, or past every one.
fn lengths(least: usize, most: Option<usize>) -> IntervalSet {
    let bound = |length: usize| i128::try_from(length).ok().map(WideInt::from);
    IntervalSet::between(bound(least), most.and_then(bound))
}
