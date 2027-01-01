//! The readings a pair with no rule of its own is given: what a schema can be
//! seen to hold or exclude without building the set it denotes.
//!
//! A refutation is a claim that a value exists in the subject and outside the
//! supertype, so every reading here that refutes names the value it stands on:
//! two schemas that share no value, a kind the other side cannot hold, a class
//! outside every kind the supertype admits, a sequence shorter than any the
//! other side has. Each is read off the constructors, and off the seven-bit
//! region summary the partition derives -- the summary is all a bitset needs to
//! decide a scalar, and the eleven-part partition itself is the descriptor's,
//! which reasons a component at a time.
//!
//! None of these is a rule: a rule proves an inclusion, and these answer the
//! question a rule left, in the direction a sound procedure may -- a reading
//! that cannot name a value declines, and the pair stays undecided.

use rustc_hash::FxHashMap;
use std::borrow::Cow;

use crate::descr::regular::{Alphabet, RegularSet};
use crate::ir::{
    Attribute, ClassIx, CollKind, ConstIx, Constraint, Field, MapClause, REACHED, Schema, SeqKind,
    name_order,
};
use crate::kind::{Kind, Region, Regions};
use crate::oracle::SCANNED;
use crate::verdict::{Relation, Verdict};

use super::constraints::{longest, shortest};
use super::emptiness::{
    a_dict_of, holds_apart, keys_beside, most_keys, refinement_verdict, value_count_bounds,
};
use super::literals::literal_constants;
use super::{Cx, LeafRelations, NoLeafRelations, denotes_a_set_within};

impl Schema {
    /// [`disjoint_with`](Self::disjoint_with) with no oracle: the reading the
    /// core gives alone, which the tests ask of a pair the bindings would kind.
    #[cfg(test)]
    pub(crate) fn disjoint(&self, other: &Schema) -> bool {
        self.disjoint_with(other, &NoLeafRelations)
    }

    /// Whether this schema and `other` are *provably* disjoint: no value
    /// belongs to both. Sound, not complete — it returns true only when the
    /// concrete types cannot overlap, positives of two kinds meeting in nothing
    /// [FCB08, (5)] (distinct builtin scalars, distinct container kinds, a
    /// refinement's base versus another, a union whose every member is, a meet
    /// one of whose members with a kind of its own is against a schema with a
    /// kind, two homogeneous sequences or sets of one container whose elements
    /// share no value where a length bound rules out the empty one, two records
    /// requiring a key whose schemas share none [Cas23, (11)]), and false
    /// (conservatively) where it cannot decide: `Any`, a reference and a
    /// complement.
    ///
    /// A `Literal` and an `Instance` are read through the `oracle`, which holds
    /// the constants and the classes the core cannot: it kinds a literal,
    /// settles a pair of them, and says whether a class admits a kind (a class
    /// may subclass a builtin). With no oracle, neither is disjoint from
    /// anything but `Nothing`.
    pub(crate) fn disjoint_with(&self, other: &Schema, oracle: &dyn LeafRelations) -> bool {
        if matches!(self, Schema::Nothing) || matches!(other, Schema::Nothing) {
            return true;
        }
        // Two sets of literals are compared as *sets*. The recursion below is a
        // member-by-member walk, so a union of literals against another is
        // quadratic in the oracle: two twenty-thousand-member unions would be
        // four hundred million calls into the bindings. The oracle can answer
        // the whole question at once where it holds the constants, and declines
        // -- leaving the walk to run -- where it cannot.
        //
        // Neither table is read until both sides are a shape that could *be*
        // one. A table is a literal or a union of them, so every other node
        // answers the question with a discriminant test here, where the call
        // would cost every pair the walk reaches.
        if matches!(self, Schema::Literal(_) | Schema::Union(_))
            && matches!(other, Schema::Literal(_) | Schema::Union(_))
            && let Some(answer) = tables_disjoint(self, other, oracle)
        {
            return answer;
        }
        // A union shares no value with a schema when none of its members does.
        // The frontend builds `Literal[...]` as a union of its constants, so a
        // single-constant literal arrives wrapped and the pair rule below would
        // never see it.
        match (self, other) {
            (Schema::Union(members), _) => {
                // Two discriminated unions are read at their tag, before the
                // arms read every pair of their records.
                if let Schema::Union(theirs) = other
                    && matches!(members.first(), Some(Schema::KeyedMap { .. }))
                    && let Some(answer) = tagged_unions_disjoint(members, theirs, oracle)
                {
                    return answer;
                }
                if let Schema::Union(theirs) = other
                    && members.len().min(theirs.len()) > SCANNED
                    && let Some(answer) = long_unions_disjoint(members, theirs, oracle)
                {
                    return answer;
                }
                return !members.is_empty()
                    && members.iter().all(|m| m.disjoint_with(other, oracle));
            }
            (_, Schema::Union(members)) => {
                return !members.is_empty()
                    && members.iter().all(|m| self.disjoint_with(m, oracle));
            }
            // Two literals pin `type(x)` exactly, so the kind rule below -- which
            // exempts `bool`/`int` because `bool` subclasses `int` -- is the wrong
            // question for them. Ask the oracle about the constants instead.
            (Schema::Literal(a), Schema::Literal(b)) => {
                return oracle.literals_disjoint(*a, *b).unwrap_or(false);
            }
            // Two records requiring one key share no value where the key's two
            // schemas share none: a dict in both holds the key, and its value
            // there is in both schemas, two record atoms meeting pointwise
            // [Cas23, (12)] and empty where a required label is [Cas23, (11)].
            // A discriminated union is two sets of such records, told apart by
            // a constant under one key, and the union arms above read it a
            // record pair at a time, so its meet is empty without the
            // distribution of every pair into a record.
            (Schema::KeyedMap { fields: mine, .. }, Schema::KeyedMap { fields: theirs, .. }) => {
                return mine.iter().filter(|field| field.required).any(|field| {
                    theirs.iter().any(|other| {
                        other.required
                            && other.name == field.name
                            && field.schema.disjoint_with(&other.schema, oracle)
                    })
                });
            }
            // An instance in both carries the attribute, and its reading there is
            // in both schemas, as for a key each record requires. The names are
            // sorted, so a class of many attributes is not read pair by pair.
            (Schema::AttrRecord { fields: mine }, Schema::AttrRecord { fields: theirs }) => {
                return mine.iter().any(|field| {
                    theirs
                        .binary_search_by(|other| other.name.cmp(&field.name))
                        .ok()
                        .and_then(|at| theirs.get(at))
                        .is_some_and(|other| field.schema.disjoint_with(&other.schema, oracle))
                });
            }
            _ => {}
        }
        // Two sequences of one container meet in the sequences of their
        // elements' meet -- `a* ∩ b* = (a ∩ b)*`, reading a homogeneous
        // sequence as a regular expression over its element. Elements that
        // share no value leave `∅*`, which is not empty: it holds the empty
        // sequence, so the two are *not* disjoint on this reading alone. A
        // length bound that rules the empty sequence out leaves nothing at all,
        // and that pair is disjoint.
        //
        // The bound is read first: only a refinement carries one, so every
        // other node answers it with one discriminant test, and this is asked
        // of every pair the walk reaches. The two tags are the ones the rule
        // below reads, taken once for both.
        let (tag, other_tag) = (self.type_tag_with(oracle), other.type_tag_with(oracle));
        if (self.holds_an_element() || other.holds_an_element())
            && tag == other_tag
            && let (Some(mine), Some(theirs)) = (self.star_element(), other.star_element())
            && mine.disjoint_with(theirs, oracle)
        {
            return true;
        }
        match (tag, other_tag) {
            // Distinct concrete types are disjoint, except bool ⊆ int.
            (Some(a), Some(b)) => !a.shares_values_with(b),
            // One side has no tag of its own, which a class never has: only the
            // bindings read a class, so the kind goes to them as a question. A
            // meet has none either, and is read through its members against the
            // tagged side, after the union arms above have read a union against
            // it branch by branch: second in the switch a class takes first,
            // so a pair the tags settle reads nothing more, and out of line.
            (None, Some(kind)) => self.excludes_untagged(kind, other, oracle),
            (Some(kind), None) => other.excludes_untagged(kind, self, oracle),
            (None, None) => false,
        }
    }

    /// Whether this schema, which has no tag, holds no value of `kind`, the tag
    /// of `tagged`: a class the oracle says lays down no such value, or a meet
    /// one of whose members shares none with `tagged`. The class is asked first,
    /// since it is the untagged side nearly every pair has.
    #[inline]
    fn excludes_untagged(&self, kind: Kind, tagged: &Schema, oracle: &dyn LeafRelations) -> bool {
        match self {
            Schema::Instance(class) => oracle.class_admits_kind(*class, kind) == Some(false),
            Schema::Intersection(_) => self.meet_disjoint_with(tagged, oracle),
            _ => false,
        }
    }

    /// [`disjoint_with`](Self::disjoint_with) where one side is a meet: the meet
    /// shares no value with the other side where one of its members shares
    /// none, a meet being below each of its members [FCB08, Def. 4.1], so a
    /// meet a union holds as a branch is read by its kinds, as the meet's own
    /// members are. Asked after the union arms, which read a union against the
    /// whole meet branch by branch: `int & str` is disjoint from `str | int`,
    /// each branch by the other member.
    ///
    /// **Only a member with a kind of its own is read, or a union whose
    /// branches each have one.** A schema shares its subterms, so a tower of
    /// unions of meets of unions is a term of linear size and a tree of
    /// exponential size, and a reading that went from a meet into a union and
    /// back would walk the tree, once per goal the decision asks. A union of
    /// kinded branches goes one level in and no further -- `(int | float) &
    /// ~bool` is a number however its bounds read -- and a meet holding no such
    /// member, a class or a literal, whose kinds are the oracle's, is not read:
    /// reading those through every branch of a union is a call per branch on
    /// every pair the refutations leave.
    #[inline(never)]
    fn meet_disjoint_with(&self, other: &Schema, oracle: &dyn LeafRelations) -> bool {
        let Schema::Intersection(members) = self else {
            return false;
        };
        members
            .iter()
            .any(|member| read_by_kind(member) && member.disjoint_with(other, oracle))
    }

    /// The element of a schema whose values are that element repeated: a
    /// homogeneous sequence, or a set.
    ///
    /// `None` for a shape that is not a plain star. A sequence with a prefix
    /// denotes more than one element type repeated, so the `(a ∩ b)*` reading
    /// above is not the whole of its meet with another.
    fn star_element(&self) -> Option<&Schema> {
        match self {
            Schema::Refine { base, .. } => base.star_element(),
            Schema::Seq { shape, .. } if shape.prefix.is_empty() => shape.tail.as_deref(),
            Schema::Coll { element, .. } => Some(element),
            _ => None,
        }
    }

    /// Whether a length bound puts at least one element in every value of this
    /// schema.
    ///
    /// What rules the empty sequence out of the meet above. Only a refinement
    /// can say it: a *shape* that guarantees an element is one with a prefix,
    /// and a shape with a prefix is not a star, so it has no element for that
    /// reading to compare and could never reach this question anyway.
    fn holds_an_element(&self) -> bool {
        match self {
            Schema::Refine { base, constraints } => {
                constraints
                    .iter()
                    .any(|constraint| matches!(constraint, Constraint::MinLen(least) if *least > 0))
                    || base.holds_an_element()
            }
            _ => false,
        }
    }

    /// Whether the subject holds a sequence the supertype's length bound leaves
    /// out.
    ///
    /// A sequence type carrying no bound of its own holds the empty sequence,
    /// and a bound of one or more is exactly what excludes that value. So the
    /// empty sequence is a value of the subject outside the supertype, which is
    /// a refutation -- and one read off two nodes, where the descriptor decides
    /// the same pair by building both sets.
    ///
    /// The subject is read as a bare shape rather than through a refinement,
    /// because a constraint this does not read -- a predicate above all -- may
    /// exclude the empty sequence as well, and then there is no value left to
    /// stand on. The supertype's bound is asked first: only a refinement
    /// carries one, so every other node answers with one discriminant test.
    pub(super) fn shorter_than(&self, other: &Schema) -> bool {
        other.holds_an_element()
            && matches!(self, Schema::Seq { .. } | Schema::Coll { .. })
            && self.star_element().is_some()
    }

    /// What a container's length settles of the pair, where a sized value or a
    /// refinement of one is the subject: `Holds` for a refinement whose length
    /// is at most zero, or a container nothing can be a member of
    /// ([`holds_none_but_the_empty`](Self::holds_none_but_the_empty)) -- the empty
    /// container of its kind and nothing else --
    /// below a supertype admitting that container, `Fails` for a subject
    /// holding a length the supertype's bounds leave out
    /// ([`length_refused`](Self::length_refused)) -- a sequence or a set one
    /// longer than the supertype's maximum among them, or a record of its
    /// required fields alone -- or one holding the
    /// empty container of its kind, which the supertype refuses
    /// ([`the_empty_refused`](Self::the_empty_refused)), `Unknown` otherwise.
    ///
    /// Out of line behind the discriminant test its caller asks, so a pair of
    /// any other shape pays the one test.
    #[inline(never)]
    pub(super) fn read_by_length(&self, other: &Schema, cx: &mut Cx<'_>) -> Relation {
        if let Schema::Refine { base, constraints } = self
            && let Some(kind) = base.type_tag()
            && base.admits_the_empty(kind)
            && constraints
                .iter()
                .any(|constraint| matches!(constraint, Constraint::MaxLen(0)))
            && other.admits_the_empty(kind)
        {
            return Relation::Holds;
        }
        if self.length_refused(other, cx)
            || self.the_empty_refused(other)
            || self.a_refined_branch_refused(other, cx)
        {
            return Relation::Fails;
        }
        Relation::proven(
            self.type_tag()
                .is_some_and(|kind| other.admits_the_empty(kind))
                && self.holds_none_but_the_empty(cx),
        )
    }

    /// Whether this container is proved to hold no value but the empty one of its kind,
    /// nothing being a member of it: a set over an empty element is inside a set over any
    /// other [FCB08, Lem. 6.30], a sequence over one has no item, and a mapping whose fields
    /// and clauses take no entry is `{}`, or no value where it requires one of them. A
    /// refinement holds no value its base does not, whatever it asks.
    fn holds_none_but_the_empty(&self, cx: &mut Cx<'_>) -> bool {
        #[cfg(test)]
        let _crossing = super::goal_tests::goals::crossing();
        let mut nothing = |schema: &Schema| schema.verdict_rec(cx) == Verdict::Empty;
        match self {
            Schema::Seq { shape, .. } => {
                shape.prefix.is_empty() && shape.tail.as_deref().is_none_or(nothing)
            }
            Schema::Coll { element, .. } => nothing(element),
            Schema::KeyedMap { fields, defaults } => {
                fields.iter().all(|field| nothing(&field.schema))
                    && defaults
                        .iter()
                        .all(|clause| nothing(&clause.key) || nothing(&clause.value))
            }
            Schema::Refine { base, .. } => base.holds_none_but_the_empty(cx),
            _ => false,
        }
    }

    /// Whether a branch of a refined union holds a value under the constraints
    /// of a kind the supertype holds none of: that value is the subject's and
    /// outside the supertype.
    ///
    /// A refinement of a union is the union of its branches refined
    /// [FCB08, Def. 4.1], a refined base type cut down a value at a time
    /// [JV20, §3.2]. A value of a branch the constraints keep is a value of
    /// the subject. So `Annotated[int | str, MaxLen(1)]` is refuted below
    /// `int` on `""`, and `Annotated[str | bytes, MaxLen(256)]` below `bytes`
    /// on a short word. Read off the branch's verdict and the supertype's
    /// kinds, asking no goal of the pair.
    fn a_refined_branch_refused(&self, other: &Schema, cx: &mut Cx<'_>) -> bool {
        let Schema::Refine { base, constraints } = self else {
            return false;
        };
        let Schema::Union(branches) = &**base else {
            return false;
        };
        branches.iter().any(|branch| {
            branch
                .type_tag()
                .is_some_and(|kind| other.holds_no_value_of(kind, cx.oracle))
                && Schema::refine(branch.clone(), constraints.to_vec()).verdict_rec(cx)
                    == Verdict::Inhabited
        })
    }

    /// Whether the exact empty container of the subject's kind is one of its
    /// values and none of the supertype's: a value of the subject outside the
    /// supertype, read on both sides by
    /// [`holds_the_exact_empty`](Self::holds_the_exact_empty).
    ///
    /// The reading the bare shapes have through their own rules, read through a
    /// refinement whose bounds admit zero, which is the same set where the
    /// base is sized: `Annotated[set[int], MinLen(0)]` holds `set()`, which
    /// `MinLen(1)` refuses, as `set[int]` does, and `Annotated[dict,
    /// MaxLen(0)]` holds `{}`, which `{"a": int}` refuses.
    pub(super) fn the_empty_refused(&self, other: &Schema) -> bool {
        self.type_tag().is_some_and(|kind| {
            self.holds_the_exact_empty(kind) == Some(true)
                && other.holds_the_exact_empty(kind) == Some(false)
        })
    }

    /// Whether this sequence's repeated element holds no value, which leaves it the
    /// values of its prefix alone [Cas23, fn. 11], and that length meets every one of
    /// `constraints`: `list[μt. tuple[t]]` holds `[]` alone, and so is below
    /// `Annotated[list[int], MaxLen(0)]` wherever it is below `list[int]`.
    #[inline(never)]
    pub(super) fn holds_its_prefix_alone_within(
        &self,
        constraints: &[Constraint],
        cx: &mut Cx<'_>,
    ) -> bool {
        let Schema::Seq { shape, .. } = self else {
            return false;
        };
        let Some(tail) = shape.tail.as_deref() else {
            return false;
        };
        let length = shape.prefix.len();
        constraints.iter().all(|constraint| match constraint {
            Constraint::MinLen(least) => length >= *least,
            Constraint::MaxLen(most) => length <= *most,
            _ => false,
        }) && tail.verdict_rec(cx) == Verdict::Empty
    }

    /// Whether a refinement holding a value of every length its bounds admit
    /// holds one the supertype's length bounds refuse.
    ///
    /// The subject's base holds a value of each length from some least one
    /// ([`every_length_from`](Self::every_length_from)), and where its
    /// constraints are length bounds alone, none excludes such a value: the
    /// subject holds one of each length from the larger of that least and its
    /// `MinLen` to its `MaxLen`, and to [`REACHED`] at most, the longest a
    /// container every interpreter builds: [`LONGEST`](crate::ir::LONGEST) is
    /// where no value is longer, and a length between the two is no witness,
    /// since the relation decided is the one every supported interpreter's
    /// values induce, as models are compared by the subtyping they induce
    /// [FCB08, §5.3]. A
    /// length the supertype's bounds leave out -- below its `MinLen`, or above
    /// its `MaxLen` -- is then a value outside the supertype whatever its base:
    /// `Annotated[str, MaxLen(256)]` holds a text of 65 code points, which
    /// `MaxLen(64)` refuses. The entailment the other way is the bound rules'
    /// [JV20, Fig. 3.4]; this is what they leave undecided, and what a pattern
    /// counting past a few hundred code points no longer holds.
    ///
    /// A union refuses a value where each branch does, so a length every
    /// branch leaves out is the same witness: a branch that is a refinement
    /// admits no length outside its bounds, whatever its base and its other
    /// constraints, and a branch holding no value of the subject's kind admits
    /// none, and a mapping's or a set's lengths are the bounds its shape says without
    /// writing them ([`lengths_held`](Self::lengths_held)): `Annotated[dict, MaxLen(2)]`
    /// holds a dict of one key, which `{}` refuses, and `set[Literal[1, 2]]` holds
    /// `{1, 2}`, which `set[Literal[1]] | set[Literal[2]]` refuses. Any other branch
    /// leaves the union unread.
    /// The length asked is the least one from the subject's least that no branch's
    /// bounds admit.
    ///
    /// A base written bare is its refinement under no bound: every length is
    /// at least zero, so `str` and `Annotated[str, MinLen(0)]` are one set,
    /// and read alike. A set holds a set of each length up to the values its
    /// element holds apart under `==` ([`holds_apart`]), and a mapping a dict of
    /// each from its required keys up to the keys it is counted to hold
    /// ([`a_dict_of`]), which the length asked is held to. So a shape written bare is refuted one past a
    /// maximum: `list[int]` below `Annotated[list[int], MaxLen(1)]` on
    /// `[0, 0]`, and `set[Literal[1, 2]]` below `MaxLen(1)` on `{1, 2}`.
    fn length_refused(&self, other: &Schema, cx: &mut Cx<'_>) -> bool {
        let (base, constraints): (&Schema, &[Constraint]) = match self {
            Schema::Refine { base, constraints } => (base, constraints),
            bare => (bare, &[]),
        };
        let branches = match other {
            Schema::Refine { .. } | Schema::KeyedMap { .. } => core::slice::from_ref(other),
            Schema::Union(members) => &members[..],
            _ => return false,
        };
        if !constraints
            .iter()
            .all(|constraint| matches!(constraint, Constraint::MinLen(_) | Constraint::MaxLen(_)))
        {
            return false;
        }
        let Some(kind) = base.type_tag() else {
            return false;
        };
        let mut admitted: Vec<(usize, Option<usize>)> = Vec::with_capacity(branches.len());
        for branch in branches {
            match branch {
                Schema::Refine {
                    constraints: theirs,
                    ..
                } => admitted.push((shortest(theirs.iter()), longest(theirs.iter()))),
                _ if branch.holds_no_value_of(kind, cx.oracle) => {}
                Schema::KeyedMap { .. } | Schema::Coll { .. } => {
                    match branch.lengths_held(cx.oracle) {
                        Some(lengths) => admitted.push(lengths),
                        None => return false,
                    }
                }
                _ => return false,
            }
        }
        let from = match base {
            Schema::Coll { .. } => Some(0),
            Schema::KeyedMap { fields, .. } => {
                Some(fields.iter().filter(|field| field.required).count())
            }
            _ => base.every_length_from(cx),
        };
        let Some(from) = from else {
            return false;
        };
        let least = from.max(shortest(constraints.iter()));
        let most = longest(constraints.iter()).unwrap_or(REACHED).min(REACHED);
        if most < least {
            return false;
        }
        admitted.sort_unstable();
        let mut length = least;
        for (low, high) in admitted {
            if low > length {
                break;
            }
            match high {
                None => return false,
                Some(high) if high >= length => length = high.saturating_add(1),
                Some(_) => {}
            }
        }
        length <= most
            && match base {
                Schema::Coll { element, .. } => holds_apart(element, length, cx),
                Schema::KeyedMap { fields, defaults } => {
                    a_dict_of(fields, defaults, length, cx) == Verdict::Inhabited
                }
                _ => true,
            }
    }

    /// The least length from which this shape holds a value of every length,
    /// or `None` where it is not read: a word of any length for `str` and
    /// `bytes`, and a sequence with a repeated element, each position holding a
    /// value, from its prefix on.
    pub(super) fn every_length_from(&self, cx: &mut Cx<'_>) -> Option<usize> {
        #[cfg(test)]
        let _crossing = super::goal_tests::goals::crossing();
        match self {
            Schema::Str | Schema::Bytes => Some(0),
            Schema::Seq { shape, .. } => {
                let tail = shape.tail.as_deref()?;
                shape
                    .prefix
                    .iter()
                    .chain([tail])
                    .all(|position| position.verdict_rec(cx) == Verdict::Inhabited)
                    .then_some(shape.prefix.len())
            }
            _ => None,
        }
    }

    /// The lengths of this schema's values, as the least and, where there is
    /// one, the most: `None` where a value may have no length, or one this
    /// does not count.
    ///
    /// Read off the two constructors whose lengths no component of the set
    /// representation counts. A set holds each member once and every member is
    /// a value of its element, so it holds at most the values the element holds
    /// apart under `==` ([`value_count_bounds`]), and none at least: the empty
    /// set is one of its values. A record's keys are its fields, every value
    /// holding the required ones, and beyond them the keys its clauses can take
    /// ([`most_keys`]): none for a closed one, two for `dict[bool, int]`, and
    /// no most for a clause keyed by a kind with no end of values. Each count
    /// is the walk's: the length of a set or a dict is read from its storage,
    /// which holds the members and the keys these count.
    ///
    /// The lengths are the bounds the shape says without writing them, so they
    /// entail a length bound as a written one does, Sub-Base's entailment
    /// [JV20, Fig. 3.4] with them among the subject's constraints
    /// ([`lengths_entail`](Self::lengths_entail)).
    pub(super) fn lengths_held(
        &self,
        oracle: &dyn LeafRelations,
    ) -> Option<(usize, Option<usize>)> {
        match self {
            Schema::Coll { element, .. } => {
                let (_, most) = value_count_bounds(element, oracle);
                Some((0, (most != usize::MAX).then_some(most)))
            }
            Schema::KeyedMap { fields, defaults } => Some((
                fields.iter().filter(|field| field.required).count(),
                most_keys(fields, defaults, oracle, |_| false),
            )),
            _ => None,
        }
    }

    /// Whether the lengths this schema holds entail every one of
    /// `constraints` ([`lengths_held`](Self::lengths_held)): a minimum at or
    /// below the least, a maximum at or above the most, as a written length
    /// bound entails a looser one; any other constraint is not entailed.
    ///
    /// Out of line behind the discriminant test its callers ask, so a schema
    /// that holds no lengths pays the one test.
    #[inline(never)]
    pub(super) fn lengths_entail(
        &self,
        constraints: &[Constraint],
        oracle: &dyn LeafRelations,
    ) -> bool {
        let Some((least, most)) = self.lengths_held(oracle) else {
            return false;
        };
        constraints.iter().all(|constraint| match constraint {
            Constraint::MinLen(wanted) => least >= *wanted,
            Constraint::MaxLen(allowed) => most.is_some_and(|most| most <= *allowed),
            _ => false,
        })
    }

    /// Whether every empty container of `kind` is a value of this schema, read
    /// off the constructors: `false` is "not seen", never "refused".
    ///
    /// A sequence shape with no prefix admits the empty sequence of its kind, a
    /// set shape the empty set of its kind whatever its element admits, and a
    /// mapping the empty dict where it requires no field [Cas23, fn. 11] -- no
    /// key is missing, and none is left for a clause to cover. A subclass's
    /// empty instance is admitted with the rest, since each node reads its
    /// container by the storage. A refinement of one keeps it under length
    /// bounds that admit zero; a predicate says nothing. The other supertypes
    /// never reach this: the rules settle the universe before any reading, and
    /// split a union and a meet into the members this reads.
    #[inline(never)]
    pub(super) fn admits_the_empty(&self, kind: Kind) -> bool {
        match self {
            Schema::Seq { shape, .. } => self.type_tag() == Some(kind) && shape.prefix.is_empty(),
            Schema::Coll { .. } => self.type_tag() == Some(kind),
            Schema::KeyedMap { fields, .. } => {
                kind == Kind::Dict && fields.iter().all(|field| !field.required)
            }
            Schema::Refine { base, constraints } => {
                base.admits_the_empty(kind)
                    && constraints.iter().all(|constraint| {
                        matches!(constraint, Constraint::MinLen(0) | Constraint::MaxLen(_))
                    })
            }
            _ => false,
        }
    }

    /// Whether the exact empty container of `kind` -- `[]`, `()`, `set()`,
    /// `frozenset()` or `{}` -- is a value of this schema, read off the
    /// constructors: `Some` where the shape says, `None` where it cannot.
    ///
    /// Three-valued where [`admits_the_empty`](Self::admits_the_empty) is not,
    /// so a complement reads as its inner answer negated: `~{"a": int}` holds
    /// `{}`, which `{"a": int}` refuses for the key it requires. A refinement
    /// keeps the answer under length bounds that admit zero and refuses it
    /// under a least length above zero; any other constraint is unread. A
    /// union holds it where a member does and a meet where every member does.
    /// One value is all a meet needs to be inhabited, so the subclasses' empty
    /// instances are not read, and a class, a literal and a reference are not
    /// read at all.
    pub(super) fn holds_the_exact_empty(&self, kind: Kind) -> Option<bool> {
        match self {
            Schema::Anything(_) => Some(true),
            Schema::Nothing
            | Schema::NoneType
            | Schema::Bool
            | Schema::Int
            | Schema::Float
            | Schema::Str
            | Schema::Bytes => Some(false),
            Schema::Seq { shape, .. } => {
                Some(self.type_tag() == Some(kind) && shape.prefix.is_empty())
            }
            Schema::Coll { .. } => Some(self.type_tag() == Some(kind)),
            Schema::KeyedMap { fields, .. } => {
                Some(kind == Kind::Dict && fields.iter().all(|field| !field.required))
            }
            Schema::Refine { base, constraints } => {
                if !base.holds_the_exact_empty(kind)? {
                    return Some(false);
                }
                let mut held = Some(true);
                for constraint in constraints.iter() {
                    match constraint {
                        Constraint::MinLen(0) | Constraint::MaxLen(_) => {}
                        Constraint::MinLen(_) => return Some(false),
                        _ => held = None,
                    }
                }
                held
            }
            Schema::Complement(inner) => inner.holds_the_exact_empty(kind).map(|held| !held),
            Schema::Union(members) => {
                let mut held = Some(false);
                for member in members.iter() {
                    match member.holds_the_exact_empty(kind) {
                        Some(true) => return Some(true),
                        Some(false) => {}
                        None => held = None,
                    }
                }
                held
            }
            Schema::Intersection(members) => {
                let mut held = Some(true);
                for member in members.iter() {
                    match member.holds_the_exact_empty(kind) {
                        Some(false) => return Some(false),
                        Some(true) => {}
                        None => held = None,
                    }
                }
                held
            }
            _ => None,
        }
    }

    /// Whether every value of `kind` belongs to this schema, read off the
    /// constructors: [`kinds_held_whole`](Self::kinds_held_whole) at one kind,
    /// with no reference unfolded.
    ///
    /// The reading a dict key needs before it can name a witness. A key schema
    /// that holds every value of a kind holds the plain one a refutation picks
    /// -- `None`, `7`, a name no field takes, `()` -- and that value is
    /// hashable whatever the kind's other values are: a class with `__hash__`
    /// set to `None` may subclass `int`, but `7` is not one of its instances.
    /// That is why the reading goes by whole kinds and never through a class,
    /// a literal or a shape: `tuple[list[int]]` holds a key only through a
    /// `list` subclass that hashes, which no plain value is, and
    /// `tuple[Any, ...]` holds `()`, which is one.
    ///
    /// Sound and incomplete. `false` is "not seen", never "a value of the kind
    /// is missing": a refinement may exclude any value, and a union is read
    /// member by member, so `Literal[True, False]` is not seen to hold every
    /// boolean.
    pub(super) fn holds_every_value_of(&self, kind: Kind, oracle: &dyn LeafRelations) -> bool {
        self.kinds_its_parts_hold_whole(oracle) & cells(kind) == cells(kind)
    }

    /// The kinds this schema holds whole, a class and a reference holding none here. Out of
    /// line, so a caller that asks one kind keeps no frame for the walk.
    #[inline(never)]
    fn kinds_its_parts_hold_whole(&self, oracle: &dyn LeafRelations) -> Kinds {
        whole(self, &mut KindWalk::new(oracle, &[], true))
    }

    /// Whether no value of `kind` belongs to this schema:
    /// [`kinds_possibly_held`](Self::kinds_possibly_held) at one kind, with no
    /// reference unfolded.
    ///
    /// The dual of [`holds_every_value_of`](Self::holds_every_value_of), and the
    /// two meet at a complement: `¬k` holds every value of a kind exactly where
    /// `k` holds none. Sound and incomplete in the same way. `bool` holds a value of
    /// `int`, each of its two being one, and every value of it no more than `~bool` does.
    /// A set of one kind is read off its constructor, before any walk.
    #[inline]
    pub(super) fn holds_no_value_of(&self, kind: Kind, oracle: &dyn LeafRelations) -> bool {
        let held = match self.type_tag() {
            Some(mine) => cells(mine),
            None => self.kinds_its_parts_may_hold(oracle),
        };
        held & cells(kind) == 0
    }

    /// The kinds this schema may hold a value of, a class read by what the oracle says it
    /// lays down and a reference as holding any. Out of line, as
    /// [`kinds_its_parts_hold_whole`](Self::kinds_its_parts_hold_whole) is.
    #[inline(never)]
    fn kinds_its_parts_may_hold(&self, oracle: &dyn LeafRelations) -> Kinds {
        possibly(self, &mut KindWalk::new(oracle, &[], true))
    }

    /// The kinds every value of which this schema holds, one bit per place in
    /// [`Kind::ALL`], `int`'s its values that are no boolean ([`cells`]): the universe
    /// holds every kind whole, a builtin's bare
    /// atom its own -- `int` `bool`'s too, every boolean being an integer --
    /// as does a tuple or frozenset of anything, a union what one branch holds
    /// whole, a meet what every member does, and a complement every kind its
    /// inner schema may hold no value of [FCB08, Def. 4.1]. A reference is read
    /// through its definition in `defs`, which it denotes. The walk enters no
    /// constructor, and a contractive table puts one on every cycle, so a chain
    /// of references ends; in a table that is not contractive, the bound below
    /// ends it, and each half answers conservatively there, the other half's
    /// answer read through a complement being conservative too.
    ///
    /// One walk for every kind rather than a walk per kind: the pairs that reach
    /// the kind refutation are many, and eleven walks each cost the relation
    /// matrix a fourteenth of its instructions. The walk reads at most
    /// [`KIND_WALK`] nodes and is conservative past them, and it reads a
    /// combination named again once, so a tower of unions of meets, a tree of
    /// exponential size over a term of linear size, is read in the term's nodes.
    /// A class is read as holding any kind here; `outside_the_class` asks the
    /// oracle about the one kind a subject has.
    pub(super) fn kinds_held_whole(&self, oracle: &dyn LeafRelations, defs: &[Schema]) -> Kinds {
        whole(self, &mut KindWalk::new(oracle, defs, false))
    }

    /// The kinds this schema may hold a value of, `int`'s its values that are no boolean
    /// ([`cells`]); a kind outside it is one the
    /// schema holds none of. An atom may hold its kind's values and no
    /// other's [FCB08, (5)], a refinement no more than its base and than the
    /// kinds its constraints can be asked of ([`kinds_asked`]), a class
    /// what the oracle says it lays down, a union what any branch may, a meet
    /// no more than each member may [FCB08, Def. 4.1], and a complement every
    /// kind its inner schema does not hold whole. The same walk as
    /// [`kinds_held_whole`](Self::kinds_held_whole), on the same bound, and a
    /// class read the same way: as any kind, the oracle asked about classes by
    /// the per-kind readings alone, where a key's class is the question.
    pub(super) fn kinds_possibly_held(&self, oracle: &dyn LeafRelations, defs: &[Schema]) -> Kinds {
        possibly(self, &mut KindWalk::new(oracle, defs, false))
    }

    /// The kinds every one of `members` may hold a value of, outside which their meet holds
    /// none [FCB08, (5)] ([`kinds_possibly_held`](Self::kinds_possibly_held)), read in one
    /// walk.
    pub(super) fn kinds_possibly_shared<'a>(
        members: impl Iterator<Item = &'a Schema>,
        oracle: &dyn LeafRelations,
        defs: &[Schema],
    ) -> Kinds {
        let mut walk = KindWalk::new(oracle, defs, false);
        members.fold(EVERY_KIND, |held, member| {
            held & possibly(member, &mut walk)
        })
    }

    /// This pair with each set neither side needs read as the empty one: a set in either
    /// side's Boolean combination that holds no value of a kind the subject may hold. `None`
    /// where every set may hold one, and of two sets that stand alone, beside which there is
    /// nothing to drop.
    ///
    /// `s ⊆ t` asks only of the values of `s`, and a set of other kinds has none of them. A
    /// clause is empty exactly where it is with the atoms of its own kind alone
    /// [FCB08, (5)], so a `dict` is below `t | int` exactly where it is below `t`. Each of
    /// these sets is one more for a reading past the rules to take in turn, beside all the
    /// others, and may turn its answer from the one the pair without it has.
    ///
    /// An object of no kind is in a set of one kind no more than a value of another is, so
    /// it is in no set read as empty here. The kinds are read off the sets' shapes, so a
    /// callback in one is asked nothing.
    pub(super) fn without_the_kinds_apart(
        &self,
        other: &Schema,
        oracle: &dyn LeafRelations,
        defs: &[Schema],
    ) -> Option<(Schema, Schema)> {
        if !self.is_a_combination() && !other.is_a_combination() {
            return None;
        }
        let held = with_every_integer(self.kinds_possibly_held(oracle, defs));
        if held == EVERY_KIND {
            return None;
        }
        let ours = self.within_its_kinds(held, oracle, defs);
        let theirs = other.of_kinds(held, oracle, defs);
        if ours.is_none() && theirs.is_none() {
            return None;
        }
        let read = |nearer: Option<Schema>, side: &Schema| nearer.unwrap_or_else(|| side.clone());
        Some((read(ours, self), read(theirs, other)))
    }

    /// [`without_the_kinds_apart`](Self::without_the_kinds_apart) of a set asked empty, the
    /// pair of it below `nothing`: a `dict` that is no `1` is a `dict`.
    pub(super) fn without_the_kinds_it_misses(
        &self,
        oracle: &dyn LeafRelations,
        defs: &[Schema],
    ) -> Option<Schema> {
        let held = with_every_integer(self.kinds_possibly_held(oracle, defs));
        if held == EVERY_KIND {
            return None;
        }
        self.within_its_kinds(held, oracle, defs)
    }

    /// Whether this is a union, a meet or a complement, whose members are sets beside each
    /// other.
    fn is_a_combination(&self) -> bool {
        matches!(
            self,
            Schema::Union(_) | Schema::Intersection(_) | Schema::Complement(_)
        )
    }

    /// This set, which holds no kind outside `held`, with each set of other kinds in it read
    /// as empty. `None` where there is none, as for a set that is no union, meet or complement
    /// and so holds a kind of `held` itself, and where what is left may hold a kind outside
    /// `held`: `~int` holds no integer, and is everything without the `int` it leaves out.
    fn within_its_kinds(
        &self,
        held: Kinds,
        oracle: &dyn LeafRelations,
        defs: &[Schema],
    ) -> Option<Schema> {
        if !self.is_a_combination() {
            return None;
        }
        self.of_kinds(held, oracle, defs)
            .filter(|nearer| nearer.kinds_possibly_held(oracle, defs) & !held == 0)
    }

    /// This set with each set in its Boolean combination that holds no kind of `held` read as
    /// the empty one, which is the same set of values of those kinds [FCB08, §6.2, (4)]. `None`
    /// where each may hold one.
    #[inline(never)]
    fn of_kinds(&self, held: Kinds, oracle: &dyn LeafRelations, defs: &[Schema]) -> Option<Schema> {
        self.without_its_atoms(&|atom| atom.kinds_possibly_held(oracle, defs) & held == 0)
    }

    /// The kinds this schema may hold where it is a guard, the complement of a
    /// container of anything: every kind but the container's, since `list[Any]`,
    /// `set[Any]` and `dict[Any, Any]` hold every list, set and dict, subclasses
    /// included, and what is outside one holds none [FCB08, Def. 4.1]. `None` for
    /// any other schema. The kind walk reads only `tuple` and `frozenset` whole,
    /// since a map's key readings take a kind it holds whole for a key to build a
    /// dict on, and no list, set or dict is a key. This is the guard JSON Schema
    /// means by a keyword of one kind, `~list | X` and `~dict | X`.
    pub(super) fn kinds_a_guard_holds(&self) -> Option<Kinds> {
        let Schema::Complement(inner) = self else {
            return None;
        };
        a_container_of_anything(inner).map(|kind| EVERY_KIND & !bit(kind))
    }

    /// The pair of this schema below `other` with each set this one leaves out on the other
    /// side: `a ∧ ¬b ∧ ¬c ⊆ d` is `a ⊆ b ∪ c ∪ d` [FCB08, §4.1]. `None` of any but a meet
    /// holding the complement of a set.
    ///
    /// A complement of what runs a callback is no set's, since the callback may answer two
    /// calls apart, and stays beside the other members.
    #[must_use]
    pub fn beside_what_it_leaves_out(
        &self,
        other: &Schema,
        oracle: &dyn LeafRelations,
        defs: &[Schema],
    ) -> Option<[Schema; 2]> {
        let Schema::Intersection(members) = self else {
            return None;
        };
        let (mut kept, mut wider) = (Vec::new(), Vec::new());
        for member in members.iter() {
            match member {
                Schema::Complement(inner) if denotes_a_set_within(inner, oracle, defs) => {
                    wider.push((**inner).clone());
                }
                member => kept.push(member.clone()),
            }
        }
        if wider.is_empty() {
            return None;
        }
        wider.push(other.clone());
        Some([Schema::meet(kept), Schema::union(wider)])
    }

    /// Whether this is a meet the asking by leaves reads as its other members below the
    /// sets it leaves out (`a_meet_below_what_it_leaves_out`): one leaving out two sets of
    /// one container ([`two_of_one_container_met`]), or one of a container a member it holds
    /// is of. `R ∧ ¬I` is empty where `R ⊆ I` [FCB08, §4.1], and between two containers that
    /// is a relation of their parts, which no reading of the complement as a set asks. A set
    /// of another kind than the members is outside them whole, and is not counted.
    ///
    /// A complement of what runs a callback is no set's and stays beside the other members
    /// there, so it is not counted either: with none that moves, that asking reads what the
    /// ones before it read.
    pub(super) fn is_below_what_it_leaves_out(
        &self,
        oracle: &dyn LeafRelations,
        defs: &[Schema],
    ) -> bool {
        let Schema::Intersection(members) = self else {
            return false;
        };
        let (mut left_out, mut kept) = (Vec::new(), Vec::new());
        for member in members.iter() {
            match member {
                Schema::Complement(inner) if denotes_a_set_within(inner, oracle, defs) => {
                    left_out.push(&**inner);
                }
                held => kept.push(held),
            }
        }
        leaves_out_a_set_of_its_container(&left_out, &kept, defs)
    }

    /// Whether `guard` is the complement of a container of anything
    /// ([`kinds_a_guard_holds`](Self::kinds_a_guard_holds)) and this schema of that
    /// container's kind, so the two share no value [FCB08, Def. 4.1]. `list[X]` is apart
    /// from `~list[Any]` whatever `X` is, which the sets cannot say of an `X` they do not
    /// lower.
    pub(super) fn a_guard_leaves_out(&self, guard: &Schema) -> bool {
        guard
            .kinds_a_guard_holds()
            .is_some_and(|held| self.type_tag().is_some_and(|kind| held & bit(kind) == 0))
    }

    /// Whether this schema is a guard ([`kinds_a_guard_holds`](Self::kinds_a_guard_holds))
    /// that may hold no kind some member of a meet other than the one at `at` may, where
    /// `kinds` are what each member may hold: a value is of one kind [FCB08, (5)], so the
    /// two share none. Each member is read over, a reference through its definition, which
    /// reads no hypothesis, as the part of a supertype is told apart from a subject. This
    /// is what a guard needs beside a member of its kind spelled another way: `~dict | R`
    /// met with `{"a": int}` is `R` met with it, and `[T] | ~list` met with `list[str]` is
    /// `[T]`. A branch of another shape is left to the complements beside it: dropped by
    /// its kinds, the JSON values' `None` beside a string, a narrowed meet is found
    /// wherever the JSON values meet a constant, and each is read under an allowance a
    /// declining reading spends, which costs a record guarded three deep its proof and
    /// five times its time.
    pub(super) fn a_guard_apart_from(&self, kinds: &[Kinds], at: usize) -> bool {
        self.kinds_a_guard_holds().is_some_and(|held| {
            kinds
                .iter()
                .enumerate()
                .any(|(beside, theirs)| beside != at && held & theirs == 0)
        })
    }

    /// Whether this schema is a table with no constant of some builtin kind `other`
    /// holds no value of: a plain value of that kind is of no constant's exact type,
    /// so it is outside the table, and outside `other`. A constant of the kind leaves
    /// that kind unread, though a table is finite and the kind need not be.
    pub(super) fn plain_kind_beside_a_table(&self, other: &Schema, cx: &Cx<'_>) -> bool {
        let Some(constants) = super::literals::literal_constants(self) else {
            return false;
        };
        let mut named = 0;
        for constant in constants.iter() {
            match cx.oracle.literal_kind(*constant) {
                Some(kind) => named |= bit(kind),
                // A constant the bindings decline may be a plain value of any
                // kind, so no kind is read beside the table.
                None if !cx.oracle.literal_of_no_kind(*constant) => return false,
                None => {}
            }
        }
        Kind::ALL
            .iter()
            .any(|kind| named & bit(*kind) == 0 && other.holds_no_value_of(*kind, cx.oracle))
    }

    /// A concrete type tag for nodes whose disjointness the core can decide
    /// soundly. `None` for nodes it cannot (`Literal`/`Instance`/`Any`/...).
    pub(super) fn type_tag(&self) -> Option<Kind> {
        self.type_tag_with(&NoLeafRelations)
    }

    /// [`type_tag`](Self::type_tag) with the oracle that kinds a `Literal`.
    ///
    /// Each atom has one kind, the constructor of its values [FCB08, §6.1],
    /// over the eleven-way split of the basic kind, and a refinement takes its
    /// base's.
    pub(super) fn type_tag_with(&self, oracle: &dyn LeafRelations) -> Option<Kind> {
        Some(match self {
            Schema::Literal(constant) => return oracle.literal_kind(*constant),
            Schema::NoneType => Kind::NoneType,
            Schema::Bool => Kind::Bool,
            Schema::Int => Kind::Int,
            Schema::Float => Kind::Float,
            Schema::Str => Kind::Str,
            Schema::Bytes => Kind::Bytes,
            Schema::Seq {
                container: SeqKind::List,
                ..
            } => Kind::List,
            Schema::Seq {
                container: SeqKind::Tuple,
                ..
            } => Kind::Tuple,
            Schema::Coll { container, .. } => match container {
                CollKind::Set => Kind::Set,
                CollKind::FrozenSet => Kind::FrozenSet,
            },
            Schema::KeyedMap { .. } => Kind::Dict,
            // A refinement is a subset of its base, so its base's disjointness
            // is sound for it.
            Schema::Refine { base, .. } => return base.type_tag_with(oracle),
            _ => return None,
        })
    }

    /// The region a scalar atom denotes *exactly*, or `None` for every other node.
    ///
    /// A basic type denotes a fixed set of constants [FCB08, §4.2], and a
    /// region is that set for the atoms the partition splits whole; `int`'s
    /// also holds the booleans. Exactness is the whole condition. A region set
    /// is read back through [`Region::complement`], and the complement of an
    /// over-approximation is an under-approximation -- which would report an
    /// inhabited schema empty. So a node earns a region only when it denotes
    /// that region and nothing less: `str` is every string, while `list[int]`
    /// is a proper part of the lists and stays opaque.
    pub(super) fn atom_region(&self) -> Option<Region> {
        Some(match self {
            Schema::NoneType => Kind::NoneType.region(),
            Schema::Bool => Kind::Bool.region(),
            // `bool` subclasses `int`, so an `int` schema admits both regions,
            // where the model's kinds partition the values [FCB08, §6.1]. This
            // is the one place a schema's regions are not its kind's.
            Schema::Int => Kind::Bool.region().union(Kind::Int.region()),
            Schema::Float => Kind::Float.region(),
            Schema::Str => Kind::Str.region(),
            Schema::Bytes => Kind::Bytes.region(),
            _ => return None,
        })
    }

    /// The value-universe regions this schema denotes, as a set over the
    /// [`Kind`] partition, or [`Regions::Unknown`] when the schema is not
    /// *scalar-decidable* — built only from the scalar atoms, `Nothing`,
    /// `Anything`, and the `Union`/`Intersection`/`Complement` combinators,
    /// read as the union, intersection and complement of sets
    /// [FCB08, Def. 4.1]. On that fragment the set is **exact**, so emptiness
    /// and subtyping are decided completely; elsewhere the caller stays
    /// conservative. Literals, instances, refinements, content-bearing
    /// containers, and references are not scalar-decidable, so any combination
    /// holding one is `Unknown`.
    #[inline]
    pub(crate) fn region_set(&self) -> Regions {
        if let Some(region) = self.atom_region() {
            return Regions::Known(region);
        }
        // A container, a constant and a reference tell it by their kind, and are most of what
        // a relation asks past the atoms, so they are answered before the call.
        if matches!(
            self,
            Schema::Seq { .. }
                | Schema::Coll { .. }
                | Schema::KeyedMap { .. }
                | Schema::AttrRecord { .. }
                | Schema::Literal(_)
                | Schema::Instance(_)
                | Schema::Ref(_)
                | Schema::SelfRef(_)
        ) {
            return Regions::Unknown;
        }
        self.region_set_of_its_parts()
    }

    /// [`region_set`](Self::region_set) of a node that is no scalar atom.
    #[inline(never)]
    fn region_set_of_its_parts(&self) -> Regions {
        Regions::Known(match self {
            Schema::Nothing => Region::EMPTY,
            Schema::Anything(_) => Region::ALL,
            Schema::Union(members) => {
                let mut acc = Regions::UNION_UNIT;
                for member in members.iter() {
                    acc = acc.union(member.region_set());
                    if acc.is_absorbing() {
                        return acc;
                    }
                }
                return acc;
            }
            Schema::Intersection(members) => {
                let mut acc = Regions::MEET_UNIT;
                for member in members.iter() {
                    acc = acc.intersect(member.region_set());
                    if acc.is_absorbing() {
                        return acc;
                    }
                }
                return acc;
            }
            Schema::Complement(inner) => match inner.region_set() {
                Regions::Known(regions) => regions.complement(),
                Regions::Unknown => return Regions::Unknown,
            },
            // A refinement with no constraint denotes exactly its base, so it
            // earns the base's regions. One with a constraint narrows, and a
            // narrowed region set read back through a complement would report an
            // inhabited schema empty -- which is why the rest are unknown.
            Schema::Refine { base, constraints } if constraints.is_empty() => {
                return base.region_set();
            }
            _ => return Regions::Unknown,
        })
    }

    /// Whether this schema's regions cover the universe, read without the early
    /// stop [`region_set`](Self::region_set) takes at the first opaque member.
    ///
    /// `~bool | bool` covers the universe and so does the same union with a set
    /// beside it; the fast reading declines the second, because it stops on the
    /// member the partition cannot read and nothing behind that member can
    /// reopen the answer -- so the same three members read as the universe in
    /// one order and as unknown in another. Here every member is read and what
    /// they cover *between* them is carried, which no pairwise step can do, and
    /// the walk stops where the cover is complete because no member can add to
    /// it. Order stops mattering in both directions.
    ///
    /// Reading on is what the fast fold cannot afford: it is taken of every
    /// pair, and a union of a thousand literals is a thousand opaque members to
    /// walk where the stop reads one. So this is asked once, by
    /// [`bounds_the_pair`](Self::bounds_the_pair), for a pair every rule has
    /// already declined.
    ///
    /// It answers a `bool` rather than a region set because that is the whole
    /// of what its one caller asks, and a set would carry a part it cannot
    /// mean: what the members cover between them is a *lower* bound, exact only
    /// where it reaches the universe.
    ///
    /// It folds the regions of the members it can read and ignores the rest,
    /// which keeps the answer independent of how the members are grouped: a
    /// member nobody can read only adds to what the union covers.
    pub(super) fn covers_the_universe(&self) -> bool {
        let Schema::Union(members) = self else {
            // Nothing else folds a member list, so nothing else has a stop to
            // read past. A meet covers the universe only when every member
            // does, and the rule for a meet on the right asks each on its own;
            // a complement covers it only when the schema under it holds no
            // value, which the complement rule already asks.
            return self.region_set() == Regions::Known(Region::ALL);
        };
        let mut covered = Region::EMPTY;
        for member in members.iter() {
            // A member this partition cannot read contributes nothing and
            // hides nothing: it is passed over rather than stopped on. Asking
            // it this question again is redundant, and the sweep says so -- a
            // member that covers the universe by itself is a branch the union
            // rule takes before this reading is reached at all.
            let Regions::Known(regions) = member.region_set() else {
                continue;
            };
            covered = covered.union(regions);
            if covered == Region::ALL {
                return true;
            }
        }
        false
    }

    /// Whether this schema's kind holds a value the supertype's class does not.
    ///
    /// A subject every value of which has one kind is refuted against a class
    /// that kind's own builtin does not derive from: a value of the kind built
    /// as that builtin has `type(v)` equal to it, so the order settles
    /// `isinstance`, and no class deriving from both changes that particular
    /// value. The dual of the reading a meet of a class and its attributes
    /// gets, with the kind and the class swapping sides.
    pub(super) fn outside_the_class(&self, other: &Schema, oracle: &dyn LeafRelations) -> bool {
        let Schema::Instance(class) = other else {
            return false;
        };
        // A complement holds a value of every kind its inner schema's own kind
        // is not, so the reading is asked of those instead of of one. Any of
        // them that the class's order refutes names the witness: a value built
        // as that kind's builtin is outside the class, and outside the inner
        // schema because its kind is not that one.
        //
        // The search stops at the first, and it is only reached by a complement
        // against a class -- everything else asks the one question it did.
        if let Schema::Complement(inner) = self {
            return inner.type_tag_with(oracle).is_some_and(|excluded| {
                Kind::ALL.iter().any(|kind| {
                    !kind.shares_values_with(excluded)
                        && oracle.kind_derives_from(*kind, *class) == Some(false)
                })
            });
        }
        self.type_tag_with(oracle)
            .is_some_and(|kind| oracle.kind_derives_from(kind, *class) == Some(false))
    }

    /// Whether the subject holds a region the supertype's kind cannot.
    ///
    /// The scalar rule decides a pair only where *both* region sets are known,
    /// and a container's is not: `list[int]` is a proper part of the lists, so
    /// it earns no region. But a container has a *kind*, and a kind bounds the
    /// regions its values can be in -- so a subject whose regions are exact and
    /// reach outside that bound holds a value the supertype rejects.
    ///
    /// Exactness on the subject's side is what makes it a refutation rather
    /// than a guess, and every region is inhabited -- `None`, `False`, `0`,
    /// `0.0`, `""`, `b""`, `[]` -- so a region outside the bound names a value.
    /// The bound is [`Kind::admitted_regions`] rather than the kind's own
    /// region, which is what keeps `bool` inside a bounded `int`.
    /// The complement of a scalar is the shape this reads: `¬int` is every
    /// region but two, and a list is one of them.
    ///
    /// Asked where no rule decided, so a pair the scalar rule already answered
    /// never reaches it, and a subject with no exact region set pays one match.
    pub(super) fn spills_past(&self, other: &Schema, oracle: &dyn LeafRelations) -> bool {
        let Regions::Known(mine) = self.region_set() else {
            return false;
        };
        other
            .type_tag_with(oracle)
            .is_some_and(|kind| !mine.subset_of(kind.admitted_regions()))
    }
}

/// Whether a meet member has a kind to read: its own, or one per branch of a
/// union, whose kinds are its branches'.
fn read_by_kind(member: &Schema) -> bool {
    member.type_tag().is_some()
        || matches!(member, Schema::Union(branches)
            if branches.iter().all(|branch| branch.type_tag().is_some()))
}

impl Schema {
    /// Whether the subject holds every value of a kind the supertype holds
    /// none of. Every kind is inhabited -- `None`, `False`, `0`, `0.0`, `""`,
    /// `b""`, `[]`, `()`, `set()`, `frozenset()`, `{}` -- and each kind is a
    /// question of its own [FCB08, §6.2, (4)], so such a kind names a value of the
    /// subject outside the supertype: `anything` is outside the JSON values at
    /// `b""`, and so is the complement of the JSON values.
    ///
    /// Asked of a subject that can hold a whole kind, the universe or a
    /// complement, and out of line behind that test, so a pair of any other
    /// shape pays one match.
    pub(super) fn spills_a_kind(&self, other: &Schema, cx: &Cx<'_>) -> bool {
        matches!(self, Schema::Anything(_) | Schema::Complement(_))
            && spills_a_kind_into(self, other, cx)
    }

    /// Whether this schema holds every value of a kind with infinitely many
    /// values, which is every kind but `None` and `bool`: no finite set of
    /// constants holds such a kind whole ([`spills_past_a_table`]).
    ///
    /// [`spills_past_a_table`]: super::literals::spills_past_a_table
    pub(super) fn holds_a_boundless_kind_whole(&self, cx: &Cx<'_>) -> bool {
        self.kinds_held_whole(cx.oracle, cx.defs) & !FINITE_KINDS != 0
    }

    /// Whether this schema holds no value of some kind, which makes its
    /// complement inhabited: the complement holds every value of that kind
    /// [FCB08, Def. 4.1], and every kind has one. Read by the witness guard
    /// for a complement subject and by the universe bound for a union, and not
    /// by emptiness. A set of one kind misses the others, which its constructor says
    /// before any walk.
    #[inline(never)]
    pub(super) fn misses_a_kind(&self, cx: &Cx<'_>) -> bool {
        self.type_tag().is_some() || self.kinds_possibly_held(cx.oracle, cx.defs) != EVERY_KIND
    }
}

/// [`Schema::spills_a_kind`] past its shape test: the kinds the subject holds
/// whole, less those the supertype may hold any value of, each kind a question
/// of its own [FCB08, §6.2, (4)]. Asked of any subject by the respelling of a pair the
/// rules declined, where it is the kinds the difference holds whole.
///
/// The subject is read first: most subjects hold no kind whole, which ends the
/// question before the supertype is walked.
#[inline(never)]
pub(super) fn spills_a_kind_into(subject: &Schema, other: &Schema, cx: &Cx<'_>) -> bool {
    let whole = subject.kinds_held_whole(cx.oracle, cx.defs);
    whole != 0 && whole & !other.kinds_possibly_held(cx.oracle, cx.defs) != 0
}

/// A meet of sequences of one container read as the one sequence of their item-wise
/// meets under every bound, a union of such sequences beside them distributed: an
/// `allOf` of arrays is one array of the items' meet, and a conjunction is pushed
/// through a disjunction [HSHP20, §4.2]. A value of the meet holds, at each position,
/// an item of every member, and a refinement is its base met with the bound
/// [JV20, §3.2], so the bounds stand on the one sequence. A fixed member shorter than
/// another's prefix holds no value of the meet. So `list[str]` met with
/// `Annotated[list[Any], MinLen(1)]` is `Annotated[list[str], MinLen(1)]`, and the
/// meet JSON Schema means by `minItems` beside the items, `list[J] & ([] | list[str])
/// & Annotated[list[Any], MinLen(1)]`, is `Annotated[list[J & str], MinLen(1)]`, its
/// `[]` branch holding none of the bound's values: the one spelling the rules read a
/// refinement of a sequence in. `None` where the meet holds fewer than two such
/// members.
///
/// The rules ask it of every meet their other readings decline, and most hold fewer
/// than two, so those are counted first and nothing is allocated where they are.
pub(crate) fn a_meet_of_sequences_as_one(members: &[Schema], defs: &[Schema]) -> Option<Schema> {
    let sequences = members
        .iter()
        .filter(|member| a_sequence(member).is_some())
        .count();
    let spreads = members
        .iter()
        .any(|member| a_union_of_sequences(member).is_some());
    if sequences + usize::from(spreads) < 2 {
        return None;
    }
    let mut container = None;
    let mut parts: Vec<&Schema> = Vec::new();
    let mut spread: Option<&[Schema]> = None;
    let mut rest: Vec<Schema> = Vec::new();
    for member in members {
        if let Some((theirs, ..)) = a_sequence(member) {
            if *container.get_or_insert(theirs) != theirs {
                return None;
            }
            parts.push(member);
        } else if spread.is_none()
            && let Some(branches) = a_union_of_sequences(member)
        {
            spread = Some(branches);
        } else {
            rest.push(member.clone());
        }
    }
    let one = |extra: Option<&Schema>| -> Option<Schema> {
        let all: Vec<&Schema> = parts.iter().copied().chain(extra).collect();
        one_sequence(&all, defs)
    };
    let combined = match spread {
        None => one(None)?,
        Some(branches) => {
            let read: Option<Vec<Schema>> =
                branches.iter().map(|branch| one(Some(branch))).collect();
            Schema::union(read?)
        }
    };
    rest.push(combined);
    Some(Schema::meet_within(rest, defs))
}

/// A meet holding two containers of one kind, read as the one container of their parts'
/// meets: the one sequence of a meet of sequences, or the one set or mapping. Records
/// meet in one in a question's asking by leaves alone: the rules read a meet of maps by its
/// record R◦ in every asking, and asked of their one record as well the first askings
/// spent the steps 22 answers of 60,000 drawn associativity questions are given with.
pub(super) fn a_meet_as_one_container(members: &[Schema], cx: &Cx<'_>) -> Option<Schema> {
    a_meet_of_sequences_as_one(members, cx.defs)
        .or_else(|| a_meet_of_containers_as_one(members, cx.defs, cx.is_asked_by_leaves()))
}

/// [`a_meet_as_one_container`] with the records read as one in any asking.
pub(super) fn a_meet_as_the_one_container(members: &[Schema], defs: &[Schema]) -> Option<Schema> {
    a_meet_of_sequences_as_one(members, defs)
        .or_else(|| a_meet_of_containers_as_one(members, defs, true))
}

/// The parts every value of `schema` holds a value of, so one of them empty leaves none: a
/// position of a sequence, the value under a record's required key [Cas23, (11)] and an
/// attribute, and in a container of at least so many items the item past those it names.
/// A meet's values hold the parts of every member, and one attribute two members name is
/// one part, their types' meet.
///
/// An item past a mapping's required keys stands under a key it may leave out or under a
/// clause, so that part is the union of what those hold, a clause's the pair of its key and
/// its value.
pub(super) fn parts_every_value_holds(schema: &Schema, defs: &[Schema]) -> Vec<Schema> {
    match schema {
        Schema::Seq { shape, .. } => shape.prefix.to_vec(),
        Schema::KeyedMap { fields, .. } => fields
            .iter()
            .filter(|field| field.required)
            .map(|field| field.schema.clone())
            .collect(),
        Schema::AttrRecord { fields } => fields.iter().map(|f| f.schema.clone()).collect(),
        Schema::Refine { base, constraints } => {
            let mut parts = parts_every_value_holds(base, defs);
            if shortest(constraints.iter()) > parts.len() {
                parts.extend(an_item_past_the_parts(base));
            }
            parts
        }
        Schema::Intersection(members) => {
            let mut parts = Vec::new();
            let mut attributes: Vec<&Attribute> = Vec::new();
            for member in members.iter() {
                match member {
                    Schema::AttrRecord { fields } => attributes.extend(fields.iter()),
                    _ => parts.extend(parts_every_value_holds(member, defs)),
                }
            }
            attributes.sort_by(|a, b| a.name.cmp(&b.name));
            parts.extend(
                attributes
                    .chunk_by(|a, b| a.name == b.name)
                    .map(|of_a_name| {
                        absorbed(
                            &of_a_name.iter().map(|f| &f.schema).collect::<Vec<_>>(),
                            defs,
                        )
                    }),
            );
            parts
        }
        _ => Vec::new(),
    }
}

/// What a container holds past the parts it names, where it holds more items than those.
fn an_item_past_the_parts(base: &Schema) -> Option<Schema> {
    match base {
        Schema::Seq { shape, .. } => shape.tail.as_deref().cloned(),
        Schema::Coll { element, .. } => Some((**element).clone()),
        Schema::KeyedMap { fields, defaults } => {
            let optional = fields.iter().filter(|field| !field.required);
            let clauses = defaults.iter().map(|clause| {
                Schema::tuple(crate::ir::SeqShape {
                    prefix: [clause.key.clone(), clause.value.clone()].into(),
                    tail: None,
                })
            });
            Some(Schema::union(
                optional.map(|field| field.schema.clone()).chain(clauses),
            ))
        }
        _ => None,
    }
}

/// A meet of sets of one container, or of mappings, read as the one set or mapping of
/// their parts' meets under every bound.
///
/// A meet of powersets is the powerset of the meet [FCB08, Lem. 6.30], two map atoms meet
/// pointwise [Cas23, (12)] ([`one_mapping`]), and a refinement is its base met with the bound
/// [JV20, §3.2], so the one denotes what the meet does. A length written over every value is a
/// length of the one. So `dict[str, int]` met with `Annotated[dict[str, Any], MinLen(1)]`, the
/// meet JSON Schema means by `minProperties`, is `Annotated[dict[str, int], MinLen(1)]`, the one
/// spelling the rules read a refinement of a mapping in.
///
/// One member may be a record, or a mapping of several clauses, where each other mapping
/// reads its names alike ([`reads_every_name`]); past that the mappings of one clause are
/// read as one beside the records. With `records_meet`, two records or more are read as
/// one too, where every mapping reads every name alike ([`one_record`]). `None` where the
/// meet holds no two members to read as one, or sets of two kinds or a set beside a
/// mapping, whose meet the kinds read.
pub(super) fn a_meet_of_containers_as_one(
    members: &[Schema],
    defs: &[Schema],
    records_meet: bool,
) -> Option<Schema> {
    if members.iter().filter(|m| a_container(m).is_some()).count() < 2 {
        return None;
    }
    let mut sets: Vec<(CollKind, &Schema)> = Vec::new();
    let (mut maps, mut records): (Vec<Entries<'_>>, Vec<Entries<'_>>) = (Vec::new(), Vec::new());
    let (mut bounds, mut rest) = (Vec::new(), Vec::new());
    for member in members {
        let Some((part, held)) = a_container(member) else {
            rest.push(member.clone());
            continue;
        };
        match part {
            Container::Members(kind, element) => sets.push((kind, element)),
            Container::Entries([], clauses @ ([] | [_])) => maps.push((&[], clauses)),
            Container::Entries(fields, clauses) => records.push((fields, clauses)),
            Container::Every => {}
        }
        bounds.extend(held.iter().cloned());
    }
    let one = match (&sets[..], &maps[..], &records[..]) {
        ([(kind, _), others @ ..], [], []) if others.iter().all(|(other, _)| other == kind) => {
            let elements: Vec<&Schema> = sets.iter().map(|(_, element)| *element).collect();
            let element = absorbed(&elements, defs);
            match kind {
                CollKind::Set => Schema::set(element),
                CollKind::FrozenSet => Schema::frozen_set(element),
            }
        }
        ([], maps, [record]) if maps.iter().all(reads_every_name) => {
            one_mapping(*record, maps, defs)
        }
        ([], maps, [_, _, ..])
            if records_meet && maps.iter().chain(&records).all(reads_every_name) =>
        {
            one_record(&[&records[..], maps].concat(), defs)
        }
        ([], [map, others @ ..], records) if records.is_empty() || !others.is_empty() => {
            rest.extend(
                records
                    .iter()
                    .map(|(fields, clauses)| Schema::keyed_map(fields.to_vec(), clauses.to_vec())),
            );
            one_mapping(*map, others, defs)
        }
        _ => return None,
    };
    rest.push(if bounds.is_empty() {
        one
    } else {
        Schema::refine(one, bounds)
    });
    Some(Schema::meet_within(rest, defs))
}

/// A mapping's fields and its clauses.
type Entries<'a> = (&'a [Field], &'a [MapClause]);

/// Whether a mapping reads every name it declares no field for alike: under each of its
/// clauses, keyed by `str` or by every value, or under none.
fn reads_every_name((_, clauses): &Entries<'_>) -> bool {
    clauses
        .iter()
        .all(|clause| matches!(clause.key, Schema::Str | Schema::Anything(_)))
}

/// The mapping `first` is met with `maps`, each of one clause or none: each name takes
/// the meet of its type and of the values `maps` read it under ([`reads_every_name`]),
/// and each clause the meet of its key and of its value with theirs [Cas23, (12)]. A
/// mapping with no clause reads a key under no value.
fn one_mapping(first: Entries<'_>, maps: &[Entries<'_>], defs: &[Schema]) -> Schema {
    let theirs = || maps.iter().map(|(_, clauses)| clauses.first());
    let keys: Vec<&Schema> = theirs().flatten().map(|clause| &clause.key).collect();
    let values: Vec<&Schema> = theirs()
        .map(|clause| clause.map_or(&Schema::Nothing, |clause| &clause.value))
        .collect();
    let met = |own, theirs: &[&Schema]| {
        let parts: Vec<&Schema> = core::iter::once(own)
            .chain(theirs.iter().copied())
            .collect();
        absorbed(&parts, defs)
    };
    let (fields, clauses) = first;
    let fields = fields.iter().map(|field| Field {
        name: field.name.clone(),
        schema: met(&field.schema, &values),
        required: field.required,
    });
    let clauses = clauses
        .iter()
        .map(|clause| MapClause {
            key: met(&clause.key, &keys),
            value: met(&clause.value, &values),
        })
        .filter(|clause| !matches!(clause.value, Schema::Nothing));
    Schema::keyed_map(fields.collect(), clauses.collect())
}

/// The record `maps` meet in, each of which reads every name alike ([`reads_every_name`]):
/// a name one of them declares takes the meet of what each reads it under, its field or
/// its clauses, and is required where one requires it, and every other key takes the meet
/// of what each holds past its fields [Cas23, (12)]. The model's record holds one type
/// there, and a mapping may hold a name under two clauses and any other key under one, so
/// the two are met apart ([`past_the_fields`]).
fn one_record(maps: &[Entries<'_>], defs: &[Schema]) -> Schema {
    let names: Vec<Cow<'_, Schema>> = maps
        .iter()
        .map(|(_, clauses)| past_the_fields(clauses.iter(), defs))
        .collect();
    let mut declared: Vec<(&Field, usize)> = maps
        .iter()
        .enumerate()
        .flat_map(|(at, (fields, _))| fields.iter().map(move |field| (field, at)))
        .collect();
    declared.sort_by(|(a, _), (b, _)| name_order(&a.name, &b.name));
    let fields = declared.chunk_by(|(a, _), (b, _)| a.name == b.name);
    let fields = fields.filter_map(|of_a_name| {
        let (first, _) = of_a_name.first()?;
        let undeclared = names
            .iter()
            .enumerate()
            .filter(|(at, _)| of_a_name.iter().all(|(_, of)| of != at))
            .map(|(_, held)| &**held);
        let types = of_a_name.iter().map(|(field, _)| &field.schema);
        Some(Field {
            name: first.name.clone(),
            schema: absorbed(&types.chain(undeclared).collect::<Vec<_>>(), defs),
            required: of_a_name.iter().any(|(field, _)| field.required),
        })
    });
    let others: Vec<Cow<'_, Schema>> = maps
        .iter()
        .map(|(_, clauses)| {
            let of_every_key = clauses.iter().filter(|clause| clause.key != Schema::Str);
            past_the_fields(of_every_key, defs)
        })
        .collect();
    let met = |held: &[Cow<'_, Schema>]| {
        absorbed(&held.iter().map(|one| &**one).collect::<Vec<_>>(), defs)
    };
    // Where every mapping holds a name as it holds any other key, so does the record.
    let of_a_name = (names != others).then(|| (Schema::Str, met(&names)));
    let clauses = of_a_name
        .into_iter()
        .chain([(Schema::ANYTHING, met(&others))])
        .filter(|(_, value)| !matches!(value, Schema::Nothing))
        .map(|(key, value)| MapClause { key, value });
    Schema::keyed_map(fields.collect(), clauses.collect())
}

/// What a key no field declares is held under by `clauses`, the ones that read it: a
/// value of any one of them, so their join, and no value where there is none.
fn past_the_fields<'a>(
    mut clauses: impl Iterator<Item = &'a MapClause>,
    defs: &[Schema],
) -> Cow<'a, Schema> {
    let Some(first) = clauses.next() else {
        return Cow::Borrowed(&Schema::Nothing);
    };
    let Some(second) = clauses.next() else {
        return Cow::Borrowed(&first.value);
    };
    let held = [first, second].into_iter().chain(clauses);
    Cow::Owned(Schema::union_within(
        held.map(|clause| clause.value.clone()),
        defs,
    ))
}

/// What a meet of sets or of mappings reads of one member.
enum Container<'a> {
    /// A set of a kind, by its element.
    Members(CollKind, &'a Schema),
    /// A mapping, by its fields and its clauses.
    Entries(&'a [Field], &'a [MapClause]),
    /// Every value of a length, which names no container of its own.
    Every,
}

/// Whether two of `sets` hold values of one container, refined or not: two lists, two
/// tuples, two sets of one type or two maps, whose parts the rules relate side by side.
/// A union holds those of its branches, and a reference those of its definition.
pub(super) fn two_of_one_container<'s>(
    sets: &(impl Iterator<Item = &'s Schema> + Clone),
    defs: &'s [Schema],
) -> bool {
    two_hold_one_container(sets, |set, kind| {
        branches(set, defs).map_or_else(
            || named(set, defs).type_tag() == Some(kind),
            |branches| holds_a_branch_of(branches, kind),
        )
    })
}

/// [`two_of_one_container`] where a meet holds the containers of a member, a union's
/// branches among them: `(R | ~dict) ∩ J`, the records JSON Schema means by an object
/// keyword over the JSON values `J`, is a set of dicts by its first member. A reference in
/// a meet is not followed: it is `J` there, which holds a container of each kind and says
/// nothing of the set.
///
/// Read of the sets a meet leaves out where the question is whether it is empty, so that
/// `D ∩ ¬((R | ~dict) ∩ J) ∩ ¬((S | ~dict) ∩ J)` is asked as `D` below the two. Read of
/// every goal below another set too, it lost a proof standing near the end of a question's
/// steps.
pub(super) fn two_of_one_container_met<'s>(
    sets: &(impl Iterator<Item = &'s Schema> + Clone),
    defs: &'s [Schema],
) -> bool {
    two_hold_one_container(sets, |set, kind| match named(set, defs) {
        Schema::Union(branches) => holds_a_branch_of(branches, kind),
        Schema::Intersection(members) => members.iter().any(|member| match member {
            Schema::Union(branches) => holds_a_branch_of(branches, kind),
            member => member.type_tag() == Some(kind),
        }),
        set => set.type_tag() == Some(kind),
    })
}

/// Whether a meet of `kept` less the sets `left_out` is one its own container relates to
/// them: two of `left_out` are of one container, or one is of a container one of `kept` is
/// of ([`two_of_one_container_met`]).
pub(super) fn leaves_out_a_set_of_its_container(
    left_out: &[&Schema],
    kept: &[&Schema],
    defs: &[Schema],
) -> bool {
    let of_one = |one, other| two_of_one_container_met(&[one, other].into_iter(), defs);
    two_of_one_container_met(&left_out.iter().copied(), defs)
        || kept
            .iter()
            .any(|&held| left_out.iter().any(|&out| of_one(held, out)))
}

/// Whether one of `branches` is of `kind`.
fn holds_a_branch_of(branches: &[Schema], kind: Kind) -> bool {
    branches
        .iter()
        .any(|branch| branch.type_tag() == Some(kind))
}

/// Whether two of `sets` hold values of one container kind, as `holds` tells of a set.
fn two_hold_one_container<'s>(
    sets: &(impl Iterator<Item = &'s Schema> + Clone),
    holds: impl Fn(&'s Schema, Kind) -> bool,
) -> bool {
    let containers = [
        Kind::List,
        Kind::Tuple,
        Kind::Set,
        Kind::FrozenSet,
        Kind::Dict,
    ];
    containers
        .into_iter()
        .any(|kind| sets.clone().filter(|set| holds(set, kind)).nth(1).is_some())
}

/// The members of a union with each that names a union read as its branches, the same set
/// [FCB08, Def. 4.1], or `None` where none does.
pub(super) fn with_the_branches_named(members: &[Schema], defs: &[Schema]) -> Option<Vec<Schema>> {
    members.iter().find_map(|member| branches(member, defs))?;
    let read = |member| branches(member, defs).unwrap_or_else(|| core::slice::from_ref(member));
    Some(members.iter().flat_map(read).cloned().collect())
}

/// The branches of a union, read through its definition where it is a reference; `None` for
/// any other schema.
pub(super) fn branches<'a>(schema: &'a Schema, defs: &'a [Schema]) -> Option<&'a [Schema]> {
    match named(schema, defs) {
        Schema::Union(branches) => Some(branches),
        _ => None,
    }
}

/// The set a reference names, its definition; any other schema as it is.
fn named<'s>(schema: &'s Schema, defs: &'s [Schema]) -> &'s Schema {
    match schema {
        Schema::Ref(at) => defs.get(at.get()).unwrap_or(schema),
        schema => schema,
    }
}

/// The set or the mapping `member` is, or is a refinement of, with its bounds, or the
/// lengths it writes over every value.
fn a_container(member: &Schema) -> Option<(Container<'_>, &[Constraint])> {
    let (shape, bounds) = match member {
        Schema::Refine { base, constraints } => (&**base, &constraints[..]),
        shape => (shape, &[][..]),
    };
    let part = match shape {
        Schema::Coll { container, element } => Container::Members(*container, element),
        Schema::KeyedMap { fields, defaults } => Container::Entries(fields, defaults),
        Schema::Anything(_) if bounds.iter().all(a_length) => Container::Every,
        _ => return None,
    };
    Some((part, bounds))
}

/// Whether a constraint bounds a length and nothing else.
fn a_length(constraint: &Constraint) -> bool {
    matches!(constraint, Constraint::MinLen(_) | Constraint::MaxLen(_))
}

/// The meet of `items`, less each that is a union holding another of them as a branch,
/// `a ∩ (a ∪ b)` being `a` by absorption [FCB08, Def. 4.1], so `str` met with the JSON
/// values is `str`. A reference is read through its definition, and the branches are
/// compared as written. An item written twice is read once, as the records of a clause of
/// a distributed meet write one name's type.
pub(super) fn absorbed(items: &[&Schema], defs: &[Schema]) -> Schema {
    let mut distinct: Vec<&Schema> = Vec::with_capacity(items.len());
    for item in items {
        if !distinct.contains(item) {
            distinct.push(item);
        }
    }
    let items = match distinct[..] {
        [item] => return item.clone(),
        ref items => items,
    };
    let kept = items.iter().enumerate().filter(|&(place, item)| {
        !branches(item, defs).is_some_and(|branches| {
            items
                .iter()
                .enumerate()
                .any(|(other, held)| other != place && branches.contains(held))
        })
    });
    Schema::meet_within(kept.map(|(_, item)| (*item).clone()), defs)
}

/// The branches of a union every one of which is a sequence, or a refinement of one.
fn a_union_of_sequences(member: &Schema) -> Option<&[Schema]> {
    match member {
        Schema::Union(branches)
            if !branches.is_empty()
                && branches.iter().all(|branch| a_sequence(branch).is_some()) =>
        {
            Some(branches)
        }
        _ => None,
    }
}

/// The sequence, or refinement of one, of a container, with its shape and its bounds.
fn a_sequence(member: &Schema) -> Option<(SeqKind, &crate::ir::SeqShape, &[Constraint])> {
    match member {
        Schema::Seq { container, shape } => Some((*container, shape, &[])),
        Schema::Refine { base, constraints } => match &**base {
            Schema::Seq { container, shape } => Some((*container, shape, constraints)),
            _ => None,
        },
        _ => None,
    }
}

/// The one sequence of the item-wise meet of `parts`, all of one container, under all
/// their bounds; `Nothing` where a fixed part is shorter than another's prefix, and
/// `None` where the parts are of two containers.
fn one_sequence(parts: &[&Schema], defs: &[Schema]) -> Option<Schema> {
    let read: Vec<_> = parts
        .iter()
        .map(|part| a_sequence(part))
        .collect::<Option<_>>()?;
    let (container, ..) = *read.first()?;
    if read.iter().any(|(theirs, ..)| *theirs != container) {
        return None;
    }
    let named = read
        .iter()
        .map(|(_, shape, _)| shape.prefix.len())
        .max()
        .unwrap_or(0);
    if read
        .iter()
        .any(|(_, shape, _)| shape.tail.is_none() && shape.prefix.len() < named)
    {
        return Some(Schema::Nothing);
    }
    let at = |position: usize| {
        let items: Vec<&Schema> = read
            .iter()
            .filter_map(|(_, shape, _)| shape.prefix.get(position).or(shape.tail.as_deref()))
            .collect();
        absorbed(&items, defs)
    };
    let prefix: Vec<Schema> = (0..named).map(at).collect();
    let tail = read
        .iter()
        .all(|(_, shape, _)| shape.tail.is_some())
        .then(|| {
            let tails: Vec<&Schema> = read
                .iter()
                .filter_map(|(_, shape, _)| shape.tail.as_deref())
                .collect();
            std::sync::Arc::new(absorbed(&tails, defs))
        });
    let shape = crate::ir::SeqShape {
        prefix: prefix.into(),
        tail,
    };
    let base = match container {
        SeqKind::List => Schema::list(shape),
        SeqKind::Tuple => Schema::tuple(shape),
    };
    let bounds: Vec<Constraint> = read
        .iter()
        .flat_map(|(.., bounds)| bounds.iter().cloned())
        .collect();
    // A fixed shape holds values of its one length, which a bound may leave out.
    let fixed = matches!(&base, Schema::Seq { shape, .. } if shape.tail.is_none());
    if fixed
        && (named < shortest(bounds.iter())
            || longest(bounds.iter()).is_some_and(|most| most < named))
    {
        return Some(Schema::Nothing);
    }
    Some(if bounds.is_empty() {
        base
    } else {
        Schema::refine(base, bounds)
    })
}

/// Whether a sequence of one item, or a mapping of one entry, the subject holds
/// lies outside every branch of a union, or one of an item outside each.
///
/// `a ⊆ b` is `a ∧ ¬b = ∅` [FCB08, §4.1], so one value refutes it, and no branch
/// can name this one: `list[int]` is refuted below `list[str]` on `[0]` and below
/// `list[bytes]` on `[0]`, each branch holds `[]`, and so none drops out of the
/// union for sharing no value. But `[v]` lies in a branch of its container only where
/// `v` lies in what that branch holds at one position, so a `v` outside all of
/// those is outside the union. What a branch holds is read wide, a refinement as its
/// base and a map as every value it holds under any key, which keeps a value
/// outside them outside the branch; a reference is read through its definition once,
/// since a branch holding itself adds nothing to what the others hold at one
/// position. A branch no sequence or map of the subject's can be in is asked the
/// cheap disjointness, and one neither reading places declines.
///
/// `[1, "s"]` is in `list[int | str]` and in neither of `list[int]` and `list[str]`, so an
/// item below the union of the items proves nothing, and an item outside each refutes: a
/// sequence holding the two is outside every branch whose items are of one set at every
/// position. A mapping holds them under two keys, and every branch read so reads the keys
/// the subject does. The subject's bounds admit a sequence of that many.
///
/// A refutation and no proof. The value is the cheap check [BBC+26, §6, p. 8] with no set
/// built.
#[inline(never)]
pub(super) fn an_item_outside(subject: &Schema, members: &[Schema], cx: &mut Cx<'_>) -> bool {
    let (subject, least, most) = match subject {
        Schema::Refine { base, constraints } => {
            let (least, most) = (shortest(constraints.iter()), longest(constraints.iter()));
            let lengths = constraints
                .iter()
                .all(|c| matches!(c, Constraint::MinLen(_) | Constraint::MaxLen(_)));
            if !lengths || least > REACHED || most.is_some_and(|most| most < least.max(1)) {
                return false;
            }
            (&**base, least, most)
        }
        subject => (subject, 0, None),
    };
    let item = match subject {
        Schema::Seq { shape, .. } => match (&shape.prefix[..], shape.tail.as_deref()) {
            ([first], _) => first,
            ([], Some(tail)) => tail,
            _ => return false,
        },
        Schema::KeyedMap { fields, defaults } if fields.is_empty() => {
            let [clause] = &defaults[..] else {
                return false;
            };
            // A key of a kind with no end of them is one a dict can hold, where
            // a class may set `__hash__` to `None`.
            if ![Kind::Str, Kind::Bytes, Kind::Int]
                .iter()
                .any(|kind| clause.key.holds_every_value_of(*kind, cx.oracle))
            {
                return false;
            }
            &clause.value
        }
        _ => return false,
    };
    let mut held = Vec::new();
    // Whether every branch holds one set at every position the subject has.
    let mut of_one_set = matches!(subject, Schema::KeyedMap { .. })
        || matches!(subject, Schema::Seq { shape, .. } if shape.prefix.is_empty());
    let mut read = Vec::new();
    let mut pending: Vec<&Schema> = members.iter().collect();
    while let Some(branch) = pending.pop() {
        match (subject, branch) {
            (
                Schema::Seq {
                    container: mine, ..
                },
                Schema::Seq { container, shape },
            ) if mine == container => match (&shape.prefix[..], shape.tail.as_deref()) {
                ([], Some(tail)) => held.push(tail.clone()),
                ([], None) => {}
                ([first, rest @ ..], _) => {
                    of_one_set = false;
                    // A sequence of one item is in no branch asking for two.
                    if rest.is_empty() || least > 1 {
                        held.push(first.clone());
                    }
                }
            },
            (Schema::KeyedMap { defaults: mine, .. }, Schema::KeyedMap { fields, defaults }) => {
                of_one_set &= fields.is_empty()
                    && matches!((&mine[..], &defaults[..]), ([a], [b]) if a.key == b.key);
                held.extend(fields.iter().map(|field| field.schema.clone()));
                held.extend(defaults.iter().map(|clause| clause.value.clone()));
            }
            (_, Schema::Refine { base, .. }) => pending.push(base),
            (_, Schema::Union(inner)) => pending.extend(inner.iter()),
            (_, Schema::Ref(at)) => {
                if !read.contains(at) {
                    read.push(*at);
                    let Some(definition) = cx.defs.get(at.get()) else {
                        return false;
                    };
                    pending.push(definition);
                }
            }
            (_, other) if subject.disjoint_with(other, cx.oracle) => {}
            _ => return false,
        }
    }
    #[cfg(test)]
    let _crossing = super::goal_tests::goals::crossing();
    if of_one_set
        && held.len() >= 2
        && most.is_none_or(|most| most >= held.len())
        && held
            .iter()
            .all(|theirs| item.is_subtype_rec(theirs, cx) == Relation::Fails)
    {
        return true;
    }
    item.is_subtype_rec(&Schema::union(held), cx) == Relation::Fails
}

/// A set of kinds, one bit per place in [`Kind::ALL`].
pub(super) type Kinds = u16;

/// Every kind.
pub(super) const EVERY_KIND: Kinds = (1 << Kind::ALL.len()) - 1;

/// The kinds with finitely many values: `None`'s one and `bool`'s two. The two
/// bits are distinct, so their sum is their union.
const FINITE_KINDS: Kinds = bit(Kind::NoneType) + bit(Kind::Bool);

/// The nodes one kind reading may read before it answers conservatively.
///
/// **This bound is cost.** The reading is a walk of a finite term, which ends
/// without it, and a combination named again is read once ([`KindWalk::once`]), so
/// what it caps is the nodes of a wide term, read on a pair the rules declined.
/// The schemas a kind is read off -- a map's key, a JSON universe, a guard --
/// read in a few dozen nodes. A literal spends none: it is a leaf whose kind
/// is one question, so a table of constants is read for the one node its
/// union is, and what the bound caps stays the nodes with members.
pub(super) const KIND_WALK: u32 = 1024;

/// The nodes a reading of one kind's plain values reads before it leaves the meet open.
///
/// **This bound is cost.** The reading keeps the bounds of a member and not of a node, so it
/// reads a node at each naming, once for each scalar kind, and a meet it leaves open is
/// distributed.
pub(super) const PLAIN_WALK: u32 = 64;

/// The kind's own bit.
const fn bit(kind: Kind) -> Kinds {
    1 << kind.position()
}

/// The cells the values of `kind` lie in: its own, and for `int` `bool`'s beside it, every
/// boolean being an integer. The kinds so read part the values of the basic types
/// [FCB08, §4.2], `int`'s cell holding the integers that are no boolean, and `bool` meets
/// `int & ~bool` in none. The two bits are distinct, so their sum is their union.
pub(super) const fn cells(kind: Kind) -> Kinds {
    match kind {
        Kind::Int => bit(Kind::Bool) + bit(Kind::Int),
        other => bit(other),
    }
}

/// These kinds with both cells of `int` where they hold either. What leaves `bool` out of
/// the integers is what says a set holds none, so it is no set of other kinds beside them.
const fn with_every_integer(held: Kinds) -> Kinds {
    if held & cells(Kind::Int) == 0 {
        held
    } else {
        held | cells(Kind::Int)
    }
}

/// The kind a container of anything holds every value of, and no other:
/// `list[Any]`, `tuple[Any, ...]`, `set[Any]`, `frozenset[Any]` or `dict[Any,
/// Any]`. `None` for any other schema.
fn a_container_of_anything(schema: &Schema) -> Option<Kind> {
    let anything = |schema: &Schema| matches!(schema, Schema::Anything(_));
    match schema {
        Schema::Seq { container, shape }
            if shape.prefix.is_empty() && shape.tail.as_deref().is_some_and(anything) =>
        {
            Some(match container {
                SeqKind::List => Kind::List,
                SeqKind::Tuple => Kind::Tuple,
            })
        }
        Schema::Coll { container, element } if anything(element) => Some(match container {
            CollKind::Set => Kind::Set,
            CollKind::FrozenSet => Kind::FrozenSet,
        }),
        Schema::KeyedMap { fields, defaults }
            if fields.is_empty()
                && matches!(&defaults[..], [clause] if anything(&clause.key) && anything(&clause.value)) =>
        {
            Some(Kind::Dict)
        }
        _ => None,
    }
}

/// One kind reading's oracle, definitions, whether it asks the oracle about a
/// class, and the nodes it has left.
pub(super) struct KindWalk<'a> {
    oracle: &'a dyn LeafRelations,
    defs: &'a [Schema],
    classes: bool,
    pub(super) left: u32,
    /// The kinds of each combination read in more than [`READ_AGAIN`] nodes, by where its
    /// members are and by its [`Reading`]: one word where none is, as in most readings.
    pub(super) kept: Option<Box<FxHashMap<usize, Kinds>>>,
}

/// The nodes a combination is read again for rather than kept.
///
/// **This bound is cost.** Keeping the kinds of a union of two ranges costs more than reading
/// it, and a node named again is read once more at the most for each naming, so a term is
/// read in as many nodes as it has, this many times over.
pub(super) const READ_AGAIN: u32 = 8;

/// Which reading of which combination a kept answer is: a union and a meet of the same
/// members may hold them in one allocation, so its address names neither alone. A number
/// below the members' alignment, so the address and it are one key.
#[derive(Clone, Copy)]
enum Reading {
    WholeUnion,
    WholeMeet,
    PossibleUnion,
    PossibleMeet,
}

impl<'a> KindWalk<'a> {
    pub(super) fn new(oracle: &'a dyn LeafRelations, defs: &'a [Schema], classes: bool) -> Self {
        Self {
            oracle,
            defs,
            classes,
            left: KIND_WALK,
            kept: None,
        }
    }

    /// The kinds of the combination of `members`, as `read` finds them, once where the
    /// reading comes back to it: they are the node's own, resting on no hypothesis, so a
    /// node shared is read as one [LN26, §5.1].
    fn once(
        &mut self,
        members: &[Schema],
        reading: Reading,
        read: impl FnOnce(&mut Self) -> Kinds,
    ) -> Kinds {
        let at = members.as_ptr().wrapping_byte_add(reading as usize).addr();
        if let Some(kinds) = self.kept.as_ref().and_then(|kept| kept.get(&at)) {
            return *kinds;
        }
        let before = self.left;
        let kinds = read(self);
        // Nothing comes back to the first node.
        if before - self.left > READ_AGAIN && before < KIND_WALK - 1 {
            self.kept.get_or_insert_default().insert(at, kinds);
        }
        kinds
    }

    /// Read one more node, or `false` where the bound is spent.
    fn read(&mut self) -> bool {
        self.left.checked_sub(1).is_some_and(|left| {
            self.left = left;
            true
        })
    }
}

/// [`Schema::kinds_held_whole`].
fn whole(schema: &Schema, walk: &mut KindWalk<'_>) -> Kinds {
    // A literal holds no kind whole, and is read without a node.
    if matches!(schema, Schema::Literal(_)) || !walk.read() {
        return 0;
    }
    match schema {
        Schema::Anything(_) => EVERY_KIND,
        Schema::NoneType | Schema::Bool | Schema::Float | Schema::Str | Schema::Bytes => {
            schema.type_tag().map_or(0, bit)
        }
        // `bool` subclasses `int`, so every boolean is an integer.
        Schema::Int => cells(Kind::Int),
        Schema::Seq {
            container: SeqKind::Tuple,
            shape,
        } if shape.prefix.is_empty()
            && matches!(shape.tail.as_deref(), Some(Schema::Anything(_))) =>
        {
            bit(Kind::Tuple)
        }
        Schema::Coll {
            container: CollKind::FrozenSet,
            element,
        } if matches!(**element, Schema::Anything(_)) => bit(Kind::FrozenSet),
        Schema::Union(members) => walk.once(members, Reading::WholeUnion, |walk| {
            members
                .iter()
                .fold(0, |held, member| held | whole(member, walk))
        }),
        Schema::Intersection(members) => walk.once(members, Reading::WholeMeet, |walk| {
            members
                .iter()
                .fold(EVERY_KIND, |held, member| held & whole(member, walk))
        }),
        Schema::Complement(inner) => EVERY_KIND & !possibly(inner, walk),
        Schema::Ref(at) => walk.defs.get(at.get()).map_or(0, |body| whole(body, walk)),
        _ => 0,
    }
}

/// The kinds each of `constraints` can be asked of, outside which a refinement holds none.
///
/// A constraint asked of another kind is not well sorted [JV20, Fig. 3.3], and the walk reads
/// the question as a non-match. A pattern is matched by a `str` alone, so by no value of no
/// kind either. `None` and a boolean have no length, and no class derives from their types.
/// Every other kind keeps its bit under a length: a class may derive `int` or `float` and
/// write a `__len__`, and so may one of no kind, for which the containers' bits stand. An
/// order bound and a step are read by the operand, which is the oracle's to name.
pub(super) fn kinds_asked(constraints: &[Constraint]) -> Kinds {
    constraints
        .iter()
        .fold(EVERY_KIND, |kinds, constraint| match constraint {
            Constraint::Regex(_) => kinds & bit(Kind::Str),
            Constraint::MinLen(_) | Constraint::MaxLen(_) => kinds & !FINITE_KINDS,
            _ => kinds,
        })
}

/// [`Schema::kinds_possibly_held`], on the same walk as [`whole`].
pub(super) fn possibly(schema: &Schema, walk: &mut KindWalk<'_>) -> Kinds {
    // A literal may hold its constant's kind, read without a node.
    if let Schema::Literal(constant) = schema {
        return walk
            .oracle
            .literal_kind(*constant)
            .map_or(EVERY_KIND, cells);
    }
    if !walk.read() {
        return EVERY_KIND;
    }
    match schema {
        Schema::Nothing => 0,
        Schema::Union(members) => walk.once(members, Reading::PossibleUnion, |walk| {
            members
                .iter()
                .fold(0, |held, member| held | possibly(member, walk))
        }),
        Schema::Intersection(members) => walk.once(members, Reading::PossibleMeet, |walk| {
            members
                .iter()
                .fold(EVERY_KIND, |held, member| held & possibly(member, walk))
        }),
        Schema::Complement(inner) => EVERY_KIND & !whole(inner, walk),
        // A base of one kind is told where it stands. Constraints that leave that kind out
        // leave the refinement empty, which its own verdict says, and here they leave it an
        // upper bound: read at every pattern, they cost a relation of patterns 0.4%.
        Schema::Refine { base, constraints } => match base.type_tag() {
            Some(kind) if kind != Kind::Int => bit(kind),
            _ => possibly(base, walk) & kinds_asked(constraints),
        },
        Schema::Ref(at) => walk
            .defs
            .get(at.get())
            .map_or(EVERY_KIND, |body| possibly(body, walk)),
        // A class is the one atom the core cannot read at all, and the answer
        // is the bindings' -- `false` for a class laid out as another kind,
        // since a subclass inherits the layout and cannot lay down a second. A
        // class laying down none is declined there rather than read as holding
        // none: a subclass of it may derive from a builtin too, and its
        // instances are then of that kind. Each kind's bit is distinct, so the
        // sum is their union.
        Schema::Instance(class) if walk.classes => Kind::ALL
            .iter()
            .filter(|&&kind| walk.oracle.class_admits_kind(*class, kind) != Some(false))
            .map(|&kind| bit(kind))
            .sum(),
        _ => schema.type_tag_with(walk.oracle).map_or(EVERY_KIND, cells),
    }
}

impl Schema {
    /// `Inhabited` where every member of this meet holds one plain value of one scalar
    /// kind among `kinds`, a value whose type is that builtin itself; `Unknown` otherwise.
    /// A schema that is no meet is its one member.
    ///
    /// A witness has one kind, so a meet is read a group of one kind at a time
    /// [ABC+22, §5.3], each member being what it keeps of the kind's plain values
    /// ([`constraints_on_a_plain_value`]), and the group is the one refinement its bounds
    /// make [JV20, §3.2], [HSHP20, §4.2]. No union is distributed, so the reading costs the
    /// members where the normal form [FCB08, Def. 4.1] costs the product of the unions'
    /// widths. JSON Schema reads a bounded `integer` as `(Annotated[int, Ge(1)] |
    /// Annotated[float, Ge(1)]) & (int | Annotated[float, MultipleOf(1)]) & ~bool`, whose
    /// group of `int` is `Annotated[int, Ge(1)]`.
    ///
    /// The value the rules name for the refinement is a plain one, an `int`, a `float` or a
    /// word of the exact type ([`refinement_verdict`]), so `0` and not `False` for the
    /// integers from 0 to 1, which `~bool` holds. A predicate may tell the two apart and is
    /// in no group.
    ///
    /// Out of line: asked of every meet the readings before it leave open.
    #[inline(never)]
    pub(super) fn a_plain_value_of_one_kind(&self, kinds: Kinds, cx: &mut Cx<'_>) -> Verdict {
        let members = match self {
            Schema::Intersection(members) => members,
            one => core::slice::from_ref(one),
        };
        if members.iter().any(keeps_no_scalar_read) {
            return Verdict::Unknown;
        }
        for (kind, atom) in SCALARS.iter().filter(|(kind, _)| kinds & bit(*kind) != 0) {
            let walk = KindWalk {
                left: PLAIN_WALK,
                ..KindWalk::new(cx.oracle, cx.defs, false)
            };
            let Some(constraints) = constraints_on_a_plain_value(members, *kind, walk) else {
                continue;
            };
            // An atom under no bound holds a value of its kind.
            if constraints.is_empty()
                || refinement_verdict(atom, &constraints, cx) == Verdict::Inhabited
            {
                return Verdict::Inhabited;
            }
        }
        Verdict::Unknown
    }
}

/// What a set keeps of the plain values of one kind, those whose type is the builtin
/// itself.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Kept<'a> {
    /// Every one of them.
    Every,
    /// None of them.
    NoValue,
    /// Those that satisfy these constraints.
    Under(&'a [Constraint]),
    /// A set of them this reading does not name.
    Unread,
}

/// The kinds a refinement bounds by a value or a length, and the two beside them that a
/// scalar atom holds whole, each with its atom.
static SCALARS: [(Kind, Schema); 6] = [
    (Kind::NoneType, Schema::NoneType),
    (Kind::Bool, Schema::Bool),
    (Kind::Int, Schema::Int),
    (Kind::Float, Schema::Float),
    (Kind::Str, Schema::Str),
    (Kind::Bytes, Schema::Bytes),
];

/// What `schema` keeps of the plain values of the scalar `kind`, read off the
/// connectives [FCB08, Def. 4.1] and off the constructors, each holding values of one
/// kind [FCB08, (5)].
///
/// A plain value has one type, so its kinds are a partition where two basic types may
/// share values [FCB08, §4.2]. So `int` holds every plain `bool`, `~bool` every plain
/// `int`, and `bool` none. A refinement of a set holding every plain value keeps those its
/// constraints admit [JV20, §3.2]. A connective whose parts keep two sets under
/// constraints keeps one that is under neither alone, and is unread, as are a predicate,
/// a class, a literal of the kind and an attribute record, which reads what a builtin
/// carries. A reference is its definition, and the walk ends as
/// [`kinds_held_whole`](Schema::kinds_held_whole) says, on [`PLAIN_WALK`] nodes.
fn kept_of<'a>(schema: &'a Schema, kind: Kind, walk: &mut KindWalk<'a>) -> Kept<'a> {
    if !walk.read() {
        return Kept::Unread;
    }
    if let Some(region) = schema.atom_region() {
        return if kind.region().subset_of(region) {
            Kept::Every
        } else {
            Kept::NoValue
        };
    }
    match schema {
        Schema::Anything(_) => Kept::Every,
        // A shape holds containers alone.
        Schema::Nothing | Schema::Seq { .. } | Schema::Coll { .. } | Schema::KeyedMap { .. } => {
            Kept::NoValue
        }
        // A literal pins the exact type of its constant.
        Schema::Literal(constant)
            if walk
                .oracle
                .literal_kind(*constant)
                .is_some_and(|theirs| theirs != kind) =>
        {
            Kept::NoValue
        }
        Schema::Refine { base, constraints } => match kept_of(base, kind, walk) {
            Kept::NoValue => Kept::NoValue,
            Kept::Every
                if !constraints
                    .iter()
                    .any(|constraint| matches!(constraint, Constraint::Predicate(_))) =>
            {
                Kept::Under(constraints)
            }
            _ => Kept::Unread,
        },
        Schema::Complement(inner) => match kept_of(inner, kind, walk) {
            Kept::Every => Kept::NoValue,
            Kept::NoValue => Kept::Every,
            Kept::Under(_) | Kept::Unread => Kept::Unread,
        },
        Schema::Union(members) => kept_between(members, kind, (Kept::NoValue, Kept::Every), walk),
        Schema::Intersection(members) => {
            kept_between(members, kind, (Kept::Every, Kept::NoValue), walk)
        }
        Schema::Ref(at) => walk
            .defs
            .get(at.get())
            .map_or(Kept::Unread, |body| kept_of(body, kind, walk)),
        _ => Kept::Unread,
    }
}

/// What a connective of `members` keeps of the plain values of `kind`: `absorbing` where
/// one member keeps that, and otherwise what the one member keeps that keeps other than
/// `unit`, or `unit` where none does.
fn kept_between<'a>(
    members: &'a [Schema],
    kind: Kind,
    (unit, absorbing): (Kept<'a>, Kept<'a>),
    walk: &mut KindWalk<'a>,
) -> Kept<'a> {
    let mut between = unit;
    for member in members {
        let theirs = kept_of(member, kind, walk);
        if theirs == absorbing {
            return absorbing;
        }
        if theirs != unit {
            between = if between == unit {
                theirs
            } else {
                Kept::Unread
            };
        }
    }
    between
}

/// Whether [`kept_of`] names no plain value of `member` at any scalar kind: a container
/// holds none, and a class, an attribute record and a predicate are unread at every one.
/// Asked of a meet's members once, before a kind is read.
fn keeps_no_scalar_read(member: &Schema) -> bool {
    match member {
        Schema::Seq { .. }
        | Schema::Coll { .. }
        | Schema::KeyedMap { .. }
        | Schema::Instance(_)
        | Schema::AttrRecord { .. } => true,
        Schema::Refine { base, constraints } => {
            constraints
                .iter()
                .any(|constraint| matches!(constraint, Constraint::Predicate(_)))
                || keeps_no_scalar_read(base)
        }
        _ => false,
    }
}

/// The constraints a plain value of the scalar `kind` satisfies exactly where it is a
/// value of every one of `members`, or `None` where a member keeps no such value or is
/// one [`kept_of`] does not read: the group a meet holds of one kind, its conjuncts of
/// other kinds dropped [ABC+22, §5.3], as one conjunction of bounds.
///
/// The members are read from the last: a complement sorts behind the bounds it is met
/// with, and is what most often leaves the kind unread, before a bound is collected.
fn constraints_on_a_plain_value<'a>(
    members: &'a [Schema],
    kind: Kind,
    mut walk: KindWalk<'a>,
) -> Option<Cow<'a, [Constraint]>> {
    let mut constraints = Cow::Borrowed([].as_slice());
    for member in members.iter().rev() {
        match kept_of(member, kind, &mut walk) {
            Kept::Every => {}
            Kept::Under(theirs) => {
                if constraints.is_empty() {
                    constraints = Cow::Borrowed(theirs);
                } else {
                    constraints.to_mut().extend_from_slice(theirs);
                }
            }
            Kept::NoValue | Kept::Unread => return None,
        }
    }
    Some(constraints)
}

/// Whether a direct instance of `class` is outside `other`, whatever its attributes hold.
///
/// The refutation a meet of a class and its attributes gets. The witness is one
/// value -- a direct instance of the class carrying the attributes -- and it is the
/// same value in every branch, so a union is read a branch at a time: a value in no
/// branch is outside the union. A meet leaves out what one of its members does, and a
/// refinement what its base does. So `P` is outside `Q | None`, for `P` and `Q` two
/// dataclasses, where neither derives from the other.
///
/// A class leaves the instance out where the order places `class` outside it, since
/// `type(v) is C` settles `isinstance(v, D)`; a set of one kind where the instance has
/// another. A branch that is neither, a bare record of attributes or a complement, ends
/// the reading, since the witness may be in that branch for all this reads.
///
/// A reference is unfolded once, to the set it names, without which a recursive record
/// reaches this reading as a node carrying no kind at all. Once, and a reference its
/// definition names at the top ends the reading: the walk then descends only the
/// schema's own finite tree and one definition's, so it ends without a trail to keep or
/// a budget to spend.
pub(super) fn outside_every_branch(other: &Schema, class: ClassIx, cx: &Cx<'_>) -> bool {
    a_direct_instance_is_outside(other, class, true, cx)
}

/// [`outside_every_branch`], with whether a reference is still to be unfolded.
fn a_direct_instance_is_outside(
    other: &Schema,
    class: ClassIx,
    unfolds: bool,
    cx: &Cx<'_>,
) -> bool {
    let outside = |part: &Schema| a_direct_instance_is_outside(part, class, unfolds, cx);
    match other {
        Schema::Union(branches) => branches.iter().all(outside),
        Schema::Intersection(members) => members.iter().any(outside),
        Schema::Refine { base, .. } => outside(base),
        Schema::Instance(_) => {
            cx.oracle.leaf_subtype(&Schema::Instance(class), other) == Some(false)
        }
        Schema::Ref(at) => {
            unfolds
                && cx
                    .defs
                    .get(at.get())
                    .is_some_and(|body| a_direct_instance_is_outside(body, class, false, cx))
        }
        _ => match other.type_tag_with(cx.oracle) {
            Some(kind) => cx.oracle.direct_instance_of_kind(class, kind) == Some(false),
            // A constant of no builtin kind, a member of an enumeration: a value of its
            // literal has the constant's exact type, which is not `class` where the
            // constant is no instance of it.
            None => {
                matches!(other, Schema::Literal(_))
                    && cx.oracle.leaf_subtype(other, &Schema::Instance(class)) == Some(false)
            }
        },
    }
}

/// Whether two tables of constants share no value, asked of the oracle for
/// both tables at once: `None` where either side is no table, or the oracle
/// cannot compare them. Its callers test both shapes first, a literal or a
/// union, so a pair that holds no table pays no call.
///
/// Each table is read only where the one before it answered: a tuple of the
/// two builds both, and the second is wasted whenever the first says the pair
/// is not two tables of constants. Building the left one walks the left
/// union's members, which a union of nothing but literals against a node that
/// is not a table would pay to reach a reading the right side was never going
/// to answer.
pub(super) fn tables_disjoint(
    left: &Schema,
    right: &Schema,
    oracle: &dyn LeafRelations,
) -> Option<bool> {
    oracle.literal_sets_disjoint(&literal_constants(left)?, &literal_constants(right)?)
}

/// [`disjoint_with`](Schema::disjoint_with) of two long unions, the constants of both asked
/// of the oracle at once and every other pair of branches read as it is: two unions share
/// no value where no branch of one shares any with a branch of the other. Read a branch at a
/// time, a constant is asked against the whole other list, which is the product of the two
/// lists. `None` where the oracle cannot compare the constants, or either union holds none.
#[inline(never)]
pub(super) fn long_unions_disjoint(
    mine: &[Schema],
    theirs: &[Schema],
    oracle: &dyn LeafRelations,
) -> Option<bool> {
    fn parted(branches: &[Schema]) -> (Vec<ConstIx>, Vec<&Schema>) {
        let mut constants = Vec::with_capacity(branches.len());
        let mut others = Vec::new();
        for branch in branches {
            match branch {
                Schema::Literal(index) => constants.push(*index),
                other => others.push(other),
            }
        }
        (constants, others)
    }
    let (my_constants, my_others) = parted(mine);
    let (their_constants, their_others) = parted(theirs);
    if my_constants.is_empty() || their_constants.is_empty() {
        return None;
    }
    let pairs_apart = || {
        my_others
            .iter()
            .all(|one| theirs.iter().all(|other| one.disjoint_with(other, oracle)))
            && mine.iter().all(|one| {
                their_others
                    .iter()
                    .all(|other| one.disjoint_with(other, oracle))
            })
    };
    Some(oracle.literal_sets_disjoint(&my_constants, &their_constants)? && pairs_apart())
}

/// How many texts of a string subject [`Schema::decided_by_its_texts`] puts to
/// the walk. A pattern holding more is read by a guess at one of its texts.
pub(super) const TEXTS_READ: usize = 64;

impl Schema {
    /// The relation read off the texts of a string subject, each put to the
    /// walk the oracle runs, where every other decider declined.
    ///
    /// A pattern's table can be past the build's limit -- a counted Unicode
    /// class under a repetition, `(?:\w{3,4})+` -- and then no set reading
    /// holds it, though the walk's own matcher answers for one text, as it
    /// answers for a literal's constant. The texts are the words of one of the
    /// subject's patterns whose table builds and holds at most [`TEXTS_READ`]
    /// words, which is every text the subject has; or, past that, a guess at a
    /// text of each pattern ([`RegularSet::a_text_of`]).
    ///
    /// A text the walk admits to the subject and refuses to `other` is a value
    /// outside it, which refutes whatever either side holds. A proof needs
    /// every text, and both sides judging two `str`s of one text alike
    /// ([`reads_the_text_alone`](Self::reads_the_text_alone)): the walk answers
    /// for a `str`, and a subclass of it with the same text is a value of the
    /// subject as well. Against `Nothing` this is the subject's emptiness.
    #[inline(never)]
    pub(super) fn decided_by_its_texts(
        &self,
        other: &Schema,
        oracle: &dyn LeafRelations,
    ) -> Relation {
        let Some((texts, every_text)) = self.texts_to_read() else {
            return Relation::Unknown;
        };
        let texts: Vec<&str> = texts.iter().map(String::as_str).collect();
        let Some(admitted) = oracle.strings_admitted(self, &texts) else {
            return Relation::Unknown;
        };
        let held: Vec<&str> = texts
            .iter()
            .zip(admitted)
            .filter_map(|(text, admitted)| admitted.then_some(*text))
            .collect();
        if held.is_empty() {
            return Relation::proven(every_text && self.reads_the_text_alone());
        }
        match oracle.strings_admitted(other, &held) {
            Some(inside) if inside.contains(&false) => Relation::Fails,
            Some(_) => Relation::proven(
                every_text && self.reads_the_text_alone() && other.reads_the_text_alone(),
            ),
            None => Relation::Unknown,
        }
    }

    /// The texts a string subject is read by, and whether they are every text
    /// it has: the words of the first of its patterns holding at most
    /// [`TEXTS_READ`], or a guess at a text of each. A meet is read by its
    /// members' patterns, since it is below each member. `None` where no
    /// pattern refines a `str` at the top.
    fn texts_to_read(&self) -> Option<(Vec<String>, bool)> {
        let members = match self {
            Schema::Intersection(members) => &members[..],
            schema => core::slice::from_ref(schema),
        };
        let patterns: Vec<&str> = members
            .iter()
            .filter_map(|member| match member {
                Schema::Refine { base, constraints } if matches!(**base, Schema::Str) => {
                    Some(constraints)
                }
                _ => None,
            })
            .flat_map(|constraints| constraints.iter())
            .filter_map(|constraint| match constraint {
                Constraint::Regex(pattern) => Some(&**pattern),
                _ => None,
            })
            .collect();
        if patterns.is_empty() {
            return None;
        }
        let every_text = patterns
            .iter()
            .find_map(|pattern| RegularSet::pattern(pattern, Alphabet::Text)?.words(TEXTS_READ));
        if let Some(words) = every_text {
            let texts = words
                .into_iter()
                .map(|word| String::from_utf8(word).ok())
                .collect::<Option<Vec<_>>>()?;
            return Some((texts, true));
        }
        let guesses: Vec<String> = patterns
            .iter()
            .filter_map(|pattern| RegularSet::a_text_of(pattern))
            .collect();
        (!guesses.is_empty()).then_some((guesses, false))
    }

    /// Whether two `str`s of one text are both values of this schema or
    /// neither: a pattern and a length read the text, and a kind no `str` is
    /// holds neither. A literal pins the exact type, a class and a predicate
    /// read the value, and each of those declines.
    fn reads_the_text_alone(&self) -> bool {
        match self {
            Schema::Anything(_)
            | Schema::Nothing
            | Schema::Str
            | Schema::NoneType
            | Schema::Bool
            | Schema::Int
            | Schema::Float
            | Schema::Bytes => true,
            Schema::Refine { base, constraints } => {
                matches!(**base, Schema::Str)
                    && constraints.iter().all(|constraint| {
                        matches!(
                            constraint,
                            Constraint::Regex(_) | Constraint::MinLen(_) | Constraint::MaxLen(_)
                        )
                    })
            }
            Schema::Complement(inner) => inner.reads_the_text_alone(),
            Schema::Union(members) | Schema::Intersection(members) => {
                members.iter().all(Schema::reads_the_text_alone)
            }
            _ => false,
        }
    }
}

/// Whether two unions of records each pinning one required key to a constant
/// share no value, read at that key; `None` where they are not two such
/// unions or the oracle declines to pair their constants ([`tag_pairs`]).
///
/// Two records requiring one key share no value where its two schemas share
/// none [Cas23, (11)], the record pair arm of [`Schema::disjoint_with`], and
/// two constants apart are two such schemas, so a pair of records pinned to
/// constants apart is disjoint by its tag. The pairs the oracle names are read
/// whole, and every other pair is answered by the tags: the answer the pairwise
/// arms give, for one pass over the tags in place of a question a pair.
///
/// Out of line, asked where the first member is a record.
#[inline(never)]
fn tagged_unions_disjoint(
    mine: &[Schema],
    theirs: &[Schema],
    oracle: &dyn LeafRelations,
) -> Option<bool> {
    let pairs = tag_pairs(mine, theirs, oracle)?;
    Some(pairs.into_iter().all(|(at, other)| {
        mine.get(at)
            .zip(theirs.get(other))
            .is_some_and(|(left, right)| left.disjoint_with(right, oracle))
    }))
}

/// The pairs of positions, one in `mine` and one in `theirs`, whose records
/// pin a shared required key to constants sharing a value
/// ([`LeafRelations::literals_paired`]); every pair not named is two records
/// disjoint by that key. `None` where some member of either is no record
/// pinning the key, or the oracle declines.
///
/// The key is one the first member requires, pinned in every member of both
/// unions; a constant is written as a literal or as the union of one the
/// frontend builds for `Literal[c]`. The pairs come ordered by their position
/// in `mine`.
///
/// Out of line, and asked only where the first member is a record, a
/// discriminant test its callers make: the union arms it sits beside are on
/// every relation's path, and a pair of unions of anything else pays that
/// test alone.
#[inline(never)]
pub(super) fn tag_pairs(
    mine: &[Schema],
    theirs: &[Schema],
    oracle: &dyn LeafRelations,
) -> Option<Vec<(usize, usize)>> {
    let Some(Schema::KeyedMap { fields, .. }) = mine.first() else {
        return None;
    };
    fields
        .iter()
        .filter(|field| field.required)
        .find_map(|field| {
            let tags = |members: &[Schema]| {
                members
                    .iter()
                    .map(|member| pinned(member, &field.name))
                    .collect::<Option<Vec<ConstIx>>>()
            };
            let mut pairs = oracle.literals_paired(&tags(mine)?, &tags(theirs)?)?;
            pairs.sort_unstable();
            Some(pairs)
        })
}

/// The constant `member`, a record, pins its required key `name` to.
fn pinned(member: &Schema, name: &str) -> Option<ConstIx> {
    let Schema::KeyedMap { fields, .. } = member else {
        return None;
    };
    let field = fields
        .iter()
        .find(|field| field.required && *field.name == *name)?;
    match &field.schema {
        Schema::Literal(constant) => Some(*constant),
        Schema::Union(members) => match &members[..] {
            [Schema::Literal(constant)] => Some(*constant),
            _ => None,
        },
        _ => None,
    }
}

/// Whether a sequence, a set or a mapping outside `other` is outside it under
/// `constraints` too, where each of them is a length: a container of an admitted length
/// escapes as one of any length does. `base` is outside `other`, and the refinement holds a value, which
/// the witness guard reads of every refutation.
///
/// A set is inside a set type where each member is inside its element [FCB08, Lem. 6.30],
/// so a set outside one holds a member outside it, and that member refutes in any set
/// holding it. A dict is inside a map type where it holds every key the type requires and
/// each of its entries is the type's [Cas23, (21)], so a dict outside one holds an entry
/// that refutes in any dict holding it, or lacks a key the type requires and refutes with
/// any entries under others.
///
/// What stands beside the member is counted up to `==`, as a set and a dict keep their
/// members apart. Of `least` values apart the one that escapes equals one at most, which
/// leaves the rest of the length beside it. A dict stands the same over the keys `base`
/// requires: of as many others as the length asks for past those ([`keys_beside`])
/// the escaping entry's key is one at most, and of one more, so is a key lacked. One
/// other is the escaping entry itself, or one the refinement's own value holds, and is
/// not counted.
///
/// A sequence holds one value as often as its length asks. `list[S]` is the words `S*`
/// [HVP05, §2.1], outside `list[T]` where an `S` is outside `T`, and that item repeated is
/// a word of every length, outside `list[T]` at each but none.
pub(super) fn an_escape_fits_the_lengths(
    base: &Schema,
    constraints: &[Constraint],
    other: &Schema,
    cx: &mut Cx<'_>,
) -> bool {
    if !constraints.iter().all(a_length) {
        return false;
    }
    let least = shortest(constraints.iter());
    let room_past = |held: usize| longest(constraints.iter()).is_none_or(|most| most > held);
    match (base, other) {
        (
            Schema::Coll { container, element },
            Schema::Coll {
                container: theirs, ..
            },
        ) => container == theirs && room_past(0) && (least <= 1 || holds_apart(element, least, cx)),
        (
            Schema::KeyedMap { fields, defaults },
            Schema::KeyedMap {
                fields: their_fields,
                ..
            },
        ) => {
            let required = || fields.iter().filter(|field| field.required);
            let held = required().count();
            let lacks = their_fields
                .iter()
                .filter(|theirs| theirs.required)
                .any(|theirs| !required().any(|field| field.name == theirs.name));
            let beside = least
                .saturating_sub(held)
                .saturating_add(usize::from(lacks));
            room_past(held)
                && (beside <= 1 || keys_beside(fields, defaults, beside, cx) == Verdict::Inhabited)
        }
        (
            Schema::Seq { container, shape },
            Schema::Seq {
                container: theirs,
                shape: their_shape,
            },
        ) => {
            container == theirs
                && shape.prefix.is_empty()
                && their_shape.prefix.is_empty()
                && room_past(0)
        }
        _ => false,
    }
}
