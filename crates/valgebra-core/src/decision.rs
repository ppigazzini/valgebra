//! The structural rules: subtyping, equivalence and disjointness, decided by
//! matching constructors against each other.
//!
//! One module per surface beside this one: the emptiness every relation
//! reduces to, the readings a pair no rule decides is given, and four
//! constructor surfaces -- a refinement's bounds, sequences split across a
//! union, keyed maps and attribute records, and tables of constants. What only
//! a binding can answer is asked of the oracle at the crate root. What stays
//! here is the coinductive procedure that ties them together: the trail,
//! the hypothesis a recursive pair is proved under, the shape match, and the
//! hand-off to the set representation where the rules decline.

mod constraints;
mod copies;
mod counted;
mod emptiness;
mod held;
mod lengths;
mod literals;
mod products;
mod readings;
#[cfg(test)]
pub(crate) use readings::a_meet_of_sequences_as_one;
mod records;

use std::cell::{Cell, OnceCell, RefCell};
use std::collections::hash_map::Entry;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use rustc_hash::{FxHashMap, FxHasher};

use crate::descr::lower::{
    BUDGET, Constants, UNFOLDS, WORK, an_empty_reading_stands, lower, lower_unfolded,
    lower_unfolded_times, nodes_for_complements, parts_a_cut_reaches, read_widened,
};
use crate::descr::{Descr, budget};
use crate::ir::{Atom, ClassIx, Constraint, DefIx, Members, Polarity, Schema, SeqShape};
use crate::kind::{Region, Regions};
use crate::verdict::{Relation, Verdict};

use crate::oracle::{
    SCANNED, denotes_a_set_beside, denotes_a_set_within, every_definition_denotes_a_set,
    has_complementary_pair,
};
use constraints::{
    a_pattern_holds_a_word, constraint_entailed, is_a_step, numbers_keep_to, words_keep_to,
};
use emptiness::{ReadBack, class_with_attributes, narrowed_below, the_rules_find_a_value};
use held::{Hypotheses, Keyed};
use literals::{
    a_union_spilled_past_as_a_table, finite_meet_below, finite_set, finite_set_below,
    spilled_past_a_table, spills_past_a_table, the_constant_speaks_for_the_literal,
};
use products::{linear_subtype, seq_splits_across_union};
use readings::{outside_every_branch, tables_disjoint, tag_pairs};
use records::{
    a_map_below_its_clauses_the_subject_spells, a_shared_field_refuted_by_the_sets,
    attr_record_subtype, keyed_map_splits_across_union, keyed_map_subtype, keyed_meet_below,
};

pub use crate::oracle::{LeafRelations, NoLeafRelations};

/// The most decision steps one top-level query may take before it stops and
/// returns the conservative answer. Subtyping distributes over unions and
/// intersections and emptiness recurses the structural fragment, so a deeply
/// nested Boolean combination can demand work exponential in its depth.
///
/// **The bound is on cost; termination does not rest on it.** Every goal a
/// query asks is a pair drawn from a finite closure of its subterms -- the
/// subterms, their complements, meets of those, and unions of some members of
/// a union among them -- because the four rules that build a term build it
/// out of the subterms: [`seq_splits_across_union`] meets a component with the
/// complements of branch components, [`keyed_map_splits_across_union`] a field
/// with the complements of member fields, the union rule narrows a union to
/// the branches the subject can meet, and a meet or a complement folds to a
/// bound.
/// A root pair whose complements cancel is asked as the pair they leave
/// ([`Schema::complements_canceled`]), once and in fewer nodes, and a pair still
/// undecided with its complements pushed to its atoms
/// ([`Schema::complements_pushed_to_atoms`]), once; the closure is of those pairs'
/// subterms.
/// Every other step asks a smaller pair or unfolds a reference onto the trail,
/// where a pair that comes back is answered by hypothesis, so every path is
/// finite. `docs/dev/decision.md` writes the argument out, and
/// `decision::goal_tests` holds its premise. The closure is exponential in the
/// subterms, a meet per subset, so a query that terminates can still outlast
/// any caller, and that is what this ceiling is for.
///
/// One budget is threaded through a whole top-level query — subtyping, the
/// emptiness checks it calls into and the two split rules share it, and the two
/// directions of an equivalence share it — so no rule spends a second one. A
/// lowering is the one cost it does not count: where the rules can neither prove
/// nor refute `A <= ~B`, the `Complement` arm of `subtype_by_shape` asks the
/// set representation whether `B` is empty, and that question is bounded by the
/// lowering's own `Bounds` -- nodes read, nesting descended, multiplying work
/// -- once for each goal that reaches it.
///
/// **A small question repeats no goal, and a large one little else.** Counted by
/// `decision::goal_tests` over the workloads' shapes and over a record of
/// thirty-two fields sharing one inner schema, the goals a query *repeats*
/// number zero: the trail absorbs recursion, and the field and position caches
/// absorb the shape where one goal is asked once per field. A goal a query has answered is
/// held past the steps such questions spend, so one whose levels each reach the next
/// twice costs a few steps a level and not twice the level's ([`held`]).
///
/// The ceiling is for a schema built to blow up the decision -- the
/// distributed tower over itself that `subtyping_terminates_on_a_distributed_tower`
/// drives to it, whose every goal rests on one assumed around it and is held nowhere --
/// and there the query answers undecided, which the conservative
/// contract allows. A relation the rules have no rule for is undecided well
/// below it, and that is the procedure's incompleteness rather than this
/// bound's.
pub(crate) const DECISION_BUDGET: u32 = 1_000_000;

/// The steps one further asking may spend ([`asked_distributed`]).
///
/// **This bound is cost.** A question left open may spend it whole, so it is what a decline
/// costs beside the first asking. [`DECISION_BUDGET`] here is nearly four times as
/// much, for the answers that take more steps than this.
pub(crate) const FURTHER_ASKING: u32 = 1 << 18;

/// The steps a pair respelled may spend, of what its query has left, in a
/// question's first asking.
///
/// **This bound is cost.** A respelled question declines as dearly as the plain one where it
/// declines too, and drawing on the whole remainder turned a pair that declined in a
/// millisecond into one that declined in fifty.
pub(crate) const RESPELLING: u32 = 4096;

/// The steps a pair respelled may spend in a question's second asking
/// ([`asked_again`]).
///
/// **This bound is cost.** Answers sat a few steps under [`RESPELLING`], so a
/// sound reading added beside the others lost them, and a question that ends
/// undecided at an allowance is asked again under this one. Raising
/// [`RESPELLING`] itself loses answers the first asking gives: a respelling
/// charged to the query spends steps the readings after it decided with, and
/// at four times the figure a mapping met with a complement lost eleven of its
/// refutations. Sixteen times it regains what four does not: two answers a
/// step-free kinds reading moved past four times the figure.
pub(crate) const RESPELLING_AGAIN: u32 = 65_536;

/// The steps a goal read by the sets is charged ([`Schema::decided_by_its_leaves`]).
///
/// **This bound is cost.** No step counts a lowering, so this is what holds how
/// many of them one asking reads: sixty-four under [`RESPELLING`].
const LEAF_READING: u32 = 64;

/// The nodes of a refinement the sets read for a value that one step of the query
/// pays for. A two-node refinement, a bound over a kind, is one step; a wide one is
/// read for what it holds. At [`LEAF_READING`] apiece the asking lost 44 answers in
/// 1,119 gained to its own small refinements, and at this figure 3 in 1,127. A name read
/// through a mapping's key ([`holds_the_name_as_a_word`](records::holds_the_name_as_a_word))
/// is charged by the key's nodes alike.
const NODES_A_STEP: usize = 8;

/// The units the goals holding a reference that one query declines are lowered
/// with between them ([`Schema::a_goal_declined`]): one build's allowance,
/// [`WORK`], for every such goal of the query rather than for each.
///
/// **This bound is cost.** Each goal's lowering arms builds of its own, so
/// without it a query reading many goals spends a build's allowance on each: a
/// meet of two recursive records over the JSON values declines many goals
/// holding the fixpoint, each of which spends its allowance and answers nothing.
/// A goal holding no reference is lowered under its builds' own allowances:
/// drawn from this pool too, such goals lose answers over the record, mapping
/// and `TypedDict` families, the refusal [`budget::under`] records.
///
/// One goal may spend it whole and answer nothing, and every goal after it is then left
/// unread. So a question's second asking ([`asked_again`]) lets a goal draw half of what is
/// left ([`a_goal_s_share`]).
const GOALS_WORK: u64 = crate::descr::lower::WORK;

/// The units of the `left` in a query's pool that one goal may draw: all of them in a
/// question's first asking, and half in its second, rounded up.
///
/// What a goal costs is not known before it is read. The first asking serves the goal that
/// needs over half the pool, and the second the goals behind it: past `k` goals that spend
/// their share, `1/2^k` of the pool is left, and the asking draws one pool as before. Halved in
/// the first asking too, the goals over half the pool are served by neither.
fn a_goal_s_share(left: u64) -> u64 {
    if respelling() == RESPELLING {
        left
    } else {
        left.div_ceil(2)
    }
}

thread_local! {
    /// Whether a split of a pair on a set is under way on this thread
    /// ([`Schema::split_on_a_set_it_negates`]): a half is not split again, so a
    /// query splits once, and a supertype negating many sets costs `SPLITS`
    /// pairs of halves rather than a tree of them.
    static SPLITTING: Cell<bool> = const { Cell::new(false) };
    /// The respelling allowance of the asking a question on this thread is in:
    /// [`RESPELLING`], or [`RESPELLING_AGAIN`] while [`asked_again`] asks a
    /// second time.
    static RESPELLING_NOW: Cell<u32> = const { Cell::new(RESPELLING) };
}

/// The sets a pair is split on, at most, where every decider declined it
/// ([`Schema::split_on_a_set_it_negates`]).
///
/// **This bound is cost.** Each split asks two halves under the respelling's allowance; a
/// supertype holding one complement negates one set, and one a second is nested in negates two.
const SPLITS: usize = 4;

/// The steps a pair respelled may spend in the asking under way.
pub(super) fn respelling() -> u32 {
    RESPELLING_NOW.with(Cell::get)
}

/// Whether a root question's first asking, undecided under `budget` with
/// `met` bounds met before it began, is asked again ([`asked_again`]): a bound
/// was met since, the question has steps of its own left, and it is no second
/// asking already. Read at the root entries after the first asking, so a
/// question that decides pays one read of the bounds met and one test.
#[inline]
fn asks_again(met: u64, budget: &Budget) -> bool {
    bounds_met() != met && budget.left() > 0 && respelling() == RESPELLING
}

/// A root question asked once more, under [`RESPELLING_AGAIN`] and a budget of
/// its own, where its first asking under [`RESPELLING`] ended undecided at a
/// bound with steps of its own left ([`asks_again`]).
///
/// The pattern of [BBC+26, §6]'s fast-fail strategy: the cheap check first,
/// and the dearer one only "when the incomplete (anyOf-r) strategy is not
/// sufficient". Here the second is the same procedure with a larger
/// allowance, not a complete one. The first asking is the whole answer
/// wherever it decides, so the second takes no answer away. A question that
/// met no bound declines the same with more steps
/// (`a_query_no_bound_stopped_answers_alike_with_more_steps`), and one that
/// spent all of its own declines at that budget, which a second asking would
/// spend again, so neither is asked twice. A question asked inside a second
/// asking is asked once, under the allowance of the asking it is in.
///
/// Out of line and cold: the root entries ask the first time inline, as they
/// did with one asking, since a closure around the first asking cost the
/// decision workload 6% of its instructions.
#[cold]
#[inline(never)]
fn asked_again<T>(ask: impl FnOnce(&Budget) -> T) -> T {
    let _again = SecondAsking::open();
    ask(&Budget::new(DECISION_BUDGET))
}

/// A question's second asking under way on this thread, closed when dropped,
/// unwinding included.
struct SecondAsking;

impl SecondAsking {
    fn open() -> Self {
        RESPELLING_NOW.with(|now| now.set(RESPELLING_AGAIN));
        Self
    }
}

impl Drop for SecondAsking {
    fn drop(&mut self) {
        RESPELLING_NOW.with(|now| now.set(RESPELLING));
    }
}

thread_local! {
    /// Whether a root question's further asking, the one that distributes a meet
    /// subject's unions ([`asked_distributed`]), is under way on this thread.
    static DISTRIBUTING: Cell<bool> = const { Cell::new(false) };
}

/// A root question asked a further time with its meets brought to almost-DNF
/// ([`a_meet_distributed_below`]), under a budget of its own, where every asking
/// before it ended undecided and its subject is a meet holding a union
/// ([`a_meet_holding_a_union`]), or its supertype the complement of one, or the
/// set `is_empty` asks of is one, a pair's difference among them
/// ([`Schema::below_by_its_difference`]). The emptiness chain reads a meet in it by its
/// clauses past [`MAX_DISTRIBUTED_TERMS`](emptiness::MAX_DISTRIBUTED_TERMS), a
/// union's branch that is a meet holding a union among them, lazily, a clause's
/// unions in its own turn [BBC+26, §6], as the relation reads a meet subject, so
/// below `nothing`, below the complement of the set and in `is_empty` the three
/// ask the set's clauses alike.
///
/// A distribution spends the steps the readings after it would decide with, so
/// asked in the first asking it took answers away: the excluded middle over the
/// JSON values `J` for an object `X`, `J <= X | (~X & J)`, read undecided
/// (`test_a_meet_read_for_its_emptiness_is_narrowed_as_written`). Read as a
/// further asking where the ones before decline, it takes none, the lesson of the
/// nested meet distributed under a narrowed one, and the cost falls on questions
/// already undecided.
#[cold]
#[inline(never)]
fn asked_distributed<T>(ask: impl FnOnce(&Budget) -> T) -> T {
    let _open = Distributing::open();
    ask(&Budget::new(FURTHER_ASKING))
}

/// A root question's further asking under way on this thread, closed when
/// dropped, unwinding included, to what was under way before it: an emptiness
/// asked inside one asks a further asking of its own, and closing it must leave
/// the one around it open.
struct Distributing(bool);

impl Distributing {
    fn open() -> Self {
        Self(DISTRIBUTING.with(|on| on.replace(true)))
    }
}

impl Drop for Distributing {
    fn drop(&mut self) {
        DISTRIBUTING.with(|on| on.set(self.0));
    }
}

/// Whether `schema` may hold an object of none of the eleven kinds, one no schema
/// names, as a fresh `object()` is: the universe holds every such object, so a set
/// that holds none is not the universe. Only a set written to reach past the
/// kinds holds one -- the top, a complement, a class, an attribute record, or a
/// definition, read as able to -- while a constant names its one value and every
/// other atom and constructor keeps to its kind. A union holds one where a member
/// does, and a meet or a refinement only where each part does.
fn may_hold_an_object_of_no_kind(schema: &Schema) -> bool {
    match schema {
        Schema::Anything(_)
        | Schema::Complement(_)
        | Schema::Instance(_)
        | Schema::AttrRecord { .. }
        | Schema::Ref(_)
        | Schema::SelfRef(_) => true,
        Schema::Union(members) => members.iter().any(may_hold_an_object_of_no_kind),
        Schema::Intersection(members) => members.iter().all(may_hold_an_object_of_no_kind),
        Schema::Refine { base, .. } => may_hold_an_object_of_no_kind(base),
        Schema::Nothing
        | Schema::NoneType
        | Schema::Bool
        | Schema::Int
        | Schema::Float
        | Schema::Str
        | Schema::Bytes
        | Schema::Literal(_)
        | Schema::Seq { .. }
        | Schema::Coll { .. }
        | Schema::KeyedMap { .. } => false,
    }
}

/// Whether a branch or more of a subject's is below `other` by a reading the rules ask of no
/// branch, and every other by the rules: a union is below a set where each branch is [BBC+26, (anyOf-l)]. The two readings are that a part each value of the
/// branch holds is empty ([`Schema::a_part_is_empty_alone`]), an empty set being below every
/// set [BBC+26, (uninhabited)], and that the pair of the branch holds `at_its_bounds`
/// ([`Schema::is_below_at_the_most`]). So a list of at least one item no value fills is below
/// `str`, as `is_empty` reads it below `nothing`.
///
/// Asked of a pair whose difference is not, a clause of the difference being read so as any
/// meet is, and under the steps of one further asking.
fn below_by_its_branches(
    branches: &[Schema],
    other: &Schema,
    at_its_bounds: &dyn Fn(&Schema, &Budget) -> bool,
    oracle: &dyn LeafRelations,
    defs: &[Schema],
) -> bool {
    asked_distributed(|budget| {
        let (placed, held): (Vec<&Schema>, Vec<&Schema>) = branches.iter().partition(|branch| {
            branch.a_part_is_empty_alone(oracle, defs, budget) || at_its_bounds(branch, budget)
        });
        !placed.is_empty()
            && held.iter().all(|branch| {
                let cx = &mut Cx::asked_further(oracle, defs, budget);
                branch.is_subtype_rec(other, cx).holds()
            })
    })
}

/// Whether `schema` is a meet, or a union with one among its members. A union of atoms is
/// its own normal form [FCB08, Lem. 6.2], so the difference of two sets holding no meet is
/// a clause for each member of the subject, of it and the complements of the supertype's
/// members, which the rules read as the pair. A meet in either is distributed.
fn holds_a_meet(schema: &Schema) -> bool {
    match schema {
        Schema::Intersection(_) => true,
        Schema::Union(members) => members.iter().any(holds_a_meet),
        _ => false,
    }
}

/// Whether `subject` is a meet one of whose members is a union, the shape a
/// further asking distributes.
fn a_meet_holding_a_union(subject: &Schema) -> bool {
    matches!(subject, Schema::Intersection(members)
        if members.iter().any(|member| matches!(member, Schema::Union(_))))
}

/// The most levels of its own recursion one decision query holds open.
///
/// The step budget bounds what a query costs and never how deep it goes: two
/// recursive schemas whose bodies nest 100 and 99 lists around the back edge
/// meet the coinductive hypothesis only after `lcm(100, 99)` levels of goals,
/// each a chain of native frames, a few steps apiece. A goal level costs about
/// 1 KiB of native stack on the profiled wheel and an emptiness level less,
/// measured, so 512 of them fit in half of the 1 MiB that is the least stack
/// any thread `CPython` creates has. Past the bound the query answers undecided,
/// which the conservative contract always allows: a schema a caller writes
/// unfolds a handful of levels, and only one built to nest coprime cycles or a
/// long chain of definitions reaches it.
pub(crate) const MAX_DECISION_DEPTH: u32 = 512;

/// What one top-level query may spend: steps of work, and levels of its own
/// recursion held open on the stack.
///
/// One value for the two because every recursive call is handed the budget
/// already, so the depth travels with it. Counting a level on every goal that
/// reaches the rules and on every emptiness question costs the decision
/// workloads 2.5% to 3.1%; a count kept per thread read 6% to 11%, a
/// thread-local in a shared library being a call to find on every level, and
/// one taken only through `verdict_rec` read less and left a union's members
/// uncounted.
///
/// The steps are fuel [JV20, §10.5], a bound no theorem derives, so which
/// pairs a query decides turns on the path it takes: a query no bound stopped
/// answers alike with more steps, and one a bound stopped may not
/// (`docs/dev/theory.md`, "The decision is fuel").
pub(crate) struct Budget {
    steps: Cell<u32>,
    depth: Cell<u32>,
}

impl Budget {
    /// A query's budget of `steps`, with no level open.
    pub(crate) const fn new(steps: u32) -> Self {
        Self {
            steps: Cell::new(steps),
            depth: Cell::new(0),
        }
    }

    /// The steps not yet spent: what a pair respelled may draw on, and what the
    /// tests that pin a cost read.
    pub(crate) fn left(&self) -> u32 {
        self.steps.get()
    }

    /// `reading` run on at most `cap` of the steps left, and what it spent
    /// charged to the query: an allowance the query's total still bounds, on
    /// this budget, so the meets the query holds open stay open inside it
    /// (`OpenMeet`, in [`emptiness`], keys them by the budget).
    pub(super) fn within<T>(&self, cap: u32, reading: impl FnOnce() -> T) -> T {
        let left = self.steps.get();
        let allowance = left.min(cap);
        self.steps.set(allowance);
        let answer = reading();
        let spent = allowance.saturating_sub(self.steps.get());
        self.steps.set(left - spent);
        answer
    }
}

/// Run `descent` one level below the budget's current depth, or answer
/// `refused` where the level would pass [`MAX_DECISION_DEPTH`].
///
/// The goal recursion and the emptiness recursion each descend through this
/// once a level, and the product and record rules once for each branch they
/// narrow by; all of them share the count, since an emptiness question asked
/// deep inside a goal, and a goal asked at the bottom of a split, run on the
/// same stack. No guard closes the level:
/// a query that unwinds drops its budget with it, so the count is restored on
/// the return alone -- a guard's drop put an unwinding path on every goal and
/// read dearer than the count itself.
pub(super) fn descending<T>(budget: &Budget, refused: T, descent: impl FnOnce() -> T) -> T {
    let depth = budget.depth.get();
    if depth >= MAX_DECISION_DEPTH {
        a_bound_is_met();
        return refused;
    }
    budget.depth.set(depth + 1);
    let answer = descent();
    budget.depth.set(depth);
    answer
}

/// The member of a meet below all the others, which is the meet: `A ∩ B` is `A`
/// where `A ⊆ B`.
///
/// A table of constants is asked in every asking: `str` met with a table of strings is that
/// table, whose own relation is a comparison where the meet's is a product of their words'
/// automata. Any other member is asked where a pair everything else declined reads its leaves
/// ([`Schema::decided_by_its_leaves`]), since each is a goal per other member, and asked of every
/// meet they starved the readings after them of steps: an enumeration met with a union holding it
/// is the enumeration, which reads its members.
///
/// A proof under a hypothesis is no fact to refute from: a goal on the trail is
/// assumed to hold, and a reading of the meet as `A` stands on `A ⊆ B` when it names
/// a value of `A`. So none is read with a hypothesis open, as a verdict is held
/// only where it rests on nothing.
#[inline(never)]
fn the_member_that_is_the_meet<'m>(members: &'m [Schema], cx: &mut Cx<'_>) -> Option<&'m Schema> {
    if !cx.rests_on_no_hypothesis() {
        return None;
    }
    let is_a_table = |member: &Schema| match member {
        Schema::Literal(_) => true,
        Schema::Union(inner) => inner.iter().all(|m| matches!(m, Schema::Literal(_))),
        _ => false,
    };
    members.iter().find(|&candidate| {
        (cx.reads_leaves() || is_a_table(candidate))
            && members.iter().all(|member| {
                core::ptr::eq(member, candidate) || candidate.is_subtype_rec(member, cx).holds()
            })
    })
}

/// The meet of `members` less each member another of them is below, the same set:
/// `A ∩ B` is `A` where `A ⊆ B` [FCB08, Def. 4.1], and where `A` is itself a meet that
/// no one member is. Two records met with the JSON values are the two records, which
/// are read as one ([`readings::a_meet_as_one_container`]) where the three are not.
/// `None` where no member is dropped.
///
/// Read for a meet's emptiness and not for the meet's own question, where its goals
/// spend the steps other answers are given with.
///
/// Read in a question's asking by leaves alone ([`Cx::is_asked_by_leaves`]), since it is a
/// goal per pair of members, and with no hypothesis open, for the reason
/// [`the_member_that_is_the_meet`] gives. Of two members that are one set the later
/// stands, the earlier being dropped before the later is read.
#[inline(never)]
fn a_meet_without_what_a_member_implies(members: &[Schema], cx: &mut Cx<'_>) -> Option<Schema> {
    if !cx.is_asked_by_leaves() || !cx.rests_on_no_hypothesis() {
        return None;
    }
    let mut kept: Vec<&Schema> = Vec::with_capacity(members.len());
    let mut unread = members.iter();
    while let Some(member) = unread.next() {
        let implied = kept
            .iter()
            .copied()
            .chain(unread.clone())
            .any(|other| other.is_subtype_rec(member, cx).holds());
        if !implied {
            kept.push(member);
        }
    }
    (kept.len() < members.len()).then(|| Schema::meet(kept.into_iter().cloned()))
}

/// Whether `sub ⊆ sup` holds by membership alone: the subject is a branch of a
/// union supertype [BBC+26, (anyOf-r)], or the supertype is a member of a meet
/// subject.
///
/// Each is set containment read off the terms -- `X ⊆ X ∪ Y` and `X ∩ Y ⊆ X`
/// -- and reads nothing below the terms' first level: the reflexive case is the
/// one a rule-based inclusion proves in linear time [BBC+26, §6, p. 8]. So it is
/// never refused for want of a step. The rule for each shape asks it before
/// anything that spends -- a meet before it asks its members, a union
/// supertype before it asks its branches -- and a goal that reaches a spent
/// budget asks it rather than declining, since a placement that waits behind
/// a dear member is a placement the member's work starved.
#[inline]
fn placed_by_membership(sub: &Schema, sup: &Schema) -> bool {
    matches!(sup, Schema::Union(branches) if branches.contains(sub))
        || matches!(sub, Schema::Intersection(members) if members.contains(sup))
}

/// Whether `¬inner ⊆ sup` holds as the complements pushed one level in: the
/// complement of a union is the meet of the complements, and the complement of
/// a meet the union of them [FCB08, Lem. 6.2], and the pushed term is `sup`
/// itself or placed in it by membership.
///
/// One level, as a rule-based procedure pushes a negation lazily, no further
/// than the question in hand needs [BBC+26, §6.2, p. 9]. So `¬(X ∪ ¬Y)` is
/// `¬X ∩ Y`, which is below `Y` by membership, and `¬(X ∪ Y)` below `¬X ∩ ¬Y`
/// is the one term spelled twice. The two terms denote one set, so a placement
/// of the pushed one is a proof about the complement as written.
///
/// Only the placements, not the rules below them. Asked of every rule, the
/// pushed term is a new subject each arm reads again, and where the pair
/// declines it reads it for nothing -- a complement of a union holding a
/// recursive universe, asked below `str`, takes ten times as long to decline
/// -- for a few answers in ten thousand. Out of line, behind the caller's test
/// of the complement's shape, since it builds a term.
///
/// Constants against an atom build no term ([`constants_pushed_in_hold_no_atom`]): a meet
/// asked below each of `n` constants built `n` such meets.
#[inline(never)]
fn pushed_complement_is_placed(inner: &Schema, sup: &Schema, defs: &[Schema]) -> bool {
    if constants_pushed_in_hold_no_atom(inner, sup) {
        return false;
    }
    let pushed = match inner {
        Schema::Union(branches) => {
            Schema::meet_within(branches.iter().map(|b| b.clone().complement()), defs)
        }
        Schema::Intersection(members) => {
            Schema::union_within(members.iter().map(|m| m.clone().complement()), defs)
        }
        _ => return false,
    };
    pushed == *sup || placed_by_membership(&pushed, sup)
}

/// Whether `inner` is a list of constants and `sup` an atom, which the complement of the
/// list pushed one level in neither is nor holds: it is the meet of the constants'
/// complements.
#[inline]
fn constants_pushed_in_hold_no_atom(inner: &Schema, sup: &Schema) -> bool {
    !matches!(
        sup,
        Schema::Union(_) | Schema::Intersection(_) | Schema::Complement(_)
    ) && finite_set(inner).is_some()
}

/// The union `members` denote, with two branches that split one set by another
/// merged into the set they split, or `None` where no two branches do.
///
/// `(R ∩ B) ∪ (R ∩ ¬B)` is `R`: the meet distributes over the join, and the
/// join of `B` and `¬B` is everything where `B` is a set [FCB08, Def. 4.1].
/// `B` is asked whether it is one, as the complement law asks, since a
/// predicate answers its two occurrences apart. Each branch is read as its conjuncts, a nested meet's
/// among them, since a meet is the set of what it holds however it is spelled:
/// the constructor flattens `B` into the branch where `B` is a meet, a rule may
/// not, and either way `Ge(0) ∩ NUMBER` is the conjuncts `Ge(0)`, `int | float`
/// and `¬bool`, which with `Ge(0) ∩ ¬NUMBER` merge into `Ge(0)`.
fn merged_split(members: &[Schema], cx: &Cx<'_>) -> Option<Schema> {
    for (at, holding) in members.iter().enumerate() {
        // The branch holding `¬B` holds a complement, at its top or in a meet
        // nested in it, and no other branch is read as that one.
        let Schema::Intersection(top) = holding else {
            continue;
        };
        if !top
            .iter()
            .any(|member| matches!(member, Schema::Complement(_) | Schema::Intersection(_)))
        {
            continue;
        }
        let holding = conjuncts_of(holding);
        for &complement in &holding {
            let Schema::Complement(split) = complement else {
                continue;
            };
            let parts = conjuncts_of(split);
            let shared: Vec<&Schema> = holding
                .iter()
                .copied()
                .filter(|member| *member != complement)
                .collect();
            let splits = |other: &Schema| {
                if !matches!(other, Schema::Intersection(_)) {
                    return false;
                }
                let other = conjuncts_of(other);
                other
                    .iter()
                    .all(|member| shared.contains(member) || parts.contains(member))
                    && shared.iter().all(|member| other.contains(member))
                    && parts.iter().all(|part| other.contains(part))
            };
            let Some(paired) = members
                .iter()
                .enumerate()
                .position(|(i, other)| i != at && splits(other))
            else {
                continue;
            };
            if !cx.denotes_a_set(split) {
                continue;
            }
            let merged = Schema::meet_within(shared.into_iter().cloned(), cx.defs);
            let rest = members
                .iter()
                .enumerate()
                .filter(|(i, _)| *i != at && *i != paired)
                .map(|(_, member)| member.clone());
            return Some(Schema::union_within(rest.chain([merged]), cx.defs));
        }
    }
    None
}

/// `theirs` without the conjuncts and the predicates `mine` holds as its own: every value
/// of `mine` is in those, so `mine` less the one is `mine` less the other.
fn beside_what_it_holds(mine: &Schema, theirs: &Schema) -> Schema {
    let held = conjuncts_of(mine);
    let asked = |constraint: &Constraint| {
        matches!(constraint, Constraint::Predicate(_))
            && held.iter().any(|conjunct| {
                matches!(conjunct, Schema::Refine { constraints, .. } if constraints.contains(constraint))
            })
    };
    Schema::meet(
        conjuncts_of(theirs)
            .into_iter()
            .filter(|conjunct| !held.contains(conjunct))
            .map(|conjunct| match conjunct {
                Schema::Refine { base, constraints } => Schema::refine(
                    (**base).clone(),
                    constraints.iter().filter(|c| !asked(c)).cloned().collect(),
                ),
                other => other.clone(),
            }),
    )
}

/// The branches of a union with those that agree in every part but one joined at that part,
/// or `None` where no two do.
///
/// Unions of products with a same projection factorize, `(s₁ × t) ∪ (s₂ × t)` being
/// `(s₁ ∪ s₂) × t` [Cas24, §3.1, p. 12], and a meet distributes over a union
/// [FCB08, Def. 4.1], so the joined union is the same set. No complement is read, so a part
/// holding a caller's predicate joins too.
pub(crate) fn joined_at_a_part(members: &[Schema], defs: &[Schema]) -> Option<Vec<Schema>> {
    // No branch is copied before two join: most unions hold none that do.
    let mut joined: Option<Vec<Schema>> = None;
    for _ in 0..ROUNDS_JOINED {
        match joined_once(joined.as_deref().unwrap_or(members), defs) {
            Some(fewer) => joined = Some(fewer),
            None => break,
        }
    }
    joined
}

/// [`joined_at_a_part`] of the products among `members`, records, sequences and attribute
/// records, each other member as it stands, or `None` where no two products join.
///
/// The set of the members, read in their place: a union of products with a same projection is
/// one product [Cas24, §3.1, p. 12], asked once where each of them is asked level by level. A
/// meet or a refinement is left as it is written: joined at a conjunct it holds a union the
/// rules distribute again, and the sets read a scalar's bounds as they stand.
fn products_joined(members: &[Schema], defs: &[Schema]) -> Option<Vec<Schema>> {
    let is_product = |member: &&Schema| {
        matches!(
            member,
            Schema::KeyedMap { .. } | Schema::Seq { .. } | Schema::AttrRecord { .. }
        )
    };
    members.iter().filter(is_product).nth(1)?;
    let (products, others): (Vec<&Schema>, Vec<&Schema>) = members.iter().partition(is_product);
    let products: Vec<Schema> = products.into_iter().cloned().collect();
    let mut joined = joined_at_a_part(&products, defs)?;
    joined.extend(others.into_iter().cloned());
    Some(joined)
}

/// `members` with those written apart from `subject` in the fewest parts first, or `None`
/// where they stand so already.
///
/// `Φ` narrows its record by one branch after another, in any order [Cas23, (19)], and asks
/// the rest once for each label the branch is apart in. A branch apart in one label leaves
/// one narrowed record, so the order is what a split costs: ten records that cover all but
/// one corner of ten fields are asked of each label of each where the farthest is first.
fn nearest_first(subject: &Schema, members: &[Schema]) -> Option<Vec<Schema>> {
    let apart = |member: &Schema| {
        (0..)
            .map_while(|at| part_at(subject, at).zip(part_at(member, at)))
            .filter(|(ours, theirs)| ours != theirs)
            .count()
    };
    if members.is_sorted_by_key(apart) {
        return None;
    }
    let mut nearest = members.to_vec();
    nearest.sort_by_cached_key(apart);
    Some(nearest)
}

/// The branches with each run of them that agree in all but one part joined there, or `None`
/// where no two do. A branch joins at one part in a round, so what a join makes is read in
/// the next.
///
/// Two branches that agree in all but one part are one thing with that part left out of
/// each, so each branch is looked up once a part and none is compared with every other:
/// the reading grows with the width of the union and not with its square.
fn joined_once(branches: &[Schema], defs: &[Schema]) -> Option<Vec<Schema>> {
    let mut seen: FxHashMap<AllBut<'_>, usize> = FxHashMap::default();
    let mut places: Vec<Joined> = branches.iter().map(|_| Joined::Alone).collect();
    let mut any = false;
    for (at, branch) in branches.iter().enumerate() {
        for rest in AllBut::one_a_part(branch) {
            let there = rest.part;
            let entry = match seen.entry(rest) {
                Entry::Vacant(free) => {
                    free.insert(at);
                    continue;
                }
                Entry::Occupied(held) => held,
            };
            let part = entry.key().part;
            let Some((first, held)) = places.get_mut(*entry.get()).zip(part_at(branch, there))
            else {
                continue;
            };
            match first {
                Joined::Alone => *first = Joined::Holding(part, vec![held.clone()]),
                Joined::Holding(at_part, others) if *at_part == part => others.push(held.clone()),
                Joined::Holding(..) | Joined::Away => continue,
            }
            if let Some(place) = places.get_mut(at) {
                *place = Joined::Away;
            }
            any = true;
            break;
        }
    }
    any.then(|| {
        branches
            .iter()
            .zip(places)
            .filter_map(|(branch, place)| match place {
                Joined::Alone => Some(branch.clone()),
                Joined::Holding(part, others) => holding_there(branch, part, others, defs),
                Joined::Away => None,
            })
            .collect()
    })
}

/// Where one round leaves a branch: as it stands, holding at a part what others hold there,
/// or joined to the branch that holds it.
enum Joined {
    Alone,
    Holding(usize, Vec<Schema>),
    Away,
}

/// A branch with the part at `part` left out: equal to another where the two are apart in
/// that part alone ([`the_part_apart`]), and hashed by the rest.
struct AllBut<'s> {
    branch: &'s Schema,
    part: usize,
    rest: u64,
}

impl<'s> AllBut<'s> {
    /// The branch without each of its parts in turn; none for one that holds none.
    fn one_a_part(branch: &'s Schema) -> impl Iterator<Item = Self> {
        let parts = || (0..).map_while(|at| Some((at, part_hashed(branch, at)?)));
        let whole = parts().fold(frame_hashed(branch), |whole, (_, part)| {
            whole.wrapping_add(part)
        });
        parts().map(move |(part, hashed)| Self {
            branch,
            part,
            rest: whole.wrapping_sub(hashed),
        })
    }
}

impl Hash for AllBut<'_> {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.rest.hash(state);
    }
}

impl PartialEq for AllBut<'_> {
    fn eq(&self, other: &Self) -> bool {
        the_part_apart(self.branch, other.branch) == Some(self.part)
            && the_part_apart(other.branch, self.branch) == Some(other.part)
    }
}

impl Eq for AllBut<'_> {}

/// What `branch` holds at the part numbered `at`, of the kinds [`the_part_apart`] reads.
fn part_at(branch: &Schema, at: usize) -> Option<&Schema> {
    match branch {
        Schema::KeyedMap { fields, .. } => fields.get(at).map(|field| &field.schema),
        Schema::Seq { shape, .. } => shape.prefix.get(at),
        Schema::AttrRecord { fields } => fields.get(at).map(|field| &field.schema),
        Schema::Refine { base, .. } => (at == 0).then_some(&**base),
        Schema::Intersection(members) => members.get(at),
        _ => None,
    }
}

/// The part of `branch` at `at` hashed with its place, which a member of a meet has none of.
fn part_hashed(branch: &Schema, at: usize) -> Option<u64> {
    let place = if matches!(branch, Schema::Intersection(_)) {
        0
    } else {
        at
    };
    let mut state = FxHasher::default();
    place.hash(&mut state);
    held::hash_by_the_head(part_at(branch, at)?, &mut state);
    Some(state.finish())
}

/// What `branch` is beside its parts, hashed: the names of its fields and what its other
/// keys hold, its container and tail, or its constraints.
fn frame_hashed(branch: &Schema) -> u64 {
    let mut state = FxHasher::default();
    match branch {
        Schema::KeyedMap { fields, defaults } => {
            for field in fields.iter() {
                field.name.hash(&mut state);
            }
            for clause in defaults.iter() {
                held::hash_by_the_head(&clause.value, &mut state);
            }
        }
        Schema::Seq { container, shape } => {
            container.hash(&mut state);
            if let Some(items) = shape.tail.as_deref() {
                held::hash_by_the_head(items, &mut state);
            }
        }
        Schema::AttrRecord { fields } => {
            for field in fields.iter() {
                field.name.hash(&mut state);
            }
        }
        Schema::Refine { constraints, .. } => constraints.hash(&mut state),
        _ => {}
    }
    state.finish()
}

/// `branch` holding at `part` the union of what it holds there and of `others`.
fn holding_there(
    branch: &Schema,
    part: usize,
    others: Vec<Schema>,
    defs: &[Schema],
) -> Option<Schema> {
    let mut held = others;
    held.push(part_at(branch, part)?.clone());
    let both = Schema::union_within(held, defs);
    Some(match branch {
        Schema::KeyedMap { fields, defaults } => {
            let mut fields = fields.to_vec();
            fields.get_mut(part)?.schema = both;
            Schema::keyed_map(fields, defaults.to_vec())
        }
        Schema::Seq { container, shape } => {
            let mut prefix = shape.prefix.to_vec();
            *prefix.get_mut(part)? = both;
            Schema::Seq {
                container: *container,
                shape: crate::ir::SeqShape {
                    prefix: prefix.into(),
                    tail: shape.tail.clone(),
                },
            }
        }
        Schema::AttrRecord { fields } => {
            let mut fields = fields.to_vec();
            fields.get_mut(part)?.schema = both;
            Schema::AttrRecord {
                fields: fields.into(),
            }
        }
        Schema::Refine { constraints, .. } => Schema::refine(both, constraints.to_vec()),
        Schema::Intersection(members) => {
            let shared = members.iter().enumerate().filter(|(at, _)| *at != part);
            Schema::meet_within(shared.map(|(_, member)| member.clone()).chain([both]), defs)
        }
        _ => return None,
    })
}

/// The part two branches of a union differ at, where they agree in every other: a record's
/// field, a position, an attribute, a conjunct of a meet, or the base of a refinement under
/// the same constraints. `None` where they are one term, are apart in two parts, or hold
/// parts no union joins at.
///
/// A sequence's items past its prefix, a set's element and a mapping's clause are no such
/// part: `[1, "a"]` is in `list[int | str]` and in neither `list[int]` nor `list[str]`.
fn the_part_apart(one: &Schema, other: &Schema) -> Option<usize> {
    match (one, other) {
        (
            Schema::KeyedMap { fields, defaults },
            Schema::KeyedMap {
                fields: others,
                defaults: beside,
            },
        ) if fields.len() == others.len() => {
            let at = the_one_apart(fields, others)?;
            let (a, b) = (fields.get(at)?, others.get(at)?);
            (a.name == b.name && a.required == b.required && defaults == beside).then_some(at)
        }
        (
            Schema::Seq { container, shape },
            Schema::Seq {
                container: others,
                shape: beside,
            },
        ) if container == others && shape.prefix.len() == beside.prefix.len() => {
            let at = the_one_apart(&shape.prefix, &beside.prefix)?;
            (shape.tail == beside.tail).then_some(at)
        }
        (Schema::AttrRecord { fields }, Schema::AttrRecord { fields: others })
            if fields.len() == others.len() =>
        {
            let at = the_one_apart(fields, others)?;
            (fields.get(at)?.name == others.get(at)?.name).then_some(at)
        }
        (
            Schema::Refine { base, constraints },
            Schema::Refine {
                base: beside,
                constraints: others,
            },
        ) => (constraints == others && base != beside).then_some(0),
        (Schema::Intersection(members), Schema::Intersection(others)) => {
            let mut apart = members
                .iter()
                .enumerate()
                .filter(|(_, member)| !others.contains(member));
            let (at, _) = apart.next()?;
            let theirs = others.iter().filter(|member| !members.contains(member));
            (apart.next().is_none() && theirs.count() == 1).then_some(at)
        }
        _ => None,
    }
}

/// Whether the rules find a value outside a union some branches of which are complements:
/// `¬C ∪ D` is everything exactly where `C ⊆ D` [FCB08, §4.1], which the rules refute on a
/// key `D` requires, where the set representation builds both.
#[inline(never)]
fn leaves_a_value_out(members: &[Schema], cx: &mut Cx<'_>) -> bool {
    let (mut left_out, mut beside) = (Vec::new(), Vec::new());
    for member in flat_members(members) {
        match member {
            Schema::Complement(set) => left_out.push((**set).clone()),
            member => beside.push(member.clone()),
        }
    }
    !left_out.is_empty()
        && !beside.is_empty()
        && Schema::meet_within(left_out, cx.defs)
            .is_subtype_rec(&Schema::union_within(beside, cx.defs), cx)
            == Relation::Fails
}

/// Whether two of `members` are of the kinds [`the_part_apart`] reads, or name a set that may
/// hold them: asked before either reading, since a union of kinds and constants joins
/// nowhere.
fn two_hold_parts(members: &[Schema]) -> bool {
    let holds_a_part = |member: &&Schema| {
        matches!(
            member,
            Schema::KeyedMap { .. }
                | Schema::Seq { .. }
                | Schema::AttrRecord { .. }
                | Schema::Refine { .. }
                | Schema::Intersection(_)
                | Schema::Ref(_)
        )
    };
    members.iter().filter(holds_a_part).nth(1).is_some()
}

/// Whether two branches of `members` are apart from `subject` in one and the same part, as
/// the branches of a split of it are.
fn splits_at_a_part(subject: &Schema, members: &[Schema]) -> bool {
    let mut found = None;
    members
        .iter()
        .filter_map(|member| the_part_apart(subject, member))
        .any(|at| found.replace(at).is_some_and(|before| before == at))
}

/// The one index at which two slices of one length differ, or `None` where they differ at
/// none or at several.
fn the_one_apart<T: PartialEq>(one: &[T], other: &[T]) -> Option<usize> {
    let mut apart = one
        .iter()
        .zip(other)
        .enumerate()
        .filter(|(_, (a, b))| a != b);
    let (at, _) = apart.next()?;
    apart.next().is_none().then_some(at)
}

/// The conjuncts of `schema`, a nested meet's own in its place: a schema that
/// is no meet is its own one conjunct.
fn conjuncts_of(schema: &Schema) -> Vec<&Schema> {
    let mut held = Vec::new();
    conjuncts(std::slice::from_ref(schema), &mut held);
    held
}

/// Push the conjuncts of `members` onto `into`, a nested meet's own in its
/// place.
fn conjuncts<'s>(members: &'s [Schema], into: &mut Vec<&'s Schema>) {
    for member in members {
        match member {
            Schema::Intersection(inner) => conjuncts(inner, into),
            other => into.push(other),
        }
    }
}

/// Whether `schema` holds every value of `kind` (`wholly`) or none of them, as
/// the kind readings answer it with no oracle: the laws hold the two readings
/// to membership.
#[cfg(test)]
pub(crate) fn kind_reading(
    schema: &Schema,
    kind: crate::Kind,
    defs: &[Schema],
    wholly: bool,
) -> bool {
    let cells = readings::cells(kind);
    if wholly {
        schema.kinds_held_whole(&NoLeafRelations, defs) & cells == cells
    } else {
        schema.kinds_possibly_held(&NoLeafRelations, defs) & cells == 0
    }
}

/// The reading of `schema` below the union of `branches` a length at a time, with no
/// definitions and no oracle: the laws hold it to membership.
#[cfg(test)]
pub(crate) fn at_each_length(schema: &Schema, branches: &[Schema]) -> crate::Relation {
    let budget = Budget::new(DECISION_BUDGET);
    schema.below_at_each_length(branches, &mut Cx::new(&NoLeafRelations, &[], &budget))
}

/// The narrowed meet of `members` with no definitions and no oracle, or `None`
/// where nothing narrows: the laws hold it to membership.
#[cfg(test)]
pub(crate) fn narrowed_meet_of(members: &[Schema]) -> Option<Schema> {
    let budget = Budget::new(DECISION_BUDGET);
    emptiness::narrowed_meet(
        members,
        &Cx::new(&NoLeafRelations, &[], &budget),
        emptiness::ReadFor::Relation,
    )
}

/// The record a meet's length bounds leave, with no definitions and no oracle:
/// the laws hold it to membership.
#[cfg(test)]
pub(crate) fn the_record_a_length_leaves_of(members: &[Schema]) -> Option<Schema> {
    let budget = Budget::new(DECISION_BUDGET);
    records::the_record_a_length_leaves(members, &Cx::new(&NoLeafRelations, &[], &budget))
}

/// Spend one unit of `budget`; returns `false` when it is already exhausted, the
/// signal a budgeted decision uses to stop and report the conservative answer.
pub(super) fn spend(budget: &Budget) -> bool {
    if let Some(remaining) = budget.steps.get().checked_sub(1) {
        budget.steps.set(remaining);
        true
    } else {
        a_bound_is_met();
        false
    }
}

/// Spend `steps` units of `budget` at once where that many are left, and none
/// where they are not: what a verdict read back from a memo spends
/// ([`emptiness::ReadBack::AsRead`]). Returns whether they were spent.
pub(super) fn spend_at_once(budget: &Budget, steps: u32) -> bool {
    budget
        .steps
        .get()
        .checked_sub(steps)
        .map(|remaining| budget.steps.set(remaining))
        .is_some()
}

thread_local! {
    /// How many times a reading on this thread has stopped at a step or a
    /// depth bound ([`bounds_met`]): a step refused, a level refused, and a
    /// reading declined for want of a step.
    static BOUNDS_MET: Cell<u64> = const { Cell::new(0) };
}

/// Count a reading stopped at a step or a depth bound: where it answered
/// `Unknown` for want of a step or a level, which more of either might decide.
fn a_bound_is_met() {
    BOUNDS_MET.with(|met| met.set(met.get() + 1));
}

/// How many readings on this thread have stopped at a bound so far.
///
/// Read before and after a reading: where the count moved, its `Unknown` is a
/// function of the steps and the depth it was read with as well as of its
/// terms, and where it did not, a reading of the same terms with as many steps
/// and no deeper declines alike (`held_verdict`, in [`emptiness`]).
pub(super) fn bounds_met() -> u64 {
    BOUNDS_MET.with(Cell::get)
}

impl SeqShape {
    /// Whether every sequence this shape admits is also admitted by `other`.
    ///
    /// The whole rule is [`linear_subtype`]; this is where the elements are
    /// borrowed out of the two shapes. There is no alternation to distribute
    /// over and no shape to first prove linear, because a shape is the linear
    /// form.
    ///
    /// **Two equal shapes never arrive here.** The arm that calls this matches
    /// on the two containers being equal, and the caller above it answers
    /// `Holds` for two equal schemas -- so an equal container and an equal
    /// shape is a pair that returned one frame earlier. A reflexivity check
    /// here would be a second answer to a question already answered, and no
    /// input reaches it.
    fn shape_subtype(&self, other: &SeqShape, cx: &mut Cx<'_>) -> Relation {
        linear_subtype(
            &self.prefix,
            self.tail.as_deref(),
            &other.prefix,
            other.tail.as_deref(),
            cx,
        )
    }
}

/// Whether `schema` is `dict[anything, anything]`, the dict kind's top, which
/// holds every dict (`docs/dev/schema-ir.md`, "A bare builtin container is
/// its kind"). The kind walk does not read it whole: it is the reading a dict
/// key asks too, and no dict is a key. A list's and a set's tops are read by
/// the other readings where this one would be asked.
fn the_dicts_top(schema: &Schema) -> bool {
    match schema {
        Schema::KeyedMap { fields, defaults } => {
            matches!((&**fields, &**defaults), ([], [clause]) if clause.is_top())
        }
        _ => false,
    }
}

/// Each member of a union as one union holds them, a union nested in it read as
/// its members: `X ∪ (Y ∪ Z)` is `X ∪ Y ∪ Z`. The constructors flatten what
/// they build, so the nesting arrives in a term built raw, which the fuzz target
/// draws; a reading that picks a union's members out by shape -- a complement,
/// the dict kind's top -- finds one nested a union deep only through this.
///
/// A worklist rather than a recursion: each node is taken once and the term is
/// a finite tree, so the walk ends within its node count. The list allocates
/// only once a nested union is met, so a flat union is read as directly as its
/// own members are.
fn flat_members(members: &[Schema]) -> impl Iterator<Item = &Schema> {
    let mut nested: Vec<&Schema> = Vec::new();
    let mut top = members.iter();
    core::iter::from_fn(move || {
        loop {
            let member = nested.pop().or_else(|| top.next())?;
            match member {
                Schema::Union(inner) => nested.extend(inner.iter()),
                _ => return Some(member),
            }
        }
    })
}

/// A meet asked below `other` in the spellings the algebra gives it: a meet of
/// refinements of one base as the one refinement it is
/// ([`emptiness::one_refinement_of`]), or the ones of one base among its members as
/// theirs ([`emptiness::the_refinements_of_one_base`]), respelled
/// ([`a_meet_respelled_below`]), then, where those decline, distributed
/// ([`a_meet_distributed_below`]).
fn a_meet_rewritten_below(members: &Members, other: &Schema, cx: &mut Cx<'_>) -> Relation {
    let as_one = match emptiness::one_refinement_of(members) {
        Some(one) => one.is_subtype_rec(other, cx),
        None => emptiness::the_refinements_of_one_base(members, other)
            .map_or(Relation::Unknown, |one| {
                one.is_subtype_rec(other, cx).proof_only()
            }),
    };
    as_one
        .or_else(|| a_meet_respelled_below(members, other, cx))
        .or_else(|| a_meet_distributed_below(members, other, cx))
}

/// A meet holding a union asked below `other` as the union of its clauses: the
/// subject brought to almost-DNF a union at a time [BBC+26, §5.2], below
/// `other` where every clause is [BBC+26, (anyOf-l)], and outside it where one
/// clause is, a clause lying inside the meet. It is read lazily [BBC+26, §6],
/// so the widest union among the members is distributed, each branch met with
/// the members beside it and that union's copies dropped, and a clause holding
/// a union distributes it in its own turn, so a clause is written only where it
/// is asked. A clause holds one union fewer, so the distribution ends.
///
/// Asked only in a root question's further asking ([`asked_distributed`]), after
/// every other reading of the meet, with that asking's own steps and trail, and a
/// respelled question inside it is asked with them too ([`NARROWING`]). A
/// distribution given steps of its own would be counted by nothing above it, and
/// one query asks a meet distributed from each reading that reaches it, so the
/// asking's budget bounds the whole product of the unions' widths.
#[inline(never)]
fn a_meet_distributed_below(members: &Members, other: &Schema, cx: &mut Cx<'_>) -> Relation {
    if !DISTRIBUTING.with(Cell::get) {
        return Relation::Unknown;
    }
    let widest = members
        .iter()
        .filter_map(|member| match member {
            Schema::Union(branches) => Some((member, branches)),
            _ => None,
        })
        .max_by_key(|(_, branches)| branches.len());
    let Some((union, branches)) = widest else {
        return a_meet_read_by_its_complements_below(members, other, cx);
    };
    let clause = |branch: &Schema| {
        Schema::meet(
            members
                .iter()
                .filter(|member| *member != union)
                .cloned()
                .chain(core::iter::once(branch.clone())),
        )
    };
    let query = cx.query();
    let _open = Narrowing::open(query);
    Relation::all(
        branches
            .iter()
            .map(|branch| clause(branch).is_subtype_rec(other, cx)),
    )
}

/// A meet with no union left to distribute asked below `other` by the sets it complements,
/// in a question's asking by leaves alone.
///
/// Read with its complements against its other members first
/// ([`Schema::complements_canceled_at_the_top`]), which is the same set in fewer nodes and is
/// asked in its place. The split of a container leaves `R & ~(R & B)` of a part `R`, to ask below
/// `R & ~B`, and canceled it is `R & ~B`, whatever its atoms are. With nothing to cancel,
/// the sets it complements are asked on the other side
/// ([`a_meet_below_what_it_leaves_out`]), and then the complement of each meet is read as
/// the union of its members' complements [FCB08, Lem. 6.2], which is distributed in its
/// turn: `list[int]` outside `(~list | short) & J`, `J` the JSON values, is the lists that
/// are not short and those outside `J`, of which there are none.
///
/// Each reading ends: canceling takes nodes away, and a pushed meet holds no complement of
/// a meet, so it is not pushed again.
#[inline(never)]
fn a_meet_read_by_its_complements_below(
    members: &Members,
    other: &Schema,
    cx: &mut Cx<'_>,
) -> Relation {
    if !cx.is_asked_by_leaves() {
        return Relation::Unknown;
    }
    let meet = Schema::Intersection(Arc::clone(members));
    if let Some(fewer) = meet.complements_canceled_at_the_top(&|set| cx.denotes_a_set(set)) {
        return fewer.is_subtype_rec(other, cx);
    }
    a_meet_below_what_it_leaves_out(members, other, cx).or_else(|| {
        meet.complements_pushed_to_atoms()
            .map_or(Relation::Unknown, |pushed| pushed.is_subtype_rec(other, cx))
    })
}

/// A meet holding the complement of a union, or of a set of the container `other` or
/// another complement holds, asked below `other` with every set it complements on the other
/// side: `A ∩ ¬B ⊆ C` is `A ⊆ B ∪ C`, the identity of [FCB08, §4.1] with the complement
/// moved across.
///
/// `oneOf` is a union of such meets, each alternative beside the complements of the
/// others, and an alternative with no `type` is a guard, `record | ~dict`. The rules
/// relate a record to a union of records by its fields, and of a meet holding a guard's
/// complement they read neither the relation nor the emptiness, so a question is asked
/// either way here ([`Schema::verdict_as_one_container`]).
///
/// Two sets of one container cover a third between them by their parts, which the split of
/// a product and of a record reads ([`Schema::splits_across_union`]) with both on one side,
/// and no rule reads with one complemented on the other. The set representation reads
/// the difference whole, and declines where a part beside the ones that tell the two apart
/// is a fixpoint, which it cuts. So `{"d": int, str: J}` less the dicts whose `d` is at most
/// 5 is below those whose `d` is over 5, `J` the JSON values.
///
/// Read in a question's asking by leaves alone: read in every distribution it spent the
/// steps a schema of 10 kB is proved below its edit with. `Unknown` of a meet
/// complementing neither, which the rules read as written. A predicate's complement
/// is no set's and stays, and of a meet of complements alone what stays is every value.
fn a_meet_below_what_it_leaves_out(
    members: &[Schema],
    other: &Schema,
    cx: &mut Cx<'_>,
) -> Relation {
    if !cx.is_asked_by_leaves() {
        return Relation::Unknown;
    }
    let (mut left_out, mut kept) = (Vec::new(), Vec::new());
    for member in members {
        match member {
            Schema::Complement(inner) if cx.denotes_a_set(inner) => {
                left_out.push((**inner).clone());
            }
            _ => kept.push(member.clone()),
        }
    }
    let a_union = left_out
        .iter()
        .any(|inner| readings::branches(inner, cx.defs).is_some());
    let of_its_container = if matches!(other, Schema::Nothing) {
        let [left_out, kept] = [&left_out, &kept].map(|sets| sets.iter().collect::<Vec<_>>());
        readings::leaves_out_a_set_of_its_container(&left_out, &kept, cx.defs)
    } else {
        readings::two_of_one_container(&left_out.iter().chain([other]), cx.defs)
    };
    left_out.push(other.clone());
    if !a_union && !of_its_container {
        return Relation::Unknown;
    }
    let wider = Schema::union_within(left_out, cx.defs);
    Schema::meet_within(kept, cx.defs).is_subtype_rec(&wider, cx)
}

/// A meet respelled as the same set below `other`: narrowed by the complements
/// beside its unions ([`narrowed_below`]), then, a meet of sequences, read as the
/// one sequence of its items' meet ([`one_container_below`]); `Unknown` where
/// neither answers.
///
/// Each is asked under an allowance of its own, [`RESPELLING`] steps of what the
/// query has left, as a respelled pair is: the meet arm asks them last, and a
/// respelling that declines spent the steps the readings after the arm -- the
/// subject's own emptiness among them -- would have decided the pair with. Asked
/// with the query's steps, the one sequence starved them of 49 refutations over
/// 60,000 drawn Boolean combinations of lists.
///
/// A respelled meet asked inside another's question is asked with that
/// question's steps and its trail, and is given no allowance of its own
/// ([`NARROWING`]). Given one, its steps were counted by nothing above it, and
/// a fixpoint met with the complement of its own lists, `μt. (int | list[t] |
/// dict[str, t]) & ~list[t]`, asked below `μt. int | dict[str, t]`, narrowed
/// again at every goal its narrowed meet asked, each time with fresh steps and
/// a trail that had forgotten the goal: the query never ended. Asked on the
/// question's trail, the goal met again is the assumption it is, and the pair
/// is `subset`. A question's asking by leaves asks it the same way
/// ([`Cx::is_asked_by_leaves`]): an allowance's question reads no leaf, and the asking's
/// steps are its own.
///
/// A respelled meet asked outside another's question is asked once a query for
/// a supertype and an allowance, and its answer read back after
/// ([`ASKED_NARROWED`]). The question runs on a trail and a budget of its own
/// and nothing it spends is charged to the query, so its answer rests on no
/// hypothesis of the query's and a read-back leaves the query's steps where
/// asking again would: it changes how often the question runs and no answer.
/// Asked again, the repeats are what cost: a pair of recursive lists, tuples
/// and records asked its narrowed meets 6,009 times over seven questions,
/// 11.6 million steps no query counted, and declined in 527 ms; read back, it
/// declines in 49.
///
/// Out of line, since the meet arm it is asked from is inlined into the goal
/// recursion, and a meet with no union answers at the first look.
#[inline(never)]
fn a_meet_respelled_below(members: &Members, other: &Schema, cx: &mut Cx<'_>) -> Relation {
    let query = cx.query();
    if NARROWING.with(Cell::get) == query || cx.is_asked_by_leaves() {
        return narrowed_below(members, cx)
            .map_or(Relation::Unknown, |narrowed| {
                narrowed.is_subtype_rec(other, cx)
            })
            .or_else(|| one_container_below(members, other, cx));
    }
    let given = cx.budget.left().min(respelling());
    let key = narrowed_key(query, members, given, other);
    let asked = ASKED_NARROWED.with_borrow(|asked| {
        asked.get(&key).and_then(|below| {
            below
                .iter()
                .find(|(_, supertype, _)| supertype == other)
                .map(|&(_, _, answer)| answer)
        })
    });
    if let Some(answer) = asked {
        return answer;
    }
    let answer = narrowed_below(members, cx)
        .map_or(Relation::Unknown, |narrowed| {
            let allowance = Budget::new(given);
            let _open = Narrowing::open(query);
            narrowed.is_subtype_rec(other, &mut cx.within_this_query(&allowance))
        })
        .or_else(|| {
            let allowance = Budget::new(given);
            let _open = Narrowing::open(query);
            one_container_below(members, other, &mut cx.within_this_query(&allowance))
        });
    ASKED_NARROWED.with_borrow_mut(|asked| {
        if asked.len() >= READINGS_HELD {
            asked.clear();
        }
        asked
            .entry(key)
            .or_default()
            .push((Arc::clone(members), other.clone(), answer));
    });
    answer
}

/// A meet of sequences of one container below `other`, asked as the one sequence of
/// its items' meet under every bound of the meet
/// ([`readings::a_meet_of_sequences_as_one`]), the same set: an `allOf` of arrays is
/// one array of the items' meet wherever it stands [HSHP20, §4.2]. A meet of sets, or
/// of mappings of one clause, is asked as the one of its parts' meets alike
/// ([`readings::a_meet_of_containers_as_one`]). A meet below a
/// record's field, a list's items or a mapping's values is a goal of its own, so the
/// reading is asked at every goal: `dict[str, J] & {"a?": list[J] & list[str] &
/// Annotated[list[Any], MaxLen(5)]}`, for `J` the JSON value, is below `{"a?":
/// Annotated[list[str], MaxLen(5)]}` by its field's one sequence, which no member of
/// the field's meet is below alone.
///
/// The one container is a goal of the closure the termination argument counts, each
/// item a meet of the items the members hold at one position [LN26, §5.1]. Asked
/// after every reading of the meet as written, and under the allowance a respelled
/// meet is given ([`a_meet_respelled_below`]); a meet holding fewer than two
/// containers is counted and left at the first look.
#[inline(never)]
fn one_container_below(members: &[Schema], other: &Schema, cx: &mut Cx<'_>) -> Relation {
    readings::a_meet_as_one_container(members, cx)
        .map_or(Relation::Unknown, |one| one.is_subtype_rec(other, cx))
}

/// A respelled meet's question open on this thread, closed when dropped: the
/// query that was open before is open again.
struct Narrowing(u64);

impl Narrowing {
    fn open(query: u64) -> Self {
        Self(NARROWING.with(|open| open.replace(query)))
    }
}

impl Drop for Narrowing {
    fn drop(&mut self) {
        NARROWING.with(|open| open.set(self.0));
    }
}

impl Schema {
    /// The nodes the set reading of this schema below `Nothing` lowers it under:
    /// [`nodes_for_complements`] for a meet, [`BUDGET`] for any other. Out of
    /// line and cold, so a relation below any other set pays one comparison.
    #[cold]
    #[inline(never)]
    fn nodes_below_nothing(&self) -> u32 {
        match self {
            Schema::Intersection(members) => nodes_for_complements(
                members
                    .iter()
                    .filter(|member| matches!(member, Schema::Complement(_)))
                    .count(),
            ),
            _ => BUDGET,
        }
    }

    /// Whether the descriptor proves every value of this schema is one of
    /// `other`, by proving the difference empty.
    ///
    /// `a ≤ b` is `a ∧ ¬b = ∅` [FCB08, §4.1], which is the whole of the test. A
    /// **widening and nothing else**, asked where
    /// [`denotes_no_value`](Self::denotes_no_value) is asked and for the same
    /// reasons.
    ///
    /// An empty left side is below every set, and it says so without lowering
    /// the right one at all -- otherwise a schema the descriptor proves empty
    /// would be below nothing whose descriptor it could not build, which is a
    /// pair of answers that contradict each other.
    pub(crate) fn descriptor_contained_in(
        &self,
        other: &Schema,
        oracle: &dyn LeafRelations,
        defs: &[Schema],
    ) -> Relation {
        #[cfg(test)]
        goal_tests::goals::read_by_the_sets();
        // A meet holding complements below `Nothing` is lowered under the nodes
        // its reading a complement at a time would read ([`nodes_for_complements`]),
        // so `is_empty` and the relation read it under one allowance; every other
        // subject under `BUDGET`.
        let nodes = if matches!(other, Schema::Nothing) {
            self.nodes_below_nothing()
        } else {
            BUDGET
        };
        // A term of length bounds over one base is the lengths it holds, read
        // without a build ([`lengths`]).
        if let Some(answer) =
            self.related_by_lengths(other, |base| denotes_a_set_within(base, oracle, defs))
        {
            return answer;
        }
        // The two sides are unfolded in opposite directions, which is what makes
        // a difference over a recursive schema sound *in one direction*: the
        // left grows and the right shrinks, so a difference proved empty here
        // was empty before.
        //
        // **The other direction does not carry.** `self⁺ ∧ ¬other⁻` contains
        // the real difference and is not contained by it, so a value found in
        // the widened reading need be no value of `self ∧ ¬other` at all, and
        // the inhabited answer refutes nothing. Where a reference was cut, as a
        // finite approximation cuts a recursive type [AC93, §3.4], an empty
        // difference proves the inclusion and an inhabited one is a decline,
        // but at a kind no cut reaches: a cut beneath a constructor changes that
        // constructor's kind of values alone, the difference being read a kind
        // at a time [FCB08, §6.2, (4)], so a value it holds at another kind is a
        // value of the real difference (`parts_a_cut_reaches`). An inhabited
        // reading refuting nothing there hands the pair to the reading the
        // other way round ([`Self::refuted_narrowed`]).
        //
        // A side this reading cannot lower, and a difference it cannot build,
        // are declines rather than refutations: nothing about the inclusion is
        // known from a set that was never constructed.
        //
        // **The difference is a build of its own**, under the allowance the two
        // lowerings each ran under. It is the dearest of the three: the sides
        // are built from a schema the node bound has already measured, and the
        // difference multiplies a complement against a meet, which is where the
        // lattices spend. Nothing else bounds it -- each lattice's width bound
        // refuses a wide *answer*, not a long search for a narrow one -- so
        // without this the cheapest thing a caller can ask for is bounded and
        // the dearest is not.
        //
        // **A literal key read as a label is the same kind of widening**, and
        // what it costs is the same half: an empty difference over a label on
        // the narrowed side may prove nothing ([`an_empty_reading_stands`]),
        // and is a decline where it does not. Asked only of an empty answer,
        // which is the one it can overturn.
        //
        // **A conjunct the subject's lowering refuses is left out**, as
        // [`read_widened`] reads it, which is a widening of the same kind:
        // the subject reads as a superset, and the label check reads the
        // members kept. A thinned subject that can only be inhabited answers
        // nothing against a supertype the lowering refuses, so where the
        // reading would be one, the supertype is lowered first, and once.
        //
        // `¬other` is what the difference meets, and a complement's is its
        // inner set, read on the widened side: `self ⊆ ¬inner` asks `self ∧
        // inner = ∅`, a double complement being the set [FCB08, Def. 4.1].
        // Complementing the lowered `¬inner` would rebuild that set
        // from a double negation, and where the negation expands -- a record
        // whose field spans two kinds expands into more atoms than it began
        // with -- the meet with the rebuilt form spends past the allowance a
        // meet with the inner set fits in: `{"t": int} ⊆ ¬({"t": str} ∪
        // {"t": bytes})` declines that way, while three field kinds, whose
        // complement stays negated, decide.
        //
        // **Each reading is decided where it is built**, and one that answers
        // nothing hands the question to the next ([`read_widened`]): an empty
        // difference the label check refuses over a whole subject is asked
        // again of the reading that leaves a scalar past the depth out. The
        // supertype is lowered once for all of them.
        let (read, side) = other.read_as_a_supertype();
        let theirs = OnceCell::new();
        let theirs = || {
            theirs
                .get_or_init(|| lower_unfolded(read, defs, side, oracle))
                .as_ref()
        };
        let negate = side == Polarity::Narrow;
        // The parts of the universe a cut reaches, on either side: past them
        // the difference is the real one, read a kind at a time. A side with no
        // reference is cut nowhere, so it reaches none.
        let cut = OnceCell::new();
        let cut = || {
            *cut.get_or_init(|| parts_a_cut_reaches(self, defs) | parts_a_cut_reaches(read, defs))
        };
        let mut inhabited = false;
        read_widened(
            self,
            defs,
            oracle,
            nodes,
            |kept| !the_rules_find_a_value(kept) || theirs().is_some(),
            |mine, kept| {
                // The schemas the subject's side reads as widened are itself,
                // or the conjuncts a thinned reading kept, collected only where
                // read.
                if mine.emptiness() == Verdict::Empty {
                    let stands = match kept {
                        None => an_empty_reading_stands(&[self], &[], defs, oracle),
                        Some(kept) => an_empty_reading_stands(
                            &kept.iter().collect::<Vec<_>>(),
                            &[],
                            defs,
                            oracle,
                        ),
                    };
                    return stands.then_some(Relation::Holds);
                }
                let theirs = theirs()?;
                let (emptiness, refuted) = budget::under(WORK, || {
                    let difference = if negate {
                        mine.minus(theirs)
                    } else {
                        mine.intersect(theirs)
                    };
                    difference.map(|difference| {
                        let emptiness = difference.emptiness();
                        // With no definitions nothing was unfolded: a
                        // reference none resolves is a set no lowering reads,
                        // so a difference built here holds none, and the one
                        // comparison keeps the cut's walk off every pair with
                        // no fixpoint.
                        let refuted = kept.is_none()
                            && emptiness == Verdict::Inhabited
                            && (defs.is_empty() || difference.holds_a_value_outside(cut()));
                        (emptiness, refuted)
                    })
                })?;
                inhabited |= emptiness == Verdict::Inhabited;
                let stands = || match (kept, negate) {
                    (None, true) => an_empty_reading_stands(&[self], &[read], defs, oracle),
                    (None, false) => an_empty_reading_stands(&[self, read], &[], defs, oracle),
                    (Some(kept), true) => an_empty_reading_stands(
                        &kept.iter().collect::<Vec<_>>(),
                        &[read],
                        defs,
                        oracle,
                    ),
                    (Some(kept), false) => {
                        let widened: Vec<&Schema> = kept.iter().chain([read]).collect();
                        an_empty_reading_stands(&widened, &[], defs, oracle)
                    }
                };
                let relation = if emptiness == Verdict::Empty && !stands() {
                    Relation::Unknown
                } else if refuted {
                    Relation::Fails
                } else {
                    Relation::proven(emptiness == Verdict::Empty)
                };
                (relation != Relation::Unknown).then_some(relation)
            },
        )
        .unwrap_or_else(|| {
            if inhabited {
                self.refuted_narrowed(read, side, defs, oracle)
            } else {
                Relation::Unknown
            }
        })
    }

    /// `Fails` where a value of the subject outside the supertype is found in
    /// the reading that holds no other: the subject narrowed, the supertype
    /// widened.
    ///
    /// The finite approximation runs in both directions. Cut to the bottom where
    /// a schema is used positively and to the top under a complement, a
    /// recursive type lies below the type it cuts [AC93, §3.4], so `self⁻ ⊆
    /// self`, and the dual cut gives `other ⊆ other⁺`, so `¬other⁺ ⊆ ¬other`.
    /// Their meet lies inside the real difference, and a value of it refutes at
    /// any kind, a kind a cut reaches included. An empty reading proves nothing,
    /// which is the half the widened reading has. `read` and `side` are what
    /// [`Self::read_as_a_supertype`] answered, and `side` flips with the cut:
    /// `other` narrowed is read as `¬read⁺`, and a complement's inner set
    /// widened as `read⁻`.
    ///
    /// **Asked only of a pair the widened reading held a value of.** A pair with
    /// no reference is refuted or proved before it gets here, so the relations
    /// over no fixpoint pay for one comparison. Asked of every undecided pair
    /// holding a reference, it builds a second difference for each. A value at a
    /// kind no cut reaches is in this reading too, the two sides reading alike
    /// there, and the difference already built names it: asking this reading for
    /// those as well read 1% to 3% more over recursive schemas, for the same
    /// answers.
    ///
    /// **One unfolding, as the widened reading.** A required field cut to the
    /// bottom empties its record, so a deeper unfolding could find a value this
    /// one does not, but the wider term spends [`BUDGET`](crate::descr::lower)
    /// first: two unfoldings left 17% more of a corpus of recursive lists and
    /// maps undecided. [`refuted_narrowed_deeper`](Self::refuted_narrowed_deeper)
    /// asks the second, past every other reading.
    #[inline(never)]
    pub(crate) fn refuted_narrowed(
        &self,
        read: &Schema,
        side: Polarity,
        defs: &[Schema],
        pool: &dyn Constants,
    ) -> Relation {
        Self::refuted_below(
            || lower_unfolded(self, defs, Polarity::Narrow, pool),
            read,
            side,
            defs,
            pool,
        )
    }

    /// `Fails` where a value of the subject outside the supertype lies one
    /// unfolding past [`refuted_narrowed`](Self::refuted_narrowed)'s reading:
    /// the subject's references unfolded twice before the cut.
    ///
    /// A recursive set holds every value built by finitely many unfoldings of its
    /// body [FCB08, §4.3], so the subject narrowed through two unfoldings lies
    /// inside it as it does through one, and a value its difference with the
    /// supertype holds is a value of the real difference: the JSON values are
    /// outside the mappings whose key `bar` holds a list, on `{"bar": None}`,
    /// which one unfolding cuts to the empty mapping. Asked once, at the root, of
    /// a query every reading left undecided and whose subject holds a reference,
    /// with the definitions it names, so a decided pair pays one comparison and
    /// an answer the one unfolding gives is never asked of the deeper term,
    /// which spends the build budget first.
    #[inline(never)]
    fn refuted_narrowed_deeper(
        &self,
        other: &Schema,
        pool: &dyn Constants,
        defs: &[Schema],
    ) -> Relation {
        let (read, side) = other.read_as_a_supertype();
        let deeper = || lower_unfolded_times(self, defs, UNFOLDS + 1, Polarity::Narrow, pool);
        Self::refuted_below(deeper, read, side, defs, pool)
    }

    /// `Fails` where the narrowed subject `mine` lowers to holds a value outside
    /// the supertype `read`, read on `side` as
    /// [`read_as_a_supertype`](Self::read_as_a_supertype) gives it.
    fn refuted_below(
        mine: impl FnOnce() -> Option<Descr>,
        read: &Schema,
        side: Polarity,
        defs: &[Schema],
        pool: &dyn Constants,
    ) -> Relation {
        #[cfg(test)]
        goal_tests::goals::read_by_the_sets();
        let refuted = || {
            let mine = mine()?;
            let theirs = lower_unfolded(read, defs, side.flipped(), pool)?;
            budget::under(WORK, || {
                let difference = if side == Polarity::Narrow {
                    mine.minus(&theirs)
                } else {
                    mine.intersect(&theirs)
                };
                difference.map(|difference| difference.emptiness() == Verdict::Inhabited)
            })
        };
        if refuted() == Some(true) {
            Relation::Fails
        } else {
            Relation::Unknown
        }
    }

    /// What the set representation lowers of this schema as a supertype, and on
    /// which side: a complement's inner set on the widened side, since `a ⊆
    /// ¬inner` asks `a ∧ inner = ∅`, and the schema itself on the narrowed side.
    pub(crate) fn read_as_a_supertype(&self) -> (&Schema, Polarity) {
        match self {
            Schema::Complement(inner) => (inner, Polarity::Widen),
            _ => (self, Polarity::Narrow),
        }
    }

    /// The decision steps [`is_subtype_of`](Self::is_subtype_of) spends, by the
    /// same argument as [`empty_steps`](Self::empty_steps).
    #[cfg(test)]
    pub(crate) fn subtype_steps(&self, other: &Schema) -> u32 {
        self.subtype_steps_under(other, &NoLeafRelations)
    }

    /// The same count where the rules can look a constant or a class up, for a
    /// rule whose work depends on what the oracle answers.
    #[cfg(test)]
    pub(crate) fn subtype_steps_under(&self, other: &Schema, oracle: &dyn LeafRelations) -> u32 {
        let budget = Budget::new(DECISION_BUDGET);
        self.is_subtype_rec(other, &mut Cx::new(oracle, &[], &budget));
        DECISION_BUDGET - budget.left()
    }

    /// Whether every value of `self` is also a value of `other` — set inclusion,
    /// the semantic-subtyping relation [Cas24, Def. 4]. Complete on the scalar
    /// fragment via `self ∧ ¬other = ∅`, and decided structurally past it by
    /// recursion on matching constructors (the lattice rules, set/frozenset
    /// element inclusion, and sequence inclusion on the prefix-and-tail form).
    /// Every rule is **sound** — it never reports a subtype it cannot justify
    /// — and conservative where it cannot decide: there it returns `false`
    /// rather than guess. A `false` is then asked again of the two *sets*,
    /// under a bound on what building them may cost, which decides what no
    /// rule about shapes reaches: a container meet, a complement nested inside
    /// another, one regular language inside another, a kind against its own
    /// literals, one step dividing another.
    ///
    /// A complement *directly* under a complement is not on that list and cannot
    /// be: [`Schema::complement`] folds `¬¬X` to `X` whichever schema it is
    /// given, so the shape reaches a comparison only from a term built without
    /// the constructors -- which the fuzz target does, and which is what the
    /// bound on a universal subject is for.
    ///
    /// The decision is bounded twice over: an adversarial schema that would take
    /// more than a fixed number of steps stops, and a descriptor too costly to
    /// build refuses. A `false` can therefore mean "not proven a subtype within
    /// the work bound". A real schema decides far inside both.
    #[must_use]
    #[inline]
    pub fn is_subtype_of(&self, other: &Schema) -> bool {
        self.is_subtype_of_under(other, &NoLeafRelations, &[])
    }

    /// [`is_subtype_of`](Self::is_subtype_of) with a [`LeafRelations`] oracle deciding
    /// the leaf relations the structural rules cannot (an `Instance` class or a
    /// `Literal` value), and the `defs` that resolve recursive references so
    /// subtyping is decided between recursive schemas too. The oracle's `None`
    /// and an unresolved reference both keep the conservative `false`.
    #[must_use]
    #[inline]
    pub fn is_subtype_of_under(
        &self,
        other: &Schema,
        oracle: &dyn LeafRelations,
        defs: &[Schema],
    ) -> bool {
        self.subtype_relation_under(other, oracle, defs).holds()
    }

    /// The inclusion in three values: proven, refuted, or neither.
    ///
    /// [`is_subtype_of_under`](Self::is_subtype_of_under) is this reduced to the
    /// two a boundary reports, and the reduction loses the distinction a caller
    /// most often wants: whether a `false` is a value outside the supertype or
    /// a question no rule here answers. Both deciders are asked, the second
    /// only where the first declines, and a refutation from either stands on a
    /// value of the subject -- which the rules' answer is read against, and
    /// which the set reading proves by finding the difference inhabited.
    #[must_use]
    #[expect(
        clippy::inline_always,
        reason = "the entry below with no reading beside the rules, inlined as that one is"
    )]
    #[inline(always)]
    pub fn subtype_relation_under(
        &self,
        other: &Schema,
        oracle: &dyn LeafRelations,
        defs: &[Schema],
    ) -> Relation {
        self.subtype_relation_beside(other, oracle, defs, || None)
    }

    /// [`subtype_relation_under`](Self::subtype_relation_under) with `beside`, a reading
    /// of the pair that is no decider's, asked where the rules decline and before the
    /// readings past them. An answer of it ends the asking, `Unknown` among them, which
    /// it gives of a pair no reading past the rules decides, and `None` leaves the pair to
    /// those.
    ///
    /// Every reading is sound, so two that decide a pair agree, and asking `beside`
    /// first changes which reading answers and never the answer. It changes the cost,
    /// as [BBC+26, §6]'s fast-fail strategy orders a check that may not suffice before
    /// the dearer one: a pair `beside` decides is asked nothing past the rules, and the
    /// readings there are the dearest a pair is asked. `beside` spends no step of the
    /// decision and meets none of its bounds, so the askings after it read the budget
    /// and the bounds met as the rules left them. The bindings read the pair by values
    /// there.
    #[must_use]
    #[expect(
        clippy::inline_always,
        reason = "measured: with its second asking, left to `#[inline]` the decision \
                  workload read 3.2% more instructions, inlined 0.96%"
    )]
    #[inline(always)]
    pub fn subtype_relation_beside(
        &self,
        other: &Schema,
        oracle: &dyn LeafRelations,
        defs: &[Schema],
        beside: impl FnOnce() -> Option<Relation>,
    ) -> Relation {
        let met = bounds_met();
        let budget = Budget::new(DECISION_BUDGET);
        let mut cx = Cx::new(oracle, defs, &budget);
        let first = self.is_subtype_rec(other, &mut cx);
        // A context that opened nothing owns nothing, and its drop is a call that frees
        // nothing: asked of every question, 3% of the decision workload.
        if first != Relation::Unknown {
            if cx.open.is_none() {
                std::mem::forget(cx);
            }
            return first;
        }
        self.left_open_by_the_rules(other, &mut cx, met, beside)
    }

    /// The askings of a root question past its first, which the rules left open under `cx`
    /// with `met` bounds met before it began.
    ///
    /// Out of line, since the entry is inlined in each caller and most questions end at
    /// their first asking: what the later ones hold is registers such a question saves and
    /// restores for nothing.
    #[inline(never)]
    fn left_open_by_the_rules(
        &self,
        other: &Schema,
        cx: &mut Cx<'_>,
        mut met: u64,
        beside: impl FnOnce() -> Option<Relation>,
    ) -> Relation {
        let (oracle, defs, budget) = (cx.oracle, cx.defs, cx.budget);
        let _question = Question::open(cx);
        let by_the_rules = bounds_met();
        if let Some(answer) = beside() {
            return answer;
        }
        if let Some(answer) = self.asked_without_the_kinds_apart(other, oracle, defs) {
            return answer.or_else(|| {
                let least = Cx::new(oracle, defs, budget).at_its_bound(other, Polarity::Narrow);
                let least = least.as_ref();
                Relation::proven(self.is_below_as_it_is_written(other, least, oracle, defs))
            });
        }
        // A bound a question of `beside` met is none of this one's.
        met += bounds_met() - by_the_rules;
        let first = self.read_past_the_rules(other, cx);
        let answer = if first == Relation::Unknown && asks_again(met, budget) {
            asked_again(|budget| {
                let mut cx = Cx::asked_further(oracle, defs, budget);
                self.is_subtype_rec(other, &mut cx)
                    .or_else(|| self.split_on_a_set_it_negates(other, &mut cx))
                    .or_else(|| self.a_side_with_no_value(other, &mut cx))
                    .or_else(|| self.decided_past_its_set(other, &mut cx))
            })
        } else {
            first
        };
        let answer = if answer == Relation::Unknown && !defs.is_empty() && self.has_reference() {
            self.refuted_narrowed_deeper(other, oracle, defs)
        } else {
            answer
        };
        if answer == Relation::Unknown {
            return self.asked_further(other, oracle, defs);
        }
        answer
    }

    /// The pair a question was read as, asked as a question of its own. Out of line, so the
    /// relation's entry, inlined in each caller, does not hold a second of itself.
    #[cold]
    #[inline(never)]
    fn asked_nearer(
        &self,
        other: &Schema,
        oracle: &dyn LeafRelations,
        defs: &[Schema],
    ) -> Relation {
        self.subtype_relation_under(other, oracle, defs)
    }

    /// The pair asked without the sets of other kinds
    /// ([`without_the_kinds_apart`](Self::without_the_kinds_apart)), `None` of a pair with
    /// none.
    ///
    /// A set of another kind is no part of the clause [FCB08, (5)], and it is dropped with
    /// the ones it is met with: no integer is in `tuple ∧ ¬0`, which is read as empty, and
    /// the `0` it names goes too. A subject that runs code is refuted by a value the code is
    /// asked of, and the values it is asked of are the ones a pair names. So where the nearer
    /// pair is left open, such a subject is split on the sets the pair negates as it is
    /// written, `{0}` here, and below `nothing` it is asked as the relation it is.
    #[inline(never)]
    fn asked_without_the_kinds_apart(
        &self,
        other: &Schema,
        oracle: &dyn LeafRelations,
        defs: &[Schema],
    ) -> Option<Relation> {
        let (ours, theirs) = self.without_the_kinds_apart(other, oracle, defs)?;
        let nearer = ours.asked_nearer(&theirs, oracle, defs);
        Some(nearer.or_else(|| {
            if matches!(other, Schema::Nothing) {
                return self.asked_as_the_relation_it_is(oracle, defs);
            }
            if denotes_a_set_within(self, oracle, defs) {
                return Relation::Unknown;
            }
            let budget = Budget::new(DECISION_BUDGET);
            self.split_on_a_set_it_negates(other, &mut Cx::new(oracle, defs, &budget))
        }))
    }

    /// Whether a pair every reading leaves open holds whole and as it is written: the rules put
    /// the most the subject holds below `least`, the least the supertype does where that is
    /// another set [CD24, §2.2], or the subject is empty [BBC+26, (uninhabited)].
    ///
    /// A pair read a branch at a time or without the sets of other kinds is the pair
    /// [FCB08, (5)], and what is set aside may be what a rule answers by: a member of another
    /// kind may empty a meet, and beside `str` the complement of a pattern's words is every
    /// value to the rules. The rules and the sets have read a refinement of a scalar whole, so
    /// no reading is left to prove one empty.
    #[inline(never)]
    fn is_below_as_it_is_written(
        &self,
        other: &Schema,
        least: Option<&Schema>,
        oracle: &dyn LeafRelations,
        defs: &[Schema],
    ) -> bool {
        let budget = Budget::new(DECISION_BUDGET);
        let cx = &mut Cx::new(oracle, defs, &budget);
        let most = cx.at_its_bound(self, Polarity::Widen);
        let is_bounded = most.is_some() || least.is_some();
        let reads_further =
            !matches!(self, Schema::Refine { .. }) || self.may_be_placed_past_the_rules();
        let (most, least) = (most.as_ref().unwrap_or(self), least.unwrap_or(other));
        is_bounded && most.is_subtype_rec(least, cx).holds()
            || (reads_further && self.is_empty_with(oracle, defs))
    }

    /// The answer of a pair the rules leave open, by the readings past them and then by its
    /// clauses, for a caller that wants a refutation the most.
    ///
    /// The readings of [`subtype_relation_beside`](Self::subtype_relation_beside) that only
    /// prove a pair, its difference read empty last among them, are asked nothing. A pair
    /// nothing decides spends the most of its time there.
    #[must_use]
    pub fn relation_past_the_rules(
        &self,
        other: &Schema,
        oracle: &dyn LeafRelations,
        defs: &[Schema],
    ) -> Relation {
        if let Some(answer) = self.asked_without_the_kinds_apart(other, oracle, defs) {
            return answer;
        }
        let budget = Budget::new(DECISION_BUDGET);
        self.read_past_the_rules(other, &mut Cx::new(oracle, defs, &budget))
            .or_else(|| self.asked_by_its_clauses(other, oracle, defs))
    }

    /// A root question the rules decline, asked first with its complements read against
    /// each other ([`Schema::complements_canceled`]) where they can be: the rules again,
    /// and then the readings past them.
    ///
    /// The pair read so is the pair, in fewer nodes, so it is asked in place of the one
    /// spelled and not beside it.
    ///
    /// Out of line, as [`decided_by_sets`](Self::decided_by_sets) is, so the relation's
    /// entry holds one call for it.
    #[cold]
    #[inline(never)]
    fn read_past_the_rules(&self, other: &Schema, cx: &mut Cx<'_>) -> Relation {
        let settled = |schema: &Schema| cx.denotes_a_set(schema);
        let ours = self.complements_canceled(&settled);
        let theirs = other.complements_canceled(&settled);
        let theirs = theirs
            .as_ref()
            .unwrap_or(other)
            .with_its_products_joined(cx.defs)
            .or(theirs);
        if ours.is_none() && theirs.is_none() {
            return self.read_past_the_rules_as_spelled(other, cx);
        }
        let ours = ours.as_ref().unwrap_or(self);
        let theirs = theirs.as_ref().unwrap_or(other);
        ours.is_subtype_rec(theirs, cx)
            .or_else(|| ours.read_past_the_rules_as_spelled(theirs, cx))
    }

    /// This union with its products that agree in every part but one joined
    /// ([`products_joined`]), or `None` where it is no union or no two do.
    fn with_its_products_joined(&self, defs: &[Schema]) -> Option<Schema> {
        match self {
            Schema::Union(branches) => {
                Some(Schema::union_within(products_joined(branches, defs)?, defs))
            }
            _ => None,
        }
    }

    /// A root question every asking left undecided, asked once more with every complement
    /// of a union or a meet pushed to the atoms it stands on
    /// ([`Schema::complements_pushed_to_atoms`]), where its sides hold one.
    ///
    /// The pushed pair may hold more nodes, a complement to each member of a meet, and it is
    /// asked every reading of a pair again. So it is asked last, with steps of its own, and a
    /// pair another asking decides pays nothing for it.
    fn asked_with_its_complements_pushed(
        &self,
        other: &Schema,
        oracle: &dyn LeafRelations,
        defs: &[Schema],
    ) -> Relation {
        let budget = Budget::new(DECISION_BUDGET);
        let cx = &mut Cx::new(oracle, defs, &budget);
        let settled = |schema: &Schema| cx.denotes_a_set(schema);
        let our_fewer = self.complements_canceled(&settled);
        let their_fewer = other.complements_canceled(&settled);
        let ours = our_fewer.as_ref().unwrap_or(self);
        let theirs = their_fewer.as_ref().unwrap_or(other);
        let our_atoms = ours.complements_pushed_to_ask();
        let their_atoms = theirs.complements_pushed_to_atoms();
        if our_atoms.is_none() && their_atoms.is_none() {
            return Relation::Unknown;
        }
        let ours = our_atoms.as_ref().unwrap_or(ours);
        let theirs = their_atoms.as_ref().unwrap_or(theirs);
        ours.is_subtype_rec(theirs, cx)
            .or_else(|| ours.read_past_the_rules_as_spelled(theirs, cx))
    }

    /// The readings past the rules: the split on a set its supertype negates, its
    /// goals read by their leaves ([`asked_by_its_leaves`](Self::asked_by_its_leaves)),
    /// the set representation of the pair, then what follows it.
    ///
    /// **The order is cost.** Every reading is sound, so which comes first moves the time
    /// an answer takes and not the answer, and the one that answers most for its time
    /// does: the split and the leaves decide from the goals' own parts, where the set
    /// representation builds each side whole. A part of a pair is asked the set
    /// representation first ([`decided_by_sets`](Self::decided_by_sets)): it spends its
    /// pair's steps, where the asking by leaves has its own.
    fn read_past_the_rules_as_spelled(&self, other: &Schema, cx: &mut Cx<'_>) -> Relation {
        self.split_on_a_set_it_negates(other, cx)
            .or_else(|| self.asked_by_its_leaves(other, cx.oracle, cx.defs))
            .or_else(|| self.a_side_with_no_value(other, cx))
            .or_else(|| self.descriptor_contained_in(other, cx.oracle, cx.defs))
            .or_else(|| self.decided_past_its_set(other, cx))
    }

    /// What follows the set representation of a root pair, whose split is asked before it:
    /// the parts of the pair, its other spellings, its texts, the leaves of a pair whose
    /// subject is asked no reading of its own by them, and its emptiness.
    fn decided_past_its_set(&self, other: &Schema, cx: &mut Cx<'_>) -> Relation {
        self.decided_by_its_parts(other, cx, true)
            .or_else(|| self.decided_as_respelled(other, cx))
            .or_else(|| self.decided_by_its_texts(other, cx.oracle))
            .or_else(|| {
                if self.is_asked_by_its_leaves(other) {
                    Relation::Unknown
                } else {
                    self.decided_by_its_leaves(other, cx, true)
                }
            })
            .or_else(|| self.decided_by_its_emptiness(other, cx))
    }

    /// Whether a root pair is asked by its leaves ([`Self::asked_by_its_leaves`]): its
    /// subject is made of parts. Below `nothing` the question is the subject's emptiness,
    /// and a universe is asked no such reading, so `anything` below the complement of a
    /// set is answered as the set's emptiness is.
    fn is_asked_by_its_leaves(&self, other: &Schema) -> bool {
        !matches!(other, Schema::Nothing) && self.is_made_of_parts()
    }

    /// Whether this set or the base it refines is made of parts ([`Self::holds_parts`]).
    fn is_made_of_parts(&self) -> bool {
        match self {
            Schema::Refine { base, .. } => base.holds_parts(),
            schema => schema.holds_parts(),
        }
    }

    /// Whether a reading past the rules and the sets may place this branch of a subject: one
    /// that holds parts, by a part, and a refinement whose base may hold a callback, at the
    /// most it holds. The sets leave out a predicate among a refinement's own constraints, so
    /// one of a scalar, a constant or the top is read by them.
    fn may_be_placed_past_the_rules(&self) -> bool {
        match self {
            Schema::Refine { base, .. } => {
                !base.is_a_leaf() || matches!(**base, Schema::Instance(_) | Schema::Ref(_))
            }
            schema => schema.holds_parts(),
        }
    }

    /// Whether this set, the most a branch of a subject holds, is below `least`, the least its
    /// supertype does: each callback of the two takes every value where it widens the
    /// difference and none where it narrows it.
    ///
    /// A type lies between its two materializations, `t⇓ ≤ t ≤ t⇑` [CD24, §2.2], so `a⇑ ≤ b⇓`
    /// puts `a` below `b` whatever the callbacks answer, two places of one apart from each
    /// other included. It is the difference read empty at the most it holds, `(a ∧ ¬b)⇑` being
    /// `a⇑ ∧ ¬b⇓` [FCB08, §4.1], as [`Self::is_empty_at_the_most`] reads a set, and a type is
    /// empty under every assignment only where it is under that one [LN26, §5.1]. So where
    /// `least` is nothing the question is that one.
    fn is_below_at_the_most(&self, least: &Schema, cx: &mut Cx<'_>) -> bool {
        self.is_subtype_rec(least, cx)
            .or_else(|| self.read_past_the_rules(least, cx))
            .holds()
    }

    /// A root question whose subject is made of parts, asked by its leaves: its meets
    /// distributed, and each goal the rules decline read by the sets
    /// ([`Cx::is_asked_by_leaves`]).
    ///
    /// The set of an object keyword with no `type` beside it is a guard at every
    /// level, `{"a?": X, str: J} | ~dict` met with the JSON values `J`, and two that part
    /// below the first are related by the goals under their fields and items, each a
    /// meet of its own. The leaves are read with a whole budget ([`FURTHER_ASKING`]), and
    /// not an allowance of the query's, as a part of a pair is read by them
    /// ([`decided_by_its_leaves`](Schema::decided_by_its_leaves)), so this asking takes no
    /// step from the readings after it.
    ///
    /// A subject with a meet over a union in it is asked by the rules first
    /// ([`asked_by_its_branches`](Self::asked_by_its_branches)).
    fn asked_by_its_leaves(
        &self,
        other: &Schema,
        oracle: &dyn LeafRelations,
        defs: &[Schema],
    ) -> Relation {
        if !self.is_asked_by_its_leaves(other) {
            return Relation::Unknown;
        }
        self.asked_by_its_branches(other, oracle, defs).or_else(|| {
            asked_distributed(|budget| {
                let mut cx = Cx::asked_further(oracle, defs, budget);
                cx.reads = Reads::Leaves;
                self.is_subtype_rec(other, &mut cx)
            })
        })
    }

    /// The asking by leaves with no leaf read, where a meet over a union stands in the
    /// subject ([`holds_a_meet_over_a_union`](Self::holds_a_meet_over_a_union)): each such
    /// meet distributed over its union and each clause asked of the rules alone.
    ///
    /// A clause is asked last of a meet, after each member whole, and a member that
    /// declines is read by the sets there, which build both sides. For `F` the lists of one
    /// item at most and `X` a set of longer ones, `F | (P & ~X)` is `(F | P) & ~X`. Met with
    /// `list[str]` below its like, each clause of the first is proved by the rules in 14
    /// microseconds, and the pair took 4,600 with the members read by the sets before them.
    ///
    /// The cheap check runs first, as [BBC+26, §6]'s fast-fail strategy orders it, under a
    /// respelled pair's allowance ([`respelling`]). The asking by leaves that follows reads
    /// all it reads with a whole budget, so no answer rests on a bound met here, and the
    /// count is put back: left as met, it had a question asked again from the start
    /// ([`asks_again`]).
    #[inline(never)]
    fn asked_by_its_branches(
        &self,
        other: &Schema,
        oracle: &dyn LeafRelations,
        defs: &[Schema],
    ) -> Relation {
        if !self.holds_a_meet_over_a_union(defs) {
            return Relation::Unknown;
        }
        let met = bounds_met();
        let answer = asked_distributed(|budget| {
            budget.within(respelling(), || {
                self.is_subtype_rec(other, &mut Cx::asked_further(oracle, defs, budget))
            })
        });
        BOUNDS_MET.with(|count| count.set(met));
        answer
    }

    /// Whether a meet holding a union ([`a_meet_holding_a_union`]) stands anywhere in this
    /// set or, where it names a definition, in one of `defs`.
    fn holds_a_meet_over_a_union(&self, defs: &[Schema]) -> bool {
        let mut unread = Some(defs);
        let mut pending = vec![self];
        while let Some(node) = pending.pop() {
            if a_meet_holding_a_union(node) {
                return true;
            }
            if matches!(node, Schema::Ref(_)) {
                pending.extend(unread.take().into_iter().flatten());
            }
            node.push_children(&mut pending);
        }
        false
    }

    /// A root question every asking left undecided, asked further
    /// ([`asked_distributed`]), as the rules alone read it: where its subject is a meet
    /// holding a union or its supertype the complement of one, then with its complements
    /// pushed to their atoms, and then as the emptiness of its difference, which below
    /// `nothing` is the subject's own. Each has steps of its own, as the asking by leaves
    /// has, so none takes an answer another gives.
    ///
    /// Below `nothing` the question is the subject's emptiness, so it is asked
    /// further as [`Schema::is_empty_with`] asks it, and the two procedures
    /// give one answer where either asks again.
    ///
    /// Out of line and cold, so the relation's entry, inlined into a caller's
    /// loop, holds one test for it: written there, the decision workload read
    /// 1.5% more instructions for a further asking none of its questions asks.
    #[cold]
    #[inline(never)]
    fn asked_further(
        &self,
        other: &Schema,
        oracle: &dyn LeafRelations,
        defs: &[Schema],
    ) -> Relation {
        self.asked_by_its_clauses(other, oracle, defs)
            .or_else(|| self.asked_with_its_complements_pushed(other, oracle, defs))
            .or_else(|| self.outside_by_its_kinds(other, oracle, defs))
            .or_else(|| {
                if matches!(other, Schema::Nothing) {
                    return self.asked_as_the_relation_it_is(oracle, defs);
                }
                Relation::proven(self.below_by_its_difference(other, oracle, defs))
                    .or_else(|| self.outside_what_it_shares_nothing_with(other, oracle, defs))
            })
    }

    /// A meet below `nothing` asked as the relation it is, every set it leaves out on the
    /// other side: `R ∧ ¬I ∧ ¬J` is empty exactly where `R ⊆ I ∪ J` [FCB08, §4.1]. The two
    /// are one question, and a reading of the pair is no reading of the meet: the split on a
    /// negated set, the leaves of a pair and its clauses read two sides. `Unknown` of a set
    /// that leaves nothing out.
    ///
    /// One question whatever the meet leaves out, and asked of the readings that may refute
    /// it ([`relation_past_the_rules`](Self::relation_past_the_rules)). Those that only prove
    /// read the pair's difference, which is this meet, so none of them is asked here and
    /// neither question asks the other without end.
    ///
    /// A callback may answer two calls apart, so `P ⊆ P` holds and `P ∧ ¬P` is not empty for
    /// it. Where a set left out runs one, the relation refutes and does not prove: a value of
    /// `R` outside `I ∪ P` whatever `P` answers is a value of the meet.
    #[inline(never)]
    fn asked_as_the_relation_it_is(&self, oracle: &dyn LeafRelations, defs: &[Schema]) -> Relation {
        let Schema::Intersection(members) = self else {
            return Relation::Unknown;
        };
        let (mut left_out, mut kept) = (Vec::new(), Vec::new());
        for member in members.iter() {
            match member {
                Schema::Complement(inner) => left_out.push((**inner).clone()),
                held => kept.push(held.clone()),
            }
        }
        if left_out.is_empty() {
            return Relation::Unknown;
        }
        let proves = left_out
            .iter()
            .all(|inner| denotes_a_set_within(inner, oracle, defs));
        let wider = Schema::union_within(left_out, defs);
        let read = Schema::meet_within(kept, defs).relation_past_the_rules(&wider, oracle, defs);
        if proves { read } else { read.refutation_only() }
    }

    /// `Fails` where a value of this set is outside `other` with each side read at its kinds
    /// ([`Schema::at_its_kinds`]): a container of `other` as every value of its kind and a
    /// refinement as its base, and what this set leaves out alike.
    ///
    /// The set `other` is read as holds `other`, and the one this is read as lies inside it,
    /// so a value of the one outside the other refutes the pair. The sets read a term a kind
    /// at a time [FCB08, §6.2, (4)], and here no kind has a component to read, so a container
    /// whose parts recurse past what the sets hold is a leaf of the pair, and a predicate is
    /// none of it. For a class `C`, `C` is outside `tuple[int, T]` whatever `T` is, an
    /// instance of `C` being no tuple.
    ///
    /// Read once and by the sets alone, before the readings that take the parts one at a
    /// time. The rules have read the kinds of the pair as it stands, which is all there is
    /// of a subject that is one term of one kind, so it is read of a union, a meet, a
    /// complement and a class. Of 350,000 drawn pairs none is decided for another subject,
    /// and asked of one, the bound of an integer below the length of a list, it takes the
    /// matrix workload 31.6% more instructions.
    #[inline(never)]
    fn outside_by_its_kinds(
        &self,
        other: &Schema,
        oracle: &dyn LeafRelations,
        defs: &[Schema],
    ) -> Relation {
        if !matches!(
            self,
            Schema::Union(_)
                | Schema::Intersection(_)
                | Schema::Complement(_)
                | Schema::Instance(_)
        ) {
            return Relation::Unknown;
        }
        let ours = self.at_its_kinds(Polarity::Narrow);
        let theirs = other.at_its_kinds(Polarity::Widen);
        if ours.is_none() && theirs.is_none() {
            return Relation::Unknown;
        }
        let (ours, theirs) = (
            ours.as_ref().unwrap_or(self),
            theirs.as_ref().unwrap_or(other),
        );
        ours.descriptor_contained_in(theirs, oracle, defs)
            .refutation_only()
    }

    /// Whether the rules put this set below the least `other` holds whatever the
    /// predicates under its complements take, each read as taking every value: that set lies
    /// inside `other` [CD24, §2.2].
    ///
    /// The rules ask a predicate of the constants a schema names, and a refinement under a
    /// complement names its base alone with its predicate gone: `Annotated[str, P]` is below
    /// the complement of `Annotated[Literal["a"], R]` where `P` refuses `"a"`, since it is
    /// below that of `Literal["a"]`, whatever `R` takes. A predicate outside every complement
    /// stays as it stands, for the rules to ask: a proof without it is one with it.
    ///
    /// Asked after the difference, which a pair of no callback and no meet is not asked: the
    /// walk that finds a predicate, taken of every open pair, is 1.1% of the relation matrix.
    #[inline(never)]
    fn below_the_least_it_holds(
        &self,
        other: &Schema,
        oracle: &dyn LeafRelations,
        defs: &[Schema],
    ) -> bool {
        let takes_every_value = |atom: Atom<'_>, under_a_complement: bool| {
            let is_a_predicate = matches!(atom, Atom::Constraint(Constraint::Predicate(_)));
            (under_a_complement && is_a_predicate).then_some(Schema::ANYTHING)
        };
        let below = |least: Schema| {
            asked_distributed(|budget| {
                let cx = &mut Cx::asked_further(oracle, defs, budget);
                self.is_subtype_rec(&least, cx).holds()
            })
        };
        other.assigned(&takes_every_value).is_some_and(below)
    }

    /// The pair asked with each goal it reaches read last for a subject that holds a value
    /// and shares none with its supertype, no union: every value of it is outside
    /// [FCB08, §4.1]. The rule for a union reads its branches so
    /// ([`below_the_branches_it_can_meet`](Self::below_the_branches_it_can_meet)), and no
    /// rule for one set does: `tuple[C, int]`, for a class `C` of which no value is built,
    /// below `Annotated[object, MaxLen(1)]`. Two lists of the two share the empty list, so
    /// it is the goal of their items that is read so and not the pair alone.
    ///
    /// Asked last, so a pair another reading decides pays for no meet of the two.
    #[inline(never)]
    fn outside_what_it_shares_nothing_with(
        &self,
        other: &Schema,
        oracle: &dyn LeafRelations,
        defs: &[Schema],
    ) -> Relation {
        if !self.is_made_of_parts() {
            return Relation::Unknown;
        }
        asked_distributed(|budget| {
            let cx = &mut Cx::asked_further(oracle, defs, budget);
            cx.reads = Reads::Apart;
            self.is_subtype_rec(other, cx)
        })
    }

    /// The pair asked a clause at a time: below `nothing`, the subject's emptiness
    /// asked further, and a subject that is a meet holding a union, or a supertype
    /// that is the complement of one, distributed over the union [FCB08, Lem. 6.2].
    /// `Unknown` for any other pair.
    ///
    /// Asked beside the difference and not in its place: a clause refutes a pair as the
    /// rules read it, where the complement of a predicate's refinement or of a constant
    /// that is no whole set leaves the difference's emptiness open.
    fn asked_by_its_clauses(
        &self,
        other: &Schema,
        oracle: &dyn LeafRelations,
        defs: &[Schema],
    ) -> Relation {
        if matches!(other, Schema::Nothing) {
            return Relation::of_difference(self.emptiness_asked_further(oracle, defs))
                .or_else(|| self.holds_a_value_by_its_leaves(oracle, defs));
        }
        let holds_a_union = a_meet_holding_a_union(self)
            || matches!(other, Schema::Complement(inner) if a_meet_holding_a_union(inner));
        if !holds_a_union {
            return Relation::Unknown;
        }
        asked_distributed(|budget| {
            self.is_subtype_rec(other, &mut Cx::asked_further(oracle, defs, budget))
        })
    }

    /// `Fails` where this set, made of parts, holds a value as its leaves are read, the
    /// answer of it below `nothing`. A pair is asked by its leaves
    /// ([`asked_by_its_leaves`](Self::asked_by_its_leaves)) and refuted on the value the
    /// subject holds, so without this asking `dict[str, ~frozenset]` of one entry or more is
    /// outside `int`, of which it holds nothing, and left open below the empty set.
    #[inline(never)]
    fn holds_a_value_by_its_leaves(&self, oracle: &dyn LeafRelations, defs: &[Schema]) -> Relation {
        if !self.is_made_of_parts() {
            return Relation::Unknown;
        }
        asked_distributed(|budget| {
            let cx = &mut Cx::asked_further(oracle, defs, budget);
            cx.reads = Reads::Leaves;
            Relation::of_difference(self.emptiness_on(cx))
        })
    }

    /// Whether the difference of a pair is read empty: `a ⊆ b` is `a ∧ ¬b = ∅`
    /// [FCB08, §4.1]. `is_empty` reads a set in ways the relation does not read a pair --
    /// a complement's members against each other and pushed to their atoms, a meet a clause
    /// of its unions at a time, by the sets as by the rules -- so asked here the two
    /// procedures do not answer one question two ways.
    ///
    /// The subject is asked a member of its union at a time and the supertype a conjunct of
    /// its meet at a time, `(a ∨ b) ∧ ¬(c ∧ d)` being the union of `a ∧ ¬c`, `a ∧ ¬d`,
    /// `b ∧ ¬c` and `b ∧ ¬d` [FCB08, Lem. 6.2] and a union empty where each member is, so
    /// that the unions the emptiness reads a branch at a time are left to the parts.
    ///
    /// Asked last, so a pair another reading decides pays nothing for it, and only where the
    /// difference reads what the pair does not: where a side holds a meet
    /// ([`holds_a_meet`]), of a supertype that may be the universe
    /// ([`may_hold_an_object_of_no_kind`]), whose complement may be empty alone, and of one
    /// a callback stands in that holds a value whatever the callback answers, whose
    /// complement is read at the least it holds ([`Cx::at_the_least`]). Of any other pair the
    /// subject's branches are read at the most they hold ([`below_by_its_branches`]), where
    /// one may be placed so, and the pair last whole ([`Self::is_below_as_it_is_written`]).
    fn below_by_its_difference(
        &self,
        other: &Schema,
        oracle: &dyn LeafRelations,
        defs: &[Schema],
    ) -> bool {
        let reads_more =
            holds_a_meet(self) || holds_a_meet(other) || may_hold_an_object_of_no_kind(other);
        let budget = Budget::new(DECISION_BUDGET);
        let least = Cx::new(oracle, defs, &budget).at_its_bound(other, Polarity::Narrow);
        let holds_some = matches!(&least, Some(least) if *least != Schema::Nothing);
        let may_be_placed = self
            .branches()
            .iter()
            .any(Schema::may_be_placed_past_the_rules);
        (reads_more || holds_some || may_be_placed)
            && self.below_past_the_rules(
                other,
                least.as_ref(),
                [reads_more, holds_some],
                oracle,
                defs,
            )
    }

    /// The branches of this set: a union's members, and any other set alone.
    fn branches(&self) -> &[Schema] {
        match self {
            Schema::Union(members) => members,
            _ => std::slice::from_ref(self),
        }
    }

    /// The readings of [`below_by_its_difference`](Self::below_by_its_difference): the
    /// branches of the subject, the difference, and the pair whole. `least` is the least
    /// `other` holds where that is another set, and `holds_some` whether it holds a value. The
    /// branches are read where the difference `reads_more` than the pair in no way, a meet's
    /// being read by the difference: over 72,000 drawn pairs they answer none beside it.
    ///
    /// Out of line, so a pair none of them is asked of pays for no frame that holds them.
    #[inline(never)]
    fn below_past_the_rules(
        &self,
        other: &Schema,
        least: Option<&Schema>,
        [reads_more, holds_some]: [bool; 2],
        oracle: &dyn LeafRelations,
        defs: &[Schema],
    ) -> bool {
        let clauses = self.branches();
        let at_its_bounds = |clause: &Schema, budget: &Budget| {
            let cx = &mut Cx::asked_further(oracle, defs, budget);
            let most = cx.at_its_bound(clause, Polarity::Widen);
            // The pair as it stands, which every reading before this one was asked of.
            let was_asked = most.is_none() && !holds_some && std::ptr::eq(clause, self);
            !was_asked
                && most
                    .as_ref()
                    .unwrap_or(clause)
                    .is_below_at_the_most(least.unwrap_or(other), cx)
        };
        let conjuncts = match other {
            Schema::Intersection(conjuncts) => &conjuncts[..],
            _ => std::slice::from_ref(other),
        };
        let has_an_empty_difference = |clause: &Schema| {
            conjuncts.iter().all(|conjunct| {
                Schema::meet_within([clause.clone(), conjunct.clone().complement()], defs)
                    .is_empty_with(oracle, defs)
            })
        };
        (!reads_more && below_by_its_branches(clauses, other, &at_its_bounds, oracle, defs))
            || ((reads_more || holds_some)
                && clauses.iter().all(|clause| {
                    asked_distributed(|budget| at_its_bounds(clause, budget))
                        || has_an_empty_difference(clause)
                }))
            || self.below_the_least_it_holds(other, oracle, defs)
            || self.is_below_as_it_is_written(other, least, oracle, defs)
    }

    /// The set representation of the pair, then both deciders asked of its
    /// parts, in the query the rules declined: what follows their decline.
    /// `by_branch` is whether a branch of a union supertype may prove the pair
    /// alone. Last, a string subject's texts put to the walk, which a meet or a
    /// refinement can carry and the shape test reads before the call.
    ///
    /// Out of line, and handed the query rather than what it holds, so the
    /// three public entries above it stay thin and are inlined into a caller's
    /// loop, which `#[inline]` on each asks for: left to the inliner they are
    /// not, and the call costs the decision workload 2% of its instructions,
    /// twice that through a wrapper. The relation's entry asks for it always:
    /// with its second asking beside the first, `#[inline]` alone left it out
    /// of the loop, at 3%.
    #[inline(never)]
    fn decided_by_sets(&self, other: &Schema, cx: &mut Cx<'_>, by_branch: bool) -> Relation {
        let read_alone = self.a_side_with_no_value(other, cx);
        if read_alone != Relation::Unknown {
            return read_alone;
        }
        cx.below_by_the_sets(self, other)
            .or_else(|| self.decided_past_the_whole_pair(other, cx, by_branch))
    }

    /// What follows the set representation of the whole pair: both deciders asked
    /// of its parts. A second asking starts here, the whole pair's reading being
    /// a function of the pair that spends no step, so read again it declines alike.
    fn decided_past_the_whole_pair(
        &self,
        other: &Schema,
        cx: &mut Cx<'_>,
        by_branch: bool,
    ) -> Relation {
        self.decided_by_its_parts(other, cx, by_branch)
            .or_else(|| {
                if by_branch {
                    self.decided_as_respelled(other, cx)
                        .or_else(|| self.split_on_a_set_it_negates(other, cx))
                } else {
                    Relation::Unknown
                }
            })
            .or_else(|| self.decided_by_its_texts(other, cx.oracle))
            .or_else(|| {
                if by_branch {
                    self.decided_by_its_leaves(other, cx, true)
                } else {
                    Relation::Unknown
                }
            })
            .or_else(|| self.decided_by_its_emptiness(other, cx))
    }

    /// Both deciders asked of the parts of a pair, and of what it complements.
    fn decided_by_its_parts(&self, other: &Schema, cx: &mut Cx<'_>, by_branch: bool) -> Relation {
        self.a_plain_value_outside_a_table(other, cx)
            .or_else(|| self.decided_by_parts(other, cx, by_branch))
            .or_else(|| self.inside_what_it_complements(other, cx))
    }

    /// `Holds` where a pair's subject is read empty past every other reading: a product
    /// holding a component read empty, as `is_empty` reads it, is below every set, and so
    /// is a meet whose maps are. Last, since a part's readings spend the query's steps:
    /// asked among the parts, they starved a refutation the respellings reach.
    fn decided_by_its_emptiness(&self, other: &Schema, cx: &mut Cx<'_>) -> Relation {
        Relation::proven(self.a_part_read_empty(cx)).or_else(|| self.below_by_emptiness(other, cx))
    }

    /// `Fails` where a subject of a builtin kind holds a value and every constant of a
    /// table is of another exact type. A literal denotes `{x | type(x) is type(c) and x
    /// == c}`, and a value of a kind is a plain one wherever it holds any: `[]` for a
    /// list of anything, `2` for an integer at or past `2`, equal to whatever subclass
    /// the set also holds. So `list[str]` is outside `Literal[Color.RED]`, and `bool`
    /// outside `Literal[2**63]`, where the sets read no such constant and a class is
    /// not asked: a member of an `IntEnum` is an `int`, and shares no plain one.
    ///
    /// The complement of a table holds such a value too: `None` is outside
    /// `Literal[Color.RED]`, so `~Literal[Color.RED]` is outside `str` on it
    /// ([`plain_kind_beside_a_table`](Self::plain_kind_beside_a_table)).
    #[inline(never)]
    fn a_plain_value_outside_a_table(&self, other: &Schema, cx: &mut Cx<'_>) -> Relation {
        if let Schema::Complement(table) = self {
            return if table.plain_kind_beside_a_table(other, cx) {
                Relation::Fails
            } else {
                Relation::Unknown
            };
        }
        if !matches!(other, Schema::Literal(_) | Schema::Union(_)) {
            return Relation::Unknown;
        }
        let Some(kind) = self.type_tag() else {
            return Relation::Unknown;
        };
        let Some(constants) = literals::literal_constants(other) else {
            return Relation::Unknown;
        };
        // A constant the bindings decline may be of any kind, the subject's
        // among them: only one kinded apart, or of no kind, is beside it.
        if constants
            .iter()
            .any(|constant| match cx.oracle.literal_kind(*constant) {
                Some(of) => of == kind,
                None => !cx.oracle.literal_of_no_kind(*constant),
            })
            || self.verdict_rec(cx) != Verdict::Inhabited
        {
            return Relation::Unknown;
        }
        Relation::Fails
    }

    /// The rules asked once more, a goal they decline read by the sets where
    /// [`Self::a_goal_declined`] reads it.
    ///
    /// The whole pair's set reading stops at what it cannot lower or at a cut,
    /// and it stops for all of the pair: `tuple[bool, R]` below `tuple[Annotated[int,
    /// Lt(8)], R]` holds a reference at one position, and the leaf at the other is
    /// a question the sets answer on their own. Both deciders are sound, so a
    /// part's answer composes through the rules as any other does. A reference on
    /// neither side is cut nowhere, so the reading is the set itself, and a goal
    /// holding one is read where a connective tops it, the cut proving it as it
    /// proves a pair.
    ///
    /// Asked last of a pair everything else declined. A goal the rules decline
    /// is the common case on the way to an answer another rule gives, and asked
    /// of every such goal a lowering cost the relation matrix ninety-six times its
    /// instructions. The rules are asked here and never reach this again, so a
    /// query asks it a fixed number of times, under [`RESPELLING`]'s allowance.
    ///
    /// `read_whole` is that the sets have read this pair, which read alike, so the
    /// goal at the root is not read again: a dict of 4,096 literal keys read it
    /// three times over for one decline.
    #[inline(never)]
    pub(super) fn decided_by_its_leaves(
        &self,
        other: &Schema,
        cx: &Cx<'_>,
        read_whole: bool,
    ) -> Relation {
        if !(self.holds_parts() || other.holds_parts()) {
            return Relation::Unknown;
        }
        let allowance = Budget::new(cx.budget.left().min(respelling()));
        let mut read = cx.within_this_query(&allowance);
        read.reads = Reads::Leaves;
        if read_whole {
            read.read_whole = (core::ptr::from_ref(self), core::ptr::from_ref(other));
        }
        self.is_subtype_rec(other, &mut read)
    }

    /// Whether a goal of this schema's can stand beneath a constructor or a
    /// reference, under the connectives. One that cannot is a leaf itself, whose
    /// whole pair the set reading has read.
    fn holds_parts(&self) -> bool {
        match self {
            Schema::Seq { .. }
            | Schema::Coll { .. }
            | Schema::KeyedMap { .. }
            | Schema::AttrRecord { .. }
            | Schema::Ref(_) => true,
            Schema::Union(members) | Schema::Intersection(members) => {
                members.iter().any(Schema::holds_parts)
            }
            Schema::Complement(inner) => inner.holds_parts(),
            _ => false,
        }
    }

    /// A goal the rules leave open, read by the sets
    /// ([`a_goal_declined`](Self::a_goal_declined)) and then, where the query asks it, for a
    /// subject apart from its supertype
    /// ([`outside_what_it_shares_nothing_with`](Self::outside_what_it_shares_nothing_with)).
    #[inline(never)]
    fn a_goal_left_open(&self, other: &Schema, cx: &mut Cx<'_>) -> Relation {
        let read = self.a_goal_declined(other, cx);
        // A union's refutation is taken as read against the member it came from
        // ([`witnessed`](Self::witnessed)), and this one comes from none. A set of no parts
        // is the sets' to read, which have read it.
        let is_read = matches!(self, Schema::Union(_)) || !self.is_made_of_parts();
        if read != Relation::Unknown || cx.reads != Reads::Apart || is_read {
            return read;
        }
        // The goals of the meet's own emptiness are not read so in turn.
        cx.reads = Reads::Leaves;
        let answer = self.below_the_branches_it_can_meet(std::slice::from_ref(other), true, cx);
        cx.reads = Reads::Apart;
        self.witnessed(answer, cx)
    }

    /// A goal the rules declined: what the sets answer of it where the query reads
    /// its leaves, charged [`LEAF_READING`] steps, since no step counts a lowering.
    /// A difference the sets read inhabited holds the value a refutation stands
    /// on, so no witness is asked of it. Out of line, as a declined goal is the
    /// path this is on: the rules' answers read one test.
    ///
    /// **A goal holding a reference is read where a connective tops one side.**
    /// The rules read a meet member by member and a union branch by branch, where
    /// the sets read the normal form, every union distributed [FCB08, Def. 4.1].
    /// So `list[int] & (list[bool] | ~list[int | str]) & J` is below
    /// `list[bool]` on the clause `list[int] & ~list[int | str]` being empty,
    /// which no member and no branch says alone: the complement is of no member
    /// and of no whole kind. The sets cut the reference once and prove through
    /// the cut [AC93, §3.4]. A goal topped by a constructor or a reference is the
    /// rules' to take apart, into goals of its parts, each read here where it
    /// declines, and a pair of references is decided on their trail: read whole,
    /// such goals cost two lists of lists around a back edge, a hundred deep, seven
    /// times the query's time and answer nothing
    /// (`a_second_asking_does_not_read_the_whole_pair_again`).
    ///
    /// Read once a question and held ([`Pairs`]), and charged each time it is asked,
    /// so the memo spares no step: a query relating two recursions over lists of patterns
    /// asked the sets of 8 pairs 346 times. A goal holding a reference draws on the query's
    /// pool, so what it leaves open is held for that query alone.
    fn a_goal_declined(&self, other: &Schema, cx: &mut Cx<'_>) -> Relation {
        let connective = |schema: &Schema| {
            matches!(
                schema,
                Schema::Intersection(_) | Schema::Union(_) | Schema::Complement(_)
            )
        };
        if !cx.reads_leaves()
            || (core::ptr::eq(self, cx.read_whole.0) && core::ptr::eq(other, cx.read_whole.1))
            || (!connective(self)
                && !connective(other)
                && (self.has_reference() || other.has_reference()))
        {
            return Relation::Unknown;
        }
        if !spend_at_once(cx.budget, LEAF_READING) {
            a_bound_is_met();
            return Relation::Unknown;
        }
        if !(self.has_reference() || other.has_reference()) {
            return cx.below_by_the_sets(self, other);
        }
        let query = cx.query();
        cx.read_as_a_pair(self, other, query, || {
            let left = match GOALS_POOL.get() {
                (owner, left) if owner == query => left,
                _ => GOALS_WORK,
            };
            if left == 0 {
                a_bound_is_met();
                return None;
            }
            let share = a_goal_s_share(left);
            let (answer, kept) = budget::pooled(share, || {
                self.descriptor_contained_in(other, cx.oracle, cx.defs)
            });
            GOALS_POOL.set((query, left - (share - kept)));
            Some(answer)
        })
    }

    /// A side proved empty settles the pair without the difference. A supertype with
    /// no value is the bottom, so the pair is the subject's own emptiness: the dual of
    /// [BBC+26, (uninhabited)]. The complement of a set with no value is every value
    /// [FCB08, Def. 4.1], so the pair is the universe's. A reference is what no reading
    /// of the pair sees through: `μt. attr{y: t}` holds no finite value, `is_empty` says
    /// so at once, and the difference the set reading builds of `str` against it is read
    /// as holding values both ways, to a depth that doubles. A schema with no reference
    /// is read by the sets, with nothing cut, so it is not asked. `Unknown` where the
    /// other side is undecided, which leaves the pair to the readings after this one:
    /// answered here, an undecided subject lost a hundred answers in 72,000 drawn pairs.
    #[inline(never)]
    fn a_side_with_no_value(&self, other: &Schema, cx: &mut Cx<'_>) -> Relation {
        let no_value = |schema: &Schema, cx: &Cx<'_>| {
            matches!(
                schema,
                Schema::Ref(_) | Schema::AttrRecord { .. } | Schema::KeyedMap { .. }
            ) && !schema.holds_a_value_shallowly()
                && schema.has_reference()
                && schema.is_empty_with(cx.oracle, cx.defs)
        };
        if no_value(other, cx) {
            return self
                .is_subtype_rec(&Schema::Nothing, cx)
                .or_else(|| self.descriptor_contained_in(&Schema::Nothing, cx.oracle, cx.defs));
        }
        if let Schema::Complement(inner) = self
            && no_value(inner, cx)
        {
            return Schema::ANYTHING.is_subtype_rec(other, cx);
        }
        Relation::Unknown
    }

    /// The two lattice bounds read once more, each under an emptiness query of its
    /// own, where every decider declined with the query's steps spent: an empty
    /// subject is below every set [BBC+26, (uninhabited)], and a subject below a
    /// complement is one sharing no value with its inner set [FCB08, §4.1]. The
    /// rules read both as they descend, under the query's steps, and a pair they
    /// spent every step on reaches the bounds with none left; `is_empty` asked of
    /// the same terms with steps of its own proves them, so the relation and the
    /// emptiness reading do not answer one question two ways. A query with steps
    /// left has asked the bounds already, and the readings asked again there cost a
    /// fifth of the relation matrix for nothing.
    #[inline(never)]
    fn below_by_emptiness(&self, other: &Schema, cx: &Cx<'_>) -> Relation {
        if cx.budget.left() > 0 {
            return Relation::Unknown;
        }
        if self.is_empty_with(cx.oracle, cx.defs) {
            return Relation::Holds;
        }
        match other {
            Schema::Complement(inner) => Relation::proven(
                Schema::meet_within([self.clone(), (**inner).clone()], cx.defs)
                    .is_empty_with(cx.oracle, cx.defs),
            ),
            _ => Relation::Unknown,
        }
    }

    /// The pair asked in the spellings the Boolean algebra gives it, where
    /// every decider declined it as written.
    ///
    /// `a ⊆ b` is `a ∧ ¬b = ∅` [FCB08, §4.1], so a difference holding every
    /// value of some kind refutes the pair: a kind the subject holds whole and
    /// the supertype holds none of. The rules read that for the universe and a
    /// complement alone (`spills_a_kind`), since a walk on every pair costs the
    /// pairs that never need it; here it is read for any subject, once the
    /// rules have declined. Against a complement the difference of `a ⊆ ¬c` is
    /// the meet `a ∧ c`, asked by the rules as a subject of its own, and the
    /// pair is `c ⊆ ¬a`, asked from its other side. Where both decline, the
    /// meet is read empty as `is_empty` reads a set (`empty_under`): a union a
    /// member at a time, each by the rules and by the set representation, so
    /// `anything ⊆ ¬s` is proved where `s` is read empty within these steps,
    /// where the rules alone stop at a member only the set representation
    /// empties.
    /// Against a union holding
    /// complements the difference is the same meet with the union's other
    /// members subtracted: `a ⊆ b ∨ ¬c` is `(a ∧ c) ∧ ¬b = ∅`, which is `a ∧ c
    /// ⊆ b`, exactly -- `anything ⊆ ¬dict ∨ x` asks whether `dict ⊆ x` -- where
    /// `c` denotes a set: the identity is excluded middle on `c`, which a
    /// predicate answering two calls apart does not obey, so `anything ⊆ p ∨ ¬p`
    /// is not `p ⊆ p` (`denotes_a_set_within`). Both are
    /// goals over the query's signed subterms, so the goals stay in the
    /// closure the budget is argued over. The difference against any other
    /// supertype is a meet the constructors build on every pair that declines,
    /// which the relation matrix pays a seventh of its instructions for, and is
    /// not asked.
    ///
    /// A meet against a meet is asked as the two together: `a ⊆ b` with
    /// `a ∧ b = ∅` holds only where `a` is empty, so a subject the rules find a
    /// value of is refuted where the meet of the two is proved empty. No rule
    /// reads the two together -- a meet subject is placed by its members and a
    /// meet supertype is asked a member at a time -- and two guarded records
    /// told apart by a tag are that pair.
    ///
    /// The rules asked again decline as dearly as they did, so they share
    /// [`RESPELLING`] steps of what the query has left rather than all of it.
    pub(super) fn decided_as_respelled(&self, other: &Schema, cx: &Cx<'_>) -> Relation {
        if readings::spills_a_kind_into(self, other, cx) {
            return Relation::Fails;
        }
        let meets = matches!(
            (self, other),
            (Schema::Intersection(_), Schema::Intersection(_))
        );
        // The dict kind's top is the complement of its complement, `K = ¬¬K`,
        // and is asked as a complement member is: `a ⊆ b ∨ K` is `a ∧ ¬K ⊆ b`
        // [FCB08, §4.1]. The kinds the kind walk reads whole are settled by the
        // cover reading already, and this one it does not read.
        let negates = match other {
            Schema::Complement(_) => true,
            Schema::Union(members) => flat_members(members)
                .any(|member| matches!(member, Schema::Complement(_)) || the_dicts_top(member)),
            _ => false,
        };
        // A subject below a table of constants is one whose meet with the
        // table's complement holds no value, `a ⊆ T` being `a ∧ ¬T = ∅`
        // [FCB08, §4.1], read as `is_empty` reads that meet, so the two answer
        // alike where no oracle kinds the constants: `None ∧ (int ∪ 1)` meets
        // `¬1` in nothing and is below `1`.
        if finite_set(other).is_some() {
            let difference =
                Schema::meet_within([self.clone(), other.clone().complement()], cx.defs);
            let allowance = Budget::new(cx.budget.left().min(respelling()));
            let part = &mut cx.within_this_query(&allowance);
            if difference.empty_under(part)
                || (matches!(difference, Schema::Intersection(_))
                    && difference.below_the_set_it_complements(part).holds())
            {
                return Relation::Holds;
            }
        }
        if matches!(other, Schema::Nothing) {
            return match self {
                Schema::Intersection(_) => self.below_the_set_it_complements(cx),
                Schema::Complement(_) => self.complement_of_the_universe(cx),
                _ => Relation::Unknown,
            };
        }
        // The relation's two lattice bounds read those readings too: a meet or
        // a complement they read empty is below every supertype
        // [BBC+26, (uninhabited)], and a subject below a complement is asked
        // through its meet with the inner set (below), so `is_empty` and the
        // relation answer alike.
        if (matches!(self, Schema::Intersection(_))
            && self.below_the_set_it_complements(cx).holds())
            || (matches!(self, Schema::Complement(_))
                && self.complement_of_the_universe(cx).holds())
        {
            return Relation::Holds;
        }
        if !meets && !negates {
            return Relation::Unknown;
        }
        let allowance = Budget::new(cx.budget.left().min(respelling()));
        let cx = &mut cx.within_this_query(&allowance);
        if let Schema::Union(members) = other {
            let (complements, rest): (Vec<&Schema>, Vec<&Schema>) = flat_members(members)
                .partition(|member| {
                    matches!(member, Schema::Complement(inner)
                        if cx.denotes_a_set(inner))
                        || the_dicts_top(member)
                });
            if complements.is_empty() {
                return Relation::Unknown;
            }
            let inners = complements.into_iter().map(|member| match member {
                Schema::Complement(inner) => (**inner).clone(),
                top => top.clone().complement(),
            });
            let narrowed =
                Schema::meet_within(core::iter::once(self.clone()).chain(inners), cx.defs);
            let rest = Schema::union_within(rest.into_iter().cloned(), cx.defs);
            // Then as the difference itself [FCB08, §4.1], read as `is_empty` reads
            // it, which empties a member of the subject where the rules decline the
            // meet below the rest. That reading folds no predicate's complement, so
            // a predicate in the union is no excluded middle here either.
            return narrowed.is_subtype_rec(&rest, cx).or_else(|| {
                let difference =
                    Schema::meet_within([self.clone(), other.clone().complement()], cx.defs);
                Relation::proven(difference.empty_under(cx))
            });
        }
        let Schema::Complement(inner) = other else {
            let disjoint = Schema::meet_within([self.clone(), other.clone()], cx.defs)
                .is_empty_rec(cx)
                && self.verdict_rec(cx) == Verdict::Inhabited;
            return if disjoint {
                Relation::Fails
            } else {
                Relation::Unknown
            };
        };
        let meet = Schema::meet_within([self.clone(), (**inner).clone()], cx.defs);
        meet.is_subtype_rec(&Schema::Nothing, cx)
            .or_else(|| inner.is_subtype_rec(&self.clone().complement(), cx))
            .or_else(|| Relation::proven(meet.empty_under(cx)))
            .or_else(|| meet.below_the_set_it_complements(cx))
            .or_else(|| {
                Relation::proven(
                    matches!(meet, Schema::Union(_)) && meet.read_as_a_relation_empty(cx),
                )
            })
    }

    /// The pair asked of the subject split on a set the supertype holds under a
    /// complement.
    ///
    /// `U ⊆ T` holds exactly where `U ∧ C ⊆ T` and `U ∧ ¬C ⊆ T` both do, `C` any
    /// set: a decision tree's node over `C` is `(C ∧ B+) ∨ (¬C ∧ B−)`
    /// [LN26, §3.1, Def. 3.3], so `U` is the union of its two halves, and a union
    /// is below `T` exactly where each member is [FCB08, Def. 4.1]. It is the split a
    /// normal form makes on every atom, made here on one, the step a binary
    /// decision diagram is built from, and it is made on a `C` the supertype holds
    /// under a complement, as a member or a conjunct of one, so that one half
    /// meets `C` and the other `¬C`: `J ⊆ Y ∪ (J ∧ ¬Y)` holds for every `Y`, and
    /// is what JSON Schema means by `anyOf [Y, not Y]`, `J` the JSON
    /// values. Either half refuted refutes the pair, since each is a part of `U`.
    /// `C` must denote a set: a predicate answering two calls apart obeys no
    /// excluded middle. Both goals are meets of signed subterms, so they stay
    /// among the normal forms over the atoms the pair holds [FCB08, §6.9], asked of the
    /// rules and the set representation for every set first, and only where none
    /// decided there of their parts ([`decided_by_parts`](Self::decided_by_parts)):
    /// a union supertype narrowed to the branches the half meets, a meet one
    /// conjunct at a time. Not of the respellings, which would ask a half below
    /// the complement of another and so past the closure; a half already holding
    /// `C` or `¬C` is not split on it again. A supertype that is itself `¬C` is
    /// not split: its halves ask the pair again.
    #[inline(never)]
    fn split_on_a_set_it_negates(&self, other: &Schema, cx: &mut Cx<'_>) -> Relation {
        fn read<'a>(schema: &'a Schema, out: &mut Vec<&'a Schema>) {
            if let Schema::Complement(inner) = schema {
                out.push(inner);
            }
        }
        if SPLITTING.with(Cell::get) {
            return Relation::Unknown;
        }
        let mut negated: Vec<&Schema> = Vec::new();
        match other {
            Schema::Union(members) | Schema::Intersection(members) => {
                for member in members.iter() {
                    read(member, &mut negated);
                    if let Schema::Intersection(conjuncts) = member {
                        for conjunct in conjuncts.iter() {
                            read(conjunct, &mut negated);
                        }
                    }
                }
            }
            _ => {}
        }
        let held = |set: &Schema| match self {
            Schema::Intersection(members) => members.iter().any(|member| {
                member == set
                    || matches!(member, Schema::Complement(inner) if inner.as_ref() == set)
            }),
            subject => subject == set,
        };
        negated.retain(|set| !held(set) && cx.denotes_a_set(set));
        negated.truncate(SPLITS);
        let allowance = Budget::new(cx.budget.left().min(respelling()));
        let cx = &mut cx.within_this_query(&allowance);
        // Every set's halves are asked of the rules and the set representation
        // first, and of their parts only where none decided: a half the parts
        // decline spends what a later set's halves prove with.
        for by_parts in [false, true] {
            for set in &negated {
                let mut halves = [(*set).clone(), (*set).clone().complement()]
                    .into_iter()
                    .map(|side| {
                        let half = Schema::meet_within([self.clone(), side], cx.defs);
                        half.is_subtype_rec(other, cx)
                            .or_else(|| cx.below_by_the_sets(&half, other))
                            .or_else(|| {
                                if by_parts {
                                    half.decided_by_parts(other, cx, true)
                                } else {
                                    Relation::Unknown
                                }
                            })
                    });
                SPLITTING.with(|splitting| splitting.set(true));
                let answer = Relation::all(&mut halves);
                SPLITTING.with(|splitting| splitting.set(false));
                if answer != Relation::Unknown {
                    return answer;
                }
            }
        }
        Relation::Unknown
    }

    /// A subject the set representation places inside `c`, against `¬c`.
    ///
    /// `a ⊆ ¬c` is `a ∧ c = ∅` [FCB08, §4.1], and `a ⊆ c` makes that meet `a`
    /// itself, so the pair holds exactly where `a` is empty and is refuted on any
    /// value of `a`. The rules' complement arm reads this from their own proof of
    /// `a ⊆ c`; this asks `a ⊆ c` as the relation does past them, the set
    /// representation and the readings after it, under the respelling's
    /// allowance: a constant record below a record of patterns over the JSON
    /// values, the set under a `not` of JSON Schema's, is proved
    /// there and declined by the rules. The goal is a pair of subterms.
    #[inline(never)]
    fn inside_what_it_complements(&self, other: &Schema, cx: &mut Cx<'_>) -> Relation {
        let Schema::Complement(inner) = other else {
            return Relation::Unknown;
        };
        let allowance = Budget::new(cx.budget.left().min(respelling()));
        let inside = {
            let cx = &mut cx.within_this_query(&allowance);
            self.is_subtype_rec(inner, cx)
                .or_else(|| self.decided_by_sets(inner, cx, true))
        };
        if inside.holds() {
            Relation::of_mismatch(self.verdict_rec(cx))
        } else {
            Relation::Unknown
        }
    }

    /// The pair asked of its parts, where both deciders declined it whole.
    ///
    /// A union subject is below a supertype where each member is, and outside
    /// it where one member is [BBC+26, (anyOf-l)], so each member is asked as
    /// a pair of its own, by both deciders and by every reading past them
    /// ([`decided_past_the_whole_pair`](Self::decided_past_the_whole_pair)):
    /// a word is outside a float step by its kind, which a member's own parts do
    /// not read. The rules
    /// distribute the union already; what this adds is the set representation
    /// asked of one member, where asked of the whole pair it is refused past
    /// its node bound: a union of seven tagged records against seven decides a
    /// record at a time.
    ///
    /// A union supertype is narrowed to the branches the subject shares a
    /// value with, as `below_a_union` narrows it, and the narrowed pair asked
    /// whole: a branch sharing no value with the subject decides nothing about
    /// the inclusion. That takes a reference out of a pair the set
    /// representation could otherwise only prove: `str` against a fixpoint of
    /// lists beside a pattern is the pattern's question alone, refuted at a
    /// string the pattern refuses. Where nothing narrows, a branch the set
    /// representation places the subject in proves the pair
    /// [BBC+26, (anyOf-r)], and a branch the rules refuted the subject below at
    /// the root is not lowered: both deciders are sound, so a containment the
    /// rules refuted is one the set representation never proves
    /// ([`Cx::refuted_at_the_root`]) -- for a subject that is not a member of a
    /// union being asked, since a union against a union would lower every
    /// member against every branch: two hundred patterns against two hundred
    /// spend three seconds that way, and decide nothing. A branch of one
    /// constant is not asked: it holds the subject only where the subject is that one
    /// value, and a subject of one value is inside every branch it shares the
    /// value with, so narrowing leaves that constant alone or beside branches
    /// that hold the subject too. Asked a constant at a time, a table lowers
    /// the subject once a constant: a millisecond each for a pattern of a
    /// thousand words, and a table of a thousand names decides nothing for it.
    ///
    /// A meet supertype is above a subject where each member is, and refuted
    /// where one member is, a meet being the intersection of its members'
    /// sets [FCB08, Def. 4.1], in Kleene's strong conjunction: a member refuted
    /// by either decider refutes the meet beside a member neither reads. The
    /// rules ask each member already, by their own readings alone, and what
    /// they answered at the root is read back ([`Cx::held_below`]); what this
    /// adds is the set representation asked of one member, where a member that
    /// runs a callback -- a predicate, a class whose `isinstance` is code --
    /// refuses the whole meet a lowering: `int` is outside `Ge(0)` at `-1`, and
    /// so outside `Ge(0)` met with a predicate. A meet of sets is read a member
    /// at a time too: the whole reading declines where one member's recursion
    /// stops it, and that member alone may be refuted, as `list[int]` is outside
    /// `complement(list[J]) | Annotated[list, MaxLen(2)]` met with the JSON values
    /// `J`.
    ///
    /// A record against a record is asked a shared field at a time by the set
    /// representation, which the pair is past the node bound of where it is
    /// wide: a field refuted refutes the record on a subject that holds a
    /// value ([`a_shared_field_refuted_by_the_sets`]).
    ///
    /// The parts are asked in the query, so the rules' work stays bounded by
    /// its budget in total, and the lowerings are one per member, per
    /// narrowing, per shared field and per branch of the one subject that is
    /// not a constant, each under its own bounds. They are asked only while the
    /// query has a step left: the lowerings are counted by no step, and a pair
    /// the rules spent the budget on is a pair wide enough that reading it a
    /// part at a time costs its width in lowerings.
    fn decided_by_parts(&self, other: &Schema, cx: &mut Cx<'_>, by_branch: bool) -> Relation {
        // A query whose steps the pair spent asks no part. A part is a reading
        // of the set representation, which no step counts, and a pair the
        // rules spent every step on has as many parts as members and
        // branches: a union of four thousand records against another, or a
        // tuple against its two thousand corners, read a part at a time cost
        // seventy times what the decline did and answered nothing more.
        if cx.budget.left() == 0 {
            a_bound_is_met();
            return Relation::Unknown;
        }
        // `¬a ⊆ ¬b` is `b ⊆ a` [FCB08, §4.1], whose parts the rules' contravariant
        // arm does not ask.
        if let (Schema::Complement(a), Schema::Complement(b)) = (self, other) {
            return b.decided_by_parts(a, cx, by_branch);
        }
        // A mapping of words under a length counting each is below its record,
        // and holds the record's plain values: a proof through the record stands,
        // and so does the record's value against the empty set. Any other
        // refutation through it may stand on a key that reads a field and not a
        // `Literal`, and proves nothing of the mapping.
        if matches!(self, Schema::Refine { .. })
            && let Some(record) = records::the_record_a_count_requires(self, cx)
        {
            return if matches!(other, Schema::Nothing) {
                Relation::of_mismatch(record.verdict_rec(cx))
            } else {
                record.is_subtype_rec(other, cx).proof_only()
            };
        }
        if let Schema::Union(members) = self {
            // The supertype is every member's, so it is lowered once: where it
            // refuses, every member's pair refuses on it, after a build of the
            // member and of the supertype up to its bound -- a millisecond a
            // member for sixty-four patterns. An empty member is below it all
            // the same, which is the one answer such a pair gives.
            let (read, side) = other.read_as_a_supertype();
            let lowers = lower_unfolded(read, cx.defs, side, cx.oracle).is_some();
            // What the rules answered of each member at the root is read back
            // rather than asked again ([`Schema::each_member_below_at_the_root`]).
            let held = cx.held_below(other, members);
            return Relation::all(members.iter().enumerate().map(|(at, member)| {
                match held {
                    Some(held) => Relation::proven(held >> at & 1 == 1),
                    None => member.is_subtype_rec(other, cx),
                }
                .or_else(|| {
                    if lowers {
                        cx.below_by_the_sets(member, other)
                    } else {
                        Relation::proven(member.holds_no_value(cx))
                    }
                })
                .or_else(|| member.decided_past_the_whole_pair(other, cx, by_branch))
            }));
        }
        if let (
            Schema::KeyedMap {
                fields: fa,
                defaults: da,
            },
            Schema::KeyedMap {
                fields: fb,
                defaults: db,
            },
        ) = (self, other)
        {
            if a_shared_field_refuted_by_the_sets(fa, fb, cx) {
                return Relation::of_mismatch(self.verdict_rec(cx));
            }
            return a_map_below_its_clauses_the_subject_spells(fa, da, fb, db, self, cx);
        }
        if let Schema::Intersection(members) = other {
            let held = cx.held_below(self, members);
            return Relation::all(members.iter().enumerate().map(|(at, member)| {
                match held {
                    Some(held) => Relation::proven(held >> at & 1 == 1),
                    None => self.is_subtype_rec(member, cx),
                }
                .or_else(|| cx.below_by_the_sets(self, member))
                .or_else(|| self.inside_what_it_complements(member, cx))
            }));
        }
        let Schema::Union(branches) = other else {
            return Relation::Unknown;
        };
        let met: Vec<Schema> = branches
            .iter()
            .filter(|branch| !self.shares_no_value_with(branch, cx))
            .cloned()
            .collect();
        if met.len() == branches.len() {
            // What the rules refuted of each branch at the root is read back
            // ([`Schema::below_a_union`]): a containment the rules refuted is
            // one the set representation, sound as they are, never proves. A
            // union past what the root keeps is asked here, which spends a step
            // where a reading of the sets rebuilds the subject: 512 frozensets
            // of a literal read 512 lowerings of 513 nodes.
            let refuted = cx.refuted_at_the_root(self, branches);
            let kept = branches.len() <= MEMBERS_HELD;
            return Relation::proven(
                by_branch
                    && branches
                        .iter()
                        .enumerate()
                        .filter(|&(at, branch)| {
                            !matches!(branch, Schema::Literal(_))
                                && (!kept || refuted >> at & 1 == 0)
                        })
                        .any(|(_, branch)| {
                            (kept || self.is_subtype_rec(branch, cx) != Relation::Fails)
                                && cx.below_by_the_sets(self, branch).holds()
                        }),
            );
        }
        let narrowed = Schema::union(met);
        self.is_subtype_rec(&narrowed, cx)
            .or_else(|| self.decided_by_sets(&narrowed, cx, by_branch))
    }

    /// The three-valued subtyping answer under an oracle, the definitions, and a
    /// work budget the caller owns.
    ///
    /// The structural procedure alone: the descriptor's own reading is a second
    /// decider the public relation asks after this one. Held here so a test can
    /// count what the rules decline rather than reading `false` for both halves
    /// of the conservative contract.
    #[cfg(test)]
    pub(crate) fn subtype_relation(
        &self,
        other: &Schema,
        oracle: &dyn LeafRelations,
        defs: &[Schema],
        budget: &Budget,
    ) -> Relation {
        self.is_subtype_rec(other, &mut Cx::new(oracle, defs, budget))
    }

    /// Whether this schema has a value by its own shape, read without descent.
    ///
    /// The witness guard runs on every refutation and at every level of one, so
    /// the shapes whose inhabitance is their own form answer here rather than
    /// through the general fold: a scalar atom is a value, a container that
    /// admits an empty one has that value whatever its elements say -- a map
    /// with no required field holds the empty dict [Cas23, fn. 11] -- and a
    /// union has one where a member does. `false` is "not seen from here" and
    /// costs the descent, never an answer -- and `laws.rs` holds this to the
    /// fold in the direction it claims.
    pub(crate) fn holds_a_value_shallowly(&self) -> bool {
        match self {
            Schema::Anything(_)
            | Schema::Bool
            | Schema::Int
            | Schema::Float
            | Schema::Str
            | Schema::Bytes
            | Schema::NoneType
            | Schema::Coll { .. } => true,
            Schema::Seq { shape, .. } => shape.prefix.is_empty(),
            // A map atom with no label required is empty only where its
            // default meets a wanted constraint in nothing, and an atom built
            // from a schema wants none [Cas23, (11)].
            Schema::KeyedMap { fields, .. } => fields.iter().all(|f| !f.required),
            Schema::Union(members) => members.iter().any(Schema::holds_a_value_shallowly),
            _ => false,
        }
    }

    /// Whether the schema shows a value at a glance: by its own shape, as a kind or
    /// an empty container is one, or as a record each of whose required fields shows
    /// one so, since a record is empty only where a required label is
    /// [Cas23, (11)].
    ///
    /// `true` is a value the set holds, so the schema is below no empty one.
    /// `false` says nothing. The question a caller asks before a decision that
    /// builds its budget and its goals to say the same: one level of the schema is
    /// read and no more, so its cost is the width of that level.
    #[must_use]
    pub fn shows_a_value(&self) -> bool {
        match self {
            Schema::KeyedMap { fields, .. } => fields
                .iter()
                .all(|field| !field.required || field.schema.holds_a_value_shallowly()),
            schema => schema.holds_a_value_shallowly(),
        }
    }

    /// One rule's answer about this subject, with a refutation believed only
    /// where the subject has a value to stand on.
    ///
    /// Every refutation the rules reach is a mismatch of shapes: a value of the
    /// subject the other schema rejects. A subject with no value is below every
    /// schema [BBC+26, (uninhabited)] and has no such value, so the reading is
    /// what turns a mismatch into a claim -- and it is taken about the subject
    /// of *this* comparison, at every level, because a composition carries a
    /// part's refutation up and the part is a subject of its own. A list of an
    /// empty element is the empty list and is below a list of anything; the
    /// mismatch its element reports is about no value.
    ///
    /// A union's refutation is read already. The rules refute a union only
    /// through a member, whose refutation was read against the member at its
    /// own level, through its exact regions, or through a constant it lists,
    /// and each of those is a value the union holds. Reading its emptiness
    /// again stops at the first member that reading cannot prove empty, which
    /// need not be the member refuted: a union of a pattern and a fixpoint
    /// holding `None` is refuted below the empty set by `None`, and the pattern
    /// read first is unknown to it.
    ///
    /// It costs the *proving* half of the decision surface 1.4%, measured by
    /// disabling it: sixteen instructions per query that never refutes, which
    /// is the price of reading a refutation honestly on the queries that do.
    #[expect(
        clippy::inline_always,
        reason = "measured: a call of its own reads 8% more instructions over the goals the \
                  rules decide, and a second caller is enough for the compiler to make it one"
    )]
    #[inline(always)]
    fn witnessed(&self, answer: Relation, cx: &mut Cx<'_>) -> Relation {
        if answer == Relation::Fails {
            if self.holds_a_value_shallowly()
                || matches!(self, Schema::Union(_))
                || self.holds_a_kind_whole(cx)
                || a_pattern_holds_a_word(self)
            {
                return answer;
            }
            let verdict = match self.verdict_rec(cx) {
                Verdict::Unknown => self.verdict_as_one_container(cx),
                verdict => verdict,
            };
            if verdict == Verdict::Unknown && cx.reads_leaves() {
                return self.a_meet_read_by_its_member(cx);
            }
            return Relation::of_mismatch(verdict);
        }
        answer
    }

    /// A meet of sequences read as the one sequence of its items' meet, where the meet's
    /// own reading leaves its emptiness open: the one sequence is the meet's set, an
    /// `allOf` of arrays being one array of the items' meet [HSHP20, §4.2]
    /// ([`readings::a_meet_of_sequences_as_one`]), and a meet of sets or of mappings of
    /// one clause is read alike ([`readings::a_meet_of_containers_as_one`]). A
    /// refutation the one container reaches ([`one_container_below`])
    /// stands on a value of it: `set[str] & Annotated[set[Any], MinLen(1)]` reads as
    /// neither empty nor inhabited as written, and its one set holds `{""}`.
    ///
    /// Read as a respelled meet is asked ([`a_meet_respelled_below`]): inside another's
    /// question with its steps, and outside one under an allowance of its own and on a
    /// trail of its own, so its verdict rests on no hypothesis of the query's. Read with
    /// the query's steps, it starved a refutation the readings after it reach.
    ///
    /// In a question's asking by leaves the meet is read first less the members another is
    /// below ([`a_meet_without_what_a_member_implies`]). It is read here and not by the
    /// emptiness beside it: a call from there to the relation's recursion takes the rules
    /// out of line in every goal, 7.3% of the rules workload's instructions. A meet no one
    /// container is, beside the complement of a union or of a meet, is empty where it is
    /// below `nothing` read by those ([`a_meet_read_by_its_complements_below`]), and holds a
    /// value where it is not.
    #[inline(never)]
    pub(super) fn verdict_as_one_container(&self, cx: &mut Cx<'_>) -> Verdict {
        let Schema::Intersection(members) = self else {
            return Verdict::Unknown;
        };
        let fewer = a_meet_without_what_a_member_implies(members, cx)
            .map_or(Verdict::Unknown, |fewer| fewer.verdict_rec(cx));
        if fewer != Verdict::Unknown {
            return fewer;
        }
        let Some(one) = readings::a_meet_as_one_container(members, cx) else {
            return match a_meet_read_by_its_complements_below(members, &Schema::Nothing, cx) {
                Relation::Holds => Verdict::Empty,
                Relation::Fails => Verdict::Inhabited,
                Relation::Unknown => Verdict::Unknown,
            };
        };
        let query = cx.query();
        if NARROWING.with(Cell::get) == query || cx.is_asked_by_leaves() {
            return one.verdict_rec(cx);
        }
        let allowance = Budget::new(cx.budget.left().min(respelling()));
        let _open = Narrowing::open(query);
        one.verdict_rec(&mut cx.within_this_query(&allowance))
    }

    /// A meet read as one of its members holds what that member holds, where the
    /// meet's own reading leaves it open: a class is no value of `str | C` by the
    /// meet's verdict, and is a value of `C`.
    #[inline(never)]
    fn a_meet_read_by_its_member(&self, cx: &mut Cx<'_>) -> Relation {
        if let Schema::Intersection(members) = self
            && let Some(member) = the_member_that_is_the_meet(members, cx)
        {
            return Relation::of_mismatch(member.verdict_rec(cx));
        }
        Relation::Unknown
    }

    /// Whether this schema is a complement holding every value of a kind,
    /// which its inner schema holds none of: every kind is inhabited, so such a
    /// complement has a value to stand a refutation on.
    ///
    /// Read here, for the subject of a refutation, and not by emptiness: a
    /// complement read inhabited inside a record or a meet lets refutations
    /// stand that the union rule then narrows on, and that work starves a
    /// proof elsewhere in the query -- a guarded meet against its own split
    /// spends 835,074 of the budget's million steps without the reading and
    /// runs out with it.
    #[inline]
    fn holds_a_kind_whole(&self, cx: &Cx<'_>) -> bool {
        matches!(self, Schema::Complement(inner) if inner.misses_a_kind(cx))
    }

    /// The rules' answer about this pair, with every refutation read against
    /// the subject it is about. See [`witnessed`](Self::witnessed).
    fn is_subtype_rec(&self, other: &Schema, cx: &mut Cx<'_>) -> Relation {
        if cx.holds_goals() && self.is_looked_up(other, cx) {
            return self.goal_held(other, cx);
        }
        // Every goal the recursion is asked reaches this, and reaches it after
        // the caches that answer a repeat without asking -- which is what makes
        // the count below a count of goals the procedure really re-derives.
        #[cfg(test)]
        goal_tests::goals::record(self, other);
        let answer = self.subtype_by_rules(other, cx);
        if answer == Relation::Unknown {
            return self.a_goal_left_open(other, cx);
        }
        self.witnessed(answer, cx)
    }

    /// The rules' answer before the witness reads it: reflexivity, the scalar
    /// fragment, a goal already on the trail assumed to hold [AC93, §1.5], and
    /// the rules below for the rest.
    fn subtype_by_rules(&self, other: &Schema, cx: &mut Cx<'_>) -> Relation {
        // Reflexivity, by identity and then by structure. The checks below are
        // ordered by what they cost, and each answers the whole query on its
        // own, so a cheaper one never hides a verdict a later one would reach.
        // Both come before the budget: they read the two terms, and a
        // reflexive pair refused for want of a step is an answer lost to the
        // work of rules that have nothing to say about it. The discriminants
        // are compared inline first, so a pair of two shapes -- most pairs --
        // pays no call: asked bare, the comparison cost the matrix and the
        // rules corpus 1.2% each, and guarded it costs neither anything.
        if core::ptr::eq(self, other)
            || (core::mem::discriminant(self) == core::mem::discriminant(other) && self == other)
        {
            return Relation::Holds;
        }
        // Bound the total work: the distribution rules below can demand effort
        // exponential in the schema depth, so once the shared budget is spent the
        // decision answers `Unknown` rather than running unbounded. A real
        // annotation decides in a few steps; only an adversarial schema reaches
        // the ceiling.
        if !spend(cx.budget) {
            // The work bound stopping a descent proves nothing about the pair,
            // except what the terms place on their own, which costs no step.
            return Relation::proven(placed_by_membership(self, other));
        }
        // Scalar fragment: exact via the region partition. Subtyping there is
        // set inclusion between the two region sets, and nothing else. A
        // non-scalar node yields `Unknown` from its own discriminant, so this
        // costs one match off the fragment.
        //
        // The subtype's own regions are read only once the supertype's are
        // known. Reading a region set is one match on an atom and a fold over
        // every member of a union, so on a Boolean schema it walks the subtree;
        // asking for a set that a mismatched partner has already made unusable
        // walks it for nothing. Both are pure, so which is asked first is free
        // to choose, and the answer is the same either way.
        let supertype_regions = other.region_set();
        if let Regions::Known(b) = supertype_regions
            && let Regions::Known(a) = self.region_set()
        {
            // Exact in both directions: on the scalar fragment the region sets
            // *are* the schemas, unions and complements of disjoint regions
            // read as the sets [FCB08, Def. 4.1], so a region outside the
            // supertype's set is a value outside it.
            return Relation::decided(a.subset_of(b));
        }
        // Coinductive hypothesis: a goal already being proven on this path is
        // assumed to hold, so two recursive types are compared at their greatest
        // fixpoint rather than unfolded forever. The scan is empty for a
        // non-recursive query; under recursion the stack holds one entry per
        // reference goal still being unfolded. Every recorded goal has a `Ref` on
        // one side, so the structural compare rejects a mismatched goal on the
        // discriminant before walking either subtree.
        if let Some(goals) = cx.trail().iter().position(|(a, b)| a == self && b == other) {
            Hypotheses::read(Hypotheses {
                goals,
                ..Hypotheses::NONE
            });
            #[cfg(test)]
            goal_tests::goals::met_again(self, other);
            return Relation::Holds;
        }
        // A level of the recursion, held while the rules descend: a pair
        // answered above opens none, and one past the depth bound proves
        // nothing, as one past the work bound does not.
        descending(cx.budget, Relation::Unknown, || {
            self.subtype_decide(other, supertype_regions, cx)
        })
    }

    /// Whether one of the lattice bounds settles `self ⊆ other`: `self` denotes
    /// the empty set [BBC+26, (uninhabited)], or `other` denotes the whole
    /// universe.
    ///
    /// Decided by emptiness rather than by matching the `Nothing` or `Anything`
    /// atom, so a record with an uninhabited required field and a union covering
    /// the universe are both recognized. Asking the atom alone is a rule that
    /// confirms itself: the pattern matches only the shape it is written for.
    ///
    /// The universe side asks whether the complement is empty, which is the
    /// same question one De Morgan step away [FCB08, §4.1] and needs no
    /// separate procedure.
    ///
    /// **Only the walk is here.** The cheap half of the universe bound -- the
    /// supertype's region set being the whole partition -- is a comparison the
    /// caller already holds, and [`subtype_decide`](Self::subtype_decide)
    /// answers on it before the rules run. A pair that reaches this one has
    /// been past that comparison, so repeating it reads a value known to be
    /// something else. What is left is the reading the comparison cannot do:
    /// the subject's own emptiness, and the complete walk over a union whose
    /// members cover the universe between them.
    fn bounds_the_pair(&self, other: &Schema, cx: &mut Cx<'_>) -> bool {
        if self.is_empty_rec(cx) {
            return true;
        }
        // The regions again, read without the stop the fast fold takes at the
        // first opaque member. `~bool | bool` covers the universe and so does
        // the same union with a set beside it, which the fast reading declines
        // because it stops on the set and a member behind it cannot reopen the
        // answer -- so the same three members read as the universe in one order
        // and as unknown in another.
        //
        // Reading on is what the fast fold cannot afford: it is asked of every
        // pair, and a union of a thousand literals is a thousand opaque members
        // to walk rather than one to stop at. Here the pair has had every rule
        // and none of them answered, so the walk is spent on a query that was
        // going to be declined, and a query that decides never reaches it.
        other.covers_the_universe() || other.union_complement_is_empty(cx)
    }

    /// Whether a union's complement holds no value, read one De Morgan step
    /// in: `¬(X₁ ∪ … ∪ Xₙ)` is `¬X₁ ∩ … ∩ ¬Xₙ`, the normal form of a negated
    /// union [FCB08, Lem. 6.2], and a meet is what emptiness decides by its
    /// members.
    ///
    /// The region walk above passes over a member the partition cannot read,
    /// and that member may be the one covering what the others leave out.
    /// `~None | ~set[Any]` is the universe -- no value is both `None` and a
    /// set -- yet `~set[Any]` has no region, so the walk sees every region but
    /// `None` and declines. Pushed through the complement, the same union is
    /// `None ∩ set[Any]`, a meet of two kinds that share no value, and the
    /// rules settle it without lowering anything.
    ///
    /// **A member that is itself a union is read as its members**, at any
    /// depth. `X ∪ (Y ∪ Z)` is `X ∪ Y ∪ Z`, so the two meets of complements are
    /// one set, and only the flat one shows the meet's own fold the pair it
    /// reads. `¬c ∪ (c)`, with `(c)` a union of one member, is the universe;
    /// taken whole, its complements are `c ∩ ¬(c)`, and the fold compares
    /// `¬(c)` with `c` and finds two spellings. Grouping holds of every set, a
    /// class with a hook among them, so which pairs cancel is the fold's own
    /// guard to say. The constructors flatten what they build, so the nesting
    /// arrives in a term built raw, which the fuzz target draws, and the walk
    /// above reads such a member as one region or as none.
    ///
    /// **The meet is the supertype's alone, so the set representation reads
    /// it where the rules leave it open** ([`Cx::denotes_no_value`]), as the
    /// complement rule reads its inner set alone. Two patterns no word
    /// matches both are a meet only the sets empty, and the descriptor route
    /// lowers the subject first, so a subject the set reading cannot lower --
    /// a literal the null oracle cannot place -- refuses the pair there: a
    /// union `is_empty` proves the universe, through the sets, bounded every
    /// set but that subject.
    ///
    /// Asked only of a union, only where every rule and the walk have
    /// declined, and only where the walk passed a member over, so a query
    /// that decides never builds the meet. Building it for every declined
    /// union cost the relation matrix a fifth of its instructions.
    ///
    /// **A union that holds no value of some kind is not everything**, its
    /// complement holding every value of that kind [FCB08, Def. 4.1], and every
    /// kind has one ([`misses_a_kind`](Self::misses_a_kind)). That walk spends
    /// no step and lowers nothing, and most unions end at it: the numbers from
    /// 0 to 900, `Annotated[int, Ge(0), Le(900)] | Annotated[float, Ge(0),
    /// Le(900)]`, hold no `None`.
    fn union_complement_is_empty(&self, cx: &mut Cx<'_>) -> bool {
        let Schema::Union(members) = self else {
            return false;
        };
        // A walk that skipped no member read every one exactly, so its `false`
        // is the answer and the meet would only say it again.
        if members.iter().all(|m| m.region_set() != Regions::Unknown) {
            return false;
        }
        if self.misses_a_kind(cx) {
            return false;
        }
        let complements = flat_members(members).map(|member| member.clone().complement());
        let meet = Schema::meet_within(complements, cx.defs);
        meet.is_empty_rec(cx) || (!leaves_a_value_out(members, cx) && cx.denotes_no_value(&meet))
    }

    /// Whether the set representation proves the set empty, asked where the rules find no
    /// value in it: they find one in most sets, for a fraction of a build that could then
    /// prove nothing. A definition being resolved is read as holding nothing, so a value
    /// found is one of the set, and an empty reading is no proof and is asked again.
    #[inline(never)]
    fn holds_no_value(&self, cx: &mut Cx<'_>) -> bool {
        self.verdict_rec(cx) != Verdict::Inhabited && cx.denotes_no_value(self)
    }

    /// `self` below the branches of a union it shares a value with, read by the
    /// set representation alone: a branch sharing no value with `self` decides
    /// nothing of the inclusion, and may be one the sets cannot lower. No reading
    /// past the sets is asked, so a caller that the respellings reach is not
    /// reached again: `int ∧ ¬(Ge(2) ∪ Le(3) ∪ Annotated[dict, MaxLen(2)])` is
    /// empty where `int` is below the two bounds.
    #[inline(never)]
    pub(super) fn below_the_branches_it_meets(&self, other: &Schema, cx: &mut Cx<'_>) -> Relation {
        let Schema::Union(branches) = other else {
            return Relation::Unknown;
        };
        let met: Vec<Schema> = branches
            .iter()
            .filter(|branch| !self.shares_no_value_with(branch, cx))
            .cloned()
            .collect();
        if met.len() == branches.len() {
            return Relation::Unknown;
        }
        cx.below_by_the_sets(self, &Schema::union(met))
    }

    /// Whether `self` and `other` share no value, which is what decides `self ⊆
    /// ¬other`.
    ///
    /// This is the semantic subtyping reduction `[[s ∧ ¬t]] = ∅` [FCB08, §4.1]
    /// applied where the structural arms have nothing to say: a complement
    /// offers no shape on the right to recurse into, so the question goes to
    /// emptiness, which already decides kind disjointness and the scalar
    /// regions. Without it a container is never seen below the complement of a
    /// scalar.
    fn shares_no_value_with(&self, other: &Schema, cx: &mut Cx<'_>) -> bool {
        self.verdict_beside(other, cx) == Verdict::Empty
    }

    /// Whether `self` and `other` share a value, as a verdict: the meet's, the
    /// question `self ⊆ ¬other` reduces to [FCB08, §4.1], which
    /// [`shares_no_value_with`](Self::shares_no_value_with) reads for its
    /// empty answer and the complement arm for both.
    fn verdict_beside(&self, other: &Schema, cx: &mut Cx<'_>) -> Verdict {
        // Kind disjointness reads two discriminants and settles most pairs: a
        // list never shares a value with an int, positives of two kinds meeting
        // in nothing [FCB08, (5)]. The general question below owns the rest,
        // and has to build the meet to ask it.
        if self.disjoint_with(other, cx.oracle) {
            return Verdict::Empty;
        }
        // Built through the meet constructor rather than as a raw node: the
        // emptiness rule that decides most pairs compares the *members* of one
        // intersection pairwise, and a member that is itself an intersection
        // hides its own members from it. Asked of `tuple[int, str]` against
        // `dict[str, int] & ~{"a": int}` as a raw node, the tuple and the dict
        // would never meet, so `A <= ~B` would decline for a pair whose meet
        // `is_empty` decides, and the two relations would disagree about one
        // question asked two ways. A query asks one such meet again at every
        // goal reaching the pair, so it is read once a query.
        emptiness::held_verdict(
            Schema::meet_within([self.clone(), other.clone()], cx.defs),
            ReadBack::AsRead,
            cx,
        )
    }

    /// Whether `self` shares no value with `part`, a part of the supertype: a
    /// branch of its union, a component of a product branch, a slot of a
    /// record branch.
    ///
    /// The meet reads `part` at a positive position, and `part` sits at a
    /// negative one of the question `self ∧ ¬T` a goal decides. A definition
    /// the emptiness recursion is resolving is read as empty [LN26, §5.1],
    /// which narrows a subject soundly and a supertype not at all: read inside `part`, it
    /// drops a branch the subject's values fall in and refutes what holds.
    /// So where a definition is being resolved the meet is not asked, and the
    /// two are told apart by the kinds each may hold, a reference read through
    /// its definition: an over-approximation of each set, and one that reads
    /// no hypothesis.
    fn shares_no_value_with_a_part_of_the_supertype(&self, part: &Schema, cx: &mut Cx<'_>) -> bool {
        if cx.visiting().is_empty() {
            return self.shares_no_value_with(part, cx);
        }
        self.disjoint_with(part, cx.oracle)
            || self.kinds_possibly_held(cx.oracle, cx.defs)
                & part.kinds_possibly_held(cx.oracle, cx.defs)
                == 0
    }

    /// Whether `self` reduces to something below `other` by a rule that reads
    /// only the left side: a reference unfolds to its definition, and a
    /// refinement drops to its base.
    ///
    /// Both rules are sound alone, and the `A ⊆ (Y ∪ Z)` rule beside them is
    /// *lossy* -- it commits to a single branch, so a subject that lands in the
    /// union only once it has been reduced gets no answer from it. A match picks
    /// one arm, but the relation is the disjunction of every sound rule that
    /// applies, so where both do, both are asked. That is what decides a
    /// recursive schema against its own body, and a refinement of a union
    /// against that union.
    ///
    /// The reference case records its goal before descending, the trail
    /// algorithm's step for a recursive type on the left [AC93, §1.5], so a
    /// cycle back to it meets the coinductive hypothesis rather than unfolding
    /// forever.
    fn left_reduces_below(&self, other: &Schema, cx: &mut Cx<'_>) -> Relation {
        match self {
            Schema::Ref(id) => match cx.defs.get(id.get()) {
                Some(def) => cx.assuming((self.clone(), other.clone()), |cx| {
                    def.is_subtype_rec(other, cx)
                }),
                // A reference into a table that does not hold it: the schema
                // names a set this query cannot read, which is not a refutation.
                None => Relation::Unknown,
            },
            // A refinement carries its base's *proof* and not its refutation:
            // the constraints can exclude every value that would stand against
            // the inclusion, which is how a bounded-length list lands inside a
            // fixed-length one whose base it is nowhere near.
            Schema::Refine { base, .. } => base.is_subtype_rec(other, cx).proof_only(),
            // Nothing on the left reduces, so this rule has nothing to say --
            // which is not the same as the relation failing.
            _ => Relation::Unknown,
        }
    }

    /// `A ⊆ R` for a reference `R`: assume the goal and ask the definition.
    ///
    /// The coinductive rule [AC93, §1.5]. The pair goes on the trail so a goal
    /// that comes back is answered by the assumption, and the definition is
    /// what `R` denotes, so the answer about it is the answer about `R`.
    /// `Unknown` for a supertype that is no reference, or a reference the table
    /// does not resolve, which names a set this query cannot read.
    fn below_a_reference(&self, other: &Schema, cx: &mut Cx<'_>) -> Relation {
        let Schema::Ref(id) = other else {
            return Relation::Unknown;
        };
        let Some(def) = cx.defs.get(id.get()) else {
            return Relation::Unknown;
        };
        cx.assuming((self.clone(), other.clone()), |cx| {
            self.is_subtype_rec(def, cx)
        })
    }

    /// The subject against the branches of a union read together, where none holds it alone:
    /// the branches a complement splits, the ones that join at a part, and the ones a
    /// sequence or a record is split across. Beside it, whether two branches hold parts and
    /// none of them join at one, which leaves a join elsewhere to be asked last.
    ///
    /// Out of line, since a split is the rare answer and the union rule is inlined into the
    /// goal recursion, where what a rule holds takes registers from every goal: written
    /// there, `--decision-repeat` and `--decision` read 0.5% and 0.3% more instructions, and
    /// no question of theirs is split.
    #[inline(never)]
    fn split_by_the_branches(&self, members: &Members, cx: &mut Cx<'_>) -> (Relation, bool) {
        if members
            .iter()
            .filter(|member| matches!(member, Schema::Intersection(_)))
            .nth(1)
            .is_some()
        {
            let merged = self.below_a_merged_split(members, cx);
            if merged != Relation::Unknown {
                return (merged, false);
            }
        }
        let joined = two_hold_parts(members).then(|| self.below_its_split_joined(members, cx));
        if let Some(Some(answer @ (Relation::Holds | Relation::Fails))) = joined {
            return (answer, false);
        }
        // The walk over the branches as written asks the joined union again, a branch at a
        // time. A branch holding a caller's predicate denotes no one set, and beside it the
        // walk proves what the joined union leaves undecided.
        if matches!(self, Schema::Seq { .. } | Schema::KeyedMap { .. })
            && !(joined.flatten().is_some()
                && members.iter().all(|member| cx.denotes_a_set(member)))
        {
            let split = self.splits_across_union(members, joined == Some(None), cx);
            if split != Relation::Unknown {
                return (split, false);
            }
        }
        if matches!(
            self,
            Schema::Seq { .. } | Schema::KeyedMap { .. } | Schema::Refine { .. }
        ) && readings::an_item_outside(self, members, cx)
        {
            return (Relation::Fails, false);
        }
        (Relation::Unknown, joined == Some(None))
    }

    /// `A ⊆ (Y ∪ Z)`: every rule that can place a subject inside a union.
    ///
    /// A branch equal to the subject settles it, which is set containment and
    /// is linear in the branches. Failing that, the subject may land in one
    /// branch [BBC+26, (anyOf-r)], or -- for a fixed-arity sequence -- split
    /// across them, which no single-branch rule sees, or be one a left-side
    /// rule reduces to something the union contains.
    ///
    /// Every rule here proves inclusion when it fires, so a union none of them
    /// places the subject in is a pair this procedure declines -- with one
    /// exception, which is the reduction below. A reference denotes exactly its
    /// definition, so a definition that holds a value outside the union names a
    /// value of the reference outside it, and that is a refutation rather than
    /// a decline. The arm for a non-union supertype already reads it that way;
    /// this reads it the same, which is the only difference a union makes.
    fn below_a_union(&self, other: &Schema, members: &Members, cx: &mut Cx<'_>) -> Relation {
        if members.contains(self) {
            return Relation::Holds;
        }
        // Each branch is asked once and the answer read for two things: a
        // branch that contains the subject settles the union, and a branch that
        // *refutes* is the answer the union inherits once the branches beside
        // it are gone. The second is what the narrowing below is for, and it is
        // why each answer is read in its three values rather than as `holds`
        // alone: whether any branch refuted is what decides to narrow.
        let refuted = if cx.budget.depth.get() == 1 && members.len() <= MEMBERS_HELD {
            match self.each_branch_at_the_root(members, cx) {
                Some(refuted) => refuted,
                None => return Relation::Holds,
            }
        } else {
            let mut refuted = false;
            for member in members.iter() {
                let answer = self.is_subtype_rec(member, cx);
                if answer.holds() {
                    return Relation::Holds;
                }
                refuted |= answer == Relation::Fails;
            }
            refuted
        };
        let (split, joins) = self.split_by_the_branches(members, cx);
        if split != Relation::Unknown {
            return split;
        }
        // A branch the subject shares no value with decides nothing about the
        // inclusion: `A ⊆ X ∪ Y` with `A ∩ X = ∅` is `A ⊆ Y`. Dropping such a
        // branch is what lets a *refutation* out -- the rules refute against a
        // single supertype, and a union but for one item, so
        // without it a chain of records beside a `None` branch is undecided
        // where the record branch alone refutes.
        //
        // Sound in both directions, by two facts: the narrowed union is a subset
        // of the original, so a `Holds` against it holds against the original,
        // and a `Fails` stands on a value of the subject outside every remaining
        // branch -- a value the dropped branches do not admit either, since they
        // share none with the subject.
        //
        // Asked with the cheap reading of disjointness first -- two
        // discriminants, which settles a `None` branch beside a record -- and
        // with the full one only where that left the question open. The full
        // reading builds a meet per branch, and the path it is asked on is the
        // one already headed for the set representation, which costs about
        // three orders of magnitude more.
        //
        // And asked at all only where a branch refutes, which is the answer
        // the narrowing carries back from the branch it leaves: a union every
        // branch of which *declines* narrows to a smaller union of declines.
        // One reading could answer there and does not -- every branch dropped,
        // which refutes on a value of the subject however its branches
        // answered -- and reaching for it costs a meet per branch on every
        // union in the language. Measured on the relation matrix: 36% of the
        // decision path asked of every union against 0.14% asked of the unions
        // a branch refutes. Where it leaves a pair undecided the set
        // representation is asked next, which is the route that pair takes
        // where no branch is dropped.
        if refuted {
            for full in [false, true] {
                let answer = self.below_the_branches_it_can_meet(members, full, cx);
                if answer != Relation::Unknown {
                    return answer;
                }
            }
        }
        // Asked once, and read twice: for the proof it may carry, and -- where
        // it carries none -- for the refutation, which only a reference's
        // reduction can give. A refinement's reduction drops its refutation
        // before this sees it, since the constraints may exclude the very value
        // that stood against the inclusion.
        let reduced = self.left_reduces_below(other, cx);
        if reduced.holds()
            // Last, and only for the one subject the oracle can answer about
            // here: an `Instance` whose *values* the bindings can enumerate
            // is below a union when each of them is, which is what makes an
            // enumeration and the union of its members one set. Asked here
            // because a union on the right never reaches the leaf arm, and
            // asked for nothing else because every other subject would pay a
            // call that always declines -- ten percent of the decision
            // workload, measured.
            || (matches!(self, Schema::Instance(_))
                && cx.oracle.leaf_subtype(self, other).unwrap_or(false))
        {
            return Relation::Holds;
        }
        reduced
            .refutation_only()
            .or_else(|| {
                if joins {
                    self.below_the_branches_joined(members, cx)
                } else {
                    Relation::Unknown
                }
            })
            .or_else(|| self.inside_what_a_branch_leaves_out(members, cx))
            .or_else(|| {
                // Behind the subject's discriminant, as its reading of one supertype is: called
                // for every union left open it cost the relation matrix 0.7%.
                if matches!(
                    self,
                    Schema::Refine { .. }
                        | Schema::Seq { .. }
                        | Schema::Coll { .. }
                        | Schema::KeyedMap { .. }
                ) {
                    self.below_at_each_length(members, cx)
                } else {
                    Relation::Unknown
                }
            })
    }

    /// The subject against the union `members` denote with the branches that agree in every
    /// part but one joined ([`joined_at_a_part`]): the same set, so its answer, either way,
    /// is the union's. `Unknown` where no two branches join.
    ///
    /// Asked first where two branches split the subject at one part ([`splits_at_a_part`]),
    /// which the joined branch answers whole, and otherwise last, once the readings of the
    /// union as written have declined: a wide union of records no branch of which is near the
    /// subject pays for no branch built.
    #[inline(never)]
    fn below_the_branches_joined(&self, members: &[Schema], cx: &mut Cx<'_>) -> Relation {
        match joined_at_a_part(members, cx.defs) {
            Some(joined) => self.is_subtype_rec(&Schema::union_within(joined, cx.defs), cx),
            None => Relation::Unknown,
        }
    }

    /// The subject below a union one branch of which holds it but for some sets, asked as its
    /// values in those sets below the other branches: `A ⊆ (B ∩ ¬C) ∪ D` is `A ∩ C ⊆ D` where
    /// `A ⊆ B`, `A ∩ ¬B ⊆ C` being `A ⊆ B ∪ C` [FCB08, §4.1]. The same question, so its answer
    /// either way is the union's, and `Unknown` where no branch is one.
    ///
    /// A question's own split on such a set asks both halves of the pair
    /// ([`split_on_a_set_it_negates`](Self::split_on_a_set_it_negates)), once, at its root.
    /// This asks one half with a branch fewer, so any goal asks it, and a part proved below a
    /// union is proved so inside a container. A branch whose other conjuncts are not proved to
    /// hold the subject is passed over: asked each as a branch of its own, they spend the
    /// steps of the goals beside them. Read in a question's asking by leaves alone, the pairs
    /// the rules read by shape paying no meet built.
    #[inline(never)]
    fn inside_what_a_branch_leaves_out(&self, branches: &[Schema], cx: &mut Cx<'_>) -> Relation {
        if !cx.is_asked_by_leaves() {
            return Relation::Unknown;
        }
        for (at, branch) in branches.iter().enumerate() {
            let Schema::Intersection(members) = branch else {
                continue;
            };
            let mut left_out = Vec::new();
            let holds_the_rest = members.iter().all(|member| match member {
                Schema::Complement(set) if cx.denotes_a_set(set) => {
                    left_out.push((**set).clone());
                    true
                }
                _ => self.is_subtype_rec(member, cx).holds(),
            });
            if !holds_the_rest {
                continue;
            }
            let left_out = Schema::union_within(left_out, cx.defs);
            let inside = Schema::meet_within([self.clone(), left_out], cx.defs);
            let mut beside = branches.to_vec();
            beside.remove(at);
            let answer = inside.is_subtype_rec(&Schema::union_within(beside, cx.defs), cx);
            if answer != Relation::Unknown {
                return answer;
            }
        }
        Relation::Unknown
    }

    /// The subject against the branches that split it at one part ([`splits_at_a_part`]),
    /// joined, or `None` where no two do. A member naming a union is read as its branches: a
    /// chain of any length is below the chains by their length modulo `n`, whose links stand
    /// in `n` definitions, each link asked once for the union of what follows it.
    #[inline(never)]
    fn below_its_split_joined(&self, members: &[Schema], cx: &mut Cx<'_>) -> Option<Relation> {
        let named = readings::with_the_branches_named(members, cx.defs);
        let branches = named.as_deref().unwrap_or(members);
        splits_at_a_part(self, branches).then(|| self.below_the_branches_joined(branches, cx))
    }

    /// The subject against the union `members` denote with two branches that
    /// split one set by another merged into the set they split
    /// ([`merged_split`]): the same set, so its answer, either way, is the
    /// union's. `Unknown` where no two branches merge.
    ///
    /// Asked by the union arm and by the meet arm, which answers a meet subject
    /// on its own, each behind a count of the meets among the branches, two
    /// being where such a pair can stand: a split is the rare supertype, and
    /// both arms are on every union's path.
    #[inline(never)]
    fn below_a_merged_split(&self, members: &[Schema], cx: &mut Cx<'_>) -> Relation {
        match merged_split(members, cx) {
            Some(merged) => self.is_subtype_rec(&merged, cx),
            None => Relation::Unknown,
        }
    }

    /// `A ⊆ (Y ∪ Z)` where `A` lands in no single branch and splits across
    /// several: a fixed-length sequence across sequences of its arity
    /// ([`seq_splits_across_union`]), a keyed map across keyed maps
    /// ([`keyed_map_splits_across_union`]), by `Φ` [Cas23, (19)]. `Unknown` for any other
    /// subject.
    ///
    /// A member naming a union is read as its branches in the asking by leaves: a record
    /// whose `t` may be absent splits across the one requiring `t` and the objects of the
    /// JSON values, which stand in a definition.
    #[inline(never)]
    fn splits_across_union(&self, members: &[Schema], joins: bool, cx: &mut Cx<'_>) -> Relation {
        let read = |members| readings::with_the_branches_named(members, cx.defs);
        let branches = cx.is_asked_by_leaves().then(|| read(members)).flatten();
        let members = branches.as_deref().unwrap_or(members);
        let joined = joins.then(|| products_joined(members, cx.defs)).flatten();
        if let Some(joined) = joined {
            let answer = self.is_subtype_rec(&Schema::union_within(joined, cx.defs), cx);
            if answer != Relation::Unknown {
                return answer;
            }
        }
        let nearest = nearest_first(self, members);
        self.split_across(nearest.as_deref().unwrap_or(members), cx)
    }

    /// The split of this sequence or map across `members`, as each is written.
    fn split_across(&self, members: &[Schema], cx: &mut Cx<'_>) -> Relation {
        match self {
            Schema::Seq { .. } => seq_splits_across_union(self, members, cx),
            Schema::KeyedMap { .. } => keyed_map_splits_across_union(self, members, cx),
            _ => Relation::Unknown,
        }
    }

    /// `A ⊆ X ∪ Y` where `A ∩ X = ∅`, which is `A ⊆ Y`, the union and the meet
    /// denoting the union and the intersection of the sets [FCB08, Def. 4.1].
    ///
    /// Answers `Unknown` where no branch is dropped, so a caller can ask twice
    /// -- once cheaply and once fully -- without the first answer standing in
    /// for the second.
    ///
    /// Sound in both directions, by two facts. The narrowed union is a subset
    /// of the original, so a `Holds` against it holds against the original.
    /// And a `Fails` stands on a value of the subject outside every remaining
    /// branch, which the dropped branches do not admit either -- they share no
    /// value with the subject at all.
    fn below_the_branches_it_can_meet(
        &self,
        members: &[Schema],
        full: bool,
        cx: &mut Cx<'_>,
    ) -> Relation {
        let mut meets = |member: &Schema| {
            if full {
                !self.shares_no_value_with_a_part_of_the_supertype(member, cx)
            } else {
                !(self.disjoint_with(member, cx.oracle)
                    || cx.is_asked_by_leaves() && self.a_guard_leaves_out(member))
            }
        };
        // Asked before the branches are collected, because the common answer is
        // that none of them goes: a union that narrows to itself is every union
        // the subject meets at every branch, and building the list to discover
        // that is an allocation and a clone per branch on a path that returns
        // without reading either.
        if members.iter().all(&mut meets) {
            return Relation::Unknown;
        }
        let narrowed: Vec<Schema> = members.iter().filter(|m| meets(m)).cloned().collect();
        match &narrowed[..] {
            // Every branch dropped: the subject shares no value with the union
            // at all. That is a *refutation* where the subject holds a value --
            // the value is outside every branch, so it is outside the union --
            // and a proof where it holds none, since the empty set is below
            // everything. Reading it as "proved, or not proven" loses the
            // refutation, which a caller acts on as much as the proof:
            // `dict[str, int]` shares no value with either of `int` and `str`,
            // and the empty dict is the value that says so.
            //
            // Which of the two it is, is read where the goal returns
            // ([`witnessed`](Self::witnessed)), as every refutation is: the
            // subject is the goal's, and that reading answers a subject with a
            // value by its shape before it walks one. Read here as well, the
            // subject's emptiness would be walked twice, the second time on a
            // budget the first has spent.
            [] => Relation::Fails,
            [only] => self.is_subtype_rec(only, cx),
            _ => self.is_subtype_rec(&Schema::Union(narrowed.into()), cx),
        }
    }

    /// `(A ∩ B) ⊆ C`: a meet is below whatever one of its conjuncts is below.
    ///
    /// When `C` is a union the meet may instead land in one branch
    /// [BBC+26, (anyOf-r)], so that sound rule is tried here too -- ahead of
    /// the plain `_ ⊆ (Y ∪ Z)` rule, so a meet that contains its own supertype
    /// (a reference beside that union) decides, which is what lets such a meet
    /// be recognized as a subtype of itself.
    ///
    /// Both halves are sound and incomplete: a conjunct that does not contain
    /// the supertype says nothing about the meet, so a disjunction of them that
    /// finds no proof is unproven rather than refuted. One shape is refuted, ahead
    /// of them: a class met with the attributes its instances carry, against a
    /// class the oracle places it outside or a supertype outside every kind it
    /// has.
    fn meet_below(&self, other: &Schema, members: &[Schema], cx: &mut Cx<'_>) -> Relation {
        // The placements by membership first, before a member is asked below
        // the supertype: a member dear enough to spend the budget would leave
        // the meet unplaced in a union that holds it.
        if placed_by_membership(self, other) {
            return Relation::Holds;
        }
        // A meet that may hold a value of no kind holds no value, and is below
        // everything [BBC+26, (uninhabited)]. It holds no kind a member cannot
        // hold, and a complement holds none its inner set holds whole
        // [FCB08, Def. 4.1] (`kinds_possibly_held`), so two members of kinds
        // apart, or a kind's complement beside a member of that kind, empty
        // it. Read before a member is asked below the supertype, which asks the
        // member whole -- a reference's definition walked, a pattern's tables
        // built -- where a member refuted says nothing of the meet: a meet of
        // patterns over `str` beside `~str` built them all to be placed by the
        // complement. Asked of a meet holding a complement, or below a
        // reference, alone: the walk asked of every meet subject cost the
        // relation matrix 3.03%, and of these two 0.60%.
        if (matches!(other, Schema::Ref(_))
            || members
                .iter()
                .any(|member| matches!(member, Schema::Complement(_))))
            && self.kinds_possibly_held(cx.oracle, cx.defs) == 0
        {
            return Relation::Holds;
        }
        // The meet a dataclass lowers to is read by its class first.
        if let Some((class, _)) = class_with_attributes(members) {
            let read = self.a_dataclass_below(class, other, cx);
            if read != Relation::Unknown {
                return read;
            }
        }
        // Two tables are compared whole, both ways, before the meet is asked below each
        // constant of a long one: `n` askings that each read the meet's tables again.
        if let Schema::Union(branches) = other
            && branches.len() > SCANNED
        {
            let read = finite_meet_below(members, other, cx.oracle);
            if read != Relation::Unknown {
                return read;
            }
        }
        // Every placement here proves and none refutes: a member that is *not*
        // below the supertype says nothing about the meet, which is a smaller
        // set than that member. So a pair none of them places is handed to the
        // reading every pair with no rule gets, rather than ending the match.
        let placed = Relation::proven(
            Relation::any(members.iter().map(|m| m.is_subtype_rec(other, cx))).holds()
                || matches!(other, Schema::Union(branches)
                    if Relation::any(
                        branches
                            .iter()
                            .map(|b| self.is_subtype_rec(b, cx)),
                    )
                    .holds()),
        );
        if placed.holds() {
            return placed;
        }
        self.a_meet_no_member_places(other, members, cx)
    }

    /// A class met with the attributes its instances carry, which a dataclass lowers to,
    /// read by where a *direct* instance of the class carrying them stands.
    ///
    /// Below another class it is as its class is: `type(v) is C` settles `isinstance(v, D)`
    /// through the order alone, and a class deriving from both changes nothing about that
    /// value. Below a set the instance is outside of ([`outside_every_branch`]) it is
    /// refuted. Below a union it is asked of the branches the instance may be in, and one
    /// that holds it proves the pair [BBC+26, (anyOf-r)].
    ///
    /// Asked before a member of the meet is: the scan is an oracle call or two a branch,
    /// where the class alone and the attributes alone are each a goal against the whole
    /// union and prove nothing of a union of dataclasses, whose branches ask for both.
    /// Every reading is sound, so the order moves the cost and not the answer.
    #[inline(never)]
    fn a_dataclass_below(&self, class: ClassIx, other: &Schema, cx: &mut Cx<'_>) -> Relation {
        let branches = match other {
            Schema::Union(branches) => &branches[..],
            _ => {
                return if outside_every_branch(other, class, cx) {
                    Relation::Fails
                } else {
                    Relation::Unknown
                };
            }
        };
        let mut read = Relation::Fails;
        for branch in branches {
            if outside_every_branch(branch, class, cx) {
                continue;
            }
            read = Relation::Unknown;
            if self.is_subtype_rec(branch, cx).holds() {
                return Relation::Holds;
            }
        }
        read
    }

    /// The readings of a meet none of whose members is below the supertype: the split of a
    /// union, the member the meet is, and the branches read together.
    ///
    /// Out of line, as every reading a goal reaches undecided is: the meet rule is inlined
    /// into the goal recursion, and what it holds takes registers from every goal.
    /// `--decision-refute` reads 0.24% fewer instructions with these apart.
    #[inline(never)]
    fn a_meet_no_member_places(
        &self,
        other: &Schema,
        members: &[Schema],
        cx: &mut Cx<'_>,
    ) -> Relation {
        // A split is the rare supertype, and its scan of the branches the cheap one.
        if let Schema::Union(branches) = other
            && branches
                .iter()
                .filter(|branch| matches!(branch, Schema::Intersection(_)))
                .nth(1)
                .is_some()
        {
            let merged = self.below_a_merged_split(branches, cx);
            if merged != Relation::Unknown {
                return merged;
            }
        }
        let branches: &[Schema] = match other {
            Schema::Union(branches) => branches,
            _ => &[],
        };
        the_member_that_is_the_meet(members, cx)
            .map_or(Relation::Unknown, |member| member.is_subtype_rec(other, cx))
            .or_else(|| {
                if two_hold_parts(branches) {
                    self.below_the_branches_joined(branches, cx)
                } else {
                    Relation::Unknown
                }
            })
            .or_else(|| self.inside_what_a_branch_leaves_out(branches, cx))
    }

    /// The structural subtyping decision: the lattice, recursion, and
    /// constructor-matching rules.
    ///
    /// Reached from [`subtype_by_rules`](Self::subtype_by_rules) after the
    /// coinductive, scalar and identity fast paths, which are the three that
    /// answer without reading a shape.
    fn subtype_decide(
        &self,
        other: &Schema,
        supertype_regions: Regions,
        cx: &mut Cx<'_>,
    ) -> Relation {
        // Two finite sets of constants, before the lattice rules distribute
        // them: inclusion between them is membership, and membership is a
        // lookup. What the distribution below would make of the same pair is a
        // decision step per pair of members, which is the product the budget
        // binds; this is a walk of the two lists, which is a sum.
        if let Some(supertype) = finite_set(other)
            && let Some(subject) = finite_set(self)
        {
            let answer = finite_set_below(subject, supertype, other, cx.oracle);
            if answer != Relation::Unknown {
                return answer;
            }
        }
        // `A ⊆ U`, read off the supertype's regions alone: the caller already
        // holds them for the scalar rule, so this is a comparison rather than a
        // walk, and it belongs ahead of the rules because a universe on the
        // right answers every pair. The other lattice bound is a walk and is
        // asked in `or_bounded`, after the rules have had the pair.
        if supertype_regions == Regions::Known(Region::ALL) {
            return Relation::Holds;
        }
        // A complemented union or meet is read pushed one level in, and taken
        // where the pushed term is the supertype or placed in it by
        // membership. Asked before the arms by shape, which would distribute
        // the supertype or unfold it and reach the complement only branch by
        // branch, where no branch alone holds it.
        if let Schema::Complement(inner) = self
            && matches!(&**inner, Schema::Union(_) | Schema::Intersection(_))
            && pushed_complement_is_placed(inner, other, cx.defs)
        {
            return Relation::Holds;
        }
        let answer = self.subtype_by_shape(other, cx);
        self.or_bounded(answer, other, cx)
    }

    /// A subject below a meet, a member at a time: `A ⊆ (Y ∩ Z)` iff `A ⊆ Y`
    /// and `A ⊆ Z`, a meet denoting the intersection of its members' sets
    /// [FCB08, Def. 4.1]. At the root of a query, what the rules answer of each
    /// member is kept ([`below_each_member_at_the_root`]); below it nothing is.
    ///
    /// [`below_each_member_at_the_root`]: Self::below_each_member_at_the_root
    fn below_each_member(&self, members: &Members, cx: &mut Cx<'_>) -> Relation {
        if cx.budget.depth.get() == 1 {
            return self.below_each_member_at_the_root(members, cx);
        }
        Relation::all(members.iter().map(|m| self.is_subtype_rec(m, cx)))
    }

    /// [`below_each_member`](Self::below_each_member) at the root of a query.
    ///
    /// There no hypothesis is open -- every stack of them is pushed by a level
    /// above the goal reading it -- so what the rules answer of a member is an
    /// answer about that pair. Where they decline the meet, the members they
    /// place the subject below are kept for the query ([`HELD`]), and the
    /// parts reading asks the set representation of the members left: asking
    /// the rules again of each one reads the answers this arm read, which on a
    /// meet of records is the cost of the whole query a second time.
    ///
    /// Out of line, with the depth tested by the caller: the goals below the
    /// root are most of a query's meets, and they keep nothing.
    #[inline(never)]
    fn below_each_member_at_the_root(&self, members: &Members, cx: &mut Cx<'_>) -> Relation {
        let keeps = members.len() <= MEMBERS_HELD;
        let mut placed = 0u64;
        let answer = Relation::all(members.iter().enumerate().map(|(at, member)| {
            let answer = self.is_subtype_rec(member, cx);
            if keeps && answer == Relation::Holds {
                placed |= 1 << at;
            }
            answer
        }));
        if keeps && answer == Relation::Unknown {
            let query = cx.query();
            HELD.with_borrow_mut(|held| {
                *held = Some((query, self.clone(), Arc::clone(members), placed, 0));
            });
        }
        answer
    }

    /// The branches of a union supertype asked at the root of a query, as the
    /// union rule asks them: `None` where one holds `self`, and otherwise
    /// whether one refuted it. A refutation stands on a value of the subject
    /// outside the branch, whatever is assumed, so the branches refuted are
    /// kept for the query ([`HELD`]), for the parts reading to read back rather
    /// than lower: both deciders are sound, and a containment the rules refuted
    /// is one the set representation never proves
    /// ([`Cx::refuted_at_the_root`]). Out of line, so the union rule the goal
    /// recursion inlines asks its branches as it did.
    #[inline(never)]
    fn each_branch_at_the_root(&self, members: &Members, cx: &mut Cx<'_>) -> Option<bool> {
        let mut refuted = 0u64;
        for (at, member) in members.iter().enumerate() {
            let answer = self.is_subtype_rec(member, cx);
            if answer.holds() {
                return None;
            }
            if answer == Relation::Fails {
                refuted |= 1 << at;
            }
        }
        if refuted != 0 {
            let query = cx.query();
            HELD.with_borrow_mut(|held| {
                *held = Some((query, self.clone(), Arc::clone(members), 0, refuted));
            });
        }
        Some(refuted != 0)
    }

    /// A union below `other`, member by member: a union is below a schema
    /// exactly where each of its members is [BBC+26, (anyOf-l)], so one member
    /// refuted refutes it.
    ///
    /// A table of constants below the complement of another is the two tables
    /// sharing no value, which the oracle answers for both at once, and a
    /// constant they share is a value of the subject outside the supertype. Distributed, each constant asks it against the whole other
    /// table, which is quadratic across the boundary.
    ///
    /// The members are asked until one refutes, or until one declines with the
    /// budget spent. A goal asked on a spent budget answers what the two terms
    /// place by membership and declines the rest ([`subtype_by_rules`]), and is
    /// never refuted, so past that decline the members left can neither prove
    /// the union nor refute it. Asked anyway, each scans the supertype's
    /// branches for itself: a union of four thousand records against another
    /// compares sixteen million pairs for the answer the first decline gave.
    ///
    /// [`subtype_by_rules`]: Self::subtype_by_rules
    fn union_below(&self, members: &[Schema], other: &Schema, cx: &mut Cx<'_>) -> Relation {
        if let Schema::Complement(inner) = other
            && matches!(members.first(), Some(Schema::Literal(_)))
            && matches!(**inner, Schema::Literal(_) | Schema::Union(_))
            && let Some(disjoint) = tables_disjoint(self, inner, cx.oracle)
        {
            return Relation::decided(disjoint);
        }
        // Two discriminated unions: a member whose tag no member of the other
        // pins shares no value with it, and is below its complement by that
        // tag alone, so only the members a pair names are read (`tag_pairs`).
        // Read a member at a time, every member against every member of the
        // other, two unions of sixteen hundred records took a quarter second.
        if let Schema::Complement(inner) = other
            && let Schema::Union(theirs) = &**inner
            && matches!(members.first(), Some(Schema::KeyedMap { .. }))
            && let Some(pairs) = tag_pairs(members, theirs, cx.oracle)
        {
            let mut named: Vec<usize> = pairs.into_iter().map(|(at, _)| at).collect();
            named.dedup();
            return Schema::each_below(
                named.into_iter().filter_map(|at| members.get(at)),
                other,
                cx,
            );
        }
        if cx.budget.depth.get() == 1
            && let Schema::Union(kept) = self
        {
            return Schema::each_member_below_at_the_root(kept, other, cx);
        }
        Schema::each_below(members, other, cx)
    }

    /// [`union_below`](Self::union_below) at the root of a query, where no
    /// hypothesis is open, so what the rules answer of a member is an answer
    /// about that pair: where they decline the union, the members they place
    /// below `other` are kept for the query ([`HELD`]), and the parts reading
    /// asks the set representation of the members left rather than the rules
    /// again, which would read the answers this arm read -- on a union of
    /// refined integers drawn eight deep, half of the query a second time.
    /// The meet supertype's arm keeps its members alike
    /// ([`below_each_member_at_the_root`](Self::below_each_member_at_the_root)).
    ///
    /// Out of line, with the depth tested by the caller.
    #[inline(never)]
    fn each_member_below_at_the_root(
        members: &Members,
        other: &Schema,
        cx: &mut Cx<'_>,
    ) -> Relation {
        let keeps = members.len() <= MEMBERS_HELD;
        let mut placed = 0u64;
        let mut declined = false;
        for (at, member) in members.iter().enumerate() {
            match member.is_subtype_rec(other, cx) {
                Relation::Fails => return Relation::Fails,
                Relation::Unknown => declined = true,
                Relation::Holds => {
                    if keeps {
                        placed |= 1 << at;
                    }
                }
            }
            if declined && cx.budget.left() == 0 {
                a_bound_is_met();
                return Relation::Unknown;
            }
        }
        if !declined {
            return Relation::Holds;
        }
        if keeps {
            let query = cx.query();
            HELD.with_borrow_mut(|held| {
                *held = Some((query, other.clone(), Arc::clone(members), placed, 0));
            });
        }
        Relation::Unknown
    }

    /// Whether each of `members` is below `other`, as the arm calling this
    /// states: `Fails` at the first refuted, `Unknown` where one declined, and
    /// `Unknown` at once where one declined with the query's steps spent.
    #[inline]
    fn each_below<'m>(
        members: impl IntoIterator<Item = &'m Schema>,
        other: &Schema,
        cx: &mut Cx<'_>,
    ) -> Relation {
        let mut declined = false;
        for member in members {
            match member.is_subtype_rec(other, cx) {
                Relation::Fails => return Relation::Fails,
                Relation::Unknown => declined = true,
                Relation::Holds => {}
            }
            if declined && cx.budget.left() == 0 {
                a_bound_is_met();
                return Relation::Unknown;
            }
        }
        if declined {
            Relation::Unknown
        } else {
            Relation::Holds
        }
    }

    /// A meet the member rule and the table reading leave, read by the rest of
    /// its readings: as one record below a map or a union of maps, as sharing
    /// no value with a complement's inner set, then as a pair with no rule of
    /// its own, then through a reference.
    ///
    /// The meet arm asks the narrowed meet after these, and never before:
    /// asked before them, a narrowed meet that declines has spent the steps
    /// they share, and asked in their place, its readings miss what the
    /// meet's own spelling gives them.
    fn a_meet_read_whole(&self, members: &[Schema], other: &Schema, cx: &mut Cx<'_>) -> Relation {
        match other {
            Schema::KeyedMap { .. } | Schema::Union(_) => keyed_meet_below(members, other, cx),
            Schema::Complement(inner) => match self.verdict_beside(inner, cx) {
                Verdict::Empty => Relation::Holds,
                Verdict::Inhabited => Relation::Fails,
                Verdict::Unknown => Relation::Unknown,
            },
            _ => Relation::Unknown,
        }
        .or_else(|| {
            // Below the record its length bounds leave, a proof: the meet is
            // below that record, which leaves out a member of another shape.
            // Read only of a meet holding a refinement, which a meet of a class
            // and its attributes never does.
            if members
                .iter()
                .any(|member| matches!(member, Schema::Refine { .. }))
            {
                records::the_record_a_length_leaves(members, cx)
                    .map_or(Relation::Unknown, |record| {
                        record.is_subtype_rec(other, cx).proof_only()
                    })
            } else {
                Relation::Unknown
            }
        })
        .or_else(|| self.unstructured(other, cx))
        .or_else(|| self.below_a_reference(other, cx))
    }

    /// A meet below `other`, by its members, as a table, whole and respelled, in that
    /// order, each asked where those before it decline.
    #[expect(
        clippy::inline_always,
        reason = "measured: left to `#[inline]` the matrix workload reads 1.1% more \
                  instructions, as one arm of the match none"
    )]
    #[inline(always)]
    fn a_meet_subject_below(&self, members: &Members, other: &Schema, cx: &mut Cx<'_>) -> Relation {
        self.meet_below(other, members, cx)
            .or_else(|| finite_meet_below(members, other, cx.oracle))
            .or_else(|| self.a_meet_read_whole(members, other, cx))
            .or_else(|| a_meet_rewritten_below(members, other, cx))
    }

    /// The arms that match a pair by the shapes on its two sides.
    ///
    /// They are rules of the kind a rule-based inclusion states: a union is
    /// below a schema where each member is [BBC+26, (anyOf-l)], a set below a
    /// set where its element is [FCB08, Lem. 6.30], and a schema below a
    /// complement where the two share no value [FCB08, §4.1].
    ///
    /// Split from its caller because the two lattice bounds around it are asked
    /// at different points and the whole read past what one function may be.
    /// No `#[inline]`: it moves no workload, since the compiler is already free
    /// to inline within the crate.
    fn subtype_by_shape(&self, other: &Schema, cx: &mut Cx<'_>) -> Relation {
        match (self, other) {
            // (X ∪ Y) ⊆ Z iff X ⊆ Z and Y ⊆ Z [BBC+26, (anyOf-l)]; A ⊆ (Y ∩ Z)
            // iff A ⊆ Y and A ⊆ Z.
            (Schema::Union(members), _) => self.union_below(members, other, cx),
            (_, Schema::Intersection(members)) => self.below_each_member(members, cx),
            // A meet is placed by the member rule where a member is below the
            // supertype, and where none is -- the meet is a branch of a
            // definition, say -- the reference it may be asked against is
            // unfolded, as it is for any other subject: a reference denotes
            // exactly its definition, and the decomposition that runs first is
            // the cheap route rather than the only one.
            //
            // A meet of tables and complements of tables is a table, which is
            // what a record's tag narrows to, and is asked as one once the
            // member rule has not placed it, and a meet a complement beside its
            // union narrows is the narrowed meet, the same set, asked after
            // every other reading, and a meet of sequences the one sequence of
            // its items' meet (`a_meet_respelled_below`). A meet of keyed maps is one record,
            // their pointwise meet, asked below a map or a union of maps; and a
            // meet below a complement is a meet sharing no value with its inner,
            // asked as the arm below asks it of any other subject.
            (Schema::Intersection(members), _) => self.a_meet_subject_below(members, other, cx),
            // A table of constants is a union of literals, and holds no kind of
            // infinitely many values whole, which the branches read alone
            // cannot say; asked where the branches have declined.
            (_, Schema::Union(members)) => self
                .below_a_union(other, members, cx)
                .or_else(|| a_union_spilled_past_as_a_table(self, members, other, cx))
                .or_else(|| self.unstructured(other, cx)),
            // A refinement carrying no constraint denotes exactly its base, so
            // it is decided as its base on whichever side it sits.
            //
            // The constructors fold this away and the frontend never builds
            // one, so the node arrives only from a term built by hand -- which
            // the fuzz target does. Without these two arms the two spellings
            // would be decided differently: `Literal[1]` is below the
            // complement of an empty sequence, and would not be below the same
            // complement wrapped in a constraint-free refinement, although the
            // wrapper narrows nothing. A rule that reads the wrapper and not
            // what it says is a rule about the spelling.
            (Schema::Refine { base, constraints }, _) if constraints.is_empty() => {
                base.is_subtype_rec(other, cx)
            }
            (_, Schema::Refine { base, constraints }) if constraints.is_empty() => {
                self.is_subtype_rec(base, cx)
            }
            // Unfold a recursive reference -- after the lattice rules, so an
            // intersection or union meeting a reference decomposes first, which
            // lets a recursive member be compared against the reference rather
            // than the reference being unfolded past it. A union member reaches
            // this arm on its own; a meet the member rule does not place reaches
            // the same reading from its arm above.
            //
            // A reference the table does not hold names a set this query cannot
            // read, so no rule about the subject has anything to say -- and the
            // supertype's rule still does. A reference on the right denotes
            // exactly its definition, so a subject below the definition is below
            // the reference whatever the subject is: every set is below the
            // universe, one nobody can read included. A reference that resolves
            // reaches that rule through its definition's own descent, so it is
            // asked here only where the unfolding has no definition to descend
            // into, and a pair of declines is not decided twice.
            (Schema::Ref(id), _) if cx.defs.get(id.get()).is_none() => {
                self.below_a_reference(other, cx)
            }
            (Schema::Ref(_), _) => self.left_reduces_below(other, cx),
            (_, Schema::Ref(_)) => self.below_a_reference(other, cx),
            // Set and frozenset inclusion reduces to element inclusion: a
            // powerset of finite sets is inside another exactly where its
            // element is [FCB08, Lem. 6.30].
            (
                Schema::Coll {
                    container: a_kind,
                    element: a,
                },
                Schema::Coll {
                    container: b_kind,
                    element: b,
                },
            ) if a_kind == b_kind => {
                #[cfg(test)]
                let _crossing = goal_tests::goals::crossing();
                a.is_subtype_rec(b, cx)
            }
            // Same-kind sequence inclusion is language inclusion on the shapes.
            (
                Schema::Seq {
                    container: ka,
                    shape: sa,
                },
                Schema::Seq {
                    container: kb,
                    shape: sb,
                },
            ) if ka == kb => sa.shape_subtype(sb, cx),
            // Record and mapping inclusion.
            (
                Schema::KeyedMap {
                    fields: fa,
                    defaults: da,
                },
                Schema::KeyedMap {
                    fields: fb,
                    defaults: db,
                },
            ) => keyed_map_subtype(fa, da, fb, db, cx).or_else(|| {
                // A record holds as many entries as its keys, which no key alone says.
                if cx.is_asked_by_leaves() {
                    self.read_by_length(other, cx)
                } else {
                    Relation::Unknown
                }
            }),
            // Record inclusion on attributes: width and depth, no class in it.
            // The nominal half of a dataclass is a separate conjunct, and the
            // lattice rules below relate the meet to the meet.
            (Schema::AttrRecord { fields: fa }, Schema::AttrRecord { fields: fb }) => {
                attr_record_subtype(fa, fb, cx)
            }
            // Complement is contravariant: ¬A ⊆ ¬B exactly when B ⊆ A. That
            // puts `B` in the subject, where only the rules read its emptiness,
            // so where they decline an empty `B` settles the pair as it does in
            // the arm below, read by the set representation alone: the
            // descriptor route lowers `¬A` first, and a predicate or a class in
            // `A` leaves it nothing to lower.
            (Schema::Complement(a), Schema::Complement(b)) => b
                .is_subtype_rec(a, cx)
                .or_else(|| Relation::proven(b.holds_no_value(cx))),
            // `A ⊆ ¬B` is disjointness [FCB08, §4.1], which the meet `A ∧ B`
            // answers both ways: empty, the pair holds; inhabited, a value of
            // the meet is a value of `A` inside `B`, so outside `¬B`, and the
            // pair is refuted. `B` stands at a positive position of the meet,
            // and where a reference is being resolved the meet reads it there
            // as empty, a subset of the set it denotes, so a value it finds is
            // a value of the real meet. The rules are sound and incomplete,
            // so a meet they leave open is neither, and the opposite proof
            // is asked: `A ⊆ B` holding puts every value of `A` in `B`, which
            // needs `A` to have one, which the reading around this settles.
            //
            // Where both decline, an empty `B` still settles it: `¬B` is the
            // universe. The rules cannot empty a pattern beside a length, and
            // the set representation can, reading `B` alone -- where the
            // subject may have no descriptor at all, as a literal the oracle
            // cannot place has none.
            (_, Schema::Complement(inner)) => {
                match self.verdict_beside(inner, cx) {
                    Verdict::Empty => return Relation::Holds,
                    Verdict::Inhabited => return Relation::Fails,
                    Verdict::Unknown => {}
                }
                if self.is_subtype_rec(inner, cx).holds() {
                    Relation::of_mismatch(self.verdict_rec(cx))
                } else if self.spills_a_kind(other, cx) {
                    Relation::Fails
                } else if let Schema::Instance(_) = self
                    && let Some(below) = cx.oracle.leaf_subtype(self, other)
                {
                    // A class the bindings read as its values -- an enumeration
                    // that is the union of its members -- is below the
                    // complement exactly where each value is, and the meet the
                    // rule above asks reads the class as an atom. The union arm
                    // asks the same of a union supertype.
                    Relation::decided(below)
                } else {
                    Relation::proven(inner.holds_no_value(cx))
                }
            }
            (
                Schema::Refine {
                    base: narrow_base,
                    constraints: narrow_cons,
                },
                Schema::Refine {
                    base: wide_base,
                    constraints: wide_cons,
                },
            ) => refinement_subtype(narrow_base, narrow_cons, wide_base, wide_cons, cx)
                // The constraint rule only proves, so a pair it leaves unproven is
                // handed to the reading every pair with no rule gets, rather than
                // ending the match here. A refinement against a *non*-refinement
                // already reaches that reading, and it is written for a refinement
                // supertype -- so without this a refinement on both sides would be
                // the one pair kept from it, and a list refinement against an
                // integer one would walk the sets to learn that a list is not an
                // integer.
                .or_else(|| self.unstructured(other, cx)),
            // Against a non-refinement, a refinement inherits its base's
            // supertypes -- and inherits nothing else, so a pair this leaves
            // unproven is a pair with no rule of its own.
            (Schema::Refine { base, constraints }, _) => {
                self.a_refinement_below(base, constraints, other, cx)
            }
            (_, Schema::Literal(_)) if spills_past_a_table(self, other, cx) => Relation::Fails,
            _ => self.unstructured(other, cx),
        }
    }

    /// A refinement below a schema that is none: below it where its base is, as
    /// [`left_reduces_below`](Self::left_reduces_below) reads it, and outside it where its
    /// base is and what escapes fits the refinement's lengths
    /// ([`readings::an_escape_fits_the_lengths`]), which keeps the answer the base gave.
    /// Where the lengths count a mapping's names the refinement is one record
    /// ([`records::the_record_a_refinement_leaves`]), which answers for it.
    fn a_refinement_below(
        &self,
        base: &Schema,
        constraints: &[Constraint],
        other: &Schema,
        cx: &mut Cx<'_>,
    ) -> Relation {
        let below = base.is_subtype_rec(other, cx);
        below
            .proof_only()
            .or_else(|| self.unstructured(other, cx))
            .or_else(|| spilled_past_a_table(self, other, cx))
            .or_else(|| {
                if below != Relation::Fails {
                    Relation::Unknown
                } else if readings::an_escape_fits_the_lengths(base, constraints, other, cx) {
                    Relation::Fails
                } else {
                    records::the_record_a_refinement_leaves(self, cx)
                        .map_or(Relation::Unknown, |record| record.is_subtype_rec(other, cx))
                }
            })
    }

    /// An empty subject below `B` [BBC+26, (uninhabited)], asked where the rules
    /// declined.
    ///
    /// The remaining lattice bound, and the one that costs a walk: whether the
    /// *subject* is empty. It is asked last rather than first because a proof
    /// stands without it and a refutation is read against that same emptiness
    /// by [`witnessed`](Self::witnessed) on the way out -- so asking first
    /// would walk the subject on every pair the rules are about to decide
    /// anyway, which is a sixth of the repeating workload.
    ///
    /// The answer is identical either way. Both readings are sound, and an
    /// empty subject is below everything whichever of them says so.
    fn or_bounded(&self, answer: Relation, other: &Schema, cx: &mut Cx<'_>) -> Relation {
        match answer {
            Relation::Unknown if self.bounds_the_pair(other, cx) => Relation::Holds,
            answer => answer,
        }
    }

    /// What a pair no structural rule decided is worth, asked in one place.
    ///
    /// Four readings, in this order. Five **refutations**, each naming a
    /// value of the subject outside the supertype: the empty sequence below a
    /// length bound (`shorter_than`), a region the subject reaches past the
    /// supertype's (`spills_past`), a kind whose builtin the supertype's class
    /// does not derive from (`outside_the_class`), a kind the subject holds
    /// whole and the supertype holds none of (`spills_a_kind`), and two
    /// schemas that share no value (`disjoint_with`) -- the cheap disjointness, two discriminants
    /// that cannot overlap, a list beside a tuple, a set beside a mapping. Then
    /// the **oracle**, the only reader of a class or a constant, whose `None`
    /// is the decline it says it is. Then the supertype's own shape: a
    /// **refinement** is a subset of its base, so a subject outside the base is
    /// outside the refinement -- the value that refutes the one refutes the
    /// other, and it is the same value. Its proof carries only where the
    /// subject's own lengths entail every constraint
    /// ([`lengths_held`](Self::lengths_held)), since being inside the base says
    /// nothing else about the constraints. Last, what a **length** settles
    /// ([`read_by_length`](Self::read_by_length)): a refinement whose length is
    /// at most zero is the empty container, a sequence or a set shape holds one
    /// longer than a supertype's maximum, and a record's required fields alone
    /// may be a length it refuses; and a class under bounds holds a value a bound
    /// gives, which the supertype refuses. Last because the pairs it reads are
    /// rare and every pair before them would pay for asking first: on the
    /// matrix workload, asked beside `shorter_than`, it cost 0.95% of the
    /// instructions, and asked here, 0.27%.
    ///
    /// The oracle is asked before the refinement because it *proves* where the
    /// refinement reading only refutes: a literal below a predicate refinement
    /// is settled by running the predicate on the constant, and a reading that
    /// answered first would take that proof away.
    ///
    /// Every arm above that answers for a shape and then *declines* ends here
    /// rather than ending the match, because a decline is not an answer: such a
    /// pair has had no rule, and this is what a pair with no rule is worth.
    ///
    /// **The five refutations are ordered by cost, which is free to choose.**
    /// Each answers `Fails` on its own and none of them proves, so a pair any
    /// two of them refute is refuted whichever ran first -- the order decides
    /// which reading names the value, never whether one is named. What it does
    /// decide is what an *unrefuted* pair pays, and that pair pays all five.
    /// Four of them are a discriminant test and an oracle call for every
    /// subject but the universe and a complement, which `spills_a_kind` reads
    /// a kind at a time; `disjoint_with` walks both subtrees and reads the kind
    /// tags, so it is asked last and the pairs the cheap four refute never
    /// reach it.
    fn unstructured(&self, other: &Schema, cx: &mut Cx<'_>) -> Relation {
        if self.shorter_than(other) {
            return Relation::Fails;
        }
        if self.spills_past(other, cx.oracle) {
            return Relation::Fails;
        }
        if self.outside_the_class(other, cx.oracle) {
            return Relation::Fails;
        }
        if self.spills_a_kind(other, cx) {
            return Relation::Fails;
        }
        if self.disjoint_with(other, cx.oracle) {
            return Relation::Fails;
        }
        // A proof walks a literal's constant, which speaks for the literal only
        // where nothing the supertype asks tells two equal values apart; a
        // proof it cannot speak for is no answer, and the pair reads as one
        // the oracle declined.
        let leaf = cx
            .oracle
            .leaf_subtype(self, other)
            .filter(|&holds| match self {
                Schema::Literal(constant) if holds => {
                    the_constant_speaks_for_the_literal(*constant, other, cx.oracle, cx.defs)
                }
                _ => true,
            });
        match leaf {
            Some(true) => Relation::Holds,
            Some(false) => Relation::Fails,
            None => match other {
                // The proof carries where the subject's own lengths entail every
                // bound ([`Schema::lengths_entail`]): a closed record below a
                // mapping, and a set below a set, are below the refinement
                // wherever their lengths are its lengths. Only those two shapes
                // hold lengths, so every other subject pays the one test.
                Schema::Refine { base, constraints } => {
                    let below = self.is_subtype_rec(base, cx);
                    if (matches!(self, Schema::Coll { .. } | Schema::KeyedMap { .. })
                        && self.lengths_entail(constraints, cx.oracle))
                        || (cx.reads_leaves()
                            && self.holds_its_prefix_alone_within(constraints, cx))
                    {
                        below
                    } else {
                        below.refutation_only()
                    }
                }
                _ => Relation::Unknown,
            }
            // Last, and out of line behind the subject's discriminant: what a
            // length settles is read only of a pair everything above left open.
            .or_else(|| {
                if matches!(
                    self,
                    Schema::Refine { .. }
                        | Schema::Str
                        | Schema::Bytes
                        | Schema::Seq { .. }
                        | Schema::Coll { .. }
                        | Schema::KeyedMap { .. }
                ) {
                    self.read_by_length(other, cx)
                        .or_else(|| self.below_at_each_length(std::slice::from_ref(other), cx))
                        .or_else(|| {
                            if emptiness::holds_a_bound_outside(self, Some(other), cx) {
                                Relation::Fails
                            } else {
                                Relation::Unknown
                            }
                        })
                } else {
                    Relation::Unknown
                }
            }),
        }
    }

    /// Whether `self` and `other` denote the same set — mutual inclusion
    /// [Cas24, Def. 4].
    ///
    /// Like the relations it composes, the decision is bounded; a `false` can mean
    /// "not proven equivalent within the work bound" for an adversarial schema.
    #[must_use]
    pub fn is_equivalent(&self, other: &Schema) -> bool {
        self.is_equivalent_under(other, &NoLeafRelations, &[])
    }

    /// [`is_equivalent`](Self::is_equivalent) under a [`LeafRelations`] oracle and
    /// the recursive definitions.
    ///
    /// It holds exactly where
    /// [`subtype_relation_under`](Self::subtype_relation_under) proves both
    /// inclusions: a first asking reads the two on one budget, and where it
    /// declines each is asked as the relation asks it.
    #[must_use]
    pub fn is_equivalent_under(
        &self,
        other: &Schema,
        oracle: &dyn LeafRelations,
        defs: &[Schema],
    ) -> bool {
        // The first asking puts both inclusions to the rules and the sets on one
        // budget, so a pair they decide spends one ceiling, and its verdict does
        // not depend on which direction happened to allocate a fresh allowance
        // first.
        let first = self.equivalence_relation(other, oracle, defs, &Budget::new(DECISION_BUDGET));
        if first != Relation::Unknown {
            return first.holds();
        }
        // Where it declines, each inclusion is asked as the inclusion asks it:
        // the second asking, the narrowing deeper and the further asking are
        // the inclusion's, and a pair both of whose inclusions it proves is one
        // set. `(a | str) & (a | bytes)` and `a` for `a` the nested lists are
        // equivalent by the further asking alone.
        self.subtype_relation_under(other, oracle, defs).holds()
            && other.subtype_relation_under(self, oracle, defs).holds()
    }

    /// The three-valued form of
    /// [`is_equivalent_under`](Self::is_equivalent_under), on the caller's
    /// budget.
    ///
    /// Equivalence is the meet of two inclusions [Cas24, Def. 4], taken in the
    /// vocabulary both of them answer in: mutual inclusion, and the
    /// conjunction's own short circuit, rather than two booleans that have each
    /// forgotten whether they were refuted or merely unproven. The public form
    /// is `holds()` of this, which reads a decline as "not proven" -- the
    /// conservative answer.
    ///
    /// The budget is a parameter, as it is on the rules' own entry the tests
    /// drive: a cell the function allocates for itself is a path no test can
    /// drive at the one value that matters, and "the budget declines, it never
    /// refutes" is a claim about this path too.
    pub(crate) fn equivalence_relation(
        &self,
        other: &Schema,
        oracle: &dyn LeafRelations,
        defs: &[Schema],
        budget: &Budget,
    ) -> Relation {
        let mut cx = Cx::new(oracle, defs, budget);
        let mut within = |sub: &Schema, sup: &Schema| {
            sub.is_subtype_rec(sup, &mut cx)
                .or_else(|| sub.decided_by_sets(sup, &mut cx, true))
        };
        within(self, other).and(|| within(other, self))
    }
}

/// What one decision query threads through both of its recursions: the
/// leaf-relation oracle, the definitions that resolve references, the budget,
/// and the two stacks of hypotheses the recursions hold open.
///
/// One per query, built where the query starts and handed down by `&mut`, so
/// every rule takes one parameter for all of it and a call passes a pointer.
/// The two directions of an equivalence share one, as they share the budget.
/// The meets the emptiness recursion unfolds a reference into are a third
/// stack, kept off it on a list `emptiness.rs` keys by the budget, for the
/// cost that list's comment gives.
///
/// **Each stack is a path's, and is given back as it was.** A frame that
/// pushes pops before it returns, so a stack holds exactly the hypotheses open
/// above the frame reading it. The goal recursion pushes the trail and nothing
/// else, and the emptiness recursion pushes `visiting`.
///
/// **A goal asked under `visiting` reads it at positive positions only.** The
/// emptiness recursion asks goals where it subtracts records from a record
/// (`a_difference_of_sets` in `emptiness.rs`), so a goal can meet a reference
/// being resolved. The hypothesis is read in one place, the reference arm of
/// the emptiness recursion, and never under a complement, whose arm reads its
/// inner's region alone; every verdict a goal reads is of its subject or of a
/// meet with its supertype's complement, positive in `S ∧ ¬T`. The one meet a
/// goal builds with a part of its supertype itself -- a branch, a component, a
/// slot the subject shares no value with -- reads that part at a negative
/// position, and is asked only where no definition is being resolved
/// ([`Schema::shares_no_value_with_a_part_of_the_supertype`]). So an answer
/// under the hypothesis is an answer about the schema with that reference's
/// positive occurrences read as empty: a proof of the smaller set, and a
/// refutation standing on one of its values, which is a value of the real one.
/// The definition's emptiness is that smaller schema's, since a value of least
/// height needs no value of the definition at a positive position below it, and
/// nothing decided under the hypothesis outlives the frame that pushed it.
pub(super) struct Cx<'a> {
    oracle: &'a dyn LeafRelations,
    defs: &'a [Schema],
    budget: &'a Budget,
    /// The hypotheses open, `None` until a first is: a query that unfolds no reference
    /// opens none, and building and dropping two empty stacks was 7% of the decision
    /// workload.
    open: Option<Box<Open>>,
    /// The number this query's set readings are memoized under, given at the
    /// first one; zero until then ([`Readings`]).
    query: Cell<u64>,
    /// How far a goal the rules decline is read.
    reads: Reads,
    /// The steps left below which the goals answered are held ([`held`]).
    holds_below: u32,
    /// Whether the goal asked next was looked up and is held nowhere, so it is answered.
    was_looked_up: bool,
    /// The pair whose whole the sets have read, which a goal read by the sets does
    /// not read again; no pair where null.
    read_whole: (*const Schema, *const Schema),
}

/// What [`HELD`] keeps of the rules' answers at a query's root: the query's
/// number, the schema on the other side of the pair, the members, the members
/// the subject was placed below and the branches it was refuted below, one bit
/// a member each.
type Held = (u64, Schema, Members, u64, u64);

/// The widest meet whose members' answers at the root are kept ([`HELD`]), one
/// bit a member: past it the parts reading asks the rules again.
const MEMBERS_HELD: usize = u64::BITS as usize;

/// The rounds a union's branches are joined in ([`joined_at_a_part`]): a join may make a
/// branch agree with another in all but one part, so each is read again with what it is.
///
/// **This bound is cost.** A split of a record at each of its fields takes a round a field,
/// and a union written so that each join makes the next takes one a branch.
const ROUNDS_JOINED: usize = 64;

/// The answers the set representation gave the query running on this thread,
/// by the schemas asked and by the oracle and definitions they were read under.
///
/// A reading is a function of its schemas, the pool and the definitions, and
/// each build within it arms an allowance of its own and gives the enclosing
/// one back untouched ([`budget::under`]), so an answer read back here is the
/// answer a reading again would give: the memo changes no answer and no
/// allowance, only how often a build runs. A query asks one reading of every
/// goal its rules decline, and the goals repeat one meet many times over -- a
/// relation between two records nested past the depth the sets descend asks a
/// hundred and thirty-six readings of one meet -- so a reading is built once a
/// query rather than once a goal.
///
/// Each answer rests on no open hypothesis, which is what a memo inside the
/// coinductive procedure owes (`docs/dev/theory.md`, "A cache under
/// coinduction is revertible or absent"): a reading takes the pool and the definitions and
/// never the trail or the definitions being resolved, so no assumption a
/// failed disjunct abandons is in what it answers.
///
/// **Held beside the query, not on its context.** A query whose rules answer
/// is a few hundred instructions on the decision workload, and one pointer on
/// the context, never allocated, read 5.4% more there: building and dropping
/// it is that query's cost. A thread's queries run one at a time, so the memo
/// is the thread's, and an answer is held under the number of the query that
/// read it: a query is numbered at its first reading, a number is never given
/// twice on a thread, and a part of a query read under the same sets shares
/// its number, so an answer is read back by the query that read it and by no
/// other. A query a callback or a reading starts inside another has a number
/// of its own and leaves the outer one's answers where they are. Nothing is
/// asked as a query starts, so a query that reads nothing pays one word; the
/// memo is emptied when it holds [`READINGS_HELD`] answers, which bounds what
/// the finished queries' answers occupy and changes no answer. What is held is the answer and never a descriptor: a
/// descriptor of a few hundred atoms is what a reading builds to throw away.
///
/// Emptiness is held here. It is the reading the goals repeat -- the meet of a
/// record's kept members, the inner set of a complement -- and the pairs the asking
/// by leaves reads by the sets are held beside it ([`Pairs`]).
type Readings = FxHashMap<(u64, Keyed), bool>;

/// What a reading by the sets is read under, by where each stands: the oracle and the
/// definitions, borrowed for as long as a [`Question`] of them is open, so no other stands
/// there.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Sets {
    oracle: *const (),
    definitions: *const [Schema],
}

impl Sets {
    fn of(cx: &Cx<'_>) -> Self {
        Self {
            oracle: std::ptr::from_ref(cx.oracle).cast(),
            definitions: cx.defs,
        }
    }
}

/// The question whose askings are under way on this thread, which share the readings of
/// [`Readings`], [`Pairs`] and [`Values`], closed when dropped, unwinding included.
///
/// A question the rules leave open is asked up to a dozen times more, each time a query of
/// its own with steps of its own, and the askings meet the same sets: of the readings a
/// class outside a union of ten makes, two in three repeat one of an earlier asking. A
/// reading takes no step and rests on no hypothesis, being a function of its schema, the
/// oracle and the definitions, so what one asking read is what the next would.
///
/// **Opened where the rules decline**, so a question they decide pays nothing for it, and
/// under the number of the query that asked them. An asking of the same sets inside it, as
/// the bindings make of the pair at the bounds of its code, joins it. One of other sets, as a
/// callback makes, stands in its place, and closing that one leaves none open: the outer
/// question's later askings read for themselves, which costs a reading and changes no
/// answer. An oracle of no size has no address of its own, so none is opened for it.
struct Question {
    joined: bool,
}

#[derive(Clone, Copy)]
struct OpenQuestion {
    sets: Sets,
    number: u64,
}

impl Question {
    fn open(cx: &Cx<'_>) -> Self {
        let sets = Sets::of(cx);
        let joined = std::mem::size_of_val(cx.oracle) == 0
            || QUESTION.get().is_some_and(|question| question.sets == sets);
        if !joined {
            let number = cx.query();
            QUESTION.set(Some(OpenQuestion { sets, number }));
        }
        Self { joined }
    }
}

impl Drop for Question {
    fn drop(&mut self) {
        if !self.joined {
            QUESTION.set(None);
        }
    }
}

/// The sets' answers to the pairs a question asks them, by the question and the pair, held
/// for the reason [`Readings`] is and emptied at the same bound. A pair is read by the sets
/// with nothing open, so its answer rests on no open hypothesis: it is a function of the
/// pair, the oracle and the definitions, and a failed disjunct has nothing in it to roll
/// back.
///
/// Beside each answer stands the query it is held for, or zero where every asking of the
/// question may read it back. A goal the asking by leaves declines draws on an allowance its
/// query's goals share ([`GOALS_WORK`]), so what it leaves open another query's allowance may
/// decide; what it decides, it decides for each.
type Pairs = FxHashMap<(u64, Keyed, Keyed), (Relation, u64)>;

/// Whether the sets read a value of a schema the asking by leaves hands them
/// ([`Schema::a_value_the_sets_read`]), by the question and the schema, held for the
/// reason [`Pairs`] is and emptied at the same bound. Every meet and complement
/// of a pair is one, and a query of drawn JSON shapes asked the sets of a meet of
/// nine nodes 3,609 times, where a reading of one thread's queries asks it once.
type Values = FxHashMap<(u64, Keyed), bool>;

/// The most answers the memo holds before it is emptied.
///
/// A query that repeats a reading repeats it within a few hundred goals, and
/// the slowest relations of the record families hold a few dozen answers at
/// once; the bound is what keeps the finished queries' answers from piling up
/// on a thread that asks millions.
const READINGS_HELD: usize = 4096;

thread_local! {
    /// The question open on this thread ([`Question`]).
    static QUESTION: Cell<Option<OpenQuestion>> = const { Cell::new(None) };
    /// The readings of the queries on this thread, by query number.
    static READINGS: RefCell<Readings> = RefCell::new(Readings::default());
    /// The query whose declined goals [`GOALS_WORK`] last drew on, and the units
    /// left to them.
    static GOALS_POOL: Cell<(u64, u64)> = const { Cell::new((0, 0)) };
    /// The pairs the questions on this thread read by the sets, by question number.
    static PAIRS: RefCell<Pairs> = RefCell::new(Pairs::default());
    /// The query whose definitions were last read for whether each denotes a set, and
    /// whether each does ([`Cx::denotes_a_set`]).
    static EACH_DEFINITION_DENOTES_A_SET: Cell<(u64, bool)> = const { Cell::new((0, false)) };
    /// The values the askings by leaves on this thread read by the sets, by query number.
    static VALUES: RefCell<Values> = RefCell::new(Values::default());
    /// The query whose respelled meet is being asked on this thread, or zero
    /// where none is ([`a_meet_respelled_below`]). Held beside the query for the
    /// reason [`Readings`] is, and by number, so a query a callback starts
    /// inside the question asks its own respelled meets as a query of its own.
    static NARROWING: Cell<u64> = const { Cell::new(0) };
    /// The number the next query to read on this thread is given.
    static QUERIES: Cell<u64> = const { Cell::new(0) };
    /// The meet supertype the rules last declined at the root of a query on
    /// this thread ([`Schema::below_each_member_at_the_root`]): the query's
    /// number, the subject, the members, and the members the subject was
    /// placed below, one bit each; or the union subject they last declined
    /// there ([`Schema::each_member_below_at_the_root`]): the number, the
    /// supertype, the union's members, and the members placed below it; or
    /// the union supertype a branch of which they refuted there
    /// ([`Schema::each_branch_at_the_root`]): the number, the subject, the
    /// branches, and the branches refuted, in a field of their own. The root
    /// pair is one of the three, and each is read back by the pair it names;
    /// read by a pair it does not name, as the reverse direction of an
    /// equivalence can, a record names no member placed and no branch refuted,
    /// which asks the set representation as no record would. Held beside the
    /// query for the reason
    /// [`Readings`] is, and by number, so a query reads back only what it
    /// kept, and the members' storage is held, so no other meet's members are
    /// at that address while the record stands.
    static HELD: RefCell<Option<Held>> = const { RefCell::new(None) };
    /// The answers of the respelled meets the queries on this thread asked
    /// outside another's question ([`a_meet_respelled_below`]): by the query's
    /// number, the address of the meet's members, the allowance the question ran
    /// under and the head of the supertype asked ([`held::hash_by_the_head`]), so a meet
    /// asked below each branch of a long union compares none of them with another. Held
    /// beside the query for the reason [`Readings`] is, and by number; the members'
    /// storage is held, so no other meet's members are at that address while
    /// the answer stands; and emptied at [`READINGS_HELD`] entries.
    static ASKED_NARROWED: RefCell<AskedNarrowed> = RefCell::new(AskedNarrowed::default());
}

/// The table of [`ASKED_NARROWED`].
type AskedNarrowed = FxHashMap<NarrowedKey, Vec<(Members, Schema, Relation)>>;

/// Where an answer of [`ASKED_NARROWED`] is held.
type NarrowedKey = (u64, usize, u32, u64);

/// The place of `members` asked below `other` by `query` under the allowance `given`.
fn narrowed_key(query: u64, members: &Members, given: u32, other: &Schema) -> NarrowedKey {
    let mut head = FxHasher::default();
    held::hash_by_the_head(other, &mut head);
    let address = Arc::as_ptr(members).cast::<Schema>().addr();
    (query, address, given, head.finish())
}

/// How far a query reads a goal its rules decline, each reading past the one before: a
/// goal declined under one is asked again under a later one, and read back under an
/// earlier ([`held`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Reads {
    /// No further than the rules.
    ByRules,
    /// By the sets ([`Schema::decided_by_its_leaves`]).
    Leaves,
    /// By the sets, and where those leave it open for a subject apart from its supertype
    /// ([`Schema::outside_what_it_shares_nothing_with`]).
    Apart,
}

/// The level a test asks its goals at: by their leaves too, or by the rules alone.
#[cfg(test)]
fn leaves_where(read_by_the_sets: bool) -> Reads {
    if read_by_the_sets {
        Reads::Leaves
    } else {
        Reads::ByRules
    }
}

/// The hypotheses a query has open ([`Cx::open`]).
#[derive(Default)]
struct Open {
    /// The `(subject, supertype)` goals the goal recursion is unfolding a
    /// reference under, innermost last: a goal that comes back is answered by
    /// hypothesis, which is the greatest fixpoint read coinductively.
    trail: Vec<(Schema, Schema)>,
    /// The definitions the emptiness recursion is resolving, innermost last: a
    /// reference reached again is read as empty, the least fixpoint read
    /// inductively.
    visiting: Vec<DefIx>,
}

impl<'a> Cx<'a> {
    /// Whether a goal the rules decline is read by the sets.
    #[inline]
    fn reads_leaves(&self) -> bool {
        self.reads != Reads::ByRules
    }

    /// The context a query starts with: nothing assumed and nothing resolved.
    pub(super) fn new(
        oracle: &'a dyn LeafRelations,
        defs: &'a [Schema],
        budget: &'a Budget,
    ) -> Self {
        Self {
            oracle,
            defs,
            budget,
            open: None,
            query: Cell::new(0),
            reads: Reads::ByRules,
            holds_below: budget.left().saturating_sub(held::HELD_AFTER),
            was_looked_up: false,
            read_whole: (core::ptr::null(), core::ptr::null()),
        }
    }

    /// The context a question's second or further asking starts with ([`asked_again`],
    /// [`asked_distributed`]), which holds the goals it answers from its first step.
    pub(super) fn asked_further(
        oracle: &'a dyn LeafRelations,
        defs: &'a [Schema],
        budget: &'a Budget,
    ) -> Self {
        Self {
            holds_below: u32::MAX,
            ..Self::new(oracle, defs, budget)
        }
    }

    /// The goals assumed to hold ([`Open::trail`]).
    #[inline]
    fn trail(&self) -> &[(Schema, Schema)] {
        self.open.as_ref().map_or(&[], |open| &open.trail)
    }

    /// The definitions being resolved ([`Open::visiting`]).
    #[inline]
    fn visiting(&self) -> &[DefIx] {
        self.open.as_ref().map_or(&[], |open| &open.visiting)
    }

    /// The hypotheses open, to open or close one.
    #[inline(never)]
    fn opening(&mut self) -> &mut Open {
        self.open.get_or_insert_default()
    }

    /// `reading` run on at most `cap` of the steps left ([`Budget::within`]), its goals held
    /// as they are outside it: the steps a cap withholds are not steps the question spent.
    fn within<T>(&mut self, cap: u32, reading: impl FnOnce(&mut Self) -> T) -> T {
        let holds_below = self.holds_below;
        let withheld = self.budget.left().saturating_sub(cap);
        self.holds_below = holds_below.saturating_sub(withheld);
        let answer = self.budget.within(cap, || reading(self));
        self.holds_below = holds_below;
        answer
    }

    /// Whether the goals answered here are held ([`held`]).
    #[inline]
    fn holds_goals(&self) -> bool {
        self.budget.left() < self.holds_below
    }

    /// The members of `members` the rules placed `subject` below at the root of
    /// this query, one bit each, where they declined that meet there; `None`
    /// where they did not ([`HELD`]).
    ///
    /// The record is taken as it is read: a query reads it once, after the
    /// rules, and nothing a finished query kept is left to occupy the thread.
    fn held_below(&self, subject: &Schema, members: &Members) -> Option<u64> {
        let query = self.query.get();
        HELD.with_borrow_mut(Option::take)
            .and_then(|(at, of, kept, placed, _)| {
                (at == query && Arc::ptr_eq(&kept, members) && of == *subject).then_some(placed)
            })
    }

    /// The branches of `members` the rules refuted `subject` below at the root
    /// of this query, one bit each; none where they kept no such record
    /// ([`HELD`]). Taken as it is read, as [`held_below`](Self::held_below)
    /// takes it.
    fn refuted_at_the_root(&self, subject: &Schema, members: &Members) -> u64 {
        let query = self.query.get();
        HELD.with_borrow_mut(Option::take)
            .filter(|(at, of, kept, _, _)| {
                *at == query && Arc::ptr_eq(kept, members) && of == subject
            })
            .map_or(0, |(_, _, _, _, refuted)| refuted)
    }

    /// A context for a part of this query, which reads the same sets and so
    /// shares its memo.
    fn within_this_query(&self, budget: &'a Budget) -> Self {
        let mut cx = Self::new(self.oracle, self.defs, budget);
        cx.query.set(self.query());
        if self.holds_goals() {
            cx.holds_below = u32::MAX;
        }
        cx
    }

    /// Whether the asking under way is a question's asking by leaves, which distributes
    /// its meets and reads its leaves ([`Schema::asked_by_its_leaves`]). A reading that
    /// spends many steps is asked here alone: the asking has steps of its own, so it
    /// starves none of another's answers.
    pub(super) fn is_asked_by_leaves(&self) -> bool {
        self.reads_leaves() && DISTRIBUTING.with(Cell::get)
    }

    /// Whether no goal is assumed, no definition is being resolved and no meet is being
    /// unfolded, so what a goal answers here is a fact about its pair.
    fn rests_on_no_hypothesis(&self) -> bool {
        self.trail().is_empty()
            && self.visiting().is_empty()
            && !emptiness::OpenMeet::any_open(self.budget)
    }

    /// This query's number, given at its first reading.
    fn query(&self) -> u64 {
        if self.query.get() == 0 {
            self.query.set(QUERIES.with(|queries| {
                let next = queries.get() + 1;
                queries.set(next);
                next
            }));
        }
        self.query.get()
    }

    /// The number this query's set readings are held under: that of the question it is
    /// one asking of, and its own where it is no such asking ([`Question`]).
    fn question(&self) -> u64 {
        match QUESTION.get() {
            Some(question) if question.sets == Sets::of(self) => question.number,
            _ => self.query(),
        }
    }

    /// [`denotes_a_set_within`] this query's definitions, whose bodies are read once a
    /// query: a reading asks it of every complement it moves, and each such walk read the
    /// bodies of the references it met again.
    fn denotes_a_set(&self, schema: &Schema) -> bool {
        if self.defs.is_empty() {
            return denotes_a_set_within(schema, self.oracle, self.defs);
        }
        let query = self.query();
        let (read_for, mut each_does) = EACH_DEFINITION_DENOTES_A_SET.get();
        if read_for != query {
            each_does = every_definition_denotes_a_set(self.defs, self.oracle);
            EACH_DEFINITION_DENOTES_A_SET.set((query, each_does));
        }
        if each_does {
            denotes_a_set_beside(schema, self.oracle, self.defs.len())
        } else {
            denotes_a_set_within(schema, self.oracle, self.defs)
        }
    }

    /// The least `schema` holds whatever its callbacks answer: its minimal
    /// materialization [CD24, §2.2], each class whose `isinstance` is code, each
    /// predicate and each reference reaching one read as the bottom where it widens
    /// the set and as the top under a complement. `None` where that is nothing, which
    /// bounds no set below it.
    fn at_the_least(&self, schema: &Schema) -> Option<Schema> {
        self.at_its_bound(schema, Polarity::Narrow)
            .filter(|least| *least != Schema::Nothing)
    }

    /// The least or the most `schema` holds whatever its callbacks answer, its minimal or its
    /// maximal materialization [CD24, §2.2]. `None` where it holds no callback, and is its
    /// own bound.
    fn at_its_bound(&self, schema: &Schema, side: Polarity) -> Option<Schema> {
        schema.materialized(side, &|atom| match atom {
            Atom::Node(node) => self.denotes_a_set(node),
            Atom::Constraint(constraint) => !matches!(constraint, Constraint::Predicate(_)),
        })
    }

    /// What a split of a part leaves of `mine` past the branch holding `theirs`, and whether
    /// it is `mine ∖ theirs` or a set that holds it, which proves a cover and refutes none.
    ///
    /// The split proves a value of `mine` in `theirs` or in what is left. A callback asked on
    /// both sides may answer the two apart, and put the value in neither. So a callback `mine`
    /// carries too is left out of `theirs`, since it admits the values of `mine` as it stands
    /// ([`beside_what_it_holds`]), and what is left of `theirs` is read at the least it holds
    /// ([`at_the_least`](Self::at_the_least), [CD24, §2.2]): what it holds on every answer
    /// it holds on that one.
    fn split_past(&self, mine: &Schema, theirs: &Schema) -> (Schema, bool) {
        let less = |held: Schema| Schema::meet([mine.clone(), held.complement()]);
        if self.denotes_a_set(theirs) {
            return (less(theirs.clone()), true);
        }
        let theirs = beside_what_it_holds(mine, theirs);
        let held = if self.denotes_a_set(&theirs) {
            Some(theirs)
        } else {
            self.at_the_least(&theirs)
        };
        (held.map_or_else(|| mine.clone(), less), false)
    }

    /// Whether the set representation proves `schema` holds no value, read once
    /// a query ([`Readings`]).
    fn denotes_no_value(&self, schema: &Schema) -> bool {
        let key = (self.question(), Keyed(schema.clone()));
        if let Some(known) = READINGS.with(|readings| readings.borrow().get(&key).copied()) {
            return known;
        }
        let answer = schema.denotes_no_value(self.oracle, self.defs);
        READINGS.with(|readings| {
            let mut readings = readings.borrow_mut();
            if readings.len() >= READINGS_HELD {
                // Emptied in place: the table grown is the one refilled.
                readings.clear();
            }
            readings.insert(key, answer);
        });
        answer
    }

    /// What the set representation answers of `sub` below `sup`, read once a question
    /// ([`Pairs`]).
    fn below_by_the_sets(&self, sub: &Schema, sup: &Schema) -> Relation {
        self.read_as_a_pair(sub, sup, 0, || {
            Some(sub.descriptor_contained_in(sup, self.oracle, self.defs))
        })
    }

    /// The answer held of a pair ([`Pairs`]), or `reading`'s, held in its turn. `query` is
    /// the one whose allowance the reading draws on, or zero where it arms its own, and
    /// what a reading leaves open under the one is held for that query alone. A `reading`
    /// that is refused answers `None`, and holds nothing.
    fn read_as_a_pair(
        &self,
        sub: &Schema,
        sup: &Schema,
        query: u64,
        reading: impl FnOnce() -> Option<Relation>,
    ) -> Relation {
        let key = (self.question(), Keyed(sub.clone()), Keyed(sup.clone()));
        let held = PAIRS.with_borrow(|pairs| pairs.get(&key).copied());
        if let Some((answer, under)) = held
            && (under == 0 || under == query)
        {
            return answer;
        }
        let Some(answer) = reading() else {
            return Relation::Unknown;
        };
        let under = if answer == Relation::Unknown {
            query
        } else {
            0
        };
        PAIRS.with_borrow_mut(|pairs| {
            if pairs.len() >= READINGS_HELD {
                pairs.clear();
            }
            pairs.insert(key, (answer, under));
        });
        answer
    }

    /// Whether the set representation reads a value of `schema`, which holds no
    /// reference, read once a question ([`Values`]).
    fn reads_a_value(&self, schema: &Schema) -> bool {
        let key = (self.question(), Keyed(schema.clone()));
        if let Some(known) = VALUES.with_borrow(|values| values.get(&key).copied()) {
            return known;
        }
        let answer =
            lower(schema, self.oracle).is_some_and(|set| set.emptiness() == Verdict::Inhabited);
        VALUES.with_borrow_mut(|values| {
            if values.len() >= READINGS_HELD {
                values.clear();
            }
            values.insert(key, answer);
        });
        answer
    }

    /// Decide `goal` with the goal itself on the trail, and take it off after.
    ///
    /// The trail is Amadio & Cardelli's, a set of pairs assumed while they are
    /// decided [AC93, §1.5], held as a stack of terms rather than of addresses
    /// [AC93, §4.4] and popped rather than kept. Assuming the goal is the
    /// coinduction principle: a set of pairs that holds the goal, and that the
    /// rules reduce to pairs of itself, proves every pair it holds [BH98, §4.2].
    ///
    /// The two places a reference is unfolded assume here, and the test-side
    /// recorder is told how deep the trail stands, so the longest trail a query
    /// builds is a number a test reads rather than a sentence a page keeps.
    fn assuming(
        &mut self,
        goal: (Schema, Schema),
        decide: impl FnOnce(&mut Self) -> Relation,
    ) -> Relation {
        #[cfg(test)]
        let _open = goal_tests::goals::held_open(&goal.0, &goal.1);
        self.opening().trail.push(goal);
        #[cfg(test)]
        goal_tests::goals::trail(self.trail().len());
        let answer = decide(self);
        self.opening().trail.pop();
        answer
    }
}

/// Whether some two members are provably disjoint (distinct concrete kinds,
/// `bool ⊆ int` aside), so their intersection is empty: positives of two kinds
/// meet in nothing [FCB08, (5)]. This decides the structural-kind disjointness
/// (a list is never a set) the scalar region bitset cannot see.
///
/// A complement is no positive: it has values of every kind but the one it leaves
/// out whole, so [`Schema::disjoint_with`] tells it from no member that holds a
/// value. It is passed over, and a meet of `n` of them asks of none of the
/// `n * (n - 1) / 2` pairs they make.
#[inline]
fn has_disjoint_pair(members: &[Schema], oracle: &dyn LeafRelations) -> bool {
    #[cfg(test)]
    goal_tests::goals::asked_a_rule("a disjoint pair");
    let is_a_positive = |member: &&Schema| !matches!(member, Schema::Complement(_));
    let mut positives = members.iter().filter(is_a_positive);
    while let Some(one) = positives.next() {
        if positives
            .clone()
            .any(|other| one.disjoint_with(other, oracle))
        {
            return true;
        }
    }
    false
}

/// A refinement below another: the base narrows and every constraint holds.
///
/// A refinement is a subset of its base. Against another refinement the base
/// must subtype and every constraint of the supertype must hold of every
/// subtype value, Sub-Base's entailment [JV20, Fig. 3.4] without a solver:
/// either it appears verbatim, or it is entailed by the subtype's bounds (a
/// tighter lower, upper or length bound entails a looser one, decided through
/// the ordering oracle), or a length bound is entailed by the lengths a set or
/// a record base keeps to without writing them
/// ([`lengths_entail`](Schema::lengths_entail)), or every word a `str` under patterns and
/// lengths holds keeps to it ([`words_keep_to`]), or, where either side holds a step
/// ([`is_a_step`]), every number between the subject's bounds that its steps divide does
/// ([`numbers_keep_to`]). A bound the oracle cannot compare and a non-order constraint stay
/// on the verbatim path, so a constraint neither written nor entailed leaves the pair
/// unproven rather than refuted.
fn refinement_subtype(
    narrow_base: &Schema,
    narrow_cons: &[Constraint],
    wide_base: &Schema,
    wide_cons: &[Constraint],
    cx: &mut Cx<'_>,
) -> Relation {
    let within = narrow_base.is_subtype_rec(wide_base, cx).proof_only();
    let proven = within.and(|| {
        Relation::proven(wide_cons.iter().all(|constraint| {
            narrow_cons.contains(constraint)
                || constraint_entailed(constraint, narrow_base, narrow_cons, cx.oracle)
                || (matches!(narrow_base, Schema::Coll { .. } | Schema::KeyedMap { .. })
                    && narrow_base.lengths_entail(core::slice::from_ref(constraint), cx.oracle))
        }))
    });
    if proven != Relation::Unknown {
        return proven;
    }
    let kept = words_keep_to(narrow_base, narrow_cons, wide_cons).or_else(|| {
        if narrow_cons.iter().chain(wide_cons).any(is_a_step) {
            numbers_keep_to(narrow_base, narrow_cons, wide_cons, cx.oracle)
        } else {
            Relation::Unknown
        }
    });
    match kept {
        Relation::Holds => within,
        read => read,
    }
}

#[cfg(test)]
mod budget_tests;

#[cfg(test)]
mod goal_tests;

#[cfg(test)]
mod tests;
