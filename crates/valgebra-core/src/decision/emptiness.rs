//! Emptiness: whether a schema denotes no value, as a three-valued verdict.
//!
//! The question every relation reduces to. Subtyping is the emptiness of a
//! difference and equivalence is two of those, so this is the module the other
//! two rest on. It reads the simulation of [FCB08, Def. 6.9] by recursion over
//! the constructors rather than as a saturation, a node met again on its own
//! path taken as empty [LN26, §5.1], which is the coinductive hypothesis -- a
//! union is empty when every member is, a meet when its members share no value,
//! a product when a component is -- with the value-region partition folded in
//! the same pass, so a Boolean node reads its children's regions in constant
//! time.
//!
//! The answer is three-valued because a refutation needs it: `Unknown` is not
//! a proof of emptiness and not a proof of inhabitation, and the boolean the
//! public entry points return folds it into "not proved empty". Where the rules
//! here decline, the question is asked once more of the *set* the schema
//! denotes, under the lowering's bound on what building it may cost.

use std::cell::{Cell, OnceCell, RefCell};
use std::sync::Arc;

use rustc_hash::FxHashMap;

use crate::descr::classes::Reach;
use crate::descr::lower::{
    Operand, an_empty_reading_stands, float_multiples, read_widened, words_narrowed_to,
};
use crate::ir::{
    Attribute, ClassIx, ConstIx, Constraint, Constraints, DefIx, Field, MapClause, Members,
    Polarity, REACHED, Schema,
};
use crate::kind::{Kind, Region, Regions};
use crate::oracle::{SCANNED, denotes_a_set_within};
use crate::unordered_pairs;
use crate::verdict::{Relation, Verdict};

use super::constraints::{
    Density, Multiples, a_word_of, bounds_unsatisfiable, is_a_step, longest, shortest,
    tightest_bounds,
};
use super::copies::{Of, holds_copies};
use super::held::{Hypotheses, Keyed};
use super::literals::{FiniteMeet, a_meet_read_by_its_constants, misses_a_fresh_object};
use super::readings::{EVERY_KIND, kinds_asked};
use super::records::{
    empty_without_the_maps_unread, holds_a_map, keyed_map_meet_verdict, keyed_map_minus_keyed_maps,
    maps_apart_at_a_type, maps_meeting_in_nothing_beside_a_member, the_required_names_verdict,
};
use super::{
    Budget, Cx, DECISION_BUDGET, DISTRIBUTING, LEAF_READING, LeafRelations, NARROWING,
    NODES_A_STEP, NoLeafRelations, Question, READINGS_HELD, Reads, a_bound_is_met,
    a_meet_holding_a_union, asked_again, asked_distributed, asks_again, bounds_met, descending,
    has_complementary_pair, has_disjoint_pair, pushed_complement_is_placed, respelling, spend,
    spend_at_once,
};

impl Schema {
    /// Whether this schema is provably empty — denotes no value. Complete on the
    /// scalar fragment (every Boolean combination of scalar atoms) and on the
    /// structural fragment reached here — a sequence whose regex matches no
    /// sequence, a keyed map with an impossible required field, and a union of
    /// empties — and sound everywhere else: it never reports a non-empty schema
    /// as empty. A set or frozenset is never empty (the empty collection is
    /// always a member). To resolve recursive references, use
    /// [`is_empty_under`](Self::is_empty_under).
    ///
    /// Where the rules decline, the question is asked again of the *set* the
    /// schema denotes, under a bound on what building it may cost, which
    /// decides a container meet, a complement nested inside another, and a kind
    /// against its own literals. What is left undecided is what no bounded descriptor holds: an
    /// unresolved recursive reference, a predicate, and a schema past one of the
    /// build's bounds.
    ///
    /// The decision is bounded: a deeply nested adversarial schema that would take
    /// more than a fixed number of steps stops and returns `false`, so a `false`
    /// means "not proven empty within the work bound", not necessarily "non-empty".
    /// A real schema decides far inside the bound. The scalar-region check is folded
    /// bottom-up from each node's children, so nested Boolean structure is decided
    /// in time linear in its size rather than by re-walking each subtree per level.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.is_empty_with(&NoLeafRelations, &[])
    }

    /// Like [`is_empty`](Self::is_empty), but resolving recursive references
    /// through `defs`, so an uninhabited recursive schema — a mandatory
    /// self-reference with no base case — is detected. A reference `defs` does
    /// not resolve stays conservative (never reported empty).
    #[must_use]
    pub fn is_empty_under(&self, defs: &[Schema]) -> bool {
        self.is_empty_with(&NoLeafRelations, defs)
    }

    /// Like [`is_empty_under`](Self::is_empty_under), but with an `oracle` that
    /// can order the pool values behind refinement bounds, so an unsatisfiable
    /// bound conjunction (a lower bound above an upper bound) is detected.
    #[must_use]
    pub fn is_empty_with(&self, oracle: &dyn LeafRelations, defs: &[Schema]) -> bool {
        let met = bounds_met();
        let budget = Budget::new(DECISION_BUDGET);
        let mut cx = Cx::new(oracle, defs, &budget);
        let first = self.emptiness_on(&mut cx);
        // As the relation's entry leaves one that opened nothing.
        if first != Verdict::Unknown {
            if cx.open.is_none() {
                std::mem::forget(cx);
            }
            return first == Verdict::Empty;
        }
        let _question = Question::open(&cx);
        let answer = if asks_again(met, &budget) {
            asked_again(|budget| self.emptiness_on(&mut Cx::asked_further(oracle, defs, budget)))
        } else {
            first
        };
        match answer {
            Verdict::Unknown => self.emptiness_asked_further(oracle, defs) == Verdict::Empty,
            answer => answer == Verdict::Empty,
        }
    }

    /// Whether a set every asking left undecided is empty or holds a value, asked once
    /// more ([`asked_distributed`]) where it is a meet holding a union; `Unknown` for any
    /// other set. A union a complement hides is one the meet holds:
    /// `R ∧ ¬(¬(A ∪ B) ∪ C)` is read as `R ∧ (A ∪ B) ∧ ¬C`
    /// ([`Schema::complements_pushed_to_ask`]).
    ///
    /// A meet less a set of a container it holds, or less two sets of one container, is asked
    /// by its leaves first: `R ∧ ¬I ∧ ¬J` is empty where `R ⊆ I ∪ J` [FCB08, §4.1], which the
    /// reading of a complement at a time asks of the rules alone
    /// ([`Schema::below_the_set_it_complements`]) and the asking by leaves of every goal under
    /// it. The union is a term no member wrote, so it is asked here, once a question and under
    /// steps of its own, and in no goal below.
    ///
    /// Out of line and cold, as the relation's own further asking is, so `is_empty` holds one
    /// test for it.
    #[cold]
    #[inline(never)]
    pub(super) fn emptiness_asked_further(
        &self,
        oracle: &dyn LeafRelations,
        defs: &[Schema],
    ) -> Verdict {
        let nearer = self.without_the_kinds_it_misses(oracle, defs);
        let read = nearer.as_ref().unwrap_or(self);
        match read.read_further(oracle, defs, None) {
            Verdict::Unknown
                if asked_distributed(|budget| read.a_part_is_empty_alone(oracle, defs, budget))
                    || read.is_empty_at_the_most(oracle, defs) =>
            {
                Verdict::Empty
            }
            verdict => verdict,
        }
    }

    /// Whether this set is empty with each callback in it taking the most, every value where
    /// it widens the set and none under a complement. A type is empty under every assignment
    /// of sets to its variables only where it is under that one [LN26, §5.1], so no answer a
    /// callback gives puts a value in it: `{"a": P, "b": str}` and `dict[Literal["a", "b"],
    /// int]` share no dict, whatever `P` takes.
    ///
    /// The bound holds no callback, so the sets read it, where they decline the set itself.
    pub(super) fn is_empty_at_the_most(&self, oracle: &dyn LeafRelations, defs: &[Schema]) -> bool {
        asked_distributed(|budget| {
            let cx = &mut Cx::asked_further(oracle, defs, budget);
            cx.at_its_bound(self, Polarity::Widen)
                .is_some_and(|most| most.emptiness_on(cx) == Verdict::Empty)
        })
    }

    /// The readings of [`emptiness_asked_further`](Self::emptiness_asked_further) that read
    /// the set whole, each under steps of its own, or all of them `within` one budget.
    fn read_further(
        &self,
        oracle: &dyn LeafRelations,
        defs: &[Schema],
        within: Option<&Budget>,
    ) -> Verdict {
        let asked = |ask: &dyn Fn(&Budget) -> Verdict| match within {
            Some(budget) => ask(budget),
            None => asked_distributed(ask),
        };
        let pushed = if a_meet_holding_a_union(self) {
            None
        } else {
            self.complements_pushed_to_ask()
        };
        let read = pushed.as_ref().unwrap_or(self);
        if read.is_below_what_it_leaves_out(oracle, defs) {
            let verdict = asked(&|budget| {
                let mut cx = Cx::asked_further(oracle, defs, budget);
                cx.reads = Reads::Leaves;
                read.emptiness_on(&mut cx)
            });
            if verdict != Verdict::Unknown {
                return verdict;
            }
        }
        if !a_meet_holding_a_union(read) {
            return Verdict::Unknown;
        }
        let verdict =
            asked(&|budget| read.emptiness_on(&mut Cx::asked_further(oracle, defs, budget)));
        if verdict != Verdict::Unknown {
            return verdict;
        }
        asked(&|budget| {
            if read.empty_a_branch_at_a_time(UNIONS_BRANCHED, oracle, defs, budget) {
                Verdict::Empty
            } else {
                Verdict::Unknown
            }
        })
    }

    /// Whether a part every value of this set holds is empty, each part asked every reading
    /// `is_empty` asks of a set: a product is empty exactly where a component is
    /// [FCB08, Lem. 6.5], and a record where a field it requires is [Cas23, (11)].
    ///
    /// A meet of containers is read as the one container of its parts' meets, a meet of
    /// products being the product of the components' [FCB08, Lem. 6.5] and one of maps their
    /// pointwise meet [Cas23, (12)]. So `tuple[A, R]` met with `tuple[B, S]` is read empty
    /// wherever `R` met with `S` is asked alone. The rules read a part by themselves, and no
    /// member of the meet wrote that part.
    ///
    /// The parts share one budget, so a container of many a caller may hold is asked no more
    /// than one set is, and a union is empty where each branch is.
    pub(super) fn a_part_is_empty_alone(
        &self,
        oracle: &dyn LeafRelations,
        defs: &[Schema],
        budget: &Budget,
    ) -> bool {
        let one = match self {
            Schema::Intersection(members) => {
                super::readings::a_meet_as_the_one_container(members, defs)
            }
            _ => None,
        };
        let empty = |part: &Schema| {
            budget.left() > 0
                && descending(budget, false, || {
                    let cx = &mut Cx::asked_further(oracle, defs, budget);
                    let verdict = match part.emptiness_on(cx) {
                        Verdict::Unknown => part.read_further(oracle, defs, Some(budget)),
                        verdict => verdict,
                    };
                    verdict == Verdict::Empty
                        || (verdict == Verdict::Unknown
                            && part.a_part_is_empty_alone(oracle, defs, budget))
                })
        };
        match one.as_ref().unwrap_or(self) {
            Schema::Nothing => true,
            Schema::Union(branches) => branches.iter().all(empty),
            read => super::readings::parts_every_value_holds(read, defs)
                .iter()
                .any(empty),
        }
    }

    /// Whether this meet is empty with each branch of one of its unions, the one of the
    /// fewest: a meet distributes over a union [FCB08, Lem. 6.2], and a union is empty
    /// where each of its members is.
    ///
    /// Each clause is a set of its own here, asked every reading `is_empty` asks, where the
    /// distribution before this one reads a clause by the rules alone. A meet of two unions
    /// each branch of which shares nothing with the other's, over a recursive set, is read
    /// empty so: `(x & ~y | ~x & ~z) & (x & y | ~x & z)` for the 504 ways to choose three
    /// of nine schemas, where 55 are open without it. The clauses share one budget, and
    /// the first not read empty ends the reading.
    ///
    /// A clause left open is read by the branches of a union of its own, the normal form
    /// being distributed over every one [FCB08, Lem. 6.2], for `unions` of them and while
    /// steps are left.
    pub(super) fn empty_a_branch_at_a_time(
        &self,
        unions: usize,
        oracle: &dyn LeafRelations,
        defs: &[Schema],
        budget: &Budget,
    ) -> bool {
        if unions == 0 || budget.left() == 0 {
            return false;
        }
        let Schema::Intersection(members) = self else {
            return false;
        };
        let Some((at, branches)) = members
            .iter()
            .enumerate()
            .filter_map(|(at, member)| match member {
                Schema::Union(branches) => Some((at, branches)),
                _ => None,
            })
            .min_by_key(|(_, branches)| branches.len())
        else {
            return false;
        };
        branches.iter().all(|branch| {
            let clause = members
                .iter()
                .enumerate()
                .map(|(other, member)| if other == at { branch } else { member }.clone());
            let clause = Schema::meet_within(clause, defs);
            clause.emptiness_on(&mut Cx::asked_further(oracle, defs, budget)) == Verdict::Empty
                || clause.empty_a_branch_at_a_time(unions - 1, oracle, defs, budget)
                || clause.a_part_is_empty_alone(oracle, defs, budget)
        })
    }

    /// The verdict [`is_empty_with`](Self::is_empty_with) reads, in one
    /// asking under `cx`: the readings of the set; then a meet the sets find
    /// a value in ([`the_sets_find_a_value`](Self::the_sets_find_a_value)),
    /// which is inhabited; then a meet holding complements and a complement read
    /// as the relations they are. What these leave open is read again with its
    /// complements read against each other ([`Schema::complements_canceled`]), and then
    /// pushed to its atoms ([`Schema::complements_pushed_to_atoms`]), as the relation
    /// below `nothing` reads its subject.
    pub(super) fn emptiness_on(&self, cx: &mut Cx<'_>) -> Verdict {
        match self.emptiness_under(cx) {
            Verdict::Unknown => self.emptiness_left_open(cx),
            verdict => verdict,
        }
    }

    /// The readings [`emptiness_on`](Self::emptiness_on) asks of a set its rules leave
    /// open. Out of line, so a question the rules answer keeps none of their registers.
    #[inline(never)]
    fn emptiness_left_open(&self, cx: &mut Cx<'_>) -> Verdict {
        if let Some(nearer) = self.without_the_kinds_it_misses(cx.oracle, cx.defs) {
            return nearer.emptiness_on(cx);
        }
        match self.emptiness_past_the_rules(cx) {
            Verdict::Unknown => {}
            verdict => return verdict,
        }
        let fewer = self.complements_canceled(&|schema: &Schema| cx.denotes_a_set(schema));
        let pushed = fewer.as_ref().unwrap_or(self).complements_pushed_to_ask();
        [fewer, pushed]
            .into_iter()
            .flatten()
            .map(|read| read.emptiness_as_spelled(cx))
            .find(|verdict| *verdict != Verdict::Unknown)
            .unwrap_or(Verdict::Unknown)
    }

    /// The readings [`emptiness_on`](Self::emptiness_on) asks, of the set as it is
    /// spelled.
    pub(super) fn emptiness_as_spelled(&self, cx: &mut Cx<'_>) -> Verdict {
        match self.emptiness_under(cx) {
            Verdict::Unknown => self.emptiness_past_the_rules(cx),
            verdict => verdict,
        }
    }

    /// The readings of a set its rules and its one lowering left open, asked of it with the
    /// products it leaves out joined ([`Self::with_its_complements_joined`]). Out of line, so
    /// a question the rules answer pays one test for them: written in their caller, they cost
    /// `--decision` 1.2% more instructions.
    #[inline(never)]
    fn emptiness_past_the_rules(&self, cx: &mut Cx<'_>) -> Verdict {
        let joined = self.with_its_complements_joined(cx);
        let read = joined.as_ref().unwrap_or(self);
        if read.the_sets_find_a_value(cx) {
            return Verdict::Inhabited;
        }
        if *read == Schema::Nothing || read.read_as_a_relation_empty(cx) {
            Verdict::Empty
        } else {
            Verdict::Unknown
        }
    }

    /// Whether a set the emptiness readings left open is empty as a relation
    /// reads it: a meet holding a complement below the set it complements, a
    /// complement of the universe, and a union whose every member is one of
    /// these or read empty, as the relation below `nothing` reads a union a
    /// member at a time. Out of line behind the discriminant test its callers
    /// ask, so a question about any other schema pays the one test.
    #[inline(never)]
    pub(super) fn read_as_a_relation_empty(&self, cx: &mut Cx<'_>) -> bool {
        match self {
            Schema::Intersection(_) => self.below_the_set_it_complements(cx).holds(),
            Schema::Complement(_) => self.complement_of_the_universe(cx).holds(),
            Schema::Union(members) => members.iter().all(|member| {
                member.emptiness_under(cx) == Verdict::Empty || member.read_as_a_relation_empty(cx)
            }),
            _ => false,
        }
    }

    /// Whether the set representation finds a value in this meet, read as the
    /// relation below `Nothing` reads its subject ([`Schema::descriptor_contained_in`]),
    /// for a meet the readings after it would read dearly: one holding
    /// [`COMPLEMENTS_READ_DEARLY`] complements or more, each asked as a relation
    /// of the rest ([`below_the_set_it_complements`](Self::below_the_set_it_complements)),
    /// or one holding a complement beside a union, whose undecided reading the
    /// further asking distributes and reads again. A set is empty exactly where
    /// it is below the empty set [FCB08, §4.1], so a value the sets find refutes
    /// the emptiness, and the question ends inhabited where the relation's own
    /// reading ends it: both procedures find the value by one reading. The
    /// reading spends no step, as no lowering does, so it starves nothing after
    /// it, and a meet whose lowering the bounds refuse reads as before.
    #[inline(never)]
    fn the_sets_find_a_value(&self, cx: &Cx<'_>) -> bool {
        let Schema::Intersection(members) = self else {
            return false;
        };
        let complements = members
            .iter()
            .filter(|member| matches!(member, Schema::Complement(_)))
            .count();
        let read_again = complements > 0
            && members
                .iter()
                .any(|member| matches!(member, Schema::Union(_)));
        (complements >= COMPLEMENTS_READ_DEARLY || read_again)
            && cx.below_by_the_sets(self, &Schema::Nothing) == Relation::Fails
    }

    /// This meet with the products it complements joined where they agree in every part but
    /// one ([`products_joined`](super::products_joined)), or `None` where no two do. The
    /// complement of a union is the meet of its members' complements [FCB08, Lem. 6.2], so
    /// `¬(s₁ × t) ∩ ¬(s₂ × t)` is `¬((s₁ ∪ s₂) × t)`, one complement to ask of the other
    /// members where each set was. A complement of what runs a callback stays as it is,
    /// being no set's.
    #[inline(never)]
    pub(super) fn with_its_complements_joined(&self, cx: &Cx<'_>) -> Option<Schema> {
        let Schema::Intersection(members) = self else {
            return None;
        };
        let (mut left_out, mut beside) = (Vec::new(), Vec::new());
        for member in members.iter() {
            match member {
                Schema::Complement(inner) if cx.denotes_a_set(inner) => {
                    left_out.push((**inner).clone());
                }
                member => beside.push(member.clone()),
            }
        }
        let joined = super::products_joined(&left_out, cx.defs)?;
        beside.extend(joined.into_iter().map(Schema::complement));
        Some(Schema::meet_within(beside, cx.defs))
    }

    /// A meet holding complements, read as the relations it is, at the root of
    /// a question every decider declined: `R ∩ ¬I` is empty exactly where
    /// `R ⊆ I` [FCB08, §4.1], `R` the meet of the other members, each
    /// complement of a set taken in turn as `¬I`
    /// ([`below_one_complement`](Self::below_one_complement)). The relation's
    /// rules read a record below a record field by field where the meet's
    /// readings distribute it, so a meet of records over the JSON value whose
    /// field holds a `complex`, met with the complement of the record of JSON
    /// fields, is proved empty. `is_empty`, the relation below `Nothing` and
    /// the relation's two lattice bounds -- a meet it reads empty is below
    /// every supertype, and a subject below a complement is asked through its
    /// meet with the inner set -- all ask it, so they answer alike, as they ask
    /// [`complement_of_the_universe`](Self::complement_of_the_universe) of a
    /// complement; asked inside every meet a question reaches, it took the
    /// steps the questions around it decided with.
    ///
    /// One complement at a time, so each pair asked is one the relation asks of
    /// the same terms, a meet of the members against one of their inner sets,
    /// and a query's goals stay drawn from its own terms: the union of the
    /// inner sets, which `R ∩ ¬I ∩ ¬J ⊆ ∅` is too as `R ⊆ I ∪ J`, is a term
    /// none of them wrote, and the last asking's ([`Schema::emptiness_asked_further`]).
    /// `I` must denote a set: a callback, or a class whose
    /// `isinstance` is code, may answer its two occurrences apart, so `P ∩ ¬P`
    /// holds a value the relation `P ⊆ P` says nothing about. A complement of
    /// such a set stays in `R` as written, a member like any other, and is read
    /// last at the least it holds, each callback in it taking nothing
    /// ([`Cx::at_the_least`]): `R ⊆ I⁻` proves the meet empty whatever the
    /// callback answers, `I⁻` being inside `I` under every answer [CD24, §2.2].
    /// So `list[nothing] ∩ ¬list[C]` holds no list, whatever `C` is, and `P ∩ ¬P`
    /// is left open.
    ///
    /// Asked under an allowance of its own, charged to nothing, so it starves no
    /// reading after it, and shared by the complements a meet holds
    /// ([`complements_allowance`]): each asks a relation of a rest holding the
    /// others, as a respelled pair is asked, so the allowance is the asking's
    /// respelling allowance a complement taken
    /// ([`respelling`]), and never more than the question
    /// has left. A meet nothing decides then spends what that many respellings
    /// would, where with every step the question had left each of its askings
    /// spent them all. A reading stopped at the allowance meets a bound, so the
    /// question is asked again ([`asked_again`]) with
    /// [`RESPELLING_AGAIN`](super::RESPELLING_AGAIN) a complement, sixteen times
    /// as many: a union of length bounds below another, which the rules prove
    /// only past [`RESPELLING`](super::RESPELLING) steps, is decided there
    /// (`test_a_meet_holding_a_complement_is_read_as_its_relation`). The
    /// rules it asks never ask it again, so a query asks it a fixed number of
    /// times and spends at most that multiple of its budget.
    ///
    /// Each complement read is the rest merged with one negated set before any
    /// complete reading, a tentative test in the sense of [BBC+26, §6.2, Alg. 3]
    /// that answers the meet where it proves, and the tests before it "must fail
    /// rapidly". Theirs drops the other negations and is cheap by construction;
    /// this one keeps them in the rest, so the allowance is what keeps a
    /// declining test rapid.
    ///
    /// The relation's readings past the sets are not asked here:
    /// they reach this reading again through the respellings, each time under
    /// steps of its own and at no depth, and drawn questions overflowed the
    /// stack. The sets themselves are, of the branches of `I` the rest meets
    /// ([`Schema::below_the_branches_it_meets`]), which reach nothing.
    /// Out of line behind the discriminant test its callers ask, so a question
    /// about any schema but a meet pays the one test.
    #[inline(never)]
    pub(super) fn below_the_set_it_complements(&self, cx: &Cx<'_>) -> Relation {
        let joined = self.with_its_complements_joined(cx);
        let Schema::Intersection(members) = joined.as_ref().unwrap_or(self) else {
            return Relation::Unknown;
        };
        let (mut taken, mut at_the_least) = (Vec::new(), Vec::new());
        for (at, member) in members.iter().enumerate() {
            let Schema::Complement(inner) = member else {
                continue;
            };
            if cx.denotes_a_set(inner) {
                taken.push((at, &**inner));
            } else if let Some(least) = cx.at_the_least(inner) {
                at_the_least.push((at, least));
            }
        }
        let allowance = Budget::new(complements_allowance(
            cx.budget.left(),
            taken.len() + at_the_least.len(),
            super::respelling(),
        ));
        if taken.len() >= COMPLEMENTS_READ_DEARLY {
            let answer = below_the_sets_left_out(members, &taken, cx);
            if answer != Relation::Unknown {
                return answer;
            }
        }
        if let Some((places, constants)) = constants_left_out(&mut taken, cx) {
            let answer = Self::below_one_complement(members, &places, &constants, cx, &allowance);
            if answer != Relation::Unknown {
                return answer;
            }
        }
        for (at, inner) in taken {
            let answer = Self::below_one_complement(members, &[at], inner, cx, &allowance);
            if answer != Relation::Unknown {
                return answer;
            }
        }
        // A value of the rest outside the least of a set may lie in the set.
        let below = at_the_least.iter().any(|(at, least)| {
            Self::below_one_complement(members, &[*at], least, cx, &allowance).holds()
        });
        if below {
            Relation::Holds
        } else {
            Relation::Unknown
        }
    }

    /// The members of a meet but the complements at `places`, in order, asked below
    /// `inner`, the set the complement there leaves out or the union of the constants the
    /// ones there do ([`constants_left_out`]): `R ∩ ¬I` is empty exactly where `R ⊆ I`
    /// [FCB08, §4.1], `R` the meet of every other member, the other complements among them. A meet holding
    /// two, `R ∩ ¬I ∩ ¬J`, is `R ∩ ¬I` below `J` and `R ∩ ¬J` below `I`, and
    /// either answers it: the emptiness of a meet holding a list, the complement
    /// of a list and the complement of the JSON values is that list below the
    /// JSON values once the other complement is beside it, a fixpoint's
    /// relation the rules' coinductive hypothesis proves and the emptiness of
    /// the difference alone does not. A value of `R` outside `I` is a value of
    /// the meet, so a refutation answers it too. The rest is asked with its complements
    /// pushed to its atoms: a complement of a union of meets among them is the meet of
    /// unions the rules distribute.
    ///
    /// Asked of the rules, of the leaves, of the branches of `I` the rest meets,
    /// and last split on a set `I` negates
    /// ([`split_on_a_set_it_negates`](Self::split_on_a_set_it_negates)), the
    /// reading that proves a pair below the excluded middle `(¬C ∩ D) ∪ C`, as
    /// `list[J]` below `(¬list[int] ∩ J) ∪ list[int]`, where no branch holds `R`
    /// alone. The split guards itself, splitting once a query, and its halves are
    /// meets of the pair's own signed subterms, so the goals stay in the query's
    /// closure and a nested asking splits nothing again.
    fn below_one_complement(
        members: &[Schema],
        places: &[usize],
        inner: &Schema,
        cx: &Cx<'_>,
        allowance: &Budget,
    ) -> Relation {
        #[cfg(test)]
        super::goal_tests::goals::read_a_complement_at_a_time();
        let rest = Schema::meet_within(
            members
                .iter()
                .enumerate()
                .filter(|(other, _)| places.binary_search(other).is_err())
                .map(|(_, member)| member.clone()),
            cx.defs,
        );
        let rest = rest.complements_pushed_to_atoms().unwrap_or(rest);
        rest.is_subtype_rec(inner, &mut cx.within_this_query(allowance))
            .or_else(|| rest.decided_by_its_leaves(inner, cx, false))
            .or_else(|| {
                rest.below_the_branches_it_meets(inner, &mut cx.within_this_query(allowance))
            })
            .or_else(|| rest.split_on_a_set_it_negates(inner, &mut cx.within_this_query(allowance)))
    }

    /// What the rules read of this refinement, and where they read nothing and the
    /// query reads its leaves, what the sets do.
    fn refinement_read(
        &self,
        base: &Schema,
        constraints: &Constraints,
        cx: &mut Cx<'_>,
    ) -> Verdict {
        let verdict = refinement_verdict(base, constraints, cx);
        if verdict == Verdict::Unknown
            && cx.reads_leaves()
            && let Some(record) = super::records::the_record_a_count_requires(self, cx)
        {
            return record.verdict_rec(cx);
        }
        verdict.or_else(|| self.a_value_the_leaves_read(cx))
    }

    /// [`a_value_the_sets_read`](Self::a_value_the_sets_read) in the asking that
    /// reads a pair's leaves, and `Unknown` in every other: the reading the rules
    /// end on for a refinement, a meet and a complement they leave open.
    ///
    /// A product is empty exactly where a component is [FCB08, Lem. 6.5], and a
    /// record exactly where a required field is [Cas23, (11)], so a component
    /// read here composes through the rules' product arm. The set reading of the
    /// whole product is refused where one component is past the build's bounds,
    /// and read a component at a time the others are not: `("", "n")` is a value of
    /// `tuple[Annotated[str, MaxLen(584)], M]`, for `M` the strings one pattern
    /// matches and another does not, whose first string is a table past the state
    /// bound and whose meet only the sets read.
    #[inline]
    fn a_value_the_leaves_read(&self, cx: &Cx<'_>) -> Verdict {
        if cx.reads_leaves() {
            self.a_value_the_sets_read(cx)
        } else {
            Verdict::Unknown
        }
    }

    /// `Inhabited` where the set representation reads a value of a schema with no
    /// reference. With no cut a set read inhabited holds a value, the one a
    /// relation refutes on when it reads this schema against nothing. Only that
    /// half is read: a set read empty rests on the label check, and the rules'
    /// answer stands on it.
    ///
    /// Charged a step for [`NODES_A_STEP`] nodes, since no step counts a lowering,
    /// and at most [`LEAF_READING`]. Charged that apiece, as a goal is, one asking's
    /// many small refinements spent its steps, and it lost answers it holds at this
    /// figure. Read once a query and held ([`Cx::reads_a_value`]), and charged each
    /// time it is asked, so the memo changes no answer and no allowance.
    #[inline(never)]
    pub(super) fn a_value_the_sets_read(&self, cx: &Cx<'_>) -> Verdict {
        if self.has_reference() {
            return Verdict::Unknown;
        }
        let steps = u32::try_from(self.node_count() / NODES_A_STEP + 1).unwrap_or(u32::MAX);
        if !spend_at_once(cx.budget, steps.min(LEAF_READING)) {
            a_bound_is_met();
            return Verdict::Unknown;
        }
        if cx.reads_a_value(self) {
            Verdict::Inhabited
        } else {
            Verdict::Unknown
        }
    }

    /// A complement read as the relation it is, at the root of a question every
    /// decider declined: `¬I` holds no value exactly where `I` holds every
    /// value [FCB08, Def. 4.1], so it is asked as the universe below `I`. The
    /// relation reads a complement below a complement by their inner sets
    /// [FCB08, §4.1], which proves `anything` below `¬¬I` where `I` is the
    /// universe; asked here, `is_empty` and the relation below `Nothing` answer
    /// alike: `¬(0 ∪ ¬(tuple[int] ∩ tuple[str]))` holds no value, its inner set
    /// holding the complement of an empty meet. Under the allowance of the
    /// asking it is in ([`respelling`]), of what the question has left.
    pub(super) fn complement_of_the_universe(&self, cx: &Cx<'_>) -> Relation {
        let Schema::Complement(inner) = self else {
            return Relation::Unknown;
        };
        let allowance = Budget::new(cx.budget.left().min(respelling()));
        Schema::ANYTHING.is_subtype_rec(inner, &mut cx.within_this_query(&allowance))
    }

    /// [`Self::is_empty_with`] in one query, whose budget and readings a union's
    /// members share.
    pub(super) fn empty_under(&self, cx: &mut Cx<'_>) -> bool {
        self.emptiness_under(cx) == Verdict::Empty
    }

    /// [`empty_under`](Self::empty_under) in three values: a proof that the
    /// schema holds a value is kept, where the `bool` reads it as no proof of
    /// emptiness.
    fn emptiness_under(&self, cx: &mut Cx<'_>) -> Verdict {
        // The rules answer in three values and the descriptor is asked where
        // they reach the third -- which is what makes the pair one procedure
        // rather than a second opinion. A proof of *inhabitation* is an answer
        // like a proof of emptiness: a value of the schema is a value of it,
        // whatever a second reading would say, so the descriptor is not asked
        // to overturn what it cannot. Reading the bool instead of the verdict
        // asked it on every inhabited schema, and lowering one determinizes
        // automata and takes products -- a third of the decision workload,
        // spent on a question already answered.
        match self.verdict_rec(cx) {
            // A string subject's texts last, a union a member at a time, and a
            // product a component at a time, as the relation below `Nothing`
            // reads them, so the two answer alike: a union is empty where each
            // member is, which a reading of the whole can miss where one
            // member's emptiness is the rules' and another's the descriptor's,
            // and a product where one component is, which a reading of the
            // whole misses where another component is past the build's bounds.
            Verdict::Unknown
                if self.denotes_no_value(cx.oracle, cx.defs)
                    || (matches!(self, Schema::Refine { .. } | Schema::Intersection(_))
                        && self
                            .decided_by_its_texts(&Schema::Nothing, cx.oracle)
                            .holds())
                    || matches!(self, Schema::Union(members)
                        if members.iter().all(|member| member.empty_under(cx)))
                    || self.a_part_read_empty(cx) =>
            {
                Verdict::Empty
            }
            verdict => verdict,
        }
    }

    /// Whether a component of this product is read empty, a component at a time
    /// as [`empty_under`](Self::empty_under) reads a schema: a product is empty
    /// where a component is [FCB08, Lem. 6.5], a record where a required field is
    /// [Cas23, (11)], and an attribute record where an attribute is.
    ///
    /// Asked where the rules and the set reading of the whole product decline. The
    /// rules read each component by their own readings alone, and the set reading
    /// of the whole is refused where one component is past the build's bounds: a
    /// string of at most 584 code points is a table past the state bound, so
    /// `tuple[Annotated[str, MaxLen(584)], E]` for a meet `E` only the sets empty
    /// is read empty here, and past here by a further asking alone
    /// ([`a_part_is_empty_alone`](Self::a_part_is_empty_alone)). A component the
    /// rules place is not lowered, and a product with no component the rules leave
    /// open is not read.
    /// `is_empty` asks it, and so does the relation of a product subject, last of
    /// what follows the reading of the whole pair
    /// ([`decided_past_the_whole_pair`](Self::decided_past_the_whole_pair)), so the
    /// two answer one set alike.
    ///
    /// A meet is read here for the part its keyed maps are, empty where they meet in
    /// nothing ([`maps_meeting_in_nothing_beside_a_member`]) or where one requires a name whose
    /// types in the others hold no value ([`maps_apart_at_a_type`]).
    pub(super) fn a_part_read_empty(&self, cx: &mut Cx<'_>) -> bool {
        if !matches!(
            self,
            Schema::Seq { .. }
                | Schema::KeyedMap { .. }
                | Schema::AttrRecord { .. }
                | Schema::Intersection(_)
        ) {
            return false;
        }
        // A level of its own, so a tower of products descends no deeper than the
        // query may.
        descending(cx.budget, false, || match self {
            Schema::Seq { shape, .. } => shape.prefix.iter().any(|item| item.empty_under(cx)),
            Schema::KeyedMap { fields, .. } => fields
                .iter()
                .any(|field| field.required && field.schema.empty_under(cx)),
            Schema::AttrRecord { fields } => {
                fields.iter().any(|field| field.schema.empty_under(cx))
            }
            Schema::Intersection(members) => {
                maps_meeting_in_nothing_beside_a_member(members, cx)
                    || maps_apart_at_a_type(members, cx)
            }
            _ => false,
        })
    }

    /// Whether the descriptor proves this schema admits no value.
    ///
    /// Asked **after** the structural rules and only where they decline, which
    /// is the ordering the cost forces: building a descriptor determinizes
    /// automata and takes products, and beside a verdict the rules already
    /// reached that work is discarded. Since it can only turn a `false` into a
    /// `true`, both orders give the same answers and only one is affordable.
    ///
    /// Asking costs a bounded amount whether or not it answers: the build is
    /// held to the nodes it may read, the nesting it may descend and the work it
    /// may spend, and past any of those it refuses. A schema the descriptor
    /// cannot hold -- a recursive one -- refuses the same way. Either way the
    /// caller keeps the verdict the rules reached.
    ///
    /// A literal key read as a label under a complement can narrow the set it
    /// should widen, and a proof over one stands only where
    /// [`an_empty_reading_stands`] says it does.
    ///
    /// A conjunct at the top the lowering refuses -- a predicate, a member
    /// nested past the depth bound -- is left out ([`read_widened`]), which
    /// reads a superset, so emptiness is monotone in a meet's members. A
    /// superset the reading can only find inhabited proves nothing here, and
    /// is not built. A proof the label check refuses is no answer, and the
    /// reading that leaves a scalar past the depth out is asked after it.
    pub(super) fn denotes_no_value(&self, oracle: &dyn LeafRelations, defs: &[Schema]) -> bool {
        // A term of length bounds over one base is read as its lengths, which
        // decide it either way, so the build is not asked ([`lengths`]).
        if let Some(lengths) = self.read_as_lengths(|base| denotes_a_set_within(base, oracle, defs))
        {
            return lengths.holds_none();
        }
        read_widened(
            self,
            defs,
            oracle,
            crate::descr::lower::BUDGET,
            |read| !the_rules_find_a_value(read),
            |set, kept| {
                (set.emptiness() == Verdict::Empty
                    && match kept {
                        None => an_empty_reading_stands(&[self], &[], defs, oracle),
                        Some(kept) => {
                            let kept: Vec<&Schema> = kept.iter().collect();
                            an_empty_reading_stands(&kept, &[], defs, oracle)
                        }
                    })
                .then_some(())
            },
        )
        .is_some()
    }

    /// The decision steps [`is_empty`](Self::is_empty) spends on this schema.
    ///
    /// The instrument for the tests that pin a complexity bound. A wall-clock
    /// assertion measures the machine as much as the algorithm: it passes on a
    /// quiet laptop and fails on a loaded runner for reasons that have nothing
    /// to do with the code. The step count is the quantity the bound is actually
    /// about, and it is the same number on every machine.
    #[cfg(test)]
    pub(crate) fn empty_steps(&self) -> u32 {
        let budget = Budget::new(DECISION_BUDGET);
        self.is_empty_rec(&mut Cx::new(&NoLeafRelations, &[], &budget));
        DECISION_BUDGET - budget.left()
    }

    /// The rules' emptiness verdict on a budget of `steps`.
    #[cfg(test)]
    pub(crate) fn verdict_within(&self, steps: u32) -> Verdict {
        self.verdict_rec(&mut Cx::new(&NoLeafRelations, &[], &Budget::new(steps)))
    }

    /// The emptiness verdict where the rules can look a constant or a class up.
    #[cfg(test)]
    pub(crate) fn verdict_under(&self, oracle: &dyn LeafRelations) -> Verdict {
        self.verdict_rec(&mut Cx::new(oracle, &[], &Budget::new(DECISION_BUDGET)))
    }

    /// The rules' emptiness verdict with references resolved through `defs`.
    #[cfg(test)]
    pub(crate) fn verdict_under_defs(&self, defs: &[Schema]) -> Verdict {
        self.verdict_rec(&mut Cx::new(
            &NoLeafRelations,
            defs,
            &Budget::new(DECISION_BUDGET),
        ))
    }

    pub(super) fn is_empty_rec(&self, cx: &mut Cx<'_>) -> bool {
        self.verdict_rec(cx).is_empty()
    }

    /// What this schema's emptiness can be proven to be, under the leaf oracle
    /// and the recursive definitions.
    ///
    /// The three-valued answer behind [`is_empty`](Self::is_empty), which reduces
    /// it: an `Unknown` is not a proof of emptiness, so the public relation
    /// answers `false` for it exactly as it does for `Inhabited`. What it is for
    /// is telling those two apart from outside -- an exhausted budget is
    /// `Unknown`, and a test can say so.
    #[cfg(test)]
    #[must_use]
    pub(crate) fn verdict(&self) -> Verdict {
        self.verdict_rec(&mut Cx::new(
            &NoLeafRelations,
            &[],
            &Budget::new(DECISION_BUDGET),
        ))
    }

    #[inline]
    pub(super) fn verdict_rec(&self, cx: &mut Cx<'_>) -> Verdict {
        self.empty_and_region(cx).0
    }

    /// The emptiness verdict and the value-region bitset of `self`, decided in a
    /// single bottom-up pass: a Boolean node folds its children's already-computed
    /// regions in O(1) each instead of re-deriving its region by re-walking the
    /// whole subtree with [`region_set`](Self::region_set). The returned bitset is
    /// exactly what `region_set` would return ([`Regions::Unknown`] off the
    /// scalar-decidable fragment), so emptiness on the scalar fragment is
    /// decided identically, and a deeply nested intersection is decided in time
    /// linear in its size: each level folds its children's regions without
    /// re-walking the levels below.
    ///
    /// The work is bounded by the shared `budget`, so the region computation cannot
    /// run unbounded down a side door any more than the rest of the decision can;
    /// on exhaustion it returns the conservative "not proven empty" with an unknown
    /// region.
    #[expect(
        clippy::inline_always,
        reason = "measured: a call here reads 1% more instructions on the refuted pairs \
                  of `scripts/perf_gate.py --decision-refute`"
    )]
    #[inline(always)]
    pub(super) fn empty_and_region(&self, cx: &mut Cx<'_>) -> (Verdict, Regions) {
        // The nodes with a value whatever stands below them are read ahead of the fold,
        // whose call keeps the registers of an arm for every node, and a record's fields, a
        // union's members and a refutation's subject are such nodes more often than not. They
        // ask nothing below them, so they open no level.
        if let Some(region) = self.region_of_an_inhabited_leaf() {
            return if spend(cx.budget) {
                (Verdict::Inhabited, region)
            } else {
                (Verdict::Unknown, Regions::Unknown)
            };
        }
        self.empty_and_region_below(cx)
    }

    /// [`empty_and_region`](Self::empty_and_region) of a node its constructor alone does
    /// not settle, held where the goals are and read one level down.
    #[inline(never)]
    fn empty_and_region_below(&self, cx: &mut Cx<'_>) -> (Verdict, Regions) {
        if cx.holds_goals() && self.is_looked_up(&Schema::Nothing, cx) {
            return self.emptiness_held(cx);
        }
        // One level of the recursion, and a level past the depth bound is a
        // frame the stack may not have, which proves nothing.
        descending(cx.budget, (Verdict::Unknown, Regions::Unknown), || {
            self.empty_and_region_at(cx)
        })
    }

    /// The regions of a node its constructor alone shows to hold a value, or `None` for
    /// every other node: an atom, which names a kind and has its values [FCB08, §4.2], and
    /// a container that holds its empty one, a set or a sequence with no prefix. A tail
    /// repeats zero times, so an element with no value empties neither.
    #[inline]
    fn region_of_an_inhabited_leaf(&self) -> Option<Regions> {
        match self {
            Schema::Coll { .. } => Some(Regions::Unknown),
            Schema::Seq { shape, .. } if shape.prefix.is_empty() => Some(Regions::Unknown),
            _ => self.atom_region().map(Regions::Known),
        }
    }

    /// [`empty_and_region`](Self::empty_and_region) one level down, inside the
    /// level it holds, of a node whose constructor alone does not show it inhabited
    /// ([`region_of_an_inhabited_leaf`](Self::region_of_an_inhabited_leaf)).
    ///
    /// Each arm is a rule of the coinductive proof of emptiness
    /// [FCB08, Def. 6.9], read over the constructors, with a reference met
    /// again on its own path read as empty, as a node met during its own
    /// traversal is [LN26, §5.1].
    #[expect(
        clippy::inline_always,
        reason = "one caller, whose frame is the fold's: a call beside it reads 1% more \
                  instructions on the refuted pairs of `scripts/perf_gate.py --decision-refute`"
    )]
    #[inline(always)]
    fn empty_and_region_at(&self, cx: &mut Cx<'_>) -> (Verdict, Regions) {
        // Bound the work, sharing the budget with the caller (the subtyping
        // decision passes its own `cx.budget` in), so emptiness cannot escape the
        // ceiling subtyping advertises. Exhaustion proves nothing either way,
        // which is what `Unknown` says and what a `false` could not.
        if !spend(cx.budget) {
            return (Verdict::Unknown, Regions::Unknown);
        }
        #[cfg(test)]
        let _crossing = super::goal_tests::goals::crossing_of(self);
        match self {
            // The lattice bounds carry a known region, which settles them the
            // same way.
            Schema::Nothing => (Verdict::Empty, Regions::Known(Region::EMPTY)),
            Schema::Anything(_) => (Verdict::Inhabited, Regions::Known(Region::ALL)),
            Schema::Ref(id) => {
                let verdict = match inside_the_reference(*id, cx, Schema::verdict_rec) {
                    Some(verdict) => verdict,
                    // A reference no definition resolves says nothing about the
                    // set it names.
                    None if cx.defs.get(id.get()).is_none() => Verdict::Unknown,
                    // Its own cycle, which holds no finite value [LN26, §5.1].
                    None => Verdict::Empty,
                };
                (verdict, Regions::Unknown)
            }
            // A sequence admits no value when a prefix element admits none, a
            // product being empty where a component is [FCB08, Lem. 6.5]. A
            // tail repeats zero times, so a shape whose prefix is all inhabited
            // admits at least the sequence that stops at the prefix. One with no
            // prefix is read before the fold.
            Schema::Seq { shape, .. } => {
                let prefix = shape.prefix.iter().map(|element| element.verdict_rec(cx));
                (Verdict::every(prefix), Regions::Unknown)
            }
            // A refinement is a subset of its base: an empty base empties it, and
            // so does an unsatisfiable bound conjunction (decided by the oracle).
            // A refinement with no constraint denotes exactly its base, so it
            // earns the base's verdict *and* its regions. One with a constraint
            // narrows, and a narrowed region set is an over-approximation whose
            // complement would report an inhabited schema empty -- which is why
            // every other refinement stays unknown.
            Schema::Refine { base, constraints } if constraints.is_empty() => {
                base.empty_and_region(cx)
            }
            Schema::Refine { base, constraints } => (
                self.refinement_read(base, constraints, cx),
                Regions::Unknown,
            ),
            Schema::Intersection(members) => intersection_verdict(self, members, cx),
            // A map is emptied by a required field that admits nothing, and
            // admits the empty dict when it requires nothing at all
            // [Cas23, (11)].
            Schema::KeyedMap { fields, .. } => {
                let required = fields.iter().filter(|field| field.required);
                let verdict = Verdict::every(required.map(|field| field.schema.verdict_rec(cx)));
                (verdict, Regions::Unknown)
            }
            // An attribute record carries no class, so its attributes decide it
            // in both directions -- the same rule as a keyed map's required
            // fields [Cas23, (11)], and for the same reason. An attribute
            // admitting nothing empties it, because no value can carry that
            // attribute; attributes that are all *proven* inhabited make it
            // inhabited, because an object carrying one witness per attribute
            // is a value of the record. That second half is what a class in the
            // same node would take away: an `isinstance` atom is opaque, so a
            // node holding both can never be more than unknown.
            Schema::AttrRecord { fields } => {
                let verdict =
                    Verdict::every(fields.iter().map(|field| field.schema.verdict_rec(cx)));
                (verdict, Regions::Unknown)
            }
            // A union is empty when every member is and inhabited when any
            // member is [FCB08, Def. 4.1]; its region is the union of the
            // members' regions, again folded from the children.
            Schema::Union(members) => {
                // A scalar atom denotes a kind every interpreter builds values
                // of, so a union holding one is inhabited, and the members
                // beside it are read for their regions alone: folding each for
                // its emptiness spends steps on a verdict already given, and
                // `region_set` reads the region the fold would, with none.
                if members.iter().any(|member| member.atom_region().is_some()) {
                    return (Verdict::Inhabited, self.region_set());
                }
                let mut verdict = Verdict::Empty;
                let mut region = Regions::UNION_UNIT;
                for m in members.iter() {
                    let (member, member_region) = m.empty_and_region(cx);
                    verdict = Verdict::any([verdict, member].into_iter());
                    region = region.union(member_region);
                    if a_union_reads_no_further(verdict, region, cx.reads_leaves()) {
                        break;
                    }
                }
                (verdict, region)
            }
            // A complement's region is the partition minus its inner's region;
            // it is empty exactly when that region is empty (`¬⊤ = ∅`,
            // [FCB08, Def. 4.1]).
            //
            // The region that settles it is read by the **fast** fold, which
            // stops at the first member a union carries that the partition
            // cannot read. So `list | object` folds to an unknown region and
            // `¬(list | object)` folds to one with it, though the inner is the
            // universe and the complement is the empty set. Where the fast
            // reading leaves the verdict open the *complete* one is asked --
            // every member read and what they cover between them carried -- and
            // only there, so a complement the regions already settle pays
            // nothing for it. The reading is a member list walked against a
            // bitset; the set representation answers the same question by
            // lowering both sides, which is about three orders of magnitude
            // dearer (`scripts/perf_gate.py --decision-sets`).
            //
            // **The verdict moves and the region does not.** They are two
            // answers, and only the first of them is this reading's to give: a
            // region is what the *partition* can say about the schema, it is
            // folded into every parent, and `region_set` recomputes it from
            // scratch, so a region here that the recomputation does not reach
            // is a divergence between two paths a test holds together
            // (`empty_and_region_folds_the_same_region_as_region_set`). The
            // emptiness verdict has no such second reader.
            //
            // Where the regions leave it open, the complement is empty where
            // its inner covers the universe by the region walk past an opaque
            // member, or where its inner is a union whose complements, pushed
            // one level in [FCB08, Lem. 6.2], meet in nothing as they are
            // built: `¬(¬s ∪ ¬(j ∩ ¬s))` is `s ∩ j ∩ ¬s`. That is the relation's
            // reading of the same subject below `nothing`
            // (`pushed_complement_is_placed`), so `is_empty` and a relation to
            // the empty set read it alike; the fold alone, which spends no
            // step, since a step spent here is one a relation asking this
            // emptiness inside its own query no longer has.
            //
            // And it holds a value where its inner is a meet one of whose
            // members is a complement of a set that holds one: pushed in, the
            // complement of a meet is the union of its members' complements
            // [FCB08, Lem. 6.2], which holds that member's inner. A record has
            // no region, so `¬(¬{"a": None} ∩ ¬{})` is read this way or not at
            // all. The member's inner is read by its own shape, which spends
            // no step, as the fold above spends none.
            //
            // And it holds a value where its inner is a finite set of
            // constants, which a fresh `object()` is no value of
            // ([`misses_a_fresh_object`]).
            Schema::Complement(inner) => self.complement_verdict(inner, cx),
            // A literal denotes `{x | type(x) is type(c) and x == c}`, the
            // model's singleton [FCB08, §4.2] widened to the values `==` joins
            // to `c`, which holds `c` itself exactly when `c` equals itself. A
            // constant that does not -- a `nan` -- denotes the empty set, and
            // every other constant is a value, which is what makes a refutation
            // naming one a refutation at all ([`literal_verdict`]).
            //
            // A literal is a *subset* of its kind's region rather than the whole
            // of it, so it has no region set of its own: one would read
            // `int <= Literal[1]` as proven.
            Schema::Literal(constant) => (literal_verdict(self, *constant, cx), Regions::Unknown),
            // A class is a set of objects the core cannot read, so this asks
            // the oracle the one question it already answers about one:
            // whether the atom denotes a set at all -- a class whose metaclass
            // leaves `isinstance` alone. Such a class reads as **inhabited**,
            // which is the open world the set representation already works in:
            // it lowers the same class to an atom holding an object, and every
            // refutation this library makes about a class rests on that. A
            // class no value can instantiate is where the assumption is wrong,
            // and it is as wrong in the descriptor, which makes the same claim:
            // answering here spares the rules the cost of deferring to it.
            //
            // A class with a hooked metaclass is not a set here, and stays
            // unknown as it is everywhere else.
            Schema::Instance(_) => (
                match cx.oracle.atom_denotes_a_set(self) {
                    Some(true) => Verdict::Inhabited,
                    _ => Verdict::Unknown,
                },
                Regions::Unknown,
            ),
            // The marker a `recursive` body carries where its back edge will go.
            // It denotes the empty set, and every decider reads it as a schema
            // it cannot relate, so neither direction is proven of it. An atom, a
            // set and a frozenset are read before the fold.
            _ => (Verdict::Unknown, Regions::Unknown),
        }
    }

    /// The verdict and the region of this complement of `inner`, read as the
    /// comment at its arm in [`empty_and_region_at`](Self::empty_and_region_at)
    /// says, and where every reading there leaves it open, by the sets in the
    /// asking that reads a pair's leaves ([`a_value_the_leaves_read`](Self::a_value_the_leaves_read)).
    /// Out of the fold, which holds an arm for every node.
    fn complement_verdict(&self, inner: &Schema, cx: &mut Cx<'_>) -> (Verdict, Regions) {
        let (_, inner_region) = inner.empty_and_region(cx);
        let region = match inner_region {
            Regions::Known(regions) => Regions::Known(regions.complement()),
            Regions::Unknown => Regions::Unknown,
        };
        let verdict = match region.verdict() {
            Verdict::Unknown
                if inner.covers_the_universe()
                    || (matches!(inner, Schema::Union(_))
                        && pushed_complement_is_placed(inner, &Schema::Nothing, cx.defs)) =>
            {
                Verdict::Empty
            }
            Verdict::Unknown if misses_a_fresh_object(inner) => Verdict::Inhabited,
            Verdict::Unknown => a_complemented_member_holds_a_value(inner)
                .or_else(|| self.a_value_the_leaves_read(cx)),
            settled => settled,
        };
        (verdict, region)
    }
}

/// `Inhabited` where `inner` is a meet a member of which is the complement of
/// a set that has a value by its own shape ([`Schema::holds_a_value_shallowly`]),
/// which the complement of the meet then holds; `Unknown` otherwise.
///
/// Read without descent: the fold that reached this complement has read the
/// set already and kept no verdict of it, and reading it again would spend the
/// steps a relation asking this emptiness inside its own query has left.
pub(super) fn a_complemented_member_holds_a_value(inner: &Schema) -> Verdict {
    let Schema::Intersection(members) = inner else {
        return Verdict::Unknown;
    };
    if members
        .iter()
        .any(|member| matches!(member, Schema::Complement(set) if set.holds_a_value_shallowly()))
    {
        Verdict::Inhabited
    } else {
        Verdict::Unknown
    }
}

/// Whether the rules find a value of the meet of `members`, so that a widened
/// reading of them, a superset, holds one too and proves nothing empty.
///
/// The reading the set representation's thinned reading is spared by: asked of
/// the conjuncts it would keep, where a build costs what the decision workloads
/// spend in thousands of queries and the rules' verdict is a fraction of one.
/// Read with no oracle, since a widened reading's conjuncts are the schema's
/// with every reference cut, and a literal or a class it would need is one the
/// reading builds as before.
pub(super) fn the_rules_find_a_value(members: &[Schema]) -> bool {
    let budget = Budget::new(DECISION_BUDGET);
    let cx = &mut Cx::new(&NoLeafRelations, &[], &budget);
    let verdict = match members {
        [only] => only.verdict_rec(cx),
        members => Schema::Intersection(members.to_vec().into()).verdict_rec(cx),
    };
    verdict == Verdict::Inhabited
}

/// Whether the values a meet admits are bounded to the integers, so a bound
/// conjunction over it may count them.
///
/// Asked by both meets the IR carries -- a refinement's constraint conjunction and
/// an [`Schema::Intersection`] of refinements -- so a rule that fires for one
/// fires for the other. An intersection is a subset of every member, so one
/// member bounded to the integers bounds the whole meet; a lone base bounds it by
/// being one. `bool` counts because it subclasses `int`. A float base does not:
/// the floats between two bounds are the set of floats' to count.
///
/// Sound and not complete for `bool`: the rule counts the integers in the
/// interval rather than the two values a boolean has, so an interval holding an
/// integer that is neither zero nor one stays conservatively inhabited.
fn density_of<'a>(bases: impl IntoIterator<Item = &'a Schema>) -> Density {
    if bases
        .into_iter()
        .any(|base| matches!(base.type_tag(), Some(Kind::Int | Kind::Bool)))
    {
        Density::Discrete
    } else {
        Density::Dense
    }
}

/// The verdict and region set of an intersection.
///
/// Seven rules can prove a meet empty and they are asked in one place: an empty
/// member, canceling scalar regions, a member beside its own complement
/// [FCB08, Def. 4.1], a pattern beside the complement of one with the same
/// constraints, two members of disjoint kinds [FCB08, (5)], refinement bounds
/// that cannot hold together, and a required key two record members cannot
/// agree on, the meet of two map atoms being the atom of the meets
/// [Cas23, (12)] and empty where a required label is empty [Cas23, (11)].
///
/// Proving a meet inhabited means finding a value in *every* member, which none
/// of the seven does. The region settles it exactly over the whole scalar
/// fragment, and past that five shapes do: a direct instance of one class
/// carrying the attribute record it is met with ([`class_with_attributes`]),
/// closed maps whose required keys meet in a value
/// ([`keyed_map_meet_verdict`]), members that keep one plain value of one
/// scalar kind between them ([`Schema::a_plain_value_of_one_kind`]), a table of
/// constants whose constants are walked through the other members
/// ([`a_meet_read_by_its_constants`]), and a reference among the members
/// unfolded into the meet ([`meet_through_a_reference`]); the last two decide it
/// either way. Any other meet is opaque however inhabited its members are.
///
/// A meet holding a complement that those leave open is read for the kinds it
/// may hold, as the relation reads it below any set (`meet_below`), before a
/// reading spends a step: a meet that may hold no kind holds no value.
///
/// Five of the rules read one shape of member -- a complement, a refinement, two
/// keyed maps, two positives -- so the fold notes the shapes as it passes and a rule
/// is asked where its own is there.
#[inline(never)]
pub(super) fn intersection_verdict(
    meet: &Schema,
    members: &[Schema],
    cx: &mut Cx<'_>,
) -> (Verdict, Regions) {
    let mut any_empty = false;
    let mut region = Regions::MEET_UNIT;
    // What the members say together, which only the shape below can read as the
    // meet's own: in general two inhabited members meet in nothing.
    let mut members_hold = Verdict::Inhabited;
    let (mut complements, mut refined, mut maps) = (0_usize, false, 0_usize);
    for m in members {
        complements += usize::from(matches!(m, Schema::Complement(_)));
        refined |= matches!(m, Schema::Refine { .. });
        maps += usize::from(holds_a_map(m));
        let (verdict, member_region) = m.empty_and_region(cx);
        any_empty |= verdict.is_empty();
        members_hold = Verdict::every([members_hold, verdict].into_iter());
        region = region.intersect(member_region);
        // Both accumulators absorb: an empty member empties the meet whatever the
        // rest are, and an opaque region stays opaque. No later member can change
        // either, so the walk stops rather than spending the budget on an answer
        // already fixed. The shapes past it go unread, and no rule is asked.
        if any_empty && region.is_absorbing() {
            break;
        }
    }
    let complemented = complements > 0;
    let mut maps_hold = Verdict::Unknown;
    let empty = any_empty
        || region.verdict().is_empty()
        || (complemented && {
            #[cfg(test)]
            super::goal_tests::goals::asked_a_rule("a complement");
            has_complementary_pair(members, cx.oracle, &[])
        })
        || (complemented && refined && has_a_pattern_and_its_complement(members, cx))
        || (members.len() - complements > 1 && has_disjoint_pair(members, cx.oracle))
        || (refined && intersection_bounds_unsatisfiable(members, cx.oracle))
        || (maps > 1 && {
            maps_hold = keyed_map_meet_verdict(members, cx);
            maps_hold.is_empty()
        });
    let verdict = if empty {
        Verdict::Empty
    } else if let Some((class, fields)) = class_with_attributes(members) {
        if members_hold == Verdict::Inhabited && !a_direct_instance_carries(class, fields, cx) {
            Verdict::Unknown
        } else {
            members_hold
        }
    } else {
        match region.verdict() {
            // A meet of closed maps is inhabited where the keys they require
            // meet in a value (`keyed_map_meet_verdict`), whatever its members
            // read as alone: a member's fold stops at the first branch of a
            // union it cannot settle, where the meet of a key's types is
            // distributed over that union and reads every branch.
            Verdict::Unknown => maps_hold,
            settled => settled,
        }
    };
    let verdict = match verdict {
        Verdict::Unknown => a_meet_left_open(meet, members, complemented, cx),
        settled => settled,
    };
    (verdict, region)
}

/// The verdict of a meet the rules of [`intersection_verdict`] leave open, by the readings
/// past them; `complemented` is whether a member is a complement. The first asks which kinds
/// every member may hold, the meet holding no other [FCB08, Def. 4.1].
///
/// Out of line, since these hold more registers than any arm of
/// [`Schema::empty_and_region_at`], and every node read there would save them.
#[inline(never)]
fn a_meet_left_open(
    meet: &Schema,
    members: &[Schema],
    complemented: bool,
    cx: &mut Cx<'_>,
) -> Verdict {
    // The complement law again, with the definitions: a reference is a set
    // where its definition is one, which a walk of the definition says, and
    // the walk is paid only by a meet the readings above left open.
    if complemented && !cx.defs.is_empty() && has_complementary_pair(members, cx.oracle, cx.defs) {
        return Verdict::Empty;
    }
    // The kinds the relation reads below any set: a meet holds no kind a
    // member cannot hold, and a complement none its inner set holds whole
    // [FCB08, Def. 4.1]. Asked of a meet holding a complement, the shape
    // `meet_below` reads them for, so that `is_empty` and the relation below
    // `nothing` answer one set alike. The walk spends no step.
    let kinds = if complemented {
        meet.kinds_possibly_held(cx.oracle, cx.defs)
    } else {
        EVERY_KIND
    };
    if kinds == 0 {
        return Verdict::Empty;
    }
    // Each reading is sound on its own, so one that cannot read the meet
    // hands it on: a narrowing or a distribution that ends undecided leaves
    // the next reading to be asked, as one that does not apply does. A
    // narrowed meet is read with its own unions distributed already, and
    // where that ends undecided the meet as written is distributed through
    // its reference too: the same set, whose guard union distributes into
    // the shape a reading decides where the narrowed one does not (a
    // fixpoint of words met with integers from 2), at the cost of the
    // branches the narrowing dropped, paid only where it decided nothing,
    // and on at most the asking's allowance (`respelling()`) of the query's
    // steps: the narrowing has spent its share already, and a distribution
    // that declines on all the rest leaves the readings after it none to
    // decide with.
    one_refinement_of(members)
        .map_or(Verdict::Unknown, |one| one.verdict_rec(cx))
        .or_else(|| the_empty_container_in_every_member(members))
        .or_else(|| sequences_meeting(members, cx))
        .or_else(|| a_meet_read_by_its_constants(members, cx.oracle, cx.defs))
        .or_else(|| meet.a_plain_value_of_one_kind(kinds, cx))
        .or_else(|| {
            if members
                .iter()
                .any(|member| matches!(member, Schema::Instance(_)))
            {
                a_class_below_the_complement_beside_it(members, cx)
            } else {
                Verdict::Unknown
            }
        })
        .or_else(|| match narrowed_by_its_members(members, cx) {
            Some(narrowed) => narrowed
                .or_else(|| cx.within(respelling(), |cx| meet_through_a_reference(members, cx))),
            None => meet_through_a_reference(members, cx),
        })
        .or_else(|| a_difference_of_sets(members, cx))
        .or_else(|| {
            if a_member_shaped_past_the_bounds_beside_it(members, cx) {
                Verdict::Empty
            } else {
                Verdict::Unknown
            }
        })
        .or_else(|| meet.a_value_the_leaves_read(cx))
        .or_else(|| the_required_names_verdict(members, cx))
        .or_else(|| the_meet_respelled_s_verdict(meet, cx))
}

/// The verdict of a meet the rules and its leaves leave open, read in a question's asking
/// by leaves in the two spellings that are the same set, less the members another is below
/// and as the one container its members are
/// ([`Schema::verdict_as_one_container`]). A refutation beneath a field stands on a value
/// of the record around it, which holds one where each field it requires does
/// [Cas23, (11)], so a field's meet is read as the subject's own is. `Unknown` in every
/// other asking.
#[inline(never)]
fn the_meet_respelled_s_verdict(meet: &Schema, cx: &mut Cx<'_>) -> Verdict {
    if cx.is_asked_by_leaves() {
        meet.verdict_as_one_container(cx)
    } else {
        Verdict::Unknown
    }
}

/// A meet holding a class, read through the complement law: `C ∧ R` holds
/// nothing where `C ⊆ ¬R`, since `a ⊆ b` is `a ∧ ¬b = ∅` [FCB08, §4.1] and the
/// complement of `¬R` is `R` [FCB08, Def. 4.1].
///
/// The class is asked against the complement of the other members' meet, and
/// only the bindings answer: an enumeration they read as its members is asked a
/// member at a time, so a meet whose other members refuse every member is
/// empty, as the meet of the members' literals with them is
/// ([`a_meet_read_by_its_constants`]). Only the proof is read. A member the walk
/// stopped at is outside `R` and `¬R` alike, so a refused inclusion names no
/// value the meet holds.
#[inline(never)]
fn a_class_below_the_complement_beside_it(members: &[Schema], cx: &Cx<'_>) -> Verdict {
    for (at, class) in members.iter().enumerate() {
        if !matches!(class, Schema::Instance(_)) {
            continue;
        }
        let beside = members
            .iter()
            .enumerate()
            .filter(|&(place, _)| place != at)
            .map(|(_, member)| member.clone());
        let outside = Schema::Complement(Arc::new(Schema::meet_within(beside, cx.defs)));
        if cx.oracle.leaf_subtype(class, &outside) == Some(true) {
            return Verdict::Empty;
        }
    }
    Verdict::Unknown
}

/// Whether a member's shape keeps its lengths outside the bounds of a
/// refinement beside it ([`lengths_miss_the_shape`]): then the meet holds no
/// value, since `m ∩ (b | c)` is within `m | c`, each of its values a value of
/// `m` the bounds keep [FCB08, Def. 4.1]. `{"a?": int} & Annotated[dict,
/// MinLen(2)]` holds none, the record holding at most one key, as
/// `Annotated[{"a?": int}, MinLen(2)]` holds none. Read off the shapes,
/// spending no step: a sequence's tail is read empty by [`read_empty`], as a
/// set's element and a mapping clause's value are, where the refinement's own
/// reading asks the rules. A verdict of each member under the bounds spent the
/// steps the readings after it decide with.
pub(super) fn a_member_shaped_past_the_bounds_beside_it(
    members: &[Schema],
    cx: &mut Cx<'_>,
) -> bool {
    members.iter().any(|refined| {
        let Schema::Refine { constraints, .. } = refined else {
            return false;
        };
        members.iter().any(|member| {
            !std::ptr::eq(member, refined)
                && lengths_miss_the_shape(member, constraints, cx, |tail, cx| read_empty(tail, cx))
        })
    })
}

/// The verdict of a literal. The core cannot read a constant, and this asks
/// the oracle the question it already answers: whether two constants denote
/// disjoint singletons, asked of one constant *against itself*. A set
/// disjoint from itself is the empty one, and a set that shares a value
/// with itself has a value. The oracle declines for a type whose equality
/// it does not trust, and there the membership walk is asked instead: the
/// constant is a value of its literal where the walk of the literal admits
/// it, which is that definition run on the one value it names. A walk that
/// stopped answers nothing (`leaf_subtype`), and a refusal proves no
/// emptiness, since a value of the type may equal the constant that the
/// constant does not.
fn literal_verdict(literal: &Schema, constant: ConstIx, cx: &Cx<'_>) -> Verdict {
    match cx.oracle.literals_disjoint(constant, constant) {
        Some(true) => Verdict::Empty,
        Some(false) => Verdict::Inhabited,
        None if cx.oracle.leaf_subtype(literal, literal) == Some(true) => Verdict::Inhabited,
        None => Verdict::Unknown,
    }
}

/// `Inhabited` where every member of the meet holds the exact empty container
/// of one kind, which is then a value of every member; `Unknown` otherwise.
///
/// The kinds asked are the containers the members name, a refinement naming
/// its base's, and each member is read by
/// [`holds_the_exact_empty`](Schema::holds_the_exact_empty): a sequence shape
/// with no prefix holds the empty sequence whatever its element admits, a set
/// shape the empty set, a mapping that requires no field the empty dict, a
/// refinement of one under length bounds that admit zero, and a complement
/// where its inner set refuses it. So the meet holds the container with no
/// element read: `[] & list[t]` has the empty list as a value where `t` is a
/// definition the recursion is resolving and reads as empty,
/// `set[Literal["a"]] & Annotated[set[int], MaxLen(1)]` the empty set though no
/// member is in both elements, and `Annotated[dict[str, int], MaxLen(0)] &
/// ~{"a": int}` the empty dict. A member the reading cannot read declines it.
fn the_empty_container_in_every_member(members: &[Schema]) -> Verdict {
    let named = members.iter().filter_map(|member| {
        member.type_tag().filter(|kind| {
            matches!(
                kind,
                Kind::List | Kind::Tuple | Kind::Set | Kind::FrozenSet | Kind::Dict
            )
        })
    });
    for kind in named {
        if members
            .iter()
            .all(|member| member.holds_the_exact_empty(kind) == Some(true))
        {
            return Verdict::Inhabited;
        }
    }
    Verdict::Unknown
}

/// The verdict of the meet `members` with every branch of a union member
/// dropped that shares no value with another member, or `None` where no
/// branch is.
///
/// `A ∩ (B ∪ C)` is `(A ∩ B) ∪ (A ∩ C)` [FCB08, Def. 4.1], which is `A ∩ C`
/// where `A ∩ B` is empty, so the narrowed meet is the same set and its verdict
/// is the meet's, either way. A branch is dropped where a complement says so
/// ([`shares_nothing_beside`]), which is what a guard needs: `~K | X` met with
/// `K` is `X` met with `K`, with no clause distributed, where three guards
/// distributed are eight clauses and past [`MAX_DISTRIBUTED_TERMS`]. A union is
/// narrowed only by the members beside it, never by itself: a branch meets its
/// own union in itself.
///
/// A query asks one narrowed meet many times over where the rules decline it,
/// since every goal that reaches it reads it again, so its verdict is read
/// once a query ([`held_verdict`]).
///
/// Out of line: asked of every meet the rules decline, it answers `None` at the
/// first look where no member is a union.
#[inline(never)]
pub(super) fn narrowed_by_its_members(members: &[Schema], cx: &mut Cx<'_>) -> Option<Verdict> {
    let narrowed = narrowed_meet(members, cx, ReadFor::Emptiness)?;
    Some(held_verdict(narrowed, ReadBack::Spared, cx))
}

/// What reading a held verdict back spends of the query's steps.
#[derive(Clone, Copy)]
pub(super) enum ReadBack {
    /// No step: the steps the reading spent are spared for the readings after
    /// it, which is what a narrowed meet asked a hundred times over needs.
    Spared,
    /// The steps a reading of the meet spends now, so the query spends its
    /// steps as it would with no memo and only the reading's own work is
    /// spared. A rule whose work between readings spends no step is bounded by
    /// the steps its readings spend: the record split skips each branch apart
    /// from the record for none, and with the meets it asks read back for no
    /// step it skipped thirty times as many branches before the budget stopped
    /// it.
    ///
    /// Exact where the reading's path does not turn on the steps it has left.
    /// Two readings do: [`Schema::below_by_emptiness`] answers only at none
    /// left, and a respelling is allowed the lesser of what is left and the
    /// asking's allowance ([`respelling`]). Where the reading held passed
    /// either, a reading now may take the other path and spend otherwise; the
    /// verdict read back is one the terms have either way, since a reading
    /// answers soundly or declines.
    AsRead,
}

/// The verdict of `meet`, read once a query where it rests on nothing.
///
/// A query asks one meet many times over where the rules decline the goals
/// reaching it. A record of guarded records three deep, below the complement
/// of a record, read its narrowed fields more than a hundred times at thirty
/// thousand steps a reading, and spent the query's million steps before the
/// reading that answers. A union of two refined unions below a third asked
/// forty thousand meets of a member and a branch, two thousand of them
/// distinct: the rules filter the branches a member meets, and the parts
/// reading filters them again. So the verdict is held for the query
/// ([`VERDICTS`]) where it was read with nothing assumed -- no goal on the
/// trail, no definition being resolved, no meet open for the query's budget,
/// no narrowed question open -- and is decided, or no reading under it stopped
/// at a step or a depth bound ([`bounds_met`]). Read back, it is the answer a
/// reading of the same terms gives with as many steps left and no deeper, and
/// a reading with fewer steps or deeper gives it too or stops at a bound: the
/// memo takes no answer away. An `Unknown` a bound stopped is not held, since
/// more steps may decide it, and nothing that rests on a hypothesis is, which
/// is what a memo inside the coinductive procedure owes [LN26, §5.1]
/// (`docs/dev/theory.md`, "A cache under coinduction is revertible or
/// absent").
///
/// A meet open for the query's budget lends a reading one hypothesis, that a
/// meet met again during its own reading is empty [LN26, §5.1], and a narrowed
/// question open lends none: its trail is its own. So a verdict read under
/// either is held where it is decided and its reading met no meet open before
/// it began ([`OpenMeet::reading`]), a node no traversal still has in an
/// unknown state, which [LN26, §5.1] reads back from its table under any
/// other. A reading under either is not the one a reading with nothing open
/// makes -- an open meet unfolds a meet past its normal form's bound, and a
/// narrowed meet asked inside another's question is asked on its steps -- so
/// an `Unknown` read under either is neither held nor read back there, and a
/// decided verdict is a fact of the terms wherever it is read back. Held
/// nowhere, a record of guarded records three deep, below a record requiring
/// a key it does not name, read its innermost guard seven hundred times in one
/// asking, each under a meet the reading had opened, and declined there.
///
/// What the read-back spends is the caller's to say ([`ReadBack`]). Read back
/// as read, it spends what a reading spends now: the steps the reading spent,
/// less those of the readings under it held to be read back for none
/// ([`SPARED`]), which a reading now reads that way. Where fewer steps are
/// left than that, the meet is read again, as it would be with no memo.
///
/// Out of line: the pairs that reach it built a meet, and the hot arms that
/// call it answer most pairs by their kinds first.
#[inline(never)]
pub(super) fn held_verdict(meet: Schema, read_back: ReadBack, cx: &mut Cx<'_>) -> Verdict {
    let query = cx.query();
    if !(cx.trail().is_empty() && cx.visiting().is_empty()) {
        return meet.empty_and_region(cx).0;
    }
    let open = OpenMeet::any_open(cx.budget) || NARROWING.with(Cell::get) == query;
    let key = (query, Keyed(meet));
    if let Some((known, spent)) = VERDICTS.with_borrow(|held| held.get(&key).copied())
        && !(open && known == Verdict::Unknown)
    {
        match read_back {
            ReadBack::Spared => return known,
            ReadBack::AsRead if spend_at_once(cx.budget, spent) => return known,
            ReadBack::AsRead => {}
        }
    }
    let before = bounds_met();
    let left = cx.budget.left();
    let spared = SPARED.with(Cell::get);
    let (verdict, met_again) = OpenMeet::reading(|| key.1.0.empty_and_region(cx).0);
    let rests_on_nothing = if open {
        verdict != Verdict::Unknown && !met_again
    } else {
        verdict != Verdict::Unknown || bounds_met() == before
    };
    if rests_on_nothing {
        let under = u32::try_from(SPARED.with(Cell::get) - spared).unwrap_or(u32::MAX);
        let spent = left.saturating_sub(cx.budget.left()).saturating_sub(under);
        if let ReadBack::Spared = read_back {
            SPARED.with(|total| total.set(total.get() + u64::from(spent)));
        }
        VERDICTS.with_borrow_mut(|held| {
            if VERDICTS_OF.replace(query) != query || held.len() >= READINGS_HELD {
                held.clear();
            }
            held.insert(key, (verdict, spent));
        });
    }
    verdict
}

/// The meet of `members` with every branch of a union member dropped that
/// shares no value with another member ([`shares_nothing_beside`]), or that is
/// a guard another member is of the kind of ([`Schema::a_guard_apart_from`]), which is the
/// same set [FCB08, Def. 4.1], or `None` where no branch is. A complement among
/// the members is read pushed in where that reads as no wider a set of members
/// ([`complements_pushed_in`]), and a branch that is a meet in the clause it
/// makes with them ([`in_its_clause`]).
///
/// The narrowed meet's members are read beside each other once more, by the
/// same complements, and the meet is empty where one shares no value with the
/// rest. Narrowing can leave such a pair with no union between them for a
/// reading of the narrowed meet to narrow: a union narrowed to one branch is
/// that branch, and a guard narrowed to what it guards sets that set's
/// conjuncts beside the rest. `(f ∪ c) ∩ ¬f` met with `¬k ∪ ¬(i ∪ c)`, `k` the
/// meet of the first two, narrows to `c ∩ ¬f ∩ ¬(i ∪ c)`, and `c` is no value
/// of `¬(i ∪ c)`.
pub(super) fn narrowed_meet(members: &[Schema], cx: &Cx<'_>, read_for: ReadFor) -> Option<Schema> {
    let pushed = match read_for {
        ReadFor::Relation => complements_pushed_in(members, cx),
        ReadFor::Emptiness => None,
    };
    let (read, beside) = pushed.as_ref().map_or((members, members), |pushed| {
        (&pushed.read[..], &pushed.beside[..])
    });
    if !read.iter().any(|member| matches!(member, Schema::Union(_))) {
        return None;
    }
    // What each member may hold is read once a guard is met, and only then.
    let kinds = OnceCell::new();
    let beside = Beside::of(beside);
    let drops = |at: usize, branch: &Schema| {
        shares_nothing_beside(branch, &beside, at, cx)
            || (branch.kinds_a_guard_holds().is_some()
                && branch.a_guard_apart_from(
                    kinds.get_or_init(|| {
                        read.iter()
                            .map(|member| member.kinds_possibly_held(cx.oracle, cx.defs))
                            .collect::<Vec<_>>()
                    }),
                    at,
                ))
    };
    let mut narrowed_at = vec![false; read.len()];
    let kept: Vec<Schema> = read
        .iter()
        .enumerate()
        .map(|(at, member)| match member {
            Schema::Union(branches) => {
                let read = branches.iter().filter_map(|branch| {
                    let clause = match read_for {
                        ReadFor::Relation => in_its_clause(branch, at, &drops, cx),
                        ReadFor::Emptiness if drops(at, branch) => Clause::Dropped,
                        ReadFor::Emptiness => Clause::AsWritten,
                    };
                    if !matches!(clause, Clause::AsWritten)
                        && let Some(narrowed) = narrowed_at.get_mut(at)
                    {
                        *narrowed = true;
                    }
                    match clause {
                        Clause::Dropped => None,
                        Clause::AsWritten => Some(branch.clone()),
                        Clause::Narrowed(narrowed) => Some(narrowed),
                    }
                });
                Schema::union_within(read, cx.defs)
            }
            other => other.clone(),
        })
        .collect();
    let narrowed = match &pushed {
        None => {
            if !narrowed_at.contains(&true) {
                return None;
            }
            Schema::meet_within(kept, cx.defs)
        }
        Some(pushed) => {
            Schema::meet_within(pushed.read_back(members, &kept, &narrowed_at)?, cx.defs)
        }
    };
    if let Schema::Intersection(parts) = &narrowed {
        let beside = Beside::of(parts);
        let mut each = parts.iter().enumerate();
        if each.any(|(at, part)| shares_nothing_beside(part, &beside, at, cx)) {
            return Some(Schema::Nothing);
        }
    }
    Some(narrowed)
}

/// [`narrowed_meet`] read for a relation, a long meet's kept for the query: it is a
/// reading of the members alone and spends no step, and a meet is asked it below each branch
/// of a supertype, so `n` constants below `n` others read it `n` times.
pub(super) fn narrowed_below(members: &Members, cx: &Cx<'_>) -> Option<Schema> {
    let width = |member: &Schema| match member {
        Schema::Union(branches) => branches.len(),
        _ => 1,
    };
    if members.iter().map(width).sum::<usize>() <= SCANNED {
        return narrowed_meet(members, cx, ReadFor::Relation);
    }
    a_long_meet_narrowed(members, cx)
}

/// [`narrowed_below`] of a long meet, out of line behind its width.
#[inline(never)]
fn a_long_meet_narrowed(members: &Members, cx: &Cx<'_>) -> Option<Schema> {
    let query = cx.query();
    let at = Arc::as_ptr(members).cast::<Schema>().addr();
    let held = NARROWED.with_borrow(|held| held.get(&(query, at)).map(|(_, read)| read.clone()));
    held.unwrap_or_else(|| {
        let read = narrowed_meet(members, cx, ReadFor::Relation);
        NARROWED.with_borrow_mut(|held| {
            if NARROWED_OF.replace(query) != query || held.len() >= READINGS_HELD {
                held.clear();
            }
            held.insert((query, at), (Arc::clone(members), read.clone()));
        });
        read
    })
}

/// What a narrowed meet is read for, which sets the readings it takes.
#[derive(Clone, Copy)]
pub(super) enum ReadFor {
    /// Its emptiness, asked before the distribution of the meet as written,
    /// which a narrowing hands the respelling's allowance alone: there a
    /// branch is dropped only where it shares no value beside the members as
    /// written. Read past that, the narrowing loses answers the distribution
    /// gives (`test_a_meet_read_for_its_emptiness_is_narrowed_as_written`).
    Emptiness,
    /// Its relation below a supertype, asked after every other reading of the
    /// meet: a complement among the members is read pushed in
    /// ([`complements_pushed_in`]), and a branch that is a meet in its clause
    /// ([`in_its_clause`]).
    Relation,
}

/// A union's branch read in the clause it makes with the meet's other members.
enum Clause {
    /// The branch shares no value with them.
    Dropped,
    /// Nothing in the branch narrows.
    AsWritten,
    /// The branch, a meet, with the unions among its conjuncts narrowed.
    Narrowed(Schema),
}

/// The branch of the union member at `at` read beside the meet's other members,
/// in the clause the normal form makes of it [FCB08, Def. 4.1]. It is dropped
/// where it shares no value with them (`drops`), or where it is a meet one
/// conjunct of which shares none, since the branch is below each conjunct; and a
/// meet's union conjuncts are narrowed by the same test.
fn in_its_clause(
    branch: &Schema,
    at: usize,
    drops: &impl Fn(usize, &Schema) -> bool,
    cx: &Cx<'_>,
) -> Clause {
    if drops(at, branch) {
        return Clause::Dropped;
    }
    let Schema::Intersection(conjuncts) = branch else {
        return Clause::AsWritten;
    };
    if conjuncts.iter().any(|conjunct| drops(at, conjunct)) {
        return Clause::Dropped;
    }
    let narrows = |conjunct: &Schema| match conjunct {
        Schema::Union(branches) => branches.iter().any(|b| drops(at, b)),
        _ => false,
    };
    if !conjuncts.iter().any(narrows) {
        return Clause::AsWritten;
    }
    let read = conjuncts.iter().map(|conjunct| match conjunct {
        Schema::Union(branches) => {
            Schema::union_within(branches.iter().filter(|b| !drops(at, b)).cloned(), cx.defs)
        }
        other => other.clone(),
    });
    Clause::Narrowed(Schema::meet_within(read, cx.defs))
}

/// The members with each complement of a union, or of a meet all of whose
/// conjuncts but one are members, pushed in ([`complements_pushed_in`]).
struct Pushed {
    /// The members, each pushed in where it is such a complement.
    read: Vec<Schema>,
    /// The positions in `read` each member became, in order, and whether it was
    /// pushed in rather than read as written.
    became: Vec<(std::ops::Range<usize>, bool)>,
    /// `read` and, after it, every complement pushed in as written, which the
    /// drops alone read, so a branch one complements is still dropped beside it.
    beside: Vec<Schema>,
}

impl Pushed {
    /// The members of the narrowed meet, `kept` being `read` narrowed and
    /// `narrowed` where it narrowed, or `None` where nothing did. A member pushed
    /// in stays as written unless what it reads as narrowed and holds no union:
    /// one left would spell the member wider, widening the normal form the
    /// readings after this one distribute. A member is read as written or pushed
    /// in, never both.
    fn read_back(
        &self,
        members: &[Schema],
        kept: &[Schema],
        narrowed: &[bool],
    ) -> Option<Vec<Schema>> {
        let mut read = Vec::with_capacity(kept.len());
        let mut narrows = false;
        for (member, (at, was_pushed)) in members.iter().zip(&self.became) {
            let pieces = kept.get(at.clone()).unwrap_or_default();
            let narrowed_here = narrowed.get(at.clone()).unwrap_or_default().contains(&true);
            if !was_pushed {
                narrows |= narrowed_here;
                read.extend(pieces.iter().cloned());
            } else if narrowed_here && !pieces.iter().any(|piece| matches!(piece, Schema::Union(_)))
            {
                narrows = true;
                read.extend(pieces.iter().cloned());
            } else {
                read.push(member.clone());
            }
        }
        narrows.then_some(read)
    }
}

/// The members with each complement pushed in where it reads as no wider a set of members, which is
/// what the drops after it read ([`Pushed`]). The complement of a union is the meet of its
/// branches' complements [FCB08, Lem. 6.2]. The complement of a meet all of whose conjuncts but one
/// are members is that one conjunct's complement: within a universe `u`, `u ∧ ¬(s ∧ u)` is `u ∧ ¬s`
/// [FCB08, Def. 4.1], which is what `not` means in JSON Schema, `~X & J` with `J` the JSON values,
/// so `not not X` beside `J` reads as `X`. A complement of a meet with more conjuncts outside is
/// left as written: pushed into the union of their complements, it widens the normal form every
/// later reading distributes. `None` where nothing is pushed in, or where the set complemented is
/// no set, a predicate obeying neither law.
///
/// The narrowed meet holds a member pushed in or as written, never both: a meet
/// holding a complement beside what it reads as keeps the complement in every
/// clause the reading's union is distributed into, the complement is read so
/// again, and the clause is met again on its own path with no constructor
/// crossed, which emptiness answers by hypothesis -- `¬(t ∩ i ∩ J) ∩ J`, the
/// complement of JSON Schema's `if i then t`, would be read empty while it
/// holds `-20`.
fn complements_pushed_in(members: &[Schema], cx: &Cx<'_>) -> Option<Pushed> {
    fn push(member: &Schema, members: &[Schema], pushed: &mut Pushed, cx: &Cx<'_>) -> bool {
        if let Schema::Complement(inner) = member
            && cx.denotes_a_set(inner)
        {
            match &**inner {
                Schema::Union(branches) => {
                    for branch in branches.iter() {
                        push(&branch.clone().complement(), members, pushed, cx);
                    }
                    return true;
                }
                Schema::Intersection(conjuncts) => {
                    let mut outside = conjuncts.iter().filter(|c| !members.contains(c));
                    if let (Some(one), None) = (outside.next(), outside.next()) {
                        push(&one.clone().complement(), members, pushed, cx);
                        return true;
                    }
                }
                _ => {}
            }
        }
        pushed.read.push(member.clone());
        false
    }
    if !members.iter().any(|member| {
        matches!(member, Schema::Complement(inner)
            if matches!(&**inner, Schema::Union(_) | Schema::Intersection(_)))
    }) {
        return None;
    }
    let mut pushed = Pushed {
        read: Vec::with_capacity(members.len()),
        became: Vec::with_capacity(members.len()),
        beside: Vec::new(),
    };
    for member in members {
        let at = pushed.read.len();
        let was_pushed = push(member, members, &mut pushed, cx);
        if was_pushed {
            pushed.beside.push(member.clone());
        }
        pushed.became.push((at..pushed.read.len(), was_pushed));
    }
    if pushed.beside.is_empty() {
        return None;
    }
    let as_written = std::mem::take(&mut pushed.beside);
    pushed.beside = pushed.read.iter().cloned().chain(as_written).collect();
    Some(pushed)
}

/// Whether `branch` shares no value with the members of a meet other than the
/// one at `at`, a set sharing none with its complement [FCB08, Def. 4.1]. That
/// is all it reads: `branch` is the complement of one of them, of a meet whose
/// conjuncts are among them, or of a union holding one of them; or one of them
/// is its complement, or the complement of a union holding it, which a guard's
/// own union flattens `¬¬(a ∪ b)` into. Each of those must be a set. The kinds
/// are left to the rules the narrowed meet reaches: a branch
/// dropped for its kind can take with it the half of a complementary pair the
/// meet's constructor would fold.
pub(super) fn shares_nothing_beside(
    branch: &Schema,
    beside: &Beside<'_>,
    at: usize,
    cx: &Cx<'_>,
) -> bool {
    if let Some(in_order) = &beside.in_order {
        return in_order.shares_nothing(branch, beside.members, at, cx);
    }
    let members = beside.members;
    let beside = || {
        members
            .iter()
            .enumerate()
            .filter(move |(i, _)| *i != at)
            .map(|(_, m)| m)
    };
    let a_set = |schema: &Schema| cx.denotes_a_set(schema);
    if let Schema::Complement(inner) = branch {
        let held = match &**inner {
            Schema::Intersection(parts) => parts.iter().all(|part| beside().any(|m| m == part)),
            Schema::Union(parts) => beside().any(|m| m == &**inner || parts.contains(m)),
            single => beside().any(|m| m == single || defined_holding(single, m, cx.defs)),
        };
        if held && a_set(inner) {
            return true;
        }
    }
    beside().any(|member| {
        let complements = matches!(member, Schema::Complement(inner)
            if **inner == *branch
                || matches!(&**inner, Schema::Union(parts) if parts.contains(branch))
                || defined_holding(inner, branch, cx.defs));
        complements && a_set(member)
    })
}

/// The members of a meet a branch is read beside ([`shares_nothing_beside`]).
pub(super) struct Beside<'s> {
    pub(super) members: &'s [Schema],
    /// Those of a long list in order, which a short one is scanned without.
    pub(super) in_order: Option<Box<InOrder<'s>>>,
}

impl<'s> Beside<'s> {
    pub(super) fn of(members: &'s [Schema]) -> Self {
        Self {
            members,
            in_order: (members.len() > SCANNED).then(|| Box::new(InOrder::of(members))),
        }
    }
}

/// What [`shares_nothing_beside`] looks for among the members of a long meet, each list in
/// order with the place of the member it was read of: a branch of a union of `n` constants
/// beside the complements of `n` others is searched for, where a scan of the members is
/// `n²` comparisons over the union.
pub(super) struct InOrder<'s> {
    members: Vec<(&'s Schema, usize)>,
    /// The sets the members are complements of, and each branch of one that is a union.
    left_out: Vec<(&'s Schema, usize)>,
    /// The references among those sets, whose definitions hold what they do.
    named: Vec<(&'s Schema, usize)>,
}

impl<'s> InOrder<'s> {
    #[inline(never)]
    pub(super) fn of(members: &'s [Schema]) -> Self {
        let mut read = Self {
            members: members.iter().zip(0..).collect(),
            left_out: Vec::new(),
            named: Vec::new(),
        };
        for (at, member) in members.iter().enumerate() {
            let Schema::Complement(inner) = member else {
                continue;
            };
            read.left_out.push((inner, at));
            match &**inner {
                Schema::Union(parts) => {
                    read.left_out.extend(parts.iter().map(|part| (part, at)));
                }
                Schema::Ref(_) => read.named.push((inner, at)),
                _ => {}
            }
        }
        read.members.sort_unstable();
        read.left_out.sort_unstable();
        read
    }

    /// The places of the members `list` holds `wanted` of, but the one at `at`.
    fn places<'l>(
        list: &'l [(&'s Schema, usize)],
        wanted: &'l Schema,
        at: usize,
    ) -> impl Iterator<Item = usize> + 'l {
        let from = list.partition_point(|(held, _)| *held < wanted);
        list.iter()
            .skip(from)
            .take_while(move |(held, _)| *held == wanted)
            .map(|(_, place)| *place)
            .filter(move |place| *place != at)
    }

    /// [`shares_nothing_beside`], each member it names searched for.
    #[inline(never)]
    fn shares_nothing(&self, branch: &Schema, members: &[Schema], at: usize, cx: &Cx<'_>) -> bool {
        let is_a_member =
            |wanted: &Schema| Self::places(&self.members, wanted, at).next().is_some();
        if let Schema::Complement(inner) = branch {
            let held = match &**inner {
                Schema::Intersection(parts) => parts.iter().all(is_a_member),
                Schema::Union(parts) => is_a_member(inner) || parts.iter().any(is_a_member),
                single => {
                    is_a_member(single) || defined_as(single, cx.defs).iter().any(is_a_member)
                }
            };
            if held && cx.denotes_a_set(inner) {
                return true;
            }
        }
        let names = self
            .named
            .iter()
            .filter(|(name, place)| *place != at && defined_holding(name, branch, cx.defs));
        Self::places(&self.left_out, branch, at)
            .chain(names.map(|(_, place)| *place))
            .any(|place| {
                members
                    .get(place)
                    .is_some_and(|member| cx.denotes_a_set(member))
            })
    }
}

/// The constants among the sets a meet leaves out, taken out of `taken`: their places, in
/// order, and their union, or `None` where fewer than [`COMPLEMENTS_READ_DEARLY`] are.
///
/// `R ∩ ¬k₁ ∩ … ∩ ¬kₙ` is empty exactly where `R ⊆ {k₁, …, kₙ}` [FCB08, §4.1], a meet of
/// complements being the complement of the union [FCB08, Lem. 6.2], so `n` constants
/// ask one relation. Asked one at a time each is asked of a rest holding the others, `n`
/// times a meet of `n`; and a rest is below one constant only where it is below them all.
#[inline(never)]
fn constants_left_out(
    taken: &mut Vec<(usize, &Schema)>,
    cx: &Cx<'_>,
) -> Option<(Vec<usize>, Schema)> {
    let is_a_constant = |schema: &Schema| matches!(schema, Schema::Literal(_));
    if taken
        .iter()
        .filter(|(_, inner)| is_a_constant(inner))
        .count()
        < COMPLEMENTS_READ_DEARLY
    {
        return None;
    }
    let (constants, others) = taken.iter().partition(|(_, inner)| is_a_constant(inner));
    *taken = others;
    let constants: Vec<(usize, &Schema)> = constants;
    let places = constants.iter().map(|(at, _)| *at).collect();
    let held = constants.into_iter().map(|(_, inner)| inner.clone());
    Some((places, Schema::union_within(held, cx.defs)))
}

/// The members of a meet but the complements `taken`, by their places, asked below the
/// union of the sets those leave out, by the rules and then by the sets:
/// `R ∩ ¬I₁ ∩ … ∩ ¬Iₙ` is empty exactly where `R ⊆ I₁ ∪ … ∪ Iₙ` [FCB08, §4.1]. One relation,
/// where [`below_one_complement`](Schema::below_one_complement) is one a complement, each
/// of a rest holding the others.
fn below_the_sets_left_out(
    members: &[Schema],
    taken: &[(usize, &Schema)],
    cx: &Cx<'_>,
) -> Relation {
    let allowance = Budget::new(complements_allowance(
        cx.budget.left(),
        1,
        super::respelling(),
    ));
    let beside = members
        .iter()
        .enumerate()
        .filter(|(at, _)| taken.binary_search_by_key(at, |(place, _)| *place).is_err())
        .map(|(_, member)| member.clone());
    let left_out = taken.iter().map(|(_, inner)| (*inner).clone());
    let beside = Schema::meet_within(beside, cx.defs);
    let left_out = Schema::union_within(left_out, cx.defs);
    beside
        .is_subtype_rec(&left_out, &mut cx.within_this_query(&allowance))
        .or_else(|| cx.below_by_the_sets(&beside, &left_out))
}

/// Whether `schema` is a reference whose definition is a union holding `held`,
/// so the reference, which denotes exactly its definition, holds `held`.
fn defined_holding(schema: &Schema, held: &Schema, defs: &[Schema]) -> bool {
    defined_as(schema, defs).contains(held)
}

/// The branches of the union a reference names, or none of any other schema.
fn defined_as<'d>(schema: &Schema, defs: &'d [Schema]) -> &'d [Schema] {
    match schema {
        Schema::Ref(id) => match defs.get(id.get()) {
            Some(Schema::Union(parts)) => parts,
            _ => &[],
        },
        _ => &[],
    }
}

/// A meet the rules declined, read as a set minus sets where it is one: a
/// table met with complements of tables ([`FiniteMeet`]), or keyed maps met
/// with complements of keyed maps ([`keyed_map_minus_keyed_maps`]), beside
/// which a member of another shape is left out.
///
/// Out of line, and asked only of a declined meet no reference unfolds, so the
/// meets the rules decide carry neither reading on their path; and a meet
/// holding no keyed map and a member of no shape the table reads -- a class
/// with its attributes, say -- leaves at the first look.
#[inline(never)]
fn a_difference_of_sets(members: &[Schema], cx: &mut Cx<'_>) -> Verdict {
    let shaped = members.iter().all(|member| {
        matches!(
            member,
            Schema::Literal(_) | Schema::Union(_) | Schema::Complement(_) | Schema::KeyedMap { .. }
        )
    });
    if shaped && let Some(meet) = FiniteMeet::of(members) {
        return meet.verdict(cx.oracle);
    }
    if shaped
        || members
            .iter()
            .any(|member| matches!(member, Schema::KeyedMap { .. }))
    {
        return match keyed_map_minus_keyed_maps(members, cx) {
            Verdict::Unknown if empty_without_the_maps_unread(members, cx) => Verdict::Empty,
            verdict => verdict,
        };
    }
    Verdict::Unknown
}

/// Whether `members` hold a pattern refinement and the complement of one with
/// the same constraints whose base holds every string.
///
/// A pattern admits no value but a `str`, so the two denote one set -- the
/// strings the constraints admit -- whatever their bases hold beside strings,
/// and `Refine(B, C) ∧ ¬Refine(B', C)` is `B ∧ C ∧ ¬B'`, empty where `C ⊆ str
/// ⊆ B'`. The spelling check beside it reads `Refine(str, C)` and
/// `Refine(Anything, C)` as two sets, while the set reading lowers both to the
/// same language, so without this a union of one and the other's complement
/// would be the universe to the set reading and short of it to the rules. The
/// constraints are read as a set first: a predicate among them may answer the
/// two occurrences differently.
fn has_a_pattern_and_its_complement(members: &[Schema], cx: &mut Cx<'_>) -> bool {
    #[cfg(test)]
    super::goal_tests::goals::asked_a_rule("a pattern and its complement");
    members.iter().any(|member| {
        let Schema::Complement(inner) = member else {
            return false;
        };
        let Schema::Refine { base, constraints } = &**inner else {
            return false;
        };
        constraints.iter().any(|c| matches!(c, Constraint::Regex(_)))
            && members.iter().any(|other| {
                matches!(other, Schema::Refine { constraints: ours, .. } if ours == constraints)
            })
            && cx.denotes_a_set(inner)
            && Schema::Str.is_subtype_rec(base, cx).holds()
    })
}

/// A meet the rules leave undecided, decided by unfolding a reference among
/// its members into it, or `Unknown` where no member is a reference a
/// definition resolves.
///
/// A meet is a set of values, and a reference denotes its definition, so `t ∧
/// X` is the definition met with `X` and a definition that is a union is the
/// union of its branches met with `X` [FCB08, Lem. 6.2], empty where every
/// branch's meet is, inhabited where one is. A branch's meet is a meet like any
/// other, so the rules read it as they read this one -- a branch of another
/// kind than `X` meets nothing, two records meet key by key, and a key's meet
/// reaches this again where its types name the reference. A union among a
/// meet's members is distributed the same way where it holds a reference
/// itself, since the reference is as often written inside one -- `{"next": Node
/// | None}` -- as around it, and below an unfolding, where the key of a
/// branch's meet is as often a union of the definition's own -- `t ∧ (None |
/// {"a": None})` asks `None ∧ (None | {"a": None})`. Elsewhere a union is
/// distributed only where the meet's normal form is a few clauses
/// ([`normal_form_within`]) and is left to the rules past them.
///
/// The meet is the goal, its members sorted and without repeats -- the members
/// of a meet are a set -- held open while the path below decides it
/// ([`OpenMeet`]) and read as empty where the path reaches it again
/// [LN26, §5.1]. That is the least fixpoint read inductively, as a reference
/// reached again on `visiting` is: a value is a finite tree, so a value of the
/// meet that needed a value of the same meet below it needs a smaller one, and
/// a smallest value needs none. The goal is popped when it is decided and
/// remembered nowhere, since what it answered rested on the goals open above
/// it. Its members are drawn from the schema's subterms and the definitions',
/// so a query has finitely many, as normal forms over the atoms a type mentions
/// are [FCB08, §6.9], and a path holds each at most once.
///
/// **A meet distributed for its normal form alone is no goal.** No reference
/// reaches it, so the path below reaches it again only through a reference
/// that opens a goal of its own, and a goal it held open would have every meet
/// below it distributed past the bound: `set[str] | set[bytes]` met with an
/// intersection-of-unions tower three levels deep reads in 334 steps without
/// one and in 87 640 with one, a factor every level multiplies.
///
/// **A branch drops every copy of the member it distributes.** A branch is
/// inside that member, so meeting it with another copy says nothing more, and a
/// copy left in would make the branch's meet the meet already open wherever the
/// branch is a member beside it: `float` distributed out of `int | float` in a
/// meet holding `float` and a second `int | float`. Reached again with no
/// constructor between, the cycle needs the same value rather than a smaller
/// one, so reading it as empty is not the least fixpoint at all. With the copies
/// gone, a distribution leaves strictly smaller members and an unfolding is
/// guarded by the contractivity every definition is built with, so a path
/// reaches an open meet again only under a constructor.
///
/// **A branch that adds nothing is passed over.** One of none of the kinds the members
/// beside the union share meets nothing there [FCB08, (5)], and one another branch holds
/// leaves the union the same set ([`Branches::one_beside_holds`]). A set nested in itself
/// by reference, each level `A | (A & B)` over the level below, is a tree that doubles at
/// each level, and is distributed in steps its levels count.
///
/// **The meet is its own goal and never the reference's.** Under `t = None |
/// {"a": t}` the meet `t ∧ {"a": None | {"a": None}}` asks of its key `t ∧
/// (None | {"a": None})`, which holds `None`. Reading that `t` as the
/// reference already being resolved -- pushing it on `visiting` here -- reads
/// the key, and the meet holding `{"a": None}`, empty.
///
/// **In a root question's further asking a union is distributed past the
/// bound.** The asking ([`asked_distributed`]) has steps of its own, so a meet in
/// it is read by its clauses lazily, a clause's unions distributed in its own
/// turn [BBC+26, §6], a branch that is a meet holding a union spliced into its
/// clause, as the relation's further asking reads a meet subject: the meet of two
/// unions of guarded records, each branch `(R | ~dict) & dict`, is
/// read empty clause by clause.
///
/// Asked only where the rules decline, so a meet they decide keeps its answer.
fn meet_through_a_reference(members: &[Schema], cx: &mut Cx<'_>) -> Verdict {
    let defs = cx.defs;
    let unfolding = members
        .iter()
        .enumerate()
        .find_map(|(at, member)| match member {
            Schema::Ref(id) => defs.get(id.get()).map(|body| match body {
                Schema::Union(branches) => (at, &branches[..]),
                body => (at, std::slice::from_ref(body)),
            }),
            _ => None,
        });
    let (at, branches, unfolds) = if let Some((at, branches)) = unfolding {
        (at, branches, true)
    } else {
        let Some((at, branches)) =
            members
                .iter()
                .enumerate()
                .find_map(|(at, member)| match member {
                    Schema::Union(branches) => Some((at, &branches[..])),
                    _ => None,
                })
        else {
            return Verdict::Unknown;
        };
        let holds_a_reference = branches
            .iter()
            .any(|branch| matches!(branch, Schema::Ref(_)));
        let unfolds = holds_a_reference || OpenMeet::any_open(cx.budget);
        if !(unfolds
            || DISTRIBUTING.with(Cell::get)
            || normal_form_within(members, MAX_DISTRIBUTED_TERMS))
        {
            return Verdict::Unknown;
        }
        (at, branches, unfolds)
    };
    let _open = if unfolds {
        let mut goal = members.to_vec();
        goal.sort();
        goal.dedup();
        let Some(open) = OpenMeet::open(cx.budget, goal) else {
            return Verdict::Empty;
        };
        Some(open)
    } else {
        None
    };
    let distributed = members.get(at);
    let kinds = Schema::kinds_possibly_shared(
        members.iter().filter(|member| Some(*member) != distributed),
        cx.oracle,
        defs,
    );
    let beside = Branches::of(branches);
    let mut verdict = Verdict::Empty;
    for branch in branches {
        if (kinds != EVERY_KIND && branch.kinds_possibly_held(cx.oracle, defs) & kinds == 0)
            || beside.one_beside_holds(branch)
        {
            continue;
        }
        let mut meet = match branch {
            Schema::Intersection(inner) => inner.to_vec(),
            branch => vec![branch.clone()],
        };
        meet.extend(
            members
                .iter()
                .filter(|member| Some(*member) != distributed)
                .cloned(),
        );
        let (held, _) = Schema::Intersection(meet.into()).empty_and_region(cx);
        verdict = Verdict::any([verdict, held].into_iter());
        if verdict == Verdict::Inhabited {
            break;
        }
    }
    verdict
}

/// The branches of a union, asked which of them another holds.
pub(super) struct Branches<'a> {
    /// The branches that are no meet, sorted, and the members of each that is one, sorted
    /// too: both empty where no branch is a meet, and none is held.
    alone: Vec<&'a Schema>,
    meets: Vec<&'a [Schema]>,
    /// The members of the shortest meet.
    fewest: usize,
}

impl<'a> Branches<'a> {
    pub(super) fn of(branches: &'a [Schema]) -> Self {
        let mut read = Self {
            alone: Vec::new(),
            meets: Vec::new(),
            fewest: usize::MAX,
        };
        let a_meet = |branch: &&Schema| matches!(branch, Schema::Intersection(_));
        let Some(last) = branches.iter().rfind(a_meet) else {
            return read;
        };
        for branch in branches {
            match branch {
                Schema::Intersection(conjuncts) => {
                    read.fewest = read.fewest.min(conjuncts.len());
                    read.meets.push(conjuncts);
                }
                branch => read.alone.push(branch),
            }
        }
        // The order puts a meet that asks a predicate past every one that asks none.
        if last.asks_a_predicate() {
            read.meets.sort();
        }
        read
    }

    /// Whether another branch holds every value of `branch`, read in the terms alone: a
    /// meet lies in each of its members, and so in a branch that is one, in branches that
    /// are all of one's, and in a branch that is a meet of fewer of them. `A | (A & B)` is
    /// `A`, the combination whose second side its context leaves redundant [LN26, §3.3],
    /// and a union less such a branch is the same set. The branch that holds it is a
    /// smaller term, so none of the two is dropped for the other.
    ///
    /// The branches are sorted, as a normal form keeps them, so each is searched for: a
    /// union of hundreds of meets is read in the steps they count and not in their pairs.
    /// Of a list out of order a branch may be missed, and is then distributed. The search
    /// finds and the terms decide: a member is found by equality, and the members of a meet
    /// found by halves are each asked of `branch`, since halves of a list out of order may
    /// end at any of it.
    pub(super) fn one_beside_holds(&self, branch: &Schema) -> bool {
        let Schema::Intersection(conjuncts) = branch else {
            return false;
        };
        let beside = |set: &Schema| match set {
            Schema::Intersection(theirs) => self.meets.binary_search(&&theirs[..]).is_ok(),
            set => self.alone.binary_search(&set).is_ok(),
        };
        conjuncts.iter().any(|conjunct| match conjunct {
            Schema::Union(parts) => parts.iter().all(beside),
            conjunct => beside(conjunct),
        }) || (self.fewest < conjuncts.len()
            && a_meet_of_fewer(&self.meets, 0, conjuncts, conjuncts.len())
                .is_some_and(|fewer| fewer.iter().all(|held| conjuncts.contains(held))))
    }
}

/// The one of `meets`, sorted and alike in the first `read` of their members, that has fewer
/// than `most` and none past those `read` but some of `left`. The meets that go on alike
/// stand together, so each member of `left` narrows them to a run.
fn a_meet_of_fewer<'a>(
    meets: &[&'a [Schema]],
    read: usize,
    mut left: &[Schema],
    most: usize,
) -> Option<&'a [Schema]> {
    #[cfg(test)]
    super::goal_tests::goals::asked_a_rule("a meet of fewer");
    if read < most
        && let Some(meet) = meets.first()
        && meet.len() == read
    {
        return Some(meet);
    }
    while let (Some((next, rest)), false) = (left.split_first(), meets.is_empty()) {
        let (_, from) = meets.split_at(meets.partition_point(|meet| meet.get(read) < Some(next)));
        let (alike, _) = from.split_at(from.partition_point(|meet| meet.get(read) == Some(next)));
        if let found @ Some(_) = a_meet_of_fewer(alike, read + 1, rest, most) {
            return found;
        }
        left = rest;
    }
    None
}

/// The complements a meet holds from which `is_empty` asks the set
/// representation for a value of the whole meet before reading it a complement
/// at a time ([`Schema::the_sets_find_a_value`]).
///
/// **This bound is cost.** The complement-at-a-time reading asks one relation a
/// complement, of a rest holding the others, and the lowering asks one build of
/// the whole meet. Below the bound the relations are the cheaper: asked first of
/// `int & ~bool & ~[3, 3]` and of `list[J] & ~list[int] & ~J`, the lowering read
/// 75 thousand and 1.78 million instructions more, and neither meet is refuted
/// by it. From the bound up the build is: a meet of the integer kind, a range
/// and the complements of 8 ranges read 384 million instructions a complement
/// at a time and 11 million with the lowering first, and the 32-complement cell
/// 572 million and 10 million, each meet counted alone under cachegrind;
/// `scripts/perf_gate.py --decision-emptiness` holds their corpus.
pub(super) const COMPLEMENTS_READ_DEARLY: usize = 3;

/// The steps the complement-at-a-time reading shares between the `taken`
/// complements of a meet, in an asking whose respelled pairs spend `each`: as
/// many as that many respellings, and never more than the question has `left`
/// ([`Schema::below_the_set_it_complements`]). Saturating, so a meet of more
/// complements than a step count names is held to what is left.
pub(super) fn complements_allowance(left: u32, taken: usize, each: u32) -> u32 {
    left.min(each.saturating_mul(u32::try_from(taken).unwrap_or(u32::MAX)))
}

/// The unions of a meet read a branch at a time, one inside a clause of the other
/// ([`Schema::empty_a_branch_at_a_time`]).
///
/// **This bound is cost.** A clause left open rebuilds the meet for each union it is
/// read by, which no step pays for. Of 7,500 drawn `a ∧ (b ∪ c) ∧ ¬d` a second union
/// finds 6 more empty and a third one more, and an open meet of 150 unions of two
/// records takes 63 ms with one, 96 with two and 127 with three.
pub(super) const UNIONS_BRANCHED: usize = 2;

/// The clauses a meet with no reference may be read as before it is distributed.
///
/// Four, the bound ty's intersection builder caps its normal form at where it
/// is bounded (`MAX_INTERSECTION_DNF_TERMS`): two keywords guarded to their
/// kind, `~K | X`, are four clauses, and a branch a guard's kind empties at
/// once costs a step.
pub(super) const MAX_DISTRIBUTED_TERMS: usize = 4;

/// Whether the normal form of the meet `members` spans at most `bound`
/// clauses: the product of the widths of the unions among its members, each
/// branch of them one clause.
///
/// A meet the rules decline is the union of the meets its union members'
/// branches make with the rest [FCB08, Def. 4.1], its normal form
/// [FCB08, Def. 6.1, Lem. 6.2], which is how every source decides it, on the
/// normal form, and a branch's meet is strictly smaller, so
/// the distribution ends. What it costs is the clauses: a meet of `k` unions of
/// two is `2^k` of them, each a decision, so a decline that spends a step
/// distributed spends a product, which [`MAX_DISTRIBUTED_TERMS`] bounds.
///
/// **A branch that is a union, or a meet holding a union or a meet, is not one
/// clause.** Distributed, its members join the branch's meet and its own unions
/// are distributed in turn, so the width counts fewer clauses than the
/// distribution reads, and the meet is left to the rules: a tower whose every
/// level is `(N | A) & (N | B)`, counted by its widths, is four clauses at each
/// level and a product of them over its depth. A meet of neither is one clause
/// ([`one_clause`]): `(has(w) & has(w, t)) | ~has(w)` is two.
pub(super) fn normal_form_within(members: &[Schema], bound: usize) -> bool {
    members
        .iter()
        .try_fold(1usize, |clauses, member| match member {
            Schema::Union(branches) if branches.iter().all(one_clause) => clauses
                .checked_mul(branches.len())
                .filter(|&clauses| clauses <= bound),
            Schema::Union(_) => None,
            _ => Some(clauses),
        })
        .is_some()
}

/// Whether a union's `branch` is one clause of the normal form
/// ([`normal_form_within`]): no union, and no meet holding a union or a meet.
/// A clause of the normal form is a set of atoms [FCB08, Def. 6.1, Lem. 6.2], so
/// a meet of atoms is its members spliced into the clause it makes.
fn one_clause(branch: &Schema) -> bool {
    match branch {
        Schema::Union(_) => false,
        Schema::Intersection(members) => members
            .iter()
            .all(|member| !matches!(member, Schema::Union(_) | Schema::Intersection(_))),
        _ => true,
    }
}

/// The table of [`NARROWED`].
pub(super) type Narrowed = FxHashMap<(u64, usize), (Members, Option<Schema>)>;

thread_local! {
    /// The verdicts of the meets one query read resting on no open hypothesis,
    /// each with the steps its reading spent, by query number ([`held_verdict`]).
    /// Held beside the query for the reason [`Readings`](super::Readings) is, and
    /// emptied at [`READINGS_HELD`] verdicts as that memo is, and at the first of
    /// another query: what is read back spares steps, so what a question decides
    /// near a bound would turn on the questions asked before it.
    pub(super) static VERDICTS: RefCell<FxHashMap<(u64, Keyed), (Verdict, u32)>> =
        RefCell::new(FxHashMap::default());
    /// The long meets one query narrowed, by its number and the address of the members,
    /// whose storage is held so no other meet's are at that address ([`narrowed_below`]).
    /// Emptied as [`VERDICTS`] is.
    pub(super) static NARROWED: RefCell<Narrowed> = RefCell::new(Narrowed::default());
    /// The query whose meets [`NARROWED`] holds.
    static NARROWED_OF: Cell<u64> = const { Cell::new(0) };
    /// The query whose verdicts [`VERDICTS`] holds.
    static VERDICTS_OF: Cell<u64> = const { Cell::new(0) };
    /// The steps the readings held to be read back for none spent, summed over
    /// this thread's queries: read before and after a reading, what moved is
    /// what a reading of the same meet now spends less ([`held_verdict`]).
    static SPARED: Cell<u64> = const { Cell::new(0) };
    /// The meets open on this thread's emptiness paths, each beside the address
    /// of the budget of the query that opened it.
    ///
    /// A meet goal is a hypothesis of one query's path and of no other, and a
    /// query can start inside another on the same thread -- a class relation
    /// the oracle asks of Python can ask one -- so each is read only by the
    /// query whose budget opened it, which is live, and so at an address no
    /// other live budget has. Held here rather than on the budget or the
    /// query's [`Cx`], beside `visiting`: a list on either is built and dropped
    /// by every query, and this one is reached only where a meet is unfolded.
    /// On the context its teardown would read 10.6% more instructions on the
    /// decision workload, whose queries take a few hundred each.
    static OPEN_MEETS: RefCell<Vec<(usize, Vec<Schema>)>> = const { RefCell::new(Vec::new()) };
}

/// A meet held open on [`OPEN_MEETS`] while the path below decides it, and
/// closed when that is decided, however the path ends.
pub(super) struct OpenMeet;

impl OpenMeet {
    /// Whether the query `budget` belongs to holds a meet open.
    pub(super) fn any_open(budget: &Budget) -> bool {
        let query = std::ptr::from_ref(budget) as usize;
        OPEN_MEETS.with_borrow(|open| open.iter().any(|(owner, _)| *owner == query))
    }

    /// Open `goal` for the query `budget` belongs to, or `None` where that
    /// query holds it open already, a node met during its own traversal being
    /// empty [LN26, §5.1]; where it is met again is kept ([`Hypotheses::read`]).
    pub(super) fn open(budget: &Budget, goal: Vec<Schema>) -> Option<Self> {
        let query = std::ptr::from_ref(budget) as usize;
        OPEN_MEETS.with_borrow_mut(|open| {
            if let Some(at) = open
                .iter()
                .position(|(owner, held)| *owner == query && *held == goal)
            {
                Hypotheses::read(Hypotheses {
                    meets: at,
                    ..Hypotheses::NONE
                });
                #[cfg(test)]
                super::goal_tests::goals::met_again(
                    &Schema::Intersection(goal.into()),
                    &Schema::Nothing,
                );
                return None;
            }
            #[cfg(test)]
            super::goal_tests::goals::opened(
                &Schema::Intersection(goal.clone().into()),
                &Schema::Nothing,
            );
            open.push((query, goal));
            Some(Self)
        })
    }

    /// What `read` answers, and whether it met again a meet open before it
    /// began: one it opened itself and met again is a hypothesis its own
    /// reading settles, and one open below it is the hypothesis its answer
    /// rests on, as a node met again in an unknown state is for every node
    /// read since it was entered [LN26, §5.1].
    pub(super) fn reading<T>(read: impl FnOnce() -> T) -> (T, bool) {
        let depth = Self::open_now();
        let outer = Hypotheses::begin();
        let answer = read();
        (answer, Hypotheses::end(outer).meets < depth)
    }

    /// How many meets the queries on this thread hold open.
    pub(super) fn open_now() -> usize {
        OPEN_MEETS.with_borrow(Vec::len)
    }
}

impl Drop for OpenMeet {
    fn drop(&mut self) {
        #[cfg(test)]
        super::goal_tests::goals::closed();
        OPEN_MEETS.with_borrow_mut(|open| {
            open.pop();
        });
    }
}

/// Whether a direct instance of `class` can carry the record it is met with.
///
/// The value [`class_with_attributes`] reads the meet as holding is a direct
/// instance of the class with a witness in each field, and the class decides
/// whether one can exist: a name its body defines cannot be missing, a property
/// answers with its getter, and an instance without a dictionary holds nothing
/// its slots do not name. Where it cannot, a subclass may carry the record and
/// may not exist, so the caller reads the meet as unknown -- the descriptor's
/// atom rule reads the same [`Reach`] off the same snapshot, and the two
/// deciders keep one answer.
///
/// Asked only of a meet whose members are inhabited, so every attribute is
/// already known to admit a value, and the class answers only whether a direct
/// instance carries each name.
fn a_direct_instance_carries(class: ClassIx, fields: &[Attribute], cx: &Cx<'_>) -> bool {
    fields.iter().all(|field| {
        matches!(
            cx.oracle.attribute_reach(class, &field.name),
            Some(Reach::Anything | Reach::AnyValue)
        )
    })
}

/// Whether this meet is one class together with the attributes its instances
/// carry, which is the shape a dataclass lowers to.
///
/// The descriptor's atom rule already reads that pair -- a class with fields,
/// inhabited when its fields are -- and the meet above says it in the
/// vocabulary the structural procedure uses. Neither member's region says
/// anything, so without this the meet of two opaque halves is opaque, and every
/// refutation about a dataclass would be dropped by the guard that believes one.
///
/// **The witness is a *direct* instance of the class**, carrying whatever the
/// fields admit: `type(v) is C`, so nothing is asked about which classes derive
/// from which. That is why exactly one class is read. Two would need a class
/// deriving from both, which is the open world the atom rule declines, and two
/// attribute records would need their fields not to contradict each other --
/// `{x: int}` and `{x: str}` are each inhabited and meet in nothing. Anything
/// else in the meet leaves the answer to the regions.
///
/// The class and the record's fields come back with the answer because the
/// callers want them: one reads the class out of the shape, and the meet's
/// reading asks whether the class carries the fields. A guard returning a
/// `bool` would make each search for what the match has already found -- a
/// search that cannot fail, and whose failure arm no input reaches.
pub(super) fn class_with_attributes(members: &[Schema]) -> Option<(ClassIx, &[Attribute])> {
    match members {
        [Schema::Instance(class), Schema::AttrRecord { fields }]
        | [Schema::AttrRecord { fields }, Schema::Instance(class)] => Some((*class, fields)),
        _ => None,
    }
}

/// What a refinement's emptiness is, read from its base and its constraints.
///
/// A refinement is a subset of its base, so an empty base empties it and so
/// does a bound conjunction nothing satisfies, or a constraint that can be asked
/// of no kind of the base ([`kinds_asked`]), which is read last, where every
/// other reading leaves the verdict open. Inhabitance is the harder half:
/// a satisfiable bound over an inhabited base proves nothing in general, since
/// whether any value of the base survives the constraints is what the bounds
/// check declines to say.
///
/// One shape is the exception, and it is the shape a length bound is written
/// for: a container that repeats one element, where a value of any length is
/// built by repeating one. Its element decides it -- a shortest length of zero
/// is met by the empty container whatever the element admits, and a longer one
/// by as many copies of an element as it asks for. Which is also the reading
/// that gives `mu t. list[t] & MinLen(1)` the answer it has: each unfolding
/// demands one more element and the cycle has no finite value.
///
/// A refinement of a union is the union of its branches refined
/// [FCB08, Def. 4.1], each cut down a value at a time [JV20, §3.2]. So it
/// holds a value where a branch under the constraints does, and none where
/// none does. A branch that is a refinement itself is one refinement with what
/// narrows it, `⟦b⟧ ∩ ⟦c1⟧ ∩ ⟦c2⟧`, as [`Schema::refine`] folds one written so.
pub(super) fn refinement_verdict(
    base: &Schema,
    constraints: &[Constraint],
    cx: &mut Cx<'_>,
) -> Verdict {
    if matches!(base, Schema::Refine { .. }) {
        return Schema::refine(base.clone(), constraints.to_vec()).verdict_rec(cx);
    }
    let density = density_of([base]);
    if base.is_empty_rec(cx)
        || bounds_unsatisfiable(constraints.iter(), cx.oracle, density)
        || lengths_miss_the_shape(base, constraints, cx, Schema::is_empty_rec)
    {
        return Verdict::Empty;
    }
    // A union is read a branch at a time, as the doc says, a branch holding a
    // value being the witness a refutation of it outside the supertype
    // stands on.
    if let Schema::Union(branches) = base {
        return Verdict::any(
            branches
                .iter()
                .map(|branch| refinement_verdict(branch, constraints, cx)),
        );
    }
    a_kind_narrowed(base, constraints, cx).or_else(|| {
        let asked = kinds_asked(constraints);
        if asked != EVERY_KIND && base.kinds_possibly_held(cx.oracle, cx.defs) & asked == 0 {
            Verdict::Empty
        } else {
            Verdict::Unknown
        }
    })
}

/// What the readings of each kind say of `base` under constraints that neither
/// contradict one another nor miss its shape: [`refinement_verdict`] past its
/// general checks, of a base that is no union.
fn a_kind_narrowed(base: &Schema, constraints: &[Constraint], cx: &mut Cx<'_>) -> Verdict {
    // The integers are their own case: they are unbounded both ways and
    // discrete, so an order bound over them is met by an integer the oracle can
    // be asked to name. Read before the length bounds below, which are a
    // different question about a different base.
    if matches!(base, Schema::Int) {
        return bounded_integer_verdict(constraints, cx.oracle);
    }
    // The floats are read by the least and the most of them the steps divide.
    if matches!(base, Schema::Float) {
        return match float_multiples(constraints, cx.oracle) {
            Some(floats) if floats.is_empty() => Verdict::Empty,
            Some(_) => Verdict::Inhabited,
            None => Verdict::Unknown,
        };
    }
    // A class is an order the core does not know, and its bounds are values of it.
    if matches!(base, Schema::Instance(_)) {
        let refinement = Schema::refine(base.clone(), constraints.to_vec());
        return if holds_a_bound_outside(&refinement, None, cx) {
            Verdict::Inhabited
        } else {
            Verdict::Unknown
        };
    }
    let lengths_only = constraints
        .iter()
        .all(|c| matches!(c, Constraint::MinLen(_) | Constraint::MaxLen(_)));
    if !lengths_only {
        return a_word_of(base, constraints);
    }
    // A container takes any length: a bound of zero is met by the empty
    // container whatever the element admits. Past zero the two container
    // families part. A sequence repeats one element, so a bound of any size is
    // met by that many copies of a single witness. A **set holds each member
    // once**, so a bound of `n` asks the element for `n` values that differ --
    // `set[None]` with `MinLen(2)` denotes no set at all, and reading it as
    // inhabited let a kind mismatch refute an inclusion that holds vacuously.
    // A shape that holds a value of every length from some least one
    // ([`Schema::every_length_from`]) -- a string, a bytes, a sequence past its
    // prefix -- holds one of a length a bound the lengths satisfy admits: the
    // least is the prefix's length, which the check above has read against the
    // bound's most. A mapping holds a dict of the least length where its keys
    // are counted that many ([`a_dict_of`]), or of its required keys,
    // which the check above has read alike.
    let least = shortest(constraints.iter());
    let verdict = match repeated_element(base) {
        Some(_) if least == 0 => Verdict::Inhabited,
        Some(element) if repeats_a_member(base) => {
            #[cfg(test)]
            let _crossing = super::goal_tests::goals::crossing();
            element.verdict_rec(cx)
        }
        Some(element) => distinct_members(element, least, cx).or_else(|| {
            #[cfg(test)]
            let _crossing = super::goal_tests::goals::crossing();
            match element.verdict_rec(cx) {
                Verdict::Empty => Verdict::Empty,
                _ => Verdict::Unknown,
            }
        }),
        None => match base {
            Schema::KeyedMap { fields, defaults } => a_dict_of(fields, defaults, least, cx),
            base if base.every_length_from(cx).is_some() => Verdict::Inhabited,
            _ => Verdict::Unknown,
        },
    };
    // A value of the least length is the witness, and one longer than every
    // interpreter builds is none: `Annotated[list[int], MinLen(2**60 + 1)]`
    // holds no list CPython can make. Its emptiness is not read either: a
    // length past the bound reaches some kinds on some interpreters and not
    // others ([`REACHED`]). An empty element proves it at any length.
    if verdict == Verdict::Inhabited && least > REACHED {
        return Verdict::Unknown;
    }
    verdict
}

/// Whether `schema`, a class under bounds, holds a value its bounds give, outside `other`
/// where one is given
/// ([`LeafRelations::holds_a_value_of_its_bounds`](crate::LeafRelations)):
/// a refined type is its base's values its predicate holds of [JV20, §3.2].
/// A class whose `isinstance` is code, and a predicate on either side, answer as they
/// like at each asking, so a value of one asking is no proof.
pub(super) fn holds_a_bound_outside(schema: &Schema, other: Option<&Schema>, cx: &Cx<'_>) -> bool {
    matches!(schema, Schema::Refine { base, .. } if matches!(**base, Schema::Instance(_)))
        && cx.denotes_a_set(schema)
        && other.is_none_or(|other| cx.denotes_a_set(other))
        && cx.oracle.holds_a_value_of_its_bounds(schema, other)
}

/// Whether a union's fold stops after the members read so far, whose verdict and
/// region it holds.
///
/// A member that is not proven empty and an opaque region are both absorbing: no
/// later member can make the union empty, and none can make the region known. The
/// stop is on "not proven empty" rather than "proven inhabited", since reading
/// further to strengthen an `Unknown` into an `Inhabited` spends steps on members
/// dearer than the question. The asking by leaves reads on to a member holding a value,
/// which is what a refutation of the union stands on: the members' order is their
/// pooled constants', not their reading's.
#[inline]
fn a_union_reads_no_further(verdict: Verdict, region: Regions, last_asking: bool) -> bool {
    region.is_absorbing()
        && (verdict == Verdict::Inhabited || (verdict != Verdict::Empty && !last_asking))
}

/// Whether an order bound over `int` is met by an integer, asked of the oracle.
///
/// The question is the one the oracle already answers for emptiness -- whether
/// an integer lies between two bounds -- read for its other answer. A
/// `Some(false)` there *is* the witness: an integer in the interval is a value
/// of the refinement.
///
/// One bound is the degenerate interval on the bound itself, because the
/// integers are unbounded the other way: an integer at `c` means one at or past
/// `c` exists, and one below it too. A bound the oracle cannot place on the
/// integer line -- `Ge(inf)`, where the question raises -- declines, and so
/// does one that lies strictly between two integers: `Ge(0.5)` has values and
/// this question cannot name one, which is the miss it is worth having.
///
/// Every comparison has to be answered. Two bounds on one side that the oracle
/// cannot order leave it unknown which is the tighter, and naming a value under
/// the looser one would name a value the tighter excludes -- sound for proving
/// the refinement *empty*, which is what the fold above does with the same
/// pair, and unsound for proving it has a value.
fn bounded_integer_verdict(constraints: &[Constraint], oracle: &dyn LeafRelations) -> Verdict {
    // Integer steps and bounds are read exactly: the set is the multiples of
    // one step between two bounds, and a range of them is empty or holds a value.
    if let Some(multiples) = Multiples::of(constraints, oracle) {
        return if multiples.is_empty() {
            Verdict::Empty
        } else {
            Verdict::Inhabited
        };
    }
    // Zero is a multiple of every float step a build admits, `0 % 0.5` being `0.0`,
    // and of an exact `Fraction` or `Decimal`, which the pool hands over as one
    // (`Operand::Rational`), `0 % q` being an exact zero. An operand of no exact
    // type declines here: a subclass's `__rmod__` answers the remainder of an
    // integer, and may refuse zero.
    if constraints.iter().all(|c| {
        matches!(c, Constraint::MultipleOf(step)
            if oracle.operand_kind(*step) == Some(Kind::Float)
                || matches!(oracle.operand(*step), Some(Operand::Rational { .. })))
    }) {
        return Verdict::Inhabited;
    }
    // A constraint that is not an order bound narrows the set by something this
    // cannot read, so it names no value.
    if !constraints.iter().all(|c| {
        matches!(
            c,
            Constraint::Ge(_) | Constraint::Gt(_) | Constraint::Le(_) | Constraint::Lt(_)
        )
    }) {
        return Verdict::Unknown;
    }
    let (lower, upper, ordered) = tightest_bounds(constraints.iter(), oracle);
    if !ordered {
        return Verdict::Unknown;
    }
    let named = match (lower, upper) {
        // Every integer, and there is one.
        (None, None) => return Verdict::Inhabited,
        (Some((lo, lo_strict)), Some((hi, hi_strict))) => {
            oracle.no_int_between(lo, lo_strict, hi, hi_strict)
        }
        (Some((c, _)), None) | (None, Some((c, _))) => oracle.no_int_between(c, false, c, false),
    };
    match named {
        Some(false) => Verdict::Inhabited,
        _ => Verdict::Unknown,
    }
}

/// Whether the container admits one value more than once.
///
/// A list and a tuple do; a set and a frozenset hold each member once, which is
/// what makes a length bound over one a question about the element's values
/// rather than about the container.
fn repeats_a_member(base: &Schema) -> bool {
    matches!(base, Schema::Seq { .. })
}

/// What a meet of refinements of one base is as one refinement of it, `⟦b⟧ ∩ ⟦c1⟧ ∩ ⟦c2⟧`
/// [JV20, §3.2], whose bounds a reading of a refinement reads together: `Annotated[int, Ge(5)]`
/// met with `Annotated[int, Le(5)]` holds 5. A member that is the base narrows the others by
/// nothing, as `str` beside a pattern and a length does. `None` where a member refines another
/// base or is of another shape, and of a meet with no refinement.
///
/// A reading rather than a fold: a meet keeps its members, which a rule reads one
/// at a time, as `A <= (A & ~B) | (A & B)` reads the `A` in each branch.
pub(super) fn one_refinement_of(members: &[Schema]) -> Option<Schema> {
    let base = members.iter().find_map(|member| match member {
        Schema::Refine { base, .. } => Some(&**base),
        _ => None,
    })?;
    // Every member before any constraint is read: most meets hold one of another shape.
    let alike = |one: &Schema| core::mem::discriminant(one) == core::mem::discriminant(base);
    let of_the_base = |member: &Schema| match member {
        Schema::Refine { base: theirs, .. } => alike(theirs) && **theirs == *base,
        member => alike(member) && member == base,
    };
    if !members.iter().all(of_the_base) {
        return None;
    }
    let constraints = members.iter().filter_map(|member| match member {
        Schema::Refine { constraints, .. } => Some(constraints.iter().cloned()),
        _ => None,
    });
    Some(Schema::refine(
        base.clone(),
        constraints.flatten().collect(),
    ))
}

/// The refinements of one base a meet holds beside members of another shape, as the one
/// refinement they are ([`one_refinement_of`]), `None` where no two are of one base or
/// neither they nor `other`, the set the meet is asked below, holds a step ([`is_a_step`]).
/// The meet lies inside each [FCB08, Def. 4.1] and so inside the one, which proves the meet
/// below a set and refutes nothing.
///
/// A number of JSON Schema is written so, its bounds and its step beside the complement of
/// `bool`: `Le(1)` and `MultipleOf(5000)` are below `Le(0)` read together, and neither is.
pub(super) fn the_refinements_of_one_base(members: &[Schema], other: &Schema) -> Option<Schema> {
    let shared = unordered_pairs(members).find_map(|pair| match pair {
        (Schema::Refine { base, .. }, Schema::Refine { base: theirs, .. }) => {
            (base == theirs).then_some(base)
        }
        _ => None,
    })?;
    let of_the_base = |member: &&Schema| match member {
        Schema::Refine { base, .. } => base == shared,
        _ => false,
    };
    let kept: Vec<Schema> = members.iter().filter(of_the_base).cloned().collect();
    let holds_a_step = |member: &Schema| match member {
        Schema::Refine { constraints, .. } => constraints.iter().any(is_a_step),
        _ => false,
    };
    if !kept.iter().chain([other]).any(holds_a_step) {
        return None;
    }
    one_refinement_of(&kept)
}

/// The verdict of a meet of sequences, read a position at a time: `Empty` where their items
/// meet in nothing at a position each of its values has, and `Inhabited` where the meet
/// holds nothing else, its items meet in a value at every such position and its bounds are
/// lengths that keep the shortest value, one item for each. A value of the meet is a value
/// of every one of them, and holds there
/// an item of each. A value holds the items its longest prefix names and the least
/// any member's bound asks of it, so the positions read are those, a shorter
/// prefix's tail reading the rest, and past every prefix one reading of the tails
/// stands for all of them, since a bound may ask for more items than a value holds.
/// A member of fixed shape that ends before such a position holds no value of that
/// length. So a list of an `int` and a `None`, and a list of at least one `int`, are
/// outside `μt. list[t]`, whose every item is a list, a list of at least one item
/// met with a list of words and a list of records holds none, and met with the list of
/// words alone it holds `[""]`.
///
/// A meet of products with no negative one is empty exactly where a component's
/// meet is [FCB08, Lem. 6.5], which at every arity is this reading by positions, in both
/// its answers. Every
/// sequence of the meet is read at once, the item-wise meet of an `allOf` of arrays
/// [HSHP20, §4.2], since the bound that names a position may sit on a member whose
/// items meet the others', `Annotated[list[Any], MinLen(1)]` beside `list[str]` and a
/// list of records. A length past [`REACHED`] is one some interpreters build no value of, so
/// it stands for no witness, as in a refinement's own reading.
pub(super) fn sequences_meeting(members: &[Schema], cx: &mut Cx<'_>) -> Verdict {
    let mut sequences = members.iter().filter_map(a_sequence);
    let Some((mine, first, mut least)) = sequences.next() else {
        return Verdict::Unknown;
    };
    let (mut named, mut read) = (first.prefix.len(), 1);
    for (theirs, shape, asked) in sequences {
        if theirs != mine {
            return Verdict::Unknown;
        }
        named = named.max(shape.prefix.len());
        least = least.max(asked);
        read += 1;
    }
    if read < 2 {
        return Verdict::Unknown;
    }
    #[cfg(test)]
    let _crossing = super::goal_tests::goals::crossing();
    // The length of the shortest value the meet may hold, one a witness may have only where
    // every interpreter builds it.
    let length = named.max(least);
    let mut held = if read == members.len()
        && length <= REACHED
        && members.iter().all(|member| may_hold(member, length))
    {
        Verdict::Inhabited
    } else {
        Verdict::Unknown
    };
    for position in 0..length.min(named + 1) {
        let items = members
            .iter()
            .filter_map(a_sequence)
            .map(|(_, shape, _)| shape.prefix.get(position).or(shape.tail.as_deref()));
        if items.clone().any(|item| item.is_none()) {
            return Verdict::Empty;
        }
        let item = Schema::meet_within(items.flatten().cloned(), cx.defs).verdict_rec(cx);
        if item == Verdict::Empty {
            return Verdict::Empty;
        }
        held = Verdict::every([held, item].into_iter());
    }
    held
}

/// Whether the bounds of a sequence, or of a refinement of one, are lengths and leave it a
/// value of `length` items.
fn may_hold(sequence: &Schema, length: usize) -> bool {
    let Schema::Refine { constraints, .. } = sequence else {
        return true;
    };
    constraints.iter().all(|bound| match bound {
        Constraint::MinLen(_) => true,
        Constraint::MaxLen(most) => length <= *most,
        _ => false,
    })
}

/// A sequence member of a meet, or a refinement of one: its container, its shape,
/// and the fewest items its bound asks for.
fn a_sequence(member: &Schema) -> Option<(crate::ir::SeqKind, &crate::ir::SeqShape, usize)> {
    match member {
        Schema::Seq { container, shape } => Some((*container, shape, 0)),
        Schema::Refine { base, constraints } => match &**base {
            Schema::Seq { container, shape } => {
                Some((*container, shape, shortest(constraints.iter())))
            }
            _ => None,
        },
        _ => None,
    }
}

/// `read` of the body `id` names, with the reference open around it, or `None` where it is
/// open already or no definition resolves it.
///
/// A reference reached again while resolving it is a cycle: this occurrence demands an
/// infinite unfolding, so on its own it has no finite inhabitant [LN26, §5.1]. A union base
/// case or an optional or starred position escapes before reaching here.
pub(super) fn inside_the_reference<T>(
    id: DefIx,
    cx: &mut Cx<'_>,
    read: impl FnOnce(&Schema, &mut Cx<'_>) -> T,
) -> Option<T> {
    if let Some(definitions) = cx.visiting().iter().position(|open| *open == id) {
        Hypotheses::read(Hypotheses {
            definitions,
            ..Hypotheses::NONE
        });
        #[cfg(test)]
        super::goal_tests::goals::met_again(&Schema::Ref(id), &Schema::Nothing);
        return None;
    }
    let body = cx.defs.get(id.get())?;
    #[cfg(test)]
    let _open = super::goal_tests::goals::held_open(&Schema::Ref(id), &Schema::Nothing);
    cx.opening().visiting.push(id);
    let answer = read(body, cx);
    cx.opening().visiting.pop();
    Some(answer)
}

/// Whether a mapping holds a dict of `length` keys, or of its required ones where those
/// are more: each required field holds a value, and the mapping holds as many keys beside
/// them as the length asks for ([`keys_beside`]).
pub(super) fn a_dict_of(
    fields: &[Field],
    defaults: &[MapClause],
    length: usize,
    cx: &mut Cx<'_>,
) -> Verdict {
    #[cfg(test)]
    let _crossing = super::goal_tests::goals::crossing();
    let mut required = 0;
    let mut held = Verdict::Inhabited;
    for field in fields.iter().filter(|field| field.required) {
        held = Verdict::every([held, field.schema.verdict_rec(cx)].into_iter());
        required += 1;
    }
    if held != Verdict::Inhabited {
        return held;
    }
    keys_beside(fields, defaults, length.saturating_sub(required), cx)
}

/// Whether a mapping holds `wanted` keys beside those it requires, each with a value it
/// admits: a dict holding its required keys is a value of it with any of these added,
/// since each entry of a dict is read alone [Cas23, (21)].
///
/// A clause holds as many as its key holds apart, less one for each name a field
/// declares, which reads a key equal to it, and an optional field whose type holds a
/// value is one more. One clause is counted and not their sum, since two may hold one
/// key. At most the mapping holds each optional field whose type is not empty and every
/// key of each clause ([`most_keys`]), so fewer of those than `wanted` is none.
pub(super) fn keys_beside(
    fields: &[Field],
    defaults: &[MapClause],
    wanted: usize,
    cx: &mut Cx<'_>,
) -> Verdict {
    #[cfg(test)]
    let _crossing = super::goal_tests::goals::crossing();
    let held_by_a_clause = |wanted: usize, cx: &mut Cx<'_>| {
        wanted == 0
            || defaults.iter().any(|clause| {
                holds_keys_apart(&clause.key, wanted.saturating_add(fields.len()), cx)
                    && clause.value.verdict_rec(cx) == Verdict::Inhabited
            })
    };
    if held_by_a_clause(wanted, cx) {
        return Verdict::Inhabited;
    }
    let (mut named, mut at_most) = (0, 0);
    for field in fields.iter().filter(|field| !field.required) {
        let verdict = field.schema.verdict_rec(cx);
        named += usize::from(verdict == Verdict::Inhabited);
        at_most += usize::from(verdict != Verdict::Empty);
    }
    if named != 0 && held_by_a_clause(wanted.saturating_sub(named), cx) {
        return Verdict::Inhabited;
    }
    let by_clauses = most_keys(&[], defaults, cx.oracle, |value| read_empty(value, cx));
    if by_clauses.is_some_and(|keys| keys.saturating_add(at_most) < wanted) {
        Verdict::Empty
    } else {
        Verdict::Unknown
    }
}

/// Whether a dict holds `wanted` keys of this schema: as many counted apart
/// ([`counted_apart`]), or the copies of a value ([`holds_copies`]), of one that is no text
/// where more than one is asked for.
fn holds_keys_apart(schema: &Schema, wanted: usize, cx: &mut Cx<'_>) -> bool {
    let of = if wanted > 1 {
        Of::AnyButText
    } else {
        Of::AnyKind
    };
    counted_apart(schema, wanted, cx) || holds_copies(schema, of, cx)
}

/// Whether a set of `wanted` members of this schema exists.
///
/// The question is how many values the schema denotes, and it is answered from
/// bounds rather than from a count: a schema is read as denoting at least
/// `least` values and at most `most`, and each side decides one answer. Where
/// the two do not reach the bound, the answer is a decline -- a union may name
/// one value twice, so its members' counts sum to an upper bound and the
/// largest of them is a lower one, and neither is the count. A member no count
/// reads is asked for a value last, one that has none adding nothing to the sum.
fn distinct_members(element: &Schema, wanted: usize, cx: &mut Cx<'_>) -> Verdict {
    #[cfg(test)]
    let _crossing = super::goal_tests::goals::crossing();
    if value_count_bounds(unfolded(element, cx.defs), cx.oracle).1 < wanted {
        return Verdict::Empty;
    }
    if holds_apart(element, wanted, cx) {
        return Verdict::Inhabited;
    }
    let Schema::Union(members) = unfolded(element, cx.defs) else {
        return Verdict::Unknown;
    };
    let mut most = 0_usize;
    for member in members.iter() {
        let (_, counted) = value_count_bounds(member, cx.oracle);
        if counted != usize::MAX || member.verdict_rec(cx) != Verdict::Empty {
            most = most.saturating_add(counted);
        }
        if most >= wanted {
            return Verdict::Unknown;
        }
    }
    Verdict::Empty
}

/// Whether this schema holds `wanted` values a set keeps apart, proved: the
/// members of a set that long, and so the set.
pub(super) fn holds_apart(schema: &Schema, wanted: usize, cx: &mut Cx<'_>) -> bool {
    // The copies before the words a pattern leaves, which are listed to be counted.
    value_count_bounds(schema, cx.oracle).0 >= wanted
        || holds_copies(schema, Of::AnyKind, cx)
        || counted_apart(schema, wanted, cx)
        || matches!(schema, Schema::Intersection(members) if a_member_counted_is_the_meet(members, wanted, cx))
}

/// Whether a member that holds `wanted` values apart is below every other, and so is the
/// meet, as `bool` is `bool & ~list[int]`. That one is below another is a proof, and a
/// proof under a hypothesis is no fact to find a value by
/// ([`the_member_that_is_the_meet`](super::the_member_that_is_the_meet)).
fn a_member_counted_is_the_meet(members: &[Schema], wanted: usize, cx: &mut Cx<'_>) -> bool {
    cx.rests_on_no_hypothesis()
        && members.iter().any(|candidate| {
            counted_apart(candidate, wanted, cx)
                && members.iter().all(|member| {
                    core::ptr::eq(member, candidate) || candidate.is_subtype_rec(member, cx).holds()
                })
        })
}

/// The body of a reference, and any other schema itself: a fixpoint is its body with the
/// fixpoint in it. The references of a body are left as they are, which no count reads.
fn unfolded<'s>(schema: &'s Schema, defs: &'s [Schema]) -> &'s Schema {
    match schema {
        Schema::Ref(id) => defs.get(id.get()).unwrap_or(schema),
        _ => schema,
    }
}

/// Whether `wanted` values apart are counted: the least a schema's kind or its literals
/// give it ([`value_count_bounds`]), a union's constants ([`constants_apart`]), or
/// the words a pattern or a length leaves of the strings, no two of them equal.
///
/// The words are read in this direction alone. That a language holds few proves nothing
/// of a mapping keyed by it, whose keys may be of a `str` subclass equal to no word.
pub(super) fn counted_apart(schema: &Schema, wanted: usize, cx: &Cx<'_>) -> bool {
    let schema = unfolded(schema, cx.defs);
    value_count_bounds(schema, cx.oracle).0 >= wanted
        || constants_apart(schema, wanted, cx.oracle)
        || words_narrowed_to(schema).is_some_and(|words| words.holds_words(wanted))
}

/// Whether a union's constants hold `wanted` values apart: `None`, the two booleans and its
/// literals, each a value and no two of them equal.
///
/// The lower count [`value_count_bounds`] gives a union is its largest member's, since two
/// members may name one value. `None` equals nothing else, and the oracle counts the rest in
/// one question ([`LeafRelations::literals_counted_apart`]), as a set holding them all would.
fn constants_apart(schema: &Schema, wanted: usize, oracle: &dyn LeafRelations) -> bool {
    let Schema::Union(members) = schema else {
        return false;
    };
    let mut none = 0_usize;
    let mut booleans = false;
    let mut constants: Vec<ConstIx> = Vec::new();
    for member in members.iter() {
        match member {
            Schema::NoneType => none = 1,
            Schema::Bool => booleans = true,
            Schema::Literal(constant) => constants.push(*constant),
            _ => {}
        }
    }
    oracle
        .literals_counted_apart(&constants, booleans)
        .saturating_add(none)
        >= wanted
}

/// How many values a schema denotes, counted up to `==`, as a lower and an
/// upper bound: the members a set drawn from it can hold apart, since a set
/// keeps one of two equal values. A literal holding a value counts one, its
/// constant's class being one member however many values `==` joins to it, the
/// model's singleton [FCB08, §4.2] read as a set reads it.
///
/// [`usize::MAX`] stands for "more than any bound a caller writes". The pair is
/// read in one direction each: the upper bound proves a set empty, the lower
/// one proves it inhabited, and a schema this cannot count reports `(0, MAX)`,
/// which proves neither.
pub(super) fn value_count_bounds(schema: &Schema, oracle: &dyn LeafRelations) -> (usize, usize) {
    match schema {
        Schema::Anything(_) | Schema::Int | Schema::Float | Schema::Str | Schema::Bytes => {
            (usize::MAX, usize::MAX)
        }
        Schema::Nothing => (0, 0),
        Schema::NoneType => (1, 1),
        // A literal is one value only where its constant's type carries the
        // equality this oracle can read. `Literal[c]` denotes `{x | type(x) is
        // type(c) and x == c}`, so a constant whose `__eq__` answers `True` for
        // its siblings denotes more than one value and a constant equal to
        // nothing -- `nan` -- denotes none. The question that separates the
        // three is the one the oracle already answers for a pair, asked of the
        // constant against itself: `Some(false)` is "it is a value, and equality
        // here is one I can read", `Some(true)` is the empty singleton, and a
        // decline leaves the count unread.
        Schema::Literal(index) => match oracle.literals_disjoint(*index, *index) {
            Some(false) => (1, 1),
            Some(true) => (0, 0),
            None => (0, usize::MAX),
        },
        Schema::Bool => (2, 2),
        // Every collection of an inhabited element is a value, and the empty
        // one is a value whatever the element is -- so one at least, and no
        // upper bound this reads.
        Schema::Coll { .. } => (1, usize::MAX),
        Schema::Union(members) => members
            .iter()
            .map(|member| value_count_bounds(member, oracle))
            .fold((0, 0), |(least, most), (member_least, member_most)| {
                (least.max(member_least), most.saturating_add(member_most))
            }),
        // A meet holds no more than the member that holds the fewest.
        Schema::Intersection(members) => {
            let most = members
                .iter()
                .map(|member| value_count_bounds(member, oracle).1);
            (0, most.min().unwrap_or(usize::MAX))
        }
        _ => (0, usize::MAX),
    }
}

/// Whether a container base's own lengths and the refinement's length bounds
/// share none.
///
/// A sequence is never shorter than its fixed positions, and never longer where
/// its tail admits nothing -- no tail, or one that is empty, which repeats zero
/// times. So `MinLen(5)` over a list of exactly three elements, or `MaxLen(1)`
/// over one of at least two, admits no sequence, whatever the conjunction's
/// other constraints say.
///
/// A set of an element with no value is the empty set alone. A mapping is never
/// shorter than its required fields, and holds no more keys than its fields and
/// the keys each clause can take: none where the clause's value has no value,
/// and otherwise as many as its key holds apart ([`value_count_bounds`]). So
/// `dict[str, int & str]` and `set[int & str]` under `MinLen(1)`, `dict[bool,
/// int]` under `MinLen(3)` and the closed `{"a": int}` under `MinLen(2)` admit
/// no value.
///
/// A set's element and a mapping clause's value are read empty by
/// [`read_empty`], and a sequence's tail by `tail_holds_none`, which the
/// caller names: the rules, for a refinement's own emptiness, or `read_empty`
/// for a reading that spends no step.
pub(super) fn lengths_miss_the_shape(
    base: &Schema,
    constraints: &[Constraint],
    cx: &mut Cx<'_>,
    tail_holds_none: impl FnOnce(&Schema, &mut Cx<'_>) -> bool,
) -> bool {
    #[cfg(test)]
    let _crossing = super::goal_tests::goals::crossing();
    let (least, most) = match base {
        Schema::Seq { shape, .. } => {
            let open = shape
                .tail
                .as_deref()
                .is_some_and(|tail| !tail_holds_none(tail, cx));
            (shape.prefix.len(), (!open).then_some(shape.prefix.len()))
        }
        Schema::Coll { element, .. } => (0, read_empty(element, cx).then_some(0)),
        Schema::KeyedMap { fields, defaults } => (
            fields.iter().filter(|field| field.required).count(),
            most_keys(fields, defaults, cx.oracle, |value| read_empty(value, cx)),
        ),
        _ => return false,
    };
    longest(constraints.iter()).is_some_and(|allowed| allowed < least)
        || most.is_some_and(|most| shortest(constraints.iter()) > most)
}

/// The most keys a mapping of `fields` and the clauses `defaults` holds: its
/// fields, and as many keys as each clause's key type holds apart under `==`
/// ([`value_count_bounds`]), a clause whose value `holds_none` takes taking
/// none; `None` where a clause's key holds no end of values. One count for
/// the relation's lengths and the emptiness reading's, which asks it with the
/// clauses it reads empty: two keys a field and a clause may share are counted
/// twice, which bounds the most from above and proves no less than it should.
pub(super) fn most_keys(
    fields: &[Field],
    defaults: &[MapClause],
    oracle: &dyn LeafRelations,
    holds_none: impl Fn(&Schema) -> bool,
) -> Option<usize> {
    defaults
        .iter()
        .filter(|clause| !holds_none(&clause.value))
        .try_fold(fields.len(), |held, clause| {
            let (_, keys) = value_count_bounds(&clause.key, oracle);
            (keys != usize::MAX).then(|| held.saturating_add(keys))
        })
}

/// Whether `schema` holds no value as its shape says or as the set
/// representation reads it for the query ([`Cx::denotes_no_value`]), asked
/// without the rules' exploration.
///
/// A length reading asks this of a set's element and of a mapping clause's
/// value, inside an emptiness question the rules are already exploring. Asked
/// through the rules, it started a second exploration of each, which runs once
/// for every question that reaches the container and multiplies with the
/// nesting; read here, an element the set representation cannot place is
/// counted as holding a value, which only leaves a length bound unread.
fn read_empty(schema: &Schema, cx: &Cx<'_>) -> bool {
    matches!(schema, Schema::Nothing) || cx.denotes_no_value(schema)
}

/// The one element schema a container repeats, for the containers that repeat
/// one: a sequence with no fixed position, a set, a frozenset.
///
/// A value of such a container is any number of values of that element, which
/// is what lets a length bound be met by building one.
fn repeated_element(base: &Schema) -> Option<&Schema> {
    match base {
        Schema::Seq { shape, .. } if shape.prefix.is_empty() => shape.tail.as_deref(),
        Schema::Coll { element, .. } => Some(element),
        _ => None,
    }
}

/// Whether the refinement constraints of the intersection's **directly refined
/// members** cannot hold together. A value in the intersection satisfies every
/// member, so the constraints of each top-level `Refine` member apply to it at
/// once. This gathers only those top-level constraints — a refinement nested
/// inside a member (say under a union arm) is not collected here; the decision
/// stays sound, since missing a contradiction only forgoes reporting emptiness,
/// never reports a non-empty intersection empty.
pub(super) fn intersection_bounds_unsatisfiable(
    members: &[Schema],
    oracle: &dyn LeafRelations,
) -> bool {
    #[cfg(test)]
    super::goal_tests::goals::asked_a_rule("bounds");
    // Gather the top-level refine members' constraints by reference — no clone, so
    // a `Regex` constraint's pattern string is not copied per intersection node.
    let merged: Vec<&Constraint> = members
        .iter()
        .filter_map(|m| match m {
            Schema::Refine { constraints, .. } => Some(&constraints[..]),
            _ => None,
        })
        .flatten()
        .collect();
    let density = density_of(members);
    !merged.is_empty() && bounds_unsatisfiable(merged.iter().copied(), oracle, density)
}
