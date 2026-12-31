//! Tables of constants, decided as the sets they denote.
//!
//! A union of literals is a *finite set*, and inclusion between two finite sets
//! is membership rather than a rule about shapes. Read as the lattice rules
//! would read it, the pair costs a decision step per pair of members -- the
//! product the work budget binds; read as two tables, it costs a walk of each,
//! which is a sum.
//!
//! What makes the reading sound is that a literal pins `type(x)` exactly, so
//! two constants are one value only where the oracle says so. The core cannot
//! compare two Python objects, which is why every question here ends at
//! [`LeafRelations`].

use std::borrow::Cow;
use std::slice;
use std::sync::Arc;

use crate::ir::{ConstIx, Constraint, Schema};
use crate::oracle::{asks_no_callback, every_node_within};
use crate::verdict::{Relation, Verdict};

use super::{Cx, LeafRelations};

/// The constants of a schema that is a literal, or a union of nothing but
/// literals; `None` for anything else.
///
/// What makes the set question askable: a union carrying one non-literal member
/// has no set of constants standing for it, and the member walk is then the
/// only reading.
///
/// Borrowed from the node where the schema is one literal: a list of one built
/// on the heap to be read once and dropped is an allocation for nothing, and
/// the reading that calls this runs on every declined pair. A union keeps its
/// constants inside its member nodes, so there is no slice of indices to borrow
/// and that one is collected.
pub(super) fn literal_constants(schema: &Schema) -> Option<Cow<'_, [ConstIx]>> {
    match schema {
        Schema::Literal(index) => Some(Cow::Borrowed(slice::from_ref(index))),
        Schema::Union(members) if !members.is_empty() => members
            .iter()
            .map(|member| match member {
                Schema::Literal(index) => Some(*index),
                _ => None,
            })
            .collect::<Option<Vec<ConstIx>>>()
            .map(Cow::Owned),
        _ => None,
    }
}

/// The members of a schema that denotes a **finite set of constants**: a
/// literal, or a union of nothing but literals in the canonical order its
/// constructor leaves them in.
///
/// `None` for everything else, and for a union whose literals are not strictly
/// increasing. The variant is public and a caller may build one by hand, and
/// the rule below reads the list as a *set* by searching it, which an unordered
/// list would answer wrongly; a union the constructors did not order keeps the
/// member walk it had. The order is the derived one, so it is the order of the
/// pool indices, and the constructors sort and deduplicate.
pub(super) fn finite_set(schema: &Schema) -> Option<&[Schema]> {
    match schema {
        Schema::Literal(_) => Some(std::slice::from_ref(schema)),
        Schema::Union(members) => {
            let mut previous: Option<ConstIx> = None;
            for member in members.iter() {
                let Schema::Literal(index) = member else {
                    return None;
                };
                if previous.is_some_and(|held| held >= *index) {
                    return None;
                }
                previous = Some(*index);
            }
            // An empty union is the bottom rather than a set of constants, and
            // the lattice bound below decides it.
            previous.is_some().then(|| members.as_ref())
        }
        _ => None,
    }
}

/// A meet of finite sets of constants and complements of finite sets, read as
/// the finite set it denotes: the constants every kept table holds and no
/// taken table does, each standing for its literal's class, the model's
/// singleton [FCB08, §4.2] where `==` joins nothing else to the constant.
///
/// It is the term a record's tag narrows to when a record is split across the
/// records that fix it, one complement per record, and the term a table minus
/// each of its members is.
pub(super) struct FiniteMeet<'s> {
    kept: Vec<&'s [Schema]>,
    taken: Vec<&'s [Schema]>,
}

impl<'s> FiniteMeet<'s> {
    /// The meet of `members`, where each is a finite set of constants or the
    /// complement of one and at least one is a set kept; `None` otherwise.
    pub(super) fn of(members: &'s [Schema]) -> Option<Self> {
        // Read once without collecting, so a meet that is no such thing -- the
        // common one -- allocates nothing to find that out.
        let table = |member: &'s Schema| match member {
            Schema::Complement(inner) => finite_set(inner),
            other => finite_set(other),
        };
        if !members.iter().all(|member| table(member).is_some()) {
            return None;
        }
        let mut kept = Vec::new();
        let mut taken = Vec::new();
        for member in members {
            match member {
                Schema::Complement(inner) => taken.push(finite_set(inner)?),
                other => kept.push(finite_set(other)?),
            }
        }
        (!kept.is_empty()).then_some(Self { kept, taken })
    }

    /// Whether the meet holds a value: empty where every constant of its first
    /// kept table is out, inhabited where one is in.
    pub(super) fn verdict(&self, oracle: &dyn LeafRelations) -> Verdict {
        let Some(first) = self.kept.first() else {
            return Verdict::Unknown;
        };
        let read = self.by_index(first);
        if read.in_every.iter().any(|index| self.is_in(*index, oracle)) {
            return Verdict::Inhabited;
        }
        if read.all_are_constants && read.in_every.is_empty() && self.are_out(read.missing, oracle)
        {
            Verdict::Empty
        } else {
            Verdict::Unknown
        }
    }

    /// `self ⊆ supertype` for a finite set `supertype`: every constant of the
    /// meet found in it, and refuted by one that is in the meet and apart from
    /// it.
    ///
    /// A constant found in the supertype by index is in it whether or not it is in the
    /// meet, so what it is there is not asked.
    pub(super) fn below(&self, supertype: &[Schema], oracle: &dyn LeafRelations) -> Relation {
        let Some(first) = self.kept.first() else {
            return Relation::Unknown;
        };
        let mut read = self.by_index(first);
        read.in_every
            .retain(|index| !holds_index(supertype, *index));
        read.missing.retain(|index| !holds_index(supertype, *index));
        let refutes =
            |index: &ConstIx| self.is_in(*index, oracle) && are_apart(&[*index], supertype, oracle);
        if read.in_every.iter().any(refutes) {
            return Relation::Fails;
        }
        let holds = read.all_are_constants
            && read.in_every.is_empty()
            && self.are_out(read.missing, oracle);
        Relation::proven(holds)
    }

    /// The constants of `table`, the first kept, by where each stands by index alone.
    ///
    /// One index is one constant, so a table holding the index holds the
    /// constant, and a constant whose index a taken table holds is out exactly and named
    /// nowhere here. The converse is the oracle's: two indices may name equal constants.
    fn by_index(&self, table: &[Schema]) -> ByIndex {
        let mut read = ByIndex {
            in_every: Vec::new(),
            missing: Vec::new(),
            all_are_constants: true,
        };
        for member in table {
            let Schema::Literal(index) = member else {
                read.all_are_constants = false;
                continue;
            };
            if self.taken.iter().any(|table| holds_index(table, *index)) {
                continue;
            }
            if self.kept.iter().all(|table| holds_index(table, *index)) {
                read.in_every.push(*index);
            } else {
                read.missing.push(*index);
            }
        }
        read
    }

    /// Whether the constant at `index`, which every kept table holds, is in the meet: a
    /// value the oracle says is apart from every taken table.
    fn is_in(&self, index: ConstIx, oracle: &dyn LeafRelations) -> bool {
        oracle.literals_disjoint(index, index) == Some(false)
            && self
                .taken
                .iter()
                .all(|table| are_apart(&[index], table, oracle))
    }

    /// Whether each of the constants `missing` from some kept table is out of the meet, as
    /// the oracle says it is apart from one that does not name it.
    ///
    /// A table is asked of every constant it does not name at once, which is one pass of
    /// the oracle over the two sets where a constant at a time is one a constant. A table
    /// sharing a value with some of them proves none, and those are asked of it alone.
    fn are_out(&self, mut missing: Vec<ConstIx>, oracle: &dyn LeafRelations) -> bool {
        for table in &self.kept {
            let (held, mut unnamed): (Vec<ConstIx>, Vec<ConstIx>) = missing
                .iter()
                .partition(|index| holds_index(table, **index));
            missing = held;
            if !unnamed.is_empty() && !are_apart(&unnamed, table, oracle) {
                unnamed.retain(|index| !are_apart(&[*index], table, oracle));
                missing.extend(unnamed);
            }
        }
        missing.is_empty()
    }
}

/// `meet ⊆ other` for a meet of `members` that is a [`FiniteMeet`] and a table
/// `other`, and `Unknown` for any other pair.
///
/// Out of line, since the meet arm it is asked from is inlined into the goal
/// recursion and nearly every pair passes it by.
#[inline(never)]
pub(super) fn finite_meet_below(
    members: &[Schema],
    other: &Schema,
    oracle: &dyn LeafRelations,
) -> Relation {
    let Some(supertype) = finite_set(other) else {
        return Relation::Unknown;
    };
    FiniteMeet::of(members).map_or(Relation::Unknown, |meet| meet.below(supertype, oracle))
}

/// The constants of a [`FiniteMeet`]'s first table no taken table names, by index.
struct ByIndex {
    /// The ones every kept table names.
    in_every: Vec<ConstIx>,
    /// The ones some kept table does not name, which may hold an equal constant.
    missing: Vec<ConstIx>,
    /// Whether the table holds constants alone.
    all_are_constants: bool,
}

/// Whether `schema` is a finite set of constants, of which a fresh `object()`
/// is no value, so that its complement holds one.
///
/// A literal is the model's singleton [FCB08, §4.2] widened to the values of
/// its constant's exact type that `==` joins to it ([`Schema::Literal`]). A
/// constant whose exact type is `object` equals nothing but itself, and one of
/// any other type holds no `object()`, so a fresh one is in no literal of the
/// set. Which constants the set holds is not asked, so no oracle is.
pub(super) fn misses_a_fresh_object(schema: &Schema) -> bool {
    finite_set(schema).is_some()
}

/// Whether `subject` holds every value of a kind no finite set of constants
/// holds whole, against `other`, which is one.
///
/// A literal holds values of its constant's exact type that equal the
/// constant, the model's singleton [FCB08, §4.2] widened by `==`
/// ([`Schema::Literal`]), so of the values whose type is a builtin, a finite set
/// holds those equal to one of its constants of that builtin and no others.
/// Every kind but `None` and `bool` has infinitely many such values no two of
/// which are equal -- `0`, `1`, `2`; `""`, `"a"`, `"aa"`; `()`, `((),)` -- and
/// a constant equals at most one of them, so the set misses one, and a subject
/// holding the kind whole holds that value outside it. A refinement of a word's
/// length holds a value outside the set where one of its lengths holds more
/// words than the set has constants ([`ByLength::holds_more_words_than`]): one
/// code point is 1,114,112 words. Which constants the set holds is not asked,
/// so no oracle is.
///
/// Out of line, asked by the arm a literal supertype reaches, by the union arm
/// once its branches have declined, and by the refinement arm, so a pair of any
/// other shape pays nothing for it.
///
/// [`ByLength::holds_more_words_than`]: super::lengths::ByLength::holds_more_words_than
#[inline(never)]
pub(super) fn spills_past_a_table(subject: &Schema, other: &Schema, cx: &Cx<'_>) -> bool {
    finite_set(other).is_some_and(|table| {
        subject.holds_a_boundless_kind_whole(cx)
            || (matches!(subject, Schema::Refine { .. })
                && subject
                    .read_as_lengths(|base| cx.denotes_a_set(base))
                    .is_some_and(|read| read.holds_more_words_than(table.len())))
    })
}

/// [`spills_past_a_table`] as the answer it gives: a refutation, or none.
pub(super) fn spilled_past_a_table(subject: &Schema, other: &Schema, cx: &Cx<'_>) -> Relation {
    if spills_past_a_table(subject, other, cx) {
        Relation::Fails
    } else {
        Relation::Unknown
    }
}

/// [`spills_past_a_table`] for a union supertype, as the answer it gives: a
/// refutation, or none. Its first member is read inline, so a union of any
/// other members pays one discriminant test and no call.
#[inline]
pub(super) fn a_union_spilled_past_as_a_table(
    subject: &Schema,
    members: &[Schema],
    other: &Schema,
    cx: &Cx<'_>,
) -> Relation {
    if matches!(members.first(), Some(Schema::Literal(_)))
        && spills_past_a_table(subject, other, cx)
    {
        Relation::Fails
    } else {
        Relation::Unknown
    }
}

/// Whether the canonical `table` holds the constant at `index`.
fn holds_index(table: &[Schema], index: ConstIx) -> bool {
    table
        .binary_search_by(|held| match held {
            Schema::Literal(at) => at.cmp(&index),
            _ => core::cmp::Ordering::Less,
        })
        .is_ok()
}

/// Whether the oracle says no constant at `indices` is one of `table`.
fn are_apart(indices: &[ConstIx], table: &[Schema], oracle: &dyn LeafRelations) -> bool {
    let held: Vec<ConstIx> = table
        .iter()
        .filter_map(|held| match held {
            Schema::Literal(at) => Some(*at),
            _ => None,
        })
        .collect();
    oracle.literal_sets_disjoint(indices, &held) == Some(true)
}

/// Whether the leaf oracle's proof that the literal of `constant` is below
/// `other` speaks for every value the literal denotes.
///
/// The oracle proves a literal below a schema by walking the constant through
/// it, a predicate included. The literal is the values of the constant's exact
/// type that `==` it: the model's singleton [FCB08, §4.2] where `==` joins no
/// other value to the constant, and a wider set where it does -- `-0.0` beside
/// `0.0`, `Decimal("1.0")` beside `Decimal("1.00")`. Two values equal under an
/// equality the atoms read through ([`LeafRelations::equal_values_read_alike`])
/// answer every atom alike but two: a callback, which may answer any function
/// of the value ([`asks_no_callback`]), and an attribute record, which reads
/// what two equal instances of a type with its own `__eq__` may hold apart.
/// Under an equality a builtin subclass defines for itself, a pattern, a
/// length, a bound and a step read the builtin's storage, which that equality
/// need not respect. Every value of the literal has the constant's exact type,
/// so a node reading the type alone ([`reads_the_type_alone`]) answers them as
/// it answers the constant, whatever their equality. A bound and a step ask
/// their operand too, whose own method may tell equal values apart
/// ([`LeafRelations::answers_equal_values_alike`]). So the constant speaks
/// for the literal where it is the only value, or where each node `other`
/// reaches reads the type alone or, under an equality read through, is neither
/// a callback nor an attribute record nor a bound or a step on such an operand.
///
/// Out of line, behind the discriminant test its caller makes, so the leaf
/// proofs of every other subject pay nothing for it.
#[inline(never)]
pub(super) fn the_constant_speaks_for_the_literal(
    constant: ConstIx,
    other: &Schema,
    oracle: &dyn LeafRelations,
    definitions: &[Schema],
) -> bool {
    if oracle.constant_is_alone(constant) {
        return true;
    }
    let mut alike = None;
    every_node_within(other, definitions, |node| {
        reads_the_type_alone(node, oracle)
            || (!matches!(node, Schema::AttrRecord { .. })
                && asks_no_callback(node, oracle)
                && operands_answer_alike(node, oracle)
                && *alike.get_or_insert_with(|| oracle.equal_values_read_alike(constant)))
    })
}

/// Whether each operand `node` compares a value with, or divides one by,
/// answers alike the values of a literal, which is its constant's type refined
/// by `==` [JV20, §3.2] ([`LeafRelations::answers_equal_values_alike`]).
fn operands_answer_alike(node: &Schema, oracle: &dyn LeafRelations) -> bool {
    let Schema::Refine { constraints, .. } = node else {
        return true;
    };
    constraints.iter().all(|constraint| match constraint {
        Constraint::Ge(operand)
        | Constraint::Gt(operand)
        | Constraint::Le(operand)
        | Constraint::Lt(operand)
        | Constraint::MultipleOf(operand) => oracle.answers_equal_values_alike(*operand),
        Constraint::MinLen(_)
        | Constraint::MaxLen(_)
        | Constraint::Predicate(_)
        | Constraint::Regex(_) => true,
    })
}

/// Whether `node` answers every value of one exact type alike: top, bottom, a
/// kind, a class whose `isinstance` runs no hook, or a connective, whose
/// members are asked in turn. Every other node reads the value: a constant, a
/// pattern, a length, a bound, a step, a callback, an attribute, an item.
fn reads_the_type_alone(node: &Schema, oracle: &dyn LeafRelations) -> bool {
    match node {
        Schema::Anything(_)
        | Schema::Nothing
        | Schema::NoneType
        | Schema::Bool
        | Schema::Int
        | Schema::Float
        | Schema::Str
        | Schema::Bytes
        | Schema::Union(_)
        | Schema::Intersection(_)
        | Schema::Complement(_) => true,
        Schema::Instance(_) => asks_no_callback(node, oracle),
        _ => false,
    }
}

/// A meet holding a table of constants, read one constant at a time.
///
/// `None`'s kind is such a table: its one value is `None`, alone in its
/// literal, which is how `Literal[None]` is built ([`values_listed`]).
///
/// The table is the union of its constants' literals, so the meet is the union
/// of each literal met with the other members [FCB08, Lem. 6.2], and a literal
/// meets a set in a value exactly where one of its values is a member
/// [FCB08, §4.2]. That is a question about one value, which the oracle's walk
/// of the constant answers. A constant every other member admits is a value of the
/// meet, where its literal holds the constant at all (`nan`'s holds nothing),
/// and the meet is inhabited. A constant some member refuses contributes
/// nothing, and the meet is empty where every constant is refused.
///
/// **A refusal is read through the member's complement.** The walk has a third
/// answer for a value it cannot read -- one at which a predicate raised -- and
/// reports such a value outside the set and outside its complement alike, so a
/// constant is out of a member only where the walk admits it to that member's
/// complement: through `Y` for a member `~Y`, through `~M` for any other `M`.
/// A bare non-member read as out would prove `Literal["a"] & P` empty for a `P`
/// raising on `"a"`, and with it `Literal["a"] <= ~P`, which the walk refutes.
///
/// **A refusal speaks for the constant, and for the literal only under
/// [`the_constant_speaks_for_the_literal`]**: `Literal[0.0]` holds `-0.0`, which
/// a sign test refusing the constant admits. An admission needs no guard, the
/// constant being a value of its literal. The guard sits on the opposite answer
/// from the one the subtyping rule for a literal puts it on, where a walk
/// admitting the constant is the proof of `Literal[c] <= T`.
///
/// A meet of tables and complements of tables is [`FiniteMeet`]'s, read by
/// index with no walk, and declines here. Asked where the rules have declined
/// and before a reference among the members is distributed: the walk reads a
/// reference as far as the constant needs, where the distribution spends a
/// branch per member of the definition to reach the same answer.
#[inline(never)]
pub(super) fn a_meet_read_by_its_constants(
    members: &[Schema],
    oracle: &dyn LeafRelations,
    definitions: &[Schema],
) -> Verdict {
    let Some((at, table)) = members
        .iter()
        .enumerate()
        .find_map(|(at, member)| values_listed(member).map(|table| (at, table)))
    else {
        return Verdict::Unknown;
    };
    if members.iter().all(|member| match member {
        Schema::Complement(inner) => finite_set(inner).is_some(),
        other => finite_set(other).is_some(),
    }) {
        return Verdict::Unknown;
    }
    let mut verdict = Verdict::Empty;
    for constant in table {
        let (holds_a_value, index) = match constant {
            Schema::Literal(index) => (oracle.literals_disjoint(*index, *index), Some(*index)),
            Schema::NoneType => (Some(false), None),
            _ => return Verdict::Unknown,
        };
        if holds_a_value == Some(true) {
            continue;
        }
        let mut admitted = true;
        let refused = members
            .iter()
            .enumerate()
            .filter(|(place, _)| *place != at)
            .any(|(_, member)| {
                // A complement the oracle does not walk is its inner set's
                // answer negated, where the oracle walks that.
                let admits = oracle
                    .leaf_subtype(constant, member)
                    .or_else(|| match member {
                        Schema::Complement(inner) => {
                            oracle.leaf_subtype(constant, inner).map(|held| !held)
                        }
                        _ => None,
                    });
                if admits == Some(true) {
                    return false;
                }
                admitted = false;
                // An oracle that cannot read the member reads no complement
                // built over it, and the build is spared.
                admits.is_some()
                    && index.is_none_or(|index| {
                        the_constant_speaks_for_the_literal(index, member, oracle, definitions)
                    })
                    && match member {
                        Schema::Complement(inner) => oracle.leaf_subtype(constant, inner),
                        member => oracle
                            .leaf_subtype(constant, &Schema::Complement(Arc::new(member.clone()))),
                    } == Some(true)
            });
        if refused {
            continue;
        }
        if admitted && holds_a_value == Some(false) {
            return Verdict::Inhabited;
        }
        verdict = Verdict::Unknown;
    }
    verdict
}

/// The values of a meet member, where they are finitely many and each read as
/// a constant's literal is, the model's singleton [FCB08, §4.2] widened by
/// `==`: a finite set of constants, or `None`'s kind, which is the literal of
/// `None` and holds `None` alone.
fn values_listed(member: &Schema) -> Option<&[Schema]> {
    match member {
        Schema::NoneType => Some(slice::from_ref(member)),
        other => finite_set(other),
    }
}

/// `A ⊆ B` between two finite sets of constants, decided by membership.
///
/// A literal denotes its constant's class under `==` within its type, which is
/// the model's singleton [FCB08, §4.2] where `==` joins nothing to the
/// constant and the empty set for a constant unequal to itself. So a union of
/// literals denotes the classes of its constants, and inclusion between two
/// such unions is membership of every constant of one in the other: a class
/// lies inside another exactly where the constants are equal, `==` being
/// transitive under the trust base. That is **exact in both directions**,
/// which is what a set gives that a shape does not: every member found is a
/// proof, and one member found nowhere is a refutation naming the value that
/// stands against the inclusion.
///
/// Both readings are one walk. The lists are canonical, so a member is found by
/// binary search rather than by a scan, and the pair costs `n log m` where the
/// distribution it stands in front of costs a decision step per pair of
/// members. A table of a thousand codes against another is a million steps
/// there and ten thousand comparisons here, which is the difference between the
/// product the budget binds and a sum it does not
/// (`docs/explanation/decidability.md`).
///
/// The refutation is the oracle's to give. Two constants at two indices are two
/// *values* only where the bindings can compare them, and a constant that does
/// not equal itself denotes no value at all -- so a member found nowhere asks
/// whether it is disjoint from the whole supertype set, in the one call that
/// question has, and declines to the rules below where the oracle does. A
/// refutation from here is a mismatch like any other: the subject's own
/// emptiness is read against it by `witnessed`, at the level this pair is
/// decided.
pub(super) fn finite_set_below(
    subject: &[Schema],
    supertype: &[Schema],
    other: &Schema,
    oracle: &dyn LeafRelations,
) -> Relation {
    // Searched by the constant's index rather than by the node. Both slices
    // come from `finite_set`, which admits nothing but literals in strictly
    // increasing index order -- so the two orderings agree, and the derived one
    // runs a comparison over the whole variant table where an index is a single
    // integer compare. Searched by the node, it would be thirty-eight percent
    // of the proving workload.
    //
    // A member that is not a literal cannot occur and is read as missing, which
    // is the conservative direction: the pair loses a proof rather than gaining
    // one.
    let index_of = |schema: &Schema| match schema {
        Schema::Literal(index) => Some(*index),
        _ => None,
    };
    let absent = |member: &Schema| {
        index_of(member).is_none_or(|wanted| {
            supertype
                .binary_search_by(|held| match index_of(held) {
                    Some(index) => index.cmp(&wanted),
                    None => core::cmp::Ordering::Less,
                })
                .is_err()
        })
    };
    // A member the supertype does not hold refutes only where it **is a value**.
    // A constant that does not equal itself -- `float("nan")` -- denotes the
    // empty set, which is a subset of every set, so a union carrying one beside
    // members the supertype does hold is still below it. Asking the oracle
    // whether a constant is disjoint from itself is asking whether it denotes
    // anything at all.
    let mut missing = None;
    let mut every_absent_member_settled = true;
    for member in subject {
        if !absent(member) {
            continue;
        }
        match index_of(member).and_then(|index| oracle.literals_disjoint(index, index)) {
            Some(true) => {}
            Some(false) => {
                missing = Some(member);
                break;
            }
            None => every_absent_member_settled = false,
        }
    }
    let Some(missing) = missing else {
        return if every_absent_member_settled {
            Relation::Holds
        } else {
            Relation::Unknown
        };
    };
    // Both sides are literals by construction, so both readings are `Some`; a
    // `None` here would be this rule and `literal_constants` disagreeing about
    // what a set of constants is, and the pair keeps the rules it had.
    let (Some(alone), Some(whole)) = (literal_constants(missing), literal_constants(other)) else {
        return Relation::Unknown;
    };
    match oracle.literal_sets_disjoint(&alone, &whole) {
        Some(true) => Relation::Fails,
        _ => Relation::Unknown,
    }
}
