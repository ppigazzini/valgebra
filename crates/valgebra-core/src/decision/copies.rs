//! The values a set keeps apart, read off one value of a kind a class derives from.
//!
//! `class L(list)` with `object`'s own `==` and hash holds what a list holds and equals
//! itself alone, so two of them over one storage are two members of a set. A schema that
//! reads a value by its storage takes both where it takes the list: a container, a number
//! under bounds, a text under a pattern, and any union, meet or complement of them. So one
//! that holds a value of such a kind holds as many apart as a length asks for, and
//! `set[tuple[int, int]]` holds a set of any length.
//!
//! `None` and a `bool` have no subclass, and a `Literal` holds the values of its constant's
//! exact type, so a copy is in none of them: those are counted
//! ([`counted_apart`](super::emptiness::counted_apart)).

use crate::ir::{Constraint, MapClause, Schema, SeqShape};
use crate::kind::Kind;
use crate::verdict::Verdict;

use super::Cx;
use super::emptiness::{OpenMeet, inside_the_reference};
use super::readings::a_meet_as_one_container;

/// Which copies a container's members are taken from.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Of {
    /// Every kind a class derives from.
    AnyKind,
    /// Every one but `str`: the relations read a mapping's name by its text, and two copies
    /// of a text are one name to them.
    AnyButText,
}

/// Whether `schema` is proved to hold a value of a kind in `of`, and reads it by its storage,
/// so that it holds copies of it apart without end.
///
/// A union holds what a branch does, and a reference what its body does, its own cycle
/// holding none [LN26, §5.1]. A sequence or a record of the body holds a value where each of
/// its parts does, the reference among them, and is asked with the reference closed: `(t,)`
/// of `t = None | (t,)` holds `(None,)`. A set's length counts its members, by this reading
/// again, so a set is asked with it open.
pub(super) fn holds_copies(schema: &Schema, of: Of, cx: &mut Cx<'_>) -> bool {
    match schema {
        Schema::Union(members) => members.iter().any(|member| holds_copies(member, of, cx)),
        Schema::Ref(id) => {
            let read = |body: &Schema, cx: &mut Cx<'_>| holds_copies(body, of, cx);
            inside_the_reference(*id, cx, read).is_some_and(|held| {
                held || cx.defs.get(id.get()).is_some_and(|body| {
                    let alone = branches(body)
                        .iter()
                        .filter(|part| asks_each_part_alone(part));
                    alone.into_iter().any(|part| holds_a_value(part, cx))
                })
            })
        }
        _ => {
            let held = if reads_storage(schema, true, cx.defs) {
                holds_a_value_of_a_kind(schema, of, cx)
            } else {
                holds_a_whole_kind(schema, of, cx)
            };
            held || matches!(schema, Schema::Intersection(members) if a_branch_holds_copies(members, of, cx))
        }
    }
}

/// Whether a branch of a member's union, or of a reference's body, holds copies met with the
/// members beside it, a meet distributing over a union [FCB08, Def. 4.1]. The meet is held
/// open below, a cycle back to it holding no finite value [LN26, §5.1].
///
/// A constant takes no copy, and a meet holding one is below it, so a list's constants are
/// not read: two lists of `n` beside other branches met each with each, `n²` meets for no
/// copy.
fn a_branch_holds_copies(members: &[Schema], of: Of, cx: &mut Cx<'_>) -> bool {
    let defs = cx.defs;
    let parts = members.iter().enumerate().find_map(|(at, member)| {
        let body = match member {
            Schema::Ref(id) => defs.get(id.get())?,
            Schema::Union(_) => member,
            _ => return None,
        };
        Some((at, branches(body)))
    });
    let Some((at, parts)) = parts else {
        return false;
    };
    let Some(_open) = OpenMeet::open(cx.budget, members.to_vec()) else {
        return false;
    };
    let others = members.iter().enumerate().filter(|(other, _)| *other != at);
    let beside: Vec<Schema> = others.map(|(_, member)| member.clone()).collect();
    let takes_copies = |branch: &&Schema| !matches!(branch, Schema::Literal(_));
    parts.iter().filter(takes_copies).any(|branch| {
        // A complement of what the branch shares nothing with holds the whole branch.
        let narrows = |member: &&Schema| {
            !matches!(member, Schema::Complement(left_out) if branch.disjoint_with(left_out, cx.oracle))
        };
        let narrowing = beside.iter().filter(narrows).cloned();
        let met = Schema::meet(narrowing.chain([branch.clone()]));
        holds_copies(&met, of, cx)
    })
}

/// The kinds a class derives from, each whole: the integers less `True` and `False`, which
/// are among them and have no copy.
pub(super) fn kinds_of_copies(of: Of) -> impl Iterator<Item = (Kind, Schema)> {
    let any = || SeqShape::homogeneous(Schema::ANYTHING);
    let integers = Schema::meet([Schema::Int, Schema::Bool.complement()]);
    let mapping = Schema::mapping(MapClause {
        key: Schema::ANYTHING,
        value: Schema::ANYTHING,
    });
    [
        (Kind::Int, integers),
        (Kind::Str, Schema::Str),
        (Kind::Float, Schema::Float),
        (Kind::Bytes, Schema::Bytes),
        (Kind::List, Schema::list(any())),
        (Kind::Tuple, Schema::tuple(any())),
        (Kind::Set, Schema::set(Schema::ANYTHING)),
        (Kind::FrozenSet, Schema::frozen_set(Schema::ANYTHING)),
        (Kind::Dict, mapping),
    ]
    .into_iter()
    .filter(move |(kind, _)| of == Of::AnyKind || *kind != Kind::Str)
}

/// Whether `schema` holds a value of a kind a class derives from: of its own, where its
/// values are of one, and asked a kind at a time elsewhere.
fn holds_a_value_of_a_kind(schema: &Schema, of: Of, cx: &mut Cx<'_>) -> bool {
    let own = schema.type_tag();
    kinds_of_copies(of)
        .filter(|(kind, _)| own.is_none_or(|own| own == *kind))
        .any(|(_, whole)| holds_a_value(&Schema::meet([whole, schema.clone()]), cx))
}

/// Whether a meet or a complement holds a kind whole, and so its copies, whatever else it
/// reads. That it does is a proof, and a proof under a hypothesis is no fact to find a value
/// by.
fn holds_a_whole_kind(schema: &Schema, of: Of, cx: &mut Cx<'_>) -> bool {
    matches!(schema, Schema::Intersection(_) | Schema::Complement(_))
        && cx.rests_on_no_hypothesis()
        && kinds_of_copies(of).any(|(_, whole)| whole.is_subtype_rec(schema, cx).holds())
}

fn holds_a_value(schema: &Schema, cx: &mut Cx<'_>) -> bool {
    let one = match schema {
        Schema::Intersection(members) => a_meet_as_one_container(members, cx),
        _ => None,
    };
    let schema = one.as_ref().unwrap_or(schema);
    schema
        .verdict_rec(cx)
        .or_else(|| schema.a_value_the_sets_read(cx))
        == Verdict::Inhabited
}

/// A union's branches, and any other schema as the one it is.
fn branches(schema: &Schema) -> &[Schema] {
    match schema {
        Schema::Union(members) => members,
        schema => core::slice::from_ref(schema),
    }
}

/// Whether a value of `schema` is a value of each of its parts, none of them counted: a
/// sequence, under lengths or bare, and a mapping under none.
fn asks_each_part_alone(schema: &Schema) -> bool {
    match schema {
        Schema::Seq { .. } | Schema::KeyedMap { .. } => true,
        Schema::Refine { base, .. } => {
            matches!(**base, Schema::Seq { .. }) && reads_storage(schema, true, &[])
        }
        _ => false,
    }
}

/// Whether `schema` takes the copy of a value it takes, for a value of a kind a class derives
/// from; under a complement, whether it takes the value whose copy it takes.
///
/// Read by polarity: a literal takes no copy, being its constant's exact type, so it stands
/// under a complement alone, as `int & ~Literal[1]` does and `~(None | ~Literal[1])` does not.
pub(super) fn reads_storage(schema: &Schema, positive: bool, defs: &[Schema]) -> bool {
    match schema {
        Schema::Anything(_)
        | Schema::Nothing
        | Schema::NoneType
        | Schema::Bool
        | Schema::Int
        | Schema::Float
        | Schema::Str
        | Schema::Bytes
        | Schema::Seq { .. }
        | Schema::Coll { .. }
        | Schema::KeyedMap { .. } => true,
        Schema::Literal(_) => !positive,
        Schema::Refine { base, constraints } => {
            let numbers = matches!(**base, Schema::Int | Schema::Float);
            reads_storage(base, positive, defs)
                && constraints.iter().all(|constraint| match constraint {
                    Constraint::MinLen(_) | Constraint::MaxLen(_) | Constraint::Regex(_) => true,
                    Constraint::Predicate(_) => false,
                    // An operand that is no number compares by code of its own.
                    _ => numbers,
                })
        }
        Schema::Complement(inner) => reads_storage(inner, !positive, defs),
        Schema::Union(members) | Schema::Intersection(members) => members
            .iter()
            .all(|member| reads_storage(member, positive, defs)),
        Schema::Ref(id) => defs
            .get(id.get())
            .is_some_and(|body| reads_storage(body, positive, &[])),
        _ => false,
    }
}
