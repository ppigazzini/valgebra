//! Records and mappings: what a keyed map admits, and when two of them relate.
//!
//! A dict is a function from keys to values that is constant, within each part
//! of a partition of the keys, on all but finitely many of them -- the quasi
//! K-step function of [Cas23, Def. 4.6] -- so a *set* of dicts is written by
//! naming the keys it constrains and saying what every other key of each part
//! maps to. That is the node these rules read, and they read it in the shape
//! the frontend writes rather than in a canonical form: the fields as spelled,
//! and the clauses unordered, so a key belongs when *some* clause admits it.
//!
//! The cursor is what keeps a field lookup from being a scan. Both field lists
//! are sorted by name where the constructors built them, so two sorted lists
//! are walked together and the cursor falls back to a scan only where one is
//! not -- which it asks once, on a miss, rather than per lookup.

use std::borrow::Cow;
use std::cell::Cell;
use std::collections::BTreeSet;

use crate::descr::lower::key_cover;
use crate::descr::maps::{KEY_KINDS, Label, PARTS, key_slot};
use crate::ir::{Attribute, Constraint, Field, MapClause, Schema, name_order};
use crate::kind::Kind;
use crate::verdict::{Relation, Verdict};

use super::constraints::{holds_a_word, longest, shortest};
use super::literals::finite_set;
use super::{Cx, NODES_A_STEP, a_bound_is_met, descending, spend, spend_at_once};

/// What the keyed maps meeting in an intersection admit between them: `Empty`
/// where no dict is in every map, `Inhabited` where every member is a map and
/// the dict the rules below name is in all of them, and `Unknown` otherwise --
/// every member a map or not.
///
/// Two record atoms meet pointwise [Cas23, (12)] -- field by field, clause by
/// clause -- and the meet is empty when a field's type is [Cas23, (11)]. A dict
/// in the meet carries every key some side requires, with a value in every type
/// its sides give that key, so two rules follow:
///
/// - a key required somewhere whose types meet to nothing admits no dict;
/// - a key required somewhere and absent from a *closed* map admits none either,
///   since a closed map is exactly its declared keys.
///
/// Only a **required** key can empty a meet. The guard is [Cas23, fn. 11], the
/// meet of two mappings "is never empty since it always contains at
/// least the empty record expression", and two optional fields are the same case
/// -- the empty dict satisfies both. So where no map requires a key and none is refined
/// the meet holds that dict, and no record is built for it.
///
/// **The converse is read off the same keys, where every member is a closed
/// map.** The dict holding exactly the required keys, each with a value in the
/// meet of the types its maps give it, is in every map: each map declares each
/// of those keys (a closed map lacking one empties the meet above), requires
/// none besides, and admits the value it is given. So the meet is inhabited
/// where every required key's types meet in a value, and nothing else of a
/// member needs reading: every closed map declares every required key, or the
/// meet is empty above, so no key is one map's alone.
///
/// **Where a map has clauses, the meet is read as one record.** A map with
/// clauses gives a key it does not declare the value its clause gives the key's
/// kind, so the meet is R◦, the pointwise meet [Cas23, (12)] that
/// [`record_of_maps`] builds -- each name the meet of what every map gives it,
/// a field's type, its kind's clause value, or nothing where a map admits no
/// such key -- and a record atom built from schemas wants no value, so it is
/// empty exactly where a label it requires is [Cas23, (11)]. The dict holding
/// exactly the required labels, each at a value of its type, is then in every
/// map. A clause keyed by constants is a name the partition does not read, and
/// declines as before. Beside a member of another shape the two rules above stand,
/// and the one record is read where every reading declined
/// ([`maps_meeting_in_nothing_beside_a_member`]).
///
/// **A meet holding a refinement of a map is read as R◦ under the constraints**
/// ([`refined_maps_verdict`]). It is a subset of its base, so a meet empty at the bases is
/// empty, and a value of the bases may be one the constraints refuse, which lengths do by
/// the number of its keys.
///
/// **The meet of a key's types is read under the caller's `visiting`.** It is a
/// required position of the node being decided, so a reference already being
/// resolved is read as the cycle it is, as the field of a single map reads it.
/// A fresh list there unfolds the reference again: a recursive meet of two maps
/// reaches this rule once per unfolding, with nothing to stop it but the stack.
///
/// **A name is read once, off the lists its maps keep in name order**, at the first map that
/// requires it: a cursor over each of the others finds its field there ([`FieldCursor`]), so
/// no table of the names is built. A map that gives the name no value settles the meet by
/// what it spells, so it is asked before any type is decided.
///
/// Asked of a meet that holds two maps or more, which [`holds_a_map`] tells of a member and
/// few meets do, so the reading is out of line.
#[inline(never)]
pub(super) fn keyed_map_meet_verdict(members: &[Schema], cx: &mut Cx<'_>) -> Verdict {
    #[cfg(test)]
    let _crossing = super::goal_tests::goals::crossing();
    #[cfg(test)]
    super::goal_tests::goals::asked_a_rule("maps");
    let maps: Vec<Entries<'_>> = maps_of(members).collect();
    let ordered = Cell::new(Some(maps.iter().all(|(fields, _)| sorted_by_name(fields))));
    let mut cursors = Vec::with_capacity(maps.len());
    let mut types: Vec<&Schema> = Vec::with_capacity(maps.len());
    let (mut required_hold, mut requires) = (Verdict::Inhabited, false);
    for (at, (own, _)) in maps.iter().enumerate() {
        cursors.clear();
        for &(fields, _) in &maps {
            cursors.push(FieldCursor::over(fields, own, &ordered));
        }
        'names: for field in own.iter().filter(|field| field.required) {
            requires = true;
            types.clear();
            for (map, (cursor, (_, clauses))) in cursors.iter_mut().zip(&maps).enumerate() {
                let given = if map == at {
                    Some(field)
                } else {
                    cursor.named(&field.name)
                };
                match given {
                    // Read with the map before this one that requires it.
                    Some(given) if map < at && given.required => continue 'names,
                    Some(given) => types.push(&given.schema),
                    None => {
                        let mut clauses = clauses.iter();
                        if clauses.all(|one| leaves_the_name_out(&one.key, &field.name, cx)) {
                            return Verdict::Empty;
                        }
                    }
                }
            }
            if types.len() < 2 {
                continue;
            }
            // A type that is itself a meet is spliced into the key's, so its
            // unions are members the readings of a meet narrow: a field guarded
            // to its kind beside a field of that kind is read as the one meet it
            // is. Nothing else is folded: a meet with `anything` among its types
            // distributes over a union the union's own reading stops in.
            let spliced = types.iter().flat_map(|ty| match ty {
                Schema::Intersection(parts) => &**parts,
                other => std::slice::from_ref(*other),
            });
            let held = Schema::Intersection(spliced.cloned().collect()).verdict_rec(cx);
            if held.is_empty() {
                return Verdict::Empty;
            }
            required_hold = Verdict::every([required_hold, held].into_iter());
        }
    }
    if maps.len() < members.len() {
        Verdict::Unknown
    } else if members
        .iter()
        .any(|member| matches!(member, Schema::Refine { .. }))
    {
        refined_maps_verdict(members, cx)
    } else if !requires || maps.iter().all(|(_, clauses)| clauses.is_empty()) {
        required_hold
    } else {
        record_of_maps_verdict(members, cx)
    }
}

/// A meet of keyed maps, some of them refined, read as R◦, the record their bases meet in
/// [Cas23, (12)], under every constraint.
///
/// A refinement is below its base [JV20, §3.2], so R◦ empty leaves the meet none. Past that
/// the lengths read how many keys a dict of R◦ holds: at the least the labels it requires,
/// with any optional one and any key of a part whose type holds a value beside them, each
/// entry of a dict being read alone [Cas23, (21)], and at the most every label and every key
/// of every part whose type may hold one. So the meet holds a value where a count between
/// the two is within the lengths, and none where no count is. A constraint past the lengths
/// may refuse the dict, which leaves the proof of an empty meet alone.
#[inline(never)]
fn refined_maps_verdict(members: &[Schema], cx: &mut Cx<'_>) -> Verdict {
    #[cfg(test)]
    let _crossing = super::goal_tests::goals::crossing();
    let (mut bases, mut constraints) = (Vec::with_capacity(members.len()), Vec::new());
    for member in members {
        bases.push(match member {
            Schema::Refine {
                base,
                constraints: held,
            } => {
                constraints.extend(held.iter());
                Schema::clone(base)
            }
            member => member.clone(),
        });
    }
    let Some(met) = record_of_maps(&bases, cx) else {
        return Verdict::Unknown;
    };
    let (mut required, mut hold) = (0, Verdict::Inhabited);
    for (_, slot) in met.named.iter().filter(|(_, slot)| !slot.absent) {
        required += 1;
        hold = Verdict::every([hold, slot.ty.verdict_rec(cx)].into_iter());
    }
    if hold.is_empty() {
        return Verdict::Empty;
    }
    let least = shortest(constraints.iter().copied());
    let most = longest(constraints.iter().copied()).unwrap_or(usize::MAX);
    if required > most {
        return Verdict::Empty;
    }
    let lengths_only = constraints
        .iter()
        .all(|one| matches!(one, Constraint::MinLen(_) | Constraint::MaxLen(_)));
    let hold = if lengths_only && least <= most {
        hold
    } else {
        Verdict::Unknown
    };
    // How many keys a dict surely may hold, and the most one may.
    let (mut surely, mut may) = (required, required);
    let optional = met.named.iter().filter(|(_, slot)| slot.absent);
    let parts = met.parts.iter().enumerate();
    let more = optional
        .map(|(_, slot)| (Some(1), &slot.ty))
        .chain(parts.filter_map(|(part, default)| Some((keys_of(part), default.as_ref()?))));
    for (keys, ty) in more {
        if surely >= least {
            return hold;
        }
        let verdict = ty.verdict_rec(cx);
        if verdict != Verdict::Empty {
            may = keys.map_or(usize::MAX, |keys| may.saturating_add(keys));
        }
        if verdict == Verdict::Inhabited {
            surely = keys.map_or(usize::MAX, |keys| surely.saturating_add(keys));
        }
    }
    if may < least {
        Verdict::Empty
    } else if surely >= least {
        hold
    } else {
        Verdict::Unknown
    }
}

/// Whether the keyed maps of a meet holding another member meet in nothing as one
/// record R◦: the meet is below its maps [FCB08, Def. 4.1]. A value they share may be
/// one the member beside them leaves out, so nothing else is read of them.
///
/// Closed maps are read for their labels by [`keyed_map_meet_verdict`], so R◦ is built
/// where a map has a clause. Asked of a question every other reading declined
/// ([`Schema::a_part_read_empty`]): asked of each meet a query reads, it spent the
/// steps two proofs that `(a ⊕ b) ⊕ c` is below `a ⊕ (b ⊕ c)` stand on.
#[inline(never)]
pub(super) fn maps_meeting_in_nothing_beside_a_member(members: &[Schema], cx: &mut Cx<'_>) -> bool {
    let (mut maps, mut clauses) = (0, false);
    for member in members {
        if let Schema::KeyedMap { defaults, .. } = member {
            maps += 1;
            clauses |= !defaults.is_empty();
        }
    }
    maps > 1 && maps < members.len() && clauses && record_of_maps_verdict(members, cx).is_empty()
}

/// Whether no key a clause of `key` reads is the name: a table that does not list it, a
/// language that does not hold it ([`holds_a_word`]), and a set of no string. A union leaves
/// it out where each member does, and any other key, a predicate's say, may hold it.
fn leaves_the_name_out(key: &Schema, name: &str, cx: &Cx<'_>) -> bool {
    if let Schema::Union(members) = key {
        let mut members = members.iter();
        return members.all(|member| leaves_the_name_out(member, name, cx));
    }
    if key.holds_no_value_of(Kind::Str, cx.oracle) {
        return true;
    }
    if reads_a_word_by_its_text(key) {
        return holds_a_word(key, name) == Some(false);
    }
    is_a_table_without(key, name, cx.oracle)
}

/// Whether `key` is a table of constants not naming `name`. A literal pins its constant's
/// type and its text, so no key equal to the name is in the table, a `str` subclass's
/// instance included.
fn is_a_table_without(key: &Schema, name: &str, oracle: &dyn super::LeafRelations) -> bool {
    key_cover(key, oracle)
        .is_some_and(|(labels, parts)| parts.is_empty() && !labels.contains(&Label::str(name)))
}

/// Whether the keyed maps of a meet give a name one of them requires types no value is in
/// all of: the label's type in their meet is the meet of what each map gives it, and a record
/// is empty where a label it requires is [Cas23, (11), (12)].
///
/// What a map gives a name it does not declare is at most the values of its clauses together,
/// whichever of their keys hold the name. So no key is read, a pattern's or a constant's among
/// them, where [`record_of_maps`] reads clauses over whole kinds alone and the sets of the maps
/// are refused past the bound one pattern in them meets: `Annotated[dict[P, dict], MinLen(1)]`
/// for a pattern `P` shares no dict with `{"b": list, str: object}`.
///
/// Asked with [`maps_meeting_in_nothing_beside_a_member`], where every other reading declined:
/// a name's types are read, and no set of a map is built.
#[inline(never)]
pub(super) fn maps_apart_at_a_type(members: &[Schema], cx: &mut Cx<'_>) -> bool {
    let maps: Vec<Entries<'_>> = maps_of(members).collect();
    if maps.len() < 2 || maps.iter().all(|(_, clauses)| clauses.is_empty()) {
        return false;
    }
    let required: BTreeSet<&str> = maps
        .iter()
        .flat_map(|(fields, _)| *fields)
        .filter(|field| field.required)
        .map(|field| &*field.name)
        .collect();
    required.into_iter().any(|name| {
        let given = maps.iter().map(|(fields, clauses)| {
            match fields.iter().find(|field| *field.name == *name) {
                Some(field) => field.schema.clone(),
                None => Schema::union(clauses.iter().map(|clause| clause.value.clone())),
            }
        });
        Schema::meet_within(given, cx.defs).empty_under(cx)
    })
}

/// A keyed map by its fields and its clauses.
type Entries<'m> = (&'m [Field], &'m [MapClause]);

/// The keyed maps among `members`, a refined one by its base, which holds it.
fn maps_of(members: &[Schema]) -> impl Iterator<Item = Entries<'_>> {
    members
        .iter()
        .filter_map(|member| match under_its_refinement(member) {
            Schema::KeyedMap { fields, defaults } => Some((&fields[..], &defaults[..])),
            _ => None,
        })
}

/// A refined member's base, which holds it, and any other member as it is.
fn under_its_refinement(member: &Schema) -> &Schema {
    match member {
        Schema::Refine { base, .. } => base,
        member => member,
    }
}

/// Whether a member of a meet is a keyed map, a refined one among them, for
/// [`keyed_map_meet_verdict`] to read.
#[inline]
pub(super) fn holds_a_map(member: &Schema) -> bool {
    matches!(under_its_refinement(member), Schema::KeyedMap { .. })
}

/// A meet of keyed maps, one of them with clauses, read as R◦, their pointwise
/// meet [Cas23, (12)], which is empty where a label it requires has no value
/// and inhabited where each has one [Cas23, (11)]. Out of line, since the
/// closed maps above never reach it, and read under the caller's `visiting`,
/// as the key meets above are.
#[inline(never)]
fn record_of_maps_verdict(members: &[Schema], cx: &mut Cx<'_>) -> Verdict {
    #[cfg(test)]
    let _crossing = super::goal_tests::goals::crossing();
    let Some(met) = record_of_maps(members, cx) else {
        return Verdict::Unknown;
    };
    Verdict::every(
        met.named
            .iter()
            .filter(|(_, slot)| !slot.absent)
            .map(|(_, slot)| slot.ty.verdict_rec(cx)),
    )
}

/// A meet of keyed maps read at the names it requires and at no other key, in the asking by
/// leaves; `Unknown` in every other, and where a member is no map.
///
/// The maps meet pointwise [Cas23, (12)], and an atom built from schemas wants no value, so
/// their meet is empty exactly where a label's type is [Cas23, (11)]. An optional label holds
/// `⊥` and a key no map names may be absent, so only a required name can empty the meet, and
/// the clauses are read for those names alone. Each takes the meet of what the maps give it,
/// a field's type or the clauses' value ([`what_the_clauses_give`]), and a map that gives it
/// none empties the meet.
///
/// Asked after [`record_of_maps_verdict`], which reads no clause holding part of a kind, and
/// after the set representation, which reads no recursion here: `{"r": J, str: J}` met with
/// `{P: int, ~P: J}`, for a pattern `P` that does not match "r" and the JSON values `J`,
/// holds a dict where `J` holds a value. A refutation beneath a field stands
/// on that value.
#[inline(never)]
pub(super) fn the_required_names_verdict(members: &[Schema], cx: &mut Cx<'_>) -> Verdict {
    if !cx.reads_leaves() {
        return Verdict::Unknown;
    }
    #[cfg(test)]
    let _crossing = super::goal_tests::goals::crossing();
    let maps: Option<Vec<Entries<'_>>> = members
        .iter()
        .map(|member| match member {
            Schema::KeyedMap { fields, defaults } => Some((&fields[..], &defaults[..])),
            _ => None,
        })
        .collect();
    let Some(maps) = maps else {
        return Verdict::Unknown;
    };
    let mut declared: Vec<(&Field, usize)> = maps
        .iter()
        .enumerate()
        .flat_map(|(at, (fields, _))| fields.iter().map(move |field| (field, at)))
        .collect();
    declared.sort_by(|(a, _), (b, _)| name_order(&a.name, &b.name));
    Verdict::every(
        declared
            .chunk_by(|(a, _), (b, _)| a.name == b.name)
            .filter(|of_a_name| of_a_name.iter().any(|(field, _)| field.required))
            .map(|of_a_name| {
                // The maps declaring the name, in the order the maps come.
                let mut declaring = of_a_name.iter().peekable();
                let types: Option<Vec<Schema>> = maps
                    .iter()
                    .enumerate()
                    .map(
                        |(at, (_, clauses))| match declaring.next_if(|(_, of)| *of == at) {
                            Some((field, _)) => Some(field.schema.clone()),
                            None => what_the_clauses_give(clauses, &of_a_name.first()?.0.name, cx),
                        },
                    )
                    .collect();
                types.map_or(Verdict::Unknown, |types| {
                    Schema::meet_within(types, cx.defs).verdict_rec(cx)
                })
            }),
    )
}

/// The type a map's clauses give a name it declares no field of: the value of the one clause
/// whose key holds the name, and `nothing` where none does. `None` where two hold it, or
/// where a key is one no name is read through ([`reads_a_word_by_its_text`]). A step the map
/// and one a clause, beside what a pattern costs to read ([`holds_the_name_as_a_word`]).
fn what_the_clauses_give(clauses: &[MapClause], name: &str, cx: &Cx<'_>) -> Option<Schema> {
    if !spend(cx.budget) {
        return None;
    }
    let mut given = None;
    for clause in clauses {
        if !spend(cx.budget) {
            return None;
        }
        let holds = if clause.key.holds_every_value_of(Kind::Str, cx.oracle)
            || leaves_the_name_out_of_a_table(&clause.key, name, cx.oracle)
        {
            Relation::Holds
        } else if reads_a_word_by_its_text(&clause.key)
            && clause.key.holds_no_value_of(Kind::Str, cx.oracle)
        {
            Relation::Fails
        } else {
            holds_the_name_as_a_word(&clause.key, name, cx)
        };
        match holds {
            Relation::Fails => {}
            Relation::Holds if given.is_none() => given = Some(clause.value.clone()),
            Relation::Holds | Relation::Unknown => return None,
        }
    }
    Some(given.unwrap_or(Schema::Nothing))
}

/// Each field of `fa` that `fb` does not name, read through `db`'s clauses. A part of
/// [`keyed_map_subtype`], whose one call inlines it.
#[inline]
fn fields_read_by_clauses(
    fa: &[Field],
    b_by_name: &mut FieldCursor<'_, '_, Field>,
    db: &[MapClause],
    cx: &mut Cx<'_>,
) -> Relation {
    // Each field `a` declares that `b` does not is read by `b` through its
    // catch-all, so a clause of `b` whose key holds every string must cover
    // it.
    //
    // A clause whose key the rules cannot read might admit the name, so
    // where `b` carries one the reading is a proof or nothing. Where every
    // clause's key is known to read the name or not to, the covering
    // clauses are the first kind, and a refutation needs a value of the
    // field that every one of them rejects: fields are independent, so a
    // value of `a` carrying that key with that value is a value `b`
    // rejects, and a clause that does not hold the name never reads it. Each
    // covering clause's own refutation stands on a value of its own, so
    // they make one only where there is at most one of them -- the closed
    // record has none. Two may cover the field together, `int | str` under
    // `str: int` and `str: str`, and refuting each in turn proves nothing
    // about the pair. Asking the field against the union of their values
    // would, and is not done: that union is a term no side spelled, so the
    // goal would fall outside the closure of the query's subterms that
    // `DECISION_BUDGET` stands on. A refutation also stands on the field
    // having a value, read the way the query reads the subject's, so a
    // field the rules cannot tell either way declines and an empty
    // *optional* field proves nothing against.
    //
    // A clause keyed by constants reads no key but those exact constants,
    // so the witness takes a `str` subclass's instance equal to the name
    // as its key: the field reads it, since the walk looks the name up,
    // and a literal, which pins the type, does not. A clause holding every
    // string reads it as it reads the name, so the count above stands, and a
    // clause of words reads it by its text
    // ([`holds_the_name_as_a_word`]).
    let reads = |clause: &MapClause, name: &str, cx: &Cx<'_>| {
        if clause.key.holds_every_value_of(Kind::Str, cx.oracle)
            || leaves_the_name_out_of_a_table(&clause.key, name, cx.oracle)
        {
            Relation::Holds
        } else if clause.key.holds_no_value_of(Kind::Str, cx.oracle)
            || finite_set(&clause.key).is_some()
        {
            Relation::Fails
        } else {
            holds_the_name_as_a_word(&clause.key, name, cx)
        }
    };
    // With no witness the fields can only prove: one unproved settles the
    // question, and the fields after it read nothing, where each would be asked
    // of every clause.
    let mut unproved = false;
    Relation::all(
        fa.iter()
            .filter(|a_field| b_by_name.named(&a_field.name).is_none())
            .map(|a_field| {
                if unproved {
                    return Relation::Unknown;
                }
                // An optional field holding no value is never present, so no
                // clause of `b` has its entry to read; read in the asking by leaves,
                // as a clause holding none is.
                if cx.reads_leaves()
                    && !a_field.required
                    && a_field.schema.verdict_rec(cx) == Verdict::Empty
                {
                    return Relation::Holds;
                }
                let (mut covering, mut unread) = (0_usize, false);
                let answer =
                    Relation::any(
                        db.iter()
                            .map(|clause| match reads(clause, &a_field.name, cx) {
                                Relation::Holds => {
                                    covering += 1;
                                    a_field.schema.is_subtype_rec(&clause.value, cx)
                                }
                                Relation::Fails => Relation::Fails,
                                Relation::Unknown => {
                                    unread = true;
                                    Relation::Fails
                                }
                            }),
                    );
                let one_witness = !unread && covering <= 1;
                match answer {
                    Relation::Holds => Relation::Holds,
                    Relation::Fails if one_witness => {
                        Relation::of_mismatch(a_field.schema.verdict_rec(cx))
                    }
                    _ => {
                        unproved = !one_witness;
                        Relation::Unknown
                    }
                }
            }),
    )
}

/// Whether the clauses of a map that declares no `field`, an optional one, put it below the
/// field: a value of the map carries that key only where one of its clauses produces it, so
/// only a clause whose **key admits the name** has anything to say about it
/// [Cas23, §3.2.1]. A clause whose key holds no string -- another kind, or the complement
/// of `str` -- never spells the name, so it governs nothing here and its value type is
/// beside the point; reading it anyway refutes on a value the map does not have.
///
/// Out of line, since a pair of records that declare the same names asks it of no field.
#[inline(never)]
fn clauses_below_a_field(clauses: &[MapClause], field: &Field, cx: &mut Cx<'_>) -> Relation {
    Relation::all(clauses.iter().map(|clause| {
        if clause.key.holds_every_value_of(Kind::Str, cx.oracle) {
            // Every string key, so this clause does spell the name.
            clause.value.is_subtype_rec(&field.schema, cx)
        } else if clause.key.holds_no_value_of(Kind::Str, cx.oracle) {
            // Asked of the key first, so a clause that never spells the name costs no
            // goal about its value.
            Relation::Holds
        } else {
            spelled_by(clause, field, cx)
        }
    }))
}

/// Whether keyed-map `a` (fields `fa`, default clauses `da`) is a subtype of
/// keyed-map `b`, read piece by piece. Sound everywhere, and complete on no
/// syntactic shape: it proves where one piece of `b` covers each piece of `a`,
/// refutes on a value it names, and declines where pieces of `b` cover one of
/// `a` only together. `dict[int | str, int]` is below `{int: int, str: int}`,
/// each key kind under a clause of its own, and no one clause covers the
/// first's. The set representation splits a clause by the parts of the key
/// partition first, which is how [Cas23, Lem. 4.7] compares defaults, one part
/// at a time, and it decides the pair.
///
/// One rule, the conjunction of three readings, for every shape a keyed map
/// takes: a closed record is the rule with `da` empty, and a pure mapping the
/// rule with both field lists empty.
///
/// 1. **Every field of `b`**: one `a` declares narrows into it and is required
///    where `b` requires it, an absent key being outside a required field
///    [Cas23, §3.2.1]; one `a` lacks is refuted where `b` requires it,
///    since a clause never requires a key, and otherwise is held to the clauses
///    of `a` whose key can spell its name.
/// 2. **Every field of `a` that `b` lacks** is covered by a clause of `b` whose
///    key holds every string.
/// 3. **Every clause of `a`** is subsumed by one clause of `b`, narrower in
///    both key and value, or asked for a key it admits that `b` reads one way
///    only ([`clause_by_key`]): a refutation where some value under that key
///    is outside `b`, a decline otherwise.
///
/// Sound throughout — a clause an oracle cannot relate is undecided rather
/// than an unsound proof, and a refutation stands on a value of the subject,
/// which the query's witness guard reads against its emptiness.
pub(super) fn keyed_map_subtype(
    fa: &[Field],
    da: &[MapClause],
    fb: &[Field],
    db: &[MapClause],
    cx: &mut Cx<'_>,
) -> Relation {
    #[cfg(test)]
    let _crossing = super::goal_tests::goals::crossing();
    // A cursor over each field list, so finding every name of one list in the
    // other is one forward walk of each rather than a scan per field.
    let order = Cell::new(None);
    let mut a_by_name = FieldCursor::over(fa, fb, &order);
    let mut b_by_name = FieldCursor::over(fb, fa, &order);
    {
        // One rule for every shape a keyed map takes. The closed record and the
        // pure mapping are not special cases needing a branch of their own: each
        // is this rule with one of the two lists empty, and a dedicated branch
        // for either can only answer the same question less well -- a closed
        // record read alone has no catch-all to read a field through, and would
        // leave `{"x": int}` undecided against `dict[str, int]`.
        //
        // Every supertype field is checked against `a`: a field `a` declares is
        // matched field-wise; a field `a` lacks is governed by `a`'s catch-all.
        // One goal, asked again. A record whose fields repeat a type asks the
        // same question once per field, and answering it once is the whole of
        // what a memo over goals would do here.
        //
        // Compared by *equality* rather than by address: two fields carrying one
        // schema hold two `Schema` values, each in its own slot of the field
        // list, and what they share is everything under them. Equality between
        // two nodes whose payloads are the same allocations is a discriminant
        // and a pointer per payload, which is what makes this cheaper than the
        // walk it skips.
        //
        // One entry rather than a table: the fields are walked in order, so a
        // repeat is the field before this one. A table of goals over the whole
        // query costs the shapes with nothing to repeat more than it saves the
        // shapes with something.
        //
        // The coinductive hypothesis needs no thought here, which is the other
        // reason this is the place for it: the trail is the same at every field
        // of one record -- a field's own decision pushes and pops its way back
        // to it -- so the answer read is the answer to the same goal under the
        // same hypotheses. A table spanning a whole query cannot say that, and
        // has to refuse every goal decided under a hypothesis at all.
        let mut last: Option<(&Schema, &Schema, Relation)> = None;
        let fields_ok = Relation::all(fb.iter().map(|b_field| {
            match a_by_name.named(&b_field.name) {
                // A field `b` requires must be required in `a` too. A key the
                // supertype requires and the subtype does not is a value of the
                // subtype -- the one leaving that key out -- that the supertype
                // rejects, whatever the field's types say of each other: the
                // value carries no entry for them to judge. So the refutation
                // stands beside a depth the rules decline.
                Some(a_field) if b_field.required && !a_field.required => Relation::Fails,
                // Shared field: it must narrow in depth.
                Some(a_field) => match last {
                    Some((sub, sup, answer))
                        if sub == &a_field.schema && sup == &b_field.schema =>
                    {
                        answer
                    }
                    _ => {
                        let answer = a_field.schema.is_subtype_rec(&b_field.schema, cx);
                        last = Some((&a_field.schema, &b_field.schema, answer));
                        answer
                    }
                },
                // A field `b` requires that `a` does not declare. A clause
                // governs the keys a value carries and never requires one, so
                // `a` admits a value without this key whatever its clauses say:
                // take a value of `a` and drop the key, and every required
                // field is still there and every key left is one a clause
                // already covered. That value is one `b` rejects, which is a
                // refutation by the same reading as a key `a` declares optional
                // two arms above. It stands on `a` having a value at all, which
                // is what the reading around this rule settles -- an empty `a`
                // is below every schema, this one included.
                None if b_field.required => Relation::Fails,
                None => clauses_below_a_field(da, b_field, cx),
            }
        }));
        // The three conjuncts below are one claim about one pair, so a
        // refutation from one is the answer whatever the others say, as
        // `Relation::all` reads them; the ones after it are not asked.
        if fields_ok == Relation::Fails {
            return Relation::Fails;
        }
        let extra_covered = fields_read_by_clauses(fa, &mut b_by_name, db, cx);
        // Every catch-all clause of `a` (governing its non-field keys) is subsumed
        // by a clause of `b` with both key and value narrower.
        if extra_covered == Relation::Fails {
            return Relation::Fails;
        }
        let defaults = Relation::all(da.iter().map(|mine| {
            // A clause holding no value carries no entry [Cas23, fn. 11], and nor
            // does one whose key holds none: it names no key. Read in the asking
            // by leaves, since a clause rarely holds none.
            if cx.reads_leaves()
                && (mine.value.verdict_rec(cx) == Verdict::Empty
                    || mine.key.verdict_rec(cx) == Verdict::Empty)
            {
                return Relation::Holds;
            }
            // One clause of `b` subsuming this one settles it. None of them
            // doing so is not yet a refutation -- the clause may be covered by
            // several of `b`'s between them, or by a clause pair the rules
            // cannot relate -- so the clause is asked for a key it admits and
            // `b` reads one way only.
            //
            // The value inclusions the search below asks are kept for that
            // second question, which asks one of them again whenever the key
            // that clause reads is one `mine` holds. Asking it twice doubles
            // the work at every level of a nested map, and a chain twenty
            // `dict[str, ...]` deep then spends the budget on a refutation one
            // reading names. Kept only where the answer is not a proof, since a
            // proof ends the search, so a subsumed clause allocates nothing.
            let mut values_asked: Vec<(&Schema, Relation)> = Vec::new();
            let subsumed = db.iter().any(|theirs| {
                if !mine.key.is_subtype_rec(&theirs.key, cx).holds() {
                    return false;
                }
                let answer = mine.value.is_subtype_rec(&theirs.value, cx);
                if !answer.holds() {
                    values_asked.push((&theirs.value, answer));
                }
                answer.holds()
            });
            if subsumed || (cx.reads_leaves() && covered_between_them(mine, db, cx)) {
                Relation::Holds
            } else {
                clause_by_key(mine, fa, fb, db, &mut values_asked, cx)
            }
        }));
        Relation::all([fields_ok, extra_covered, defaults])
    }
}

/// The one record a meet of keyed maps is under length bounds that count its
/// names, or `None` where the bounds count none of them. A length bound narrows
/// what its base holds [JV20, §3.2], and a bound over every mapping met with
/// keyed maps narrows the one record R◦ they meet into [Cas23, (12)], whose
/// keys are its names where every part of the key partition admits none. So a
/// least length counting every name of a closed R◦ leaves each name present,
/// and a greatest length counting its required names leaves no key beside them:
/// `{"a?": J} & Annotated[dict[str, Any], MinLen(1)]` is `{"a": J}`, and
/// `{"a": J, str: J} & Annotated[dict[str, Any], MaxLen(1)]` is the closed
/// `{"a": J}`. The members are keyed maps and refinements of a map holding every key of a
/// kind by `MinLen` and `MaxLen` alone, one at least of each; a member of
/// another shape is left out, the meet being below the record, so a reading
/// through it is a proof or nothing.
#[inline(never)]
pub(super) fn the_record_a_length_leaves(members: &[Schema], cx: &Cx<'_>) -> Option<Schema> {
    let mut bounds = None;
    let mut maps = Vec::with_capacity(members.len());
    for member in members {
        match member {
            Schema::KeyedMap { .. } => maps.push(member.clone()),
            Schema::Refine { base, constraints } if every_mapping(base) => {
                let (least, most) = bounds.get_or_insert((0, usize::MAX));
                for constraint in constraints.iter() {
                    match constraint {
                        Constraint::MinLen(len) => *least = (*least).max(*len),
                        Constraint::MaxLen(len) => *most = (*most).min(*len),
                        _ => return None,
                    }
                }
            }
            _ => {}
        }
    }
    let (least, most) = bounds?;
    if least > most {
        return None;
    }
    counted(&maps, least, most, cx).or_else(|| match &maps[..] {
        // One mapping keyed by words is the record its count requires where the
        // least length counts every word, a greatest one past it narrowing
        // nothing more.
        [map] => the_record_a_count_requires(
            &Schema::refine(map.clone(), vec![Constraint::MinLen(least)]),
            cx,
        ),
        _ => None,
    })
}

/// [`the_record_a_length_leaves`] of one keyed map refined by length bounds
/// alone, `Annotated[{"a?": J}, MinLen(1)]` being `{"a": J}`.
#[inline(never)]
pub(super) fn the_record_a_refinement_leaves(subject: &Schema, cx: &Cx<'_>) -> Option<Schema> {
    let Schema::Refine { base, constraints } = subject else {
        return None;
    };
    if !matches!(**base, Schema::KeyedMap { .. }) {
        return None;
    }
    let (mut least, mut most) = (0, usize::MAX);
    for constraint in constraints.iter() {
        match constraint {
            Constraint::MinLen(len) => least = least.max(*len),
            Constraint::MaxLen(len) => most = most.min(*len),
            _ => return None,
        }
    }
    if least > most {
        return None;
    }
    counted(core::slice::from_ref(&**base), least, most, cx)
}

/// The record R◦ of `maps` is under a length of `least` to `most`: every name
/// required where R◦ admits no other key and `least` counts them all, and the
/// closed record of its required names where `most` counts those.
fn counted(maps: &[Schema], least: usize, most: usize, cx: &Cx<'_>) -> Option<Schema> {
    let met = record_of_maps(maps, cx)?;
    let closed = met.parts.iter().all(Option::is_none);
    let required = met.named.iter().filter(|(_, slot)| !slot.absent).count();
    let kept: Vec<Field> = if closed && least == met.named.len() {
        met.named
            .iter()
            .map(|(name, slot)| Field {
                name: (*name).into(),
                schema: slot.ty.clone(),
                required: true,
            })
            .collect()
    } else if most == required {
        met.named
            .iter()
            .filter(|(_, slot)| !slot.absent)
            .map(|(name, slot)| Field {
                name: (*name).into(),
                schema: slot.ty.clone(),
                required: true,
            })
            .collect()
    } else {
        return None;
    };
    Some(Schema::keyed_map(kept, Vec::new()))
}

/// Whether `base` is a map holding every key of a kind, or every key, with any value:
/// `dict[str, Any]` or `dict[Any, Any]`, which JSON Schema's `minProperties` and
/// `maxProperties` bound.
fn every_mapping(base: &Schema) -> bool {
    matches!(base, Schema::KeyedMap { fields, defaults }
        if fields.is_empty()
            && matches!(&defaults[..], [clause]
                if matches!(clause.key, Schema::Str | Schema::Anything(_))
                    && matches!(clause.value, Schema::Anything(_))))
}

/// The record a mapping keyed by words is, under a length that counts every word:
/// each value then holds each name. A `Literal` key is its exact type and a field
/// reads every key equal to its name, so the mapping is below the record, and a
/// plain value of the record, whose keys are exact, is a value of the mapping.
/// A record refined by lengths alone is the record they leave
/// ([`the_record_a_refinement_leaves`]). `None` for any other subject: a key
/// holding a kind or a name twice, a key of another kind, or a constraint past
/// the count.
pub(super) fn the_record_a_count_requires(subject: &Schema, cx: &Cx<'_>) -> Option<Schema> {
    let Schema::Refine { base, constraints } = subject else {
        return None;
    };
    let Schema::KeyedMap { fields, defaults } = &**base else {
        return None;
    };
    if !fields.is_empty() || defaults.is_empty() {
        return the_record_a_refinement_leaves(subject, cx);
    }
    let mut named: Vec<Field> = Vec::new();
    for clause in defaults.iter() {
        let (labels, parts) = key_cover(&clause.key, cx.oracle)?;
        if !parts.is_empty() {
            return None;
        }
        for label in labels {
            let Label::Word(word, Kind::Str) = label else {
                return None;
            };
            let name = String::from_utf8(word).ok()?;
            if named.iter().any(|field| *field.name == *name) {
                return None;
            }
            named.push(Field {
                name: name.into(),
                schema: clause.value.clone(),
                required: true,
            });
        }
    }
    let count = named.len();
    let counted = constraints.iter().all(|constraint| match constraint {
        Constraint::MinLen(least) => *least <= count,
        Constraint::MaxLen(most) => *most >= count,
        _ => false,
    }) && constraints
        .iter()
        .any(|constraint| matches!(constraint, Constraint::MinLen(least) if *least == count));
    counted.then(|| Schema::keyed_map(named, Vec::new()))
}

/// A record below a map, read by the sets against the map without its clauses of
/// constants the record never spells: no field of the record names one, and no
/// clause of it shares a key with one. A map without a clause is narrower, since
/// a key its other clauses read is read by the join of their values, so a proof
/// of that pair stands. The sets read a `Literal` key as every key equal to its
/// constant, which on the supertype's side costs them the proof the clause does
/// not bear on.
#[inline(never)]
pub(super) fn a_map_below_its_clauses_the_subject_spells(
    fa: &[Field],
    da: &[MapClause],
    fb: &[Field],
    db: &[MapClause],
    subject: &Schema,
    cx: &mut Cx<'_>,
) -> Relation {
    let mut kept = Vec::with_capacity(db.len());
    for theirs in db {
        if !names_no_key_of(theirs, fa, da, cx) {
            kept.push(theirs.clone());
        }
    }
    if kept.len() == db.len() {
        return Relation::Unknown;
    }
    let narrowed = Schema::keyed_map(fb.to_vec(), kept);
    subject
        .descriptor_contained_in(&narrowed, cx.oracle, cx.defs)
        .proof_only()
}

/// Whether this clause of a supertype names constants alone, none of them a field
/// of the subject, and none a key of a clause of the subject. A constant is one
/// value, so it is outside a key exactly where it is refuted below it, by the
/// rules or by the sets, which read a word against a pattern.
pub(super) fn names_no_key_of(
    theirs: &MapClause,
    fa: &[Field],
    da: &[MapClause],
    cx: &mut Cx<'_>,
) -> bool {
    let Some(constants) = finite_set(&theirs.key) else {
        return false;
    };
    let Some((labels, _)) = key_cover(&theirs.key, cx.oracle) else {
        return false;
    };
    !fa.iter()
        .any(|field| labels.contains(&Label::str(&field.name)))
        && da.iter().all(|mine| {
            constants.iter().all(|constant| {
                constant
                    .is_subtype_rec(&mine.key, cx)
                    .or_else(|| constant.descriptor_contained_in(&mine.key, cx.oracle, cx.defs))
                    == Relation::Fails
            })
        })
}

/// Whether the clauses of `b` holding this clause's value hold its key between
/// them: a map is below another one key region at a time [Cas23, Lem. 4.7], so a
/// key several clauses split is covered where each part lands in a clause reading
/// its value. `dict[A | B, V]` is `{A: V, B: V}`, and `dict[object, V]` is below
/// `{str: V, ~str: anything}`. The names `b`'s fields read are held apart by the
/// fields' own conjunct, as for one clause subsuming this one.
#[inline(never)]
fn covered_between_them(mine: &MapClause, db: &[MapClause], cx: &mut Cx<'_>) -> bool {
    let holding: Vec<Schema> = db
        .iter()
        .filter(|theirs| mine.value.is_subtype_rec(&theirs.value, cx).holds())
        .map(|theirs| theirs.key.clone())
        .collect();
    holding.len() > 1 && mine.key.is_subtype_rec(&Schema::union(holding), cx).holds()
}

/// Whether the catch-all clause `mine` of a subject admits an entry no dict of
/// the supertype's clauses `db` holds: `Fails` where one is found, `Unknown`
/// where none is.
///
/// A map below another is refuted one key type at a time [Cas23, Lem. 4.7], by
/// a key the subject's clause admits and no clause of the supertype does, or
/// one both admit whose value the subject's clause allows and the supertype's
/// forbids. This is that, read one **key kind** at a time. For a kind whose
/// every value the clause's key holds, each clause of `b` either holds every
/// value of the kind too or holds none ([`holds_every_value_of`],
/// [`holds_no_value_of`]); a clause doing neither declines the kind. Then a
/// key of the kind is read by at most one clause of `b`, and the witness is a
/// value of `a` with one entry added, under a key the rule chooses:
///
/// - **no clause reads the kind**: any value of `mine`'s value type, which
///   needs that type to have one;
/// - **one clause reads it**: a value `mine` allows and that clause forbids,
///   which is the clause's value refuted below it.
///
/// The key is a plain value of the kind -- `None`, `True`, `7`, `0.5`, `b""`,
/// `()`, `frozenset()` -- and for `str` a name neither map declares as a field,
/// which exists because fields are finitely many and the clause holds every
/// string. Each of those is hashable, and none is a field name of `b`, so `b`
/// reads it through its clauses alone and reads it as this says; and none is
/// a field name of `a`, so `a` admits the entry through `mine`. The rest of
/// the witness is a value of `a` with its undeclared keys dropped, which the
/// witness guard around the query reads as `a` being inhabited.
///
/// **Two clauses reading one kind decline**, as two covering one field do
/// above: each refutes on a value of its own, and the union of their values
/// is a term neither side spelled, outside the closure of subterms the
/// budget's argument counts goals in. **A kind is read whole or not at all**,
/// because a whole kind holds the plain key the rule names and a part of one
/// need not: `tuple[list[int]]` and a class whose own instances are unhashable
/// each hold a key only through a subclass that hashes. `{U: int} <= {str:
/// int}` is refuted by `{U2(): 1}` for such a subclass and by no plain value,
/// so the pair declines.
///
/// The finite kinds need nothing of their own. The lemma is proved under the
/// hypothesis that every key type is infinite [Cas23, §4.4], and `NoneType` and
/// `bool` are not; but the rule refutes on one key, and a finite kind has one
/// as surely as an infinite one. What a finite kind changes is the *proof*,
/// which this does not attempt.
///
/// [`holds_every_value_of`]: Schema::holds_every_value_of
/// [`holds_no_value_of`]: Schema::holds_no_value_of
///
/// `values_asked` holds the inclusions of `mine.value` in a clause value the
/// caller has already asked, and gains the ones asked here: the same goal asked
/// twice is the same work twice, and at every level of a nested map.
fn clause_by_key<'b>(
    mine: &MapClause,
    fa: &[Field],
    fb: &'b [Field],
    db: &'b [MapClause],
    values_asked: &mut Vec<(&'b Schema, Relation)>,
    cx: &mut Cx<'_>,
) -> Relation {
    // The questions a kind asks of `mine.value` repeat across kinds -- a
    // complement key reads seven of them -- so each is asked once: its own
    // inhabitance, and its inclusion in each clause value it is held to.
    let mut inhabited: Option<Relation> = None;
    for kind in KEY_KINDS {
        if !mine.key.holds_every_value_of(kind, cx.oracle) {
            continue;
        }
        let mut reader: Option<&Schema> = None;
        let mut read_one_way = true;
        for theirs in db {
            if theirs.key.holds_no_value_of(kind, cx.oracle) {
                continue;
            }
            if reader.is_none() && theirs.key.holds_every_value_of(kind, cx.oracle) {
                reader = Some(&theirs.value);
                continue;
            }
            read_one_way = false;
            break;
        }
        if read_one_way
            && entered(mine, reader, &mut inhabited, values_asked, cx) == Relation::Fails
        {
            return Relation::Fails;
        }
    }
    // The constants a literal key names, each a key of its own: `a` admits it
    // through `mine` unless a field of `a` reads it, and `b` reads it through
    // its field of that name or through the clauses whose key holds it -- a
    // literal naming it, or the whole kind. One reader or none, as for a kind.
    // A key naming constants and nothing else holds no key but those, so it is
    // covered where each lands inside its reader: exact, since a literal pins
    // the key's type and the reader reads that very key.
    //
    // A key names a constant only through a literal, alone or in a union, so a
    // key of kinds -- the common one -- is not read into the partition again.
    let literal = |key: &Schema| matches!(key, Schema::Literal(_));
    let names_constants = literal(&mine.key)
        || matches!(&mine.key, Schema::Union(members) if members.iter().any(literal));
    if !names_constants {
        if cx.reads_leaves() {
            return a_constant_of_theirs_refuted(
                mine,
                fa,
                fb,
                db,
                &mut inhabited,
                values_asked,
                cx,
            )
            .or_else(|| a_word_no_clause_reads(mine, fa, fb, db, &mut inhabited, cx));
        }
        return Relation::Unknown;
    }
    by_constants(mine, fa, fb, db, &mut inhabited, values_asked, cx)
}

/// Whether this key is the complement of a table not naming `name`, so it holds every
/// key equal to the name ([`is_a_table_without`]).
pub(super) fn leaves_the_name_out_of_a_table(
    key: &Schema,
    name: &str,
    oracle: &dyn super::LeafRelations,
) -> bool {
    matches!(key, Schema::Complement(table) if is_a_table_without(table, name, oracle))
}

/// Whether `name` is a word of this key ([`holds_a_word`]), in the asking by leaves: `Fails`
/// where the key holds no such word, and `Unknown` where that is left open. A field reads
/// a key by its hash and `==`, a language by its text, and a `str` key's are one
/// (`docs/explanation/soundness.md`), so the field is read against the clause's value, as
/// a label the other map does not name is read against the default of the part holding
/// it [Cas23, Lem. 4.7]. `{"a": int}` is then below a recursion over
/// `Annotated[str, MaxLen(1)]` keys, as it is below one such mapping, which the sets
/// read whole where no reference stands in the way, and `{"b": t}` below `{P: t, ~P:
/// t}` for a pattern `P` and a recursion `t`, a clause keyed by the complement holding
/// the name as one keyed by `P` holds a word of it. Charged a step for [`NODES_A_STEP`]
/// nodes of the key, each of which reads the word once, since it is asked of each field
/// under each clause whose key holds a word.
pub(super) fn holds_the_name_as_a_word(key: &Schema, name: &str, cx: &Cx<'_>) -> Relation {
    if !cx.reads_leaves()
        || key.holds_no_value_of(Kind::Str, cx.oracle)
        || !reads_a_word_by_its_text(key)
    {
        return Relation::Unknown;
    }
    let steps = u32::try_from(key.node_count() / NODES_A_STEP + 1).unwrap_or(u32::MAX);
    if !spend_at_once(cx.budget, steps) {
        a_bound_is_met();
        return Relation::Unknown;
    }
    match holds_a_word(key, name) {
        Some(true) => Relation::Holds,
        Some(false) => Relation::Fails,
        None => Relation::Unknown,
    }
}

/// Whether this key holds a `str` exactly where it holds the plain `str` of its text,
/// so that the part of the key partition [Cas23, Def. 4.6] holding the name as a word
/// holds every key the field reads: each is a `str` whose hash and `==` are its text's
/// (`docs/explanation/soundness.md`). `str` and a pattern or a length over it read a key
/// by its text, a node of another kind holds no `str` at all, and a union, a meet or a
/// complement of such keys keeps the reading. A `Literal` pins its constant's type, so
/// its text holds a subclass's instance the literal does not; a class may hold a
/// subclass's instance and not the text; and a predicate or a reference reads what the
/// text does not show. Each of those keeps the field out of the clause's reading, which
/// then declines.
pub(super) fn reads_a_word_by_its_text(key: &Schema) -> bool {
    match key {
        Schema::Anything(_) | Schema::Nothing => true,
        Schema::Union(members) | Schema::Intersection(members) => {
            members.iter().all(reads_a_word_by_its_text)
        }
        Schema::Complement(inner) => reads_a_word_by_its_text(inner),
        // A refinement of another kind holds no `str`, whatever it constrains.
        Schema::Refine { base, constraints } => match base.type_tag() {
            Some(kind) if kind != Kind::Str => true,
            _ => {
                reads_a_word_by_its_text(base)
                    && constraints.iter().all(|constraint| {
                        matches!(
                            constraint,
                            Constraint::Regex(_) | Constraint::MinLen(_) | Constraint::MaxLen(_)
                        )
                    })
            }
        },
        other => other.type_tag().is_some(),
    }
}

/// `Fails` where `mine`'s key is a language holding a word the keys of `b` do not, read
/// by the sets, whose entry `b` holds no reader for: `{"b": 1}` under `Regex("a|b")` keys
/// is refused by `Regex("a")` keys. With no field on either side, a word's entry being
/// `mine`'s alone. A str or a bytes key hashes, as a kind's plain value does.
///
/// A key holding every word of its kind beside keys that are tables of constants alone
/// holds a word none of them names, the words being without end, so no set is built:
/// `dict[str, int]` below a table of 1,024 words built the table's automaton to read it.
pub(super) fn a_word_no_clause_reads(
    mine: &MapClause,
    fa: &[Field],
    fb: &[Field],
    db: &[MapClause],
    inhabited: &mut Option<Relation>,
    cx: &mut Cx<'_>,
) -> Relation {
    let Some(kind @ (Kind::Str | Kind::Bytes)) = mine.key.type_tag() else {
        return Relation::Unknown;
    };
    if !fa.is_empty() || !fb.is_empty() {
        return Relation::Unknown;
    }
    let escapes_a_table = mine.key.holds_every_value_of(kind, cx.oracle)
        && db.iter().all(|clause| {
            key_cover(&clause.key, cx.oracle).is_some_and(|(_, parts)| parts.is_empty())
        });
    if !escapes_a_table {
        let keys = Schema::union(db.iter().map(|clause| clause.key.clone()));
        if mine.key.descriptor_contained_in(&keys, cx.oracle, cx.defs) != Relation::Fails {
            return Relation::Unknown;
        }
    }
    #[cfg(test)]
    let _crossing = super::goal_tests::goals::crossing();
    *inhabited.get_or_insert_with(|| Relation::of_mismatch(mine.value.verdict_rec(cx)))
}

/// `Fails` where a key a clause of `b` names, of a kind `mine` holds whole, carries a
/// value of `mine`'s that clause forbids: `{}` opened holds `{"a": "s"}`, and `{Literal["a"]:
/// bool}` opened refuses it. A key is read as [`by_constants`] reads one, and this is the
/// refutation alone: the other keys of the kind are not read. In the asking by leaves, since
/// a key of kinds is the common one and a table beside it is not.
#[inline(never)]
pub(super) fn a_constant_of_theirs_refuted<'b>(
    mine: &MapClause,
    fa: &[Field],
    fb: &'b [Field],
    db: &'b [MapClause],
    inhabited: &mut Option<Relation>,
    values_asked: &mut Vec<(&'b Schema, Relation)>,
    cx: &mut Cx<'_>,
) -> Relation {
    for theirs in db {
        let Some((labels, _)) = key_cover(&theirs.key, cx.oracle) else {
            continue;
        };
        // One constant a clause: the clause reads each of its constants alike, and
        // asked of them all a table of 4,096 read its clause 4,096 times.
        let free = labels.into_iter().find(|label| {
            let named = |field: &Field| Label::str(&field.name) == *label;
            mine.key.holds_every_value_of(label.kind(), cx.oracle)
                && !fa.iter().any(named)
                && !fb.iter().any(named)
        });
        let Some(label) = free else {
            continue;
        };
        let (reader, read_one_way) = read_once(&label, db, cx);
        if read_one_way && entered(mine, reader, inhabited, values_asked, cx) == Relation::Fails {
            return Relation::Fails;
        }
    }
    Relation::Unknown
}

/// The constants `mine`'s key names, each read as a key of its own, as the
/// paper reads the keys of a finite key type as labels [Cas23, §4.4], and
/// refuted by one whose entry escapes the supertype [Cas23, Lem. 4.7], and
/// proved where the key names constants alone and each lands inside its reader.
///
/// Out of line, behind the discriminant test its caller makes, so a key of
/// kinds pays nothing for it.
#[inline(never)]
fn by_constants<'b>(
    mine: &MapClause,
    fa: &[Field],
    fb: &'b [Field],
    db: &'b [MapClause],
    inhabited: &mut Option<Relation>,
    values_asked: &mut Vec<(&'b Schema, Relation)>,
    cx: &mut Cx<'_>,
) -> Relation {
    let Some((labels, parts)) = key_cover(&mine.key, cx.oracle) else {
        return Relation::Unknown;
    };
    let mut covered = parts.is_empty();
    for label in labels {
        let named = |field: &&Field| Label::str(&field.name) == label;
        if fa.iter().any(|field| named(&field)) {
            continue;
        }
        let (reader, read_one_way) = match fb.iter().find(named) {
            Some(field) => (Some(&field.schema), true),
            None => read_once(&label, db, cx),
        };
        if !read_one_way {
            covered = false;
            continue;
        }
        match entered(mine, reader, inhabited, values_asked, cx) {
            Relation::Fails => return Relation::Fails,
            Relation::Unknown => covered = false,
            Relation::Holds => {}
        }
    }
    if covered {
        Relation::Holds
    } else {
        Relation::Unknown
    }
}

/// The clause of `db` reading the key `label` names, or none, and whether it
/// is read one way: `false` where two clauses read it or one cannot be placed.
fn read_once<'b>(label: &Label, db: &'b [MapClause], cx: &Cx<'_>) -> (Option<&'b Schema>, bool) {
    let mut reader = None;
    for theirs in db {
        // The complement of a table holding the key does not read it: the clause a
        // display writes beside a literal key to free every other.
        if let Schema::Complement(inner) = &theirs.key
            && key_cover(inner, cx.oracle).is_some_and(|(labels, _)| labels.contains(label))
        {
            continue;
        }
        let Some((labels, parts)) = key_cover(&theirs.key, cx.oracle) else {
            return (None, false);
        };
        if !labels.contains(label) && !parts.contains(&Some(label.kind())) {
            continue;
        }
        if reader.replace(&theirs.value).is_some() {
            return (None, false);
        }
    }
    (reader, true)
}

/// Whether the entries `mine` admits under a key `reader` reads land inside the
/// supertype: refuted by a value of `mine`'s where nothing reads the key, which
/// the supertype maps to absence alone [Cas23, §3.2.1], or by one `reader`
/// forbids [Cas23, Lem. 4.7]. The two questions repeat across keys, so each is
/// asked once.
fn entered<'b>(
    mine: &MapClause,
    reader: Option<&'b Schema>,
    inhabited: &mut Option<Relation>,
    values_asked: &mut Vec<(&'b Schema, Relation)>,
    cx: &mut Cx<'_>,
) -> Relation {
    #[cfg(test)]
    let _crossing = super::goal_tests::goals::crossing();
    match reader {
        None => *inhabited.get_or_insert_with(|| Relation::of_mismatch(mine.value.verdict_rec(cx))),
        Some(value) => {
            if let Some((_, answer)) = values_asked
                .iter()
                .find(|(asked, _)| core::ptr::eq(*asked, value))
            {
                *answer
            } else {
                let answer = mine.value.is_subtype_rec(value, cx);
                values_asked.push((value, answer));
                answer
            }
        }
    }
}

/// The field `field` of `b` against a clause of `a` whose key holds some strings
/// and not every one.
///
/// A key naming constants spells the name exactly where one of them is it, as
/// the paper reads the keys of a finite key type as labels [Cas23, §4.4]. A
/// literal pins the type, and the field reads the key the name is. A key of
/// words holds the name or leaves it out by its text
/// ([`holds_the_name_as_a_word`]), read where the values are not below alone,
/// since a proof stands on them whatever the key holds. A key the rules cannot
/// place -- a class, a predicate -- might admit it, so a proof carries and a
/// refutation does not. Out of line, since the loop over `b`'s
/// fields it is asked from is the hot part of comparing two records and this
/// case is the rare one.
#[inline(never)]
fn spelled_by(clause: &MapClause, field: &Field, cx: &mut Cx<'_>) -> Relation {
    #[cfg(test)]
    let _crossing = super::goal_tests::goals::crossing();
    let spelled = key_cover(&clause.key, cx.oracle)
        .filter(|(_, parts)| !parts.contains(&Some(Kind::Str)))
        .map(|(labels, _)| labels.contains(&Label::str(&field.name)));
    if spelled == Some(false) {
        return Relation::Holds;
    }
    let below = clause.value.is_subtype_rec(&field.schema, cx);
    if spelled == Some(true) || below.holds() {
        return below;
    }
    match holds_the_name_as_a_word(&clause.key, &field.name, cx) {
        Relation::Holds => below,
        Relation::Fails => Relation::Holds,
        Relation::Unknown => Relation::Unknown,
    }
}

/// Whether the keyed map `schema` is below the union of `members`, split
/// across the keyed maps among them: the backtrack-free `Φ` in the form
/// [Cas23, (22)] gives it, the defaults read part by part, to which
/// [Cas23, (17)] reduces the inclusion.
///
/// A record whose tag takes three values lands in no single branch of a union
/// of three records that each fix the tag, and [`keyed_map_subtype`] compares
/// one map with one map, so this is the rule that sees it. It is
/// [`product_subtype`](super::products::product_subtype) one component over:
/// labels in place of positions, and the defaults as the guard (22) puts on
/// each branch.
///
/// ```text
/// Φ(R, [])       = R is empty
/// Φ(R, [B, ..N]) = if def(R) ≤ def(B) on every part
///                  then for every label ℓ:  R(ℓ) ≤ B(ℓ)  or  Φ(R with ℓ := R(ℓ) ∖ B(ℓ), N)
///                  else Φ(R, N)
/// ```
///
/// The paper's `Φ(R, ∅)` is `false` [Cas23, (18)], with (17) asking `R ≤ 0`
/// once beside it; reading the record's emptiness at the base, and a narrowed
/// label's where it moves, folds that disjunct into the recursion.
///
/// A label is read in `T⊥`, where an optional field holds absence as a value
/// (`Slot`), and the labels are those the record and the branch name: a label
/// both read through their defaults is below on the guard the branch was
/// entered on, so the paper's union over every map adds nothing.
///
/// **A branch is set aside exactly where some label shares no value**, as in
/// the product rule: narrowing by it leaves the record as it was. Without the
/// drop a record below its sixteen corners narrows by every corner at every
/// label.
///
/// **The else-branch refutes only through an infinite part.** [Cas23, Thm. 4.5]
/// proves (22) under the hypothesis [Cas23, §4.4] makes of every key type, that
/// it is infinite, and the paper says the hypothesis "is actually used": the
/// proof of [Cas23, Lem. 4.7] takes a key of the part that no label names
/// [Cas23, App. C.1]. `None` has one key and `bool` two, where the paper would
/// write their keys as labels; this keeps the part, so a branch set aside on it
/// alone keeps the proof the rest give and drops their refutation. Every other
/// part, the one for keys of no listed kind included, has a key no label takes.
///
/// A member that is no map this reads is set aside, and a refutation stands
/// only where each such member shares no kind with the subject, which is
/// [`Schema::disjoint_with`]'s two discriminants.
///
/// The rule reads the clauses the way the set representation does
/// ([`key_cover`]), so the two deciders agree on which key falls in which part.
/// A clause naming a constant or holding part of a kind declines, as [`clause_by_key`]
/// declines it, and two clauses that read one part give it the join of their values
/// ([`parts_of`]).
pub(super) fn keyed_map_splits_across_union(
    schema: &Schema,
    members: &[Schema],
    cx: &mut Cx<'_>,
) -> Relation {
    let Schema::KeyedMap { fields, defaults } = schema else {
        return Relation::Unknown;
    };
    // One branch is the pair the union rule asked already, and most unions
    // carry no second map, so this costs them one walk of the members.
    if members
        .iter()
        .filter(|member| matches!(member, Schema::KeyedMap { .. }))
        .nth(1)
        .is_none()
    {
        return Relation::Unknown;
    }
    let Some((parts, subject)) = read_map(fields, defaults, cx) else {
        return Relation::Unknown;
    };
    split_across(&subject, &parts, members.iter(), schema, cx)
}

/// The meet `R₁ ∧ … ∧ Rₘ ∧ ¬N₁ ∧ … ∧ ¬Nₙ` of keyed maps with the complements
/// of keyed maps: empty exactly where the positive maps, met into one record
/// R◦, are below the union of the removed ones, which is
/// [`keyed_map_splits_across_union`] read as emptiness, the form the paper
/// decides `Φ` on [Cas23, §4.3]. The paper moves the positive atoms into one
/// record by their pointwise meet [Cas23, (12)] ([`record_of_maps`]).
///
/// Without it the two routes to one question part: `a <= b` would decide
/// where `a & ~b` is left to the set representation, whose difference spends
/// its allowance on the chain this decides one complement at a time.
/// `Unknown` for a meet holding no map or no complement, and asked only where
/// the meet's own rules have declined.
///
/// **A member of another shape is left out**, a meet being below the members
/// it keeps, so the meet read is a superset and the rule proves emptiness
/// alone: `R ∧ ¬N ∧ P` is empty where `R ∧ ¬N` is, for a predicate `P` no rule
/// reads.
///
/// **A complement is read here only where its inner denotes a set**, the
/// guard the complement law takes ([`Cx::denotes_a_set`]). The rule
/// relates the subject to each removed map through the subtyping rules, which
/// prove a predicate below itself by identity, so `R ∧ ¬R` would read as
/// empty for an `R` carrying one -- and a predicate may answer its two
/// occurrences apart, which is why that law declines it.
pub(super) fn keyed_map_minus_keyed_maps(members: &[Schema], cx: &mut Cx<'_>) -> Verdict {
    // The shape first, which reads discriminants alone; the walk the set guard
    // takes is paid only by a meet of this shape.
    let (mut maps, mut removed, mut others) = (0usize, 0usize, false);
    for member in members {
        match member {
            Schema::KeyedMap { .. } => maps += 1,
            Schema::Complement(_) => removed += 1,
            _ => others = true,
        }
    }
    if maps == 0 || removed == 0 {
        return Verdict::Unknown;
    }
    let sets = members.iter().all(|member| match member {
        Schema::Complement(inner) => cx.denotes_a_set(inner),
        _ => true,
    });
    if !sets {
        return Verdict::Unknown;
    }
    // The complement of a union is the meet of its members' complements
    // [FCB08, Lem. 6.2], so a removed union is its maps removed one by one.
    let removed: Vec<Schema> = members
        .iter()
        .flat_map(|member| match member {
            Schema::Complement(inner) => match &**inner {
                Schema::Union(branches) => branches.iter(),
                other => core::slice::from_ref(other).iter(),
            },
            _ => [].iter(),
        })
        .cloned()
        .collect();
    // And the maps removed are the ones they join into, as in a union they are split across.
    let removed = super::products_joined(&removed, cx.defs).unwrap_or(removed);
    let nearest = members
        .iter()
        .find(|member| matches!(member, Schema::KeyedMap { .. }))
        .and_then(|map| super::nearest_first(map, &removed));
    let removed = nearest.as_deref().unwrap_or(&removed);
    let answer = split_the_maps(members, maps, removed.iter(), cx);
    match answer {
        Relation::Holds => Verdict::Empty,
        Relation::Fails if !others => Verdict::Inhabited,
        _ => Verdict::Unknown,
    }
}

/// Whether a meet holding a record the key partition cannot read
/// ([`read_map`]) beside a complement is empty without that record, by the
/// set representation; `false` where it holds no such record.
///
/// A meet is below the members it keeps [FCB08, Def. 4.1], so the meet of the
/// rest is a superset, and its emptiness is the meet's. A record whose clause
/// names part of a kind -- `{Literal[1]: str, ~Literal[1]: anything}`, an
/// open record keyed by an integer -- leaves the records' readings the whole
/// meet unread, and the rest is asked of the set representation, which reads
/// no decision step of the query's: a reading asked beside the ones that
/// declined spends nothing they share.
pub(super) fn empty_without_the_maps_unread(members: &[Schema], cx: &Cx<'_>) -> bool {
    let unread = |member: &Schema| {
        matches!(member, Schema::KeyedMap { fields, defaults }
            if read_map(fields, defaults, cx).is_none())
    };
    if !members
        .iter()
        .any(|member| matches!(member, Schema::Complement(_)))
        || !members.iter().any(unread)
    {
        return false;
    }
    let kept: Vec<Schema> = members
        .iter()
        .filter(|member| !unread(member))
        .cloned()
        .collect();
    cx.denotes_no_value(&Schema::meet_within(kept, cx.defs))
}

/// Whether a field two records share is refuted by the set representation,
/// asked of the field alone where the records were refused it as a pair.
///
/// One record is below another where it is empty or where each label's type
/// is below the other's [Cas23, Lem. 2.3], one record on each side, and a key
/// both records declare is read by each through its field alone. So a value
/// outside the supertype's field, carried under that key by a value of the
/// subject, is a value of the subject outside the supertype, which stands on
/// the subject holding a value -- the caller's to read. Two hundred guarded fields
/// are past the node bound as a pair, and each field is a pair of a few nodes.
pub(super) fn a_shared_field_refuted_by_the_sets(fa: &[Field], fb: &[Field], cx: &Cx<'_>) -> bool {
    let order = Cell::new(None);
    let mut a_by_name = FieldCursor::over(fa, fb, &order);
    fb.iter().any(|b_field| {
        a_by_name.named(&b_field.name).is_some_and(|a_field| {
            a_field
                .schema
                .descriptor_contained_in(&b_field.schema, cx.oracle, cx.defs)
                == Relation::Fails
        })
    })
}

/// `meet ⊆ other` for a meet holding two keyed maps or more and `other` a
/// keyed map or a union holding one: the maps met into one record R◦
/// [Cas23, (12)], split across the maps of `other` as one record is
/// [Cas23, (17)]. A member of another shape is left out, the meet being below
/// the maps it holds, and the answer is then a proof or nothing.
///
/// No member is below `other` where this is asked -- the member rule ran
/// first -- so R◦ is the reading that relates the meet at all. Out of line,
/// behind the caller's test of `other`'s shape.
#[inline(never)]
pub(super) fn keyed_meet_below(members: &[Schema], other: &Schema, cx: &mut Cx<'_>) -> Relation {
    let maps = members
        .iter()
        .filter(|member| matches!(member, Schema::KeyedMap { .. }))
        .count();
    let branches = match other {
        Schema::Union(branches) => &branches[..],
        other => core::slice::from_ref(other),
    };
    if maps < 2
        || !branches
            .iter()
            .any(|branch| matches!(branch, Schema::KeyedMap { .. }))
    {
        return Relation::Unknown;
    }
    let answer = split_the_maps(members, maps, branches.iter(), cx);
    if maps < members.len() {
        answer.proof_only()
    } else {
        answer
    }
}

/// The keyed maps among `members`, `maps` of them, as one record split across
/// the maps among `branches`: the record itself where there is one, and R◦
/// where there are more.
fn split_the_maps<'s>(
    members: &'s [Schema],
    maps: usize,
    branches: impl Iterator<Item = &'s Schema>,
    cx: &mut Cx<'_>,
) -> Relation {
    let mut positive = members
        .iter()
        .filter(|member| matches!(member, Schema::KeyedMap { .. }));
    let Some(first @ Schema::KeyedMap { fields, defaults }) = positive.next() else {
        return Relation::Unknown;
    };
    if maps == 1 {
        let Some((parts, subject)) = read_map(fields, defaults, cx) else {
            return Relation::Unknown;
        };
        return split_across(&subject, &parts, branches, first, cx);
    }
    let Some(met) = record_of_maps(members, cx) else {
        return Relation::Unknown;
    };
    let parts = met
        .parts
        .each_ref()
        .map(|part| part.as_ref().map(Cow::Borrowed));
    let subject = Labels {
        named: met.named,
        rest: names_read(&parts),
    };
    split_across(&subject, &parts, branches, first, cx)
}

/// A keyed map as `Φ` reads it: what each part of the key partition maps to,
/// and its labels; `None` where [`parts_of`] or [`Labels::of`] declines.
fn read_map<'s>(
    fields: &'s [Field],
    defaults: &'s [MapClause],
    cx: &Cx<'_>,
) -> Option<(Parts<'s>, Labels<'s>)> {
    let parts = parts_of(defaults, cx)?;
    let labels = Labels::of(fields, names_read(&parts))?;
    Some((parts, labels))
}

/// The keyed maps among `members` met into one record, the R◦ of
/// [Cas23, §4.3], since two record atoms meet pointwise [Cas23, (12)]. A part
/// of the key partition maps
/// to the meet of what each map gives it, and admits no key where one map
/// admits none; a name to the meet of what each map reads under it, its label
/// or its part's default, and may be absent only where every map allows its
/// absence, `⊥` being in a meet of `T⊥` types only where it is in each
/// [Cas23, §4.1]. `None` where one map declines to be read.
fn record_of_maps<'s>(members: &'s [Schema], cx: &Cx<'_>) -> Option<Met<'s>> {
    let read: Vec<(Parts<'s>, Labels<'s>)> = members
        .iter()
        .filter_map(|member| match member {
            Schema::KeyedMap { fields, defaults } => Some(read_map(fields, defaults, cx)),
            _ => None,
        })
        .collect::<Option<_>>()?;
    let parts = core::array::from_fn(|part| {
        read.iter()
            .map(|(parts, _)| parts.get(part)?.as_deref().cloned())
            .collect::<Option<Vec<Schema>>>()
            .map(Schema::meet)
    });
    let labels: Vec<&Labels<'s>> = read.iter().map(|(_, labels)| labels).collect();
    Some(Met {
        parts,
        named: labels_met(&labels),
    })
}

/// Every name the maps label, each met across them as [`Labels::slot`] reads
/// it in each: the type a map declares it with, or that map's default where it
/// declares none; absent only where every map allows its absence.
///
/// A meet is the set of its members [FCB08, Def. 4.1], and the maps that label
/// no name give it their defaults, which are a few distinct schemas however
/// many maps hold them. So a name's meet is built from the maps that label it
/// and the defaults of the maps left, each once, and it is the meet a slot of
/// every map builds. A slot a map is the square of the meet's width: a
/// thousand records met, each with one field, are a million slots.
fn labels_met<'s>(maps: &[&Labels<'s>]) -> Vec<(&'s str, Slot)> {
    // The distinct defaults, with how many maps give each, and the one each
    // map gives.
    let mut defaults: Vec<(Option<&Schema>, usize)> = Vec::new();
    let given: Vec<usize> = maps
        .iter()
        .map(|labels| {
            let default = labels.rest.as_deref();
            if let Some(at) = defaults.iter().position(|(rest, _)| *rest == default) {
                if let Some((_, given)) = defaults.get_mut(at) {
                    *given += 1;
                }
                at
            } else {
                defaults.push((default, 1));
                defaults.len() - 1
            }
        })
        .collect();
    let mut labeled: Vec<(&'s str, usize, &Slot)> = maps
        .iter()
        .enumerate()
        .flat_map(|(at, labels)| {
            labels
                .named
                .iter()
                .map(move |(name, slot)| (*name, at, slot))
        })
        .collect();
    labeled.sort_unstable_by_key(|(name, at, _)| (*name, *at));
    let mut left = Vec::with_capacity(defaults.len());
    labeled
        .chunk_by(|a, b| a.0 == b.0)
        .filter_map(|labeling| {
            let (name, _, _) = labeling.first()?;
            left.clear();
            left.extend(defaults.iter().map(|(_, given)| *given));
            for (_, at, _) in labeling {
                if let Some(left) = given.get(*at).and_then(|group| left.get_mut(*group)) {
                    *left -= 1;
                }
            }
            let declared = labeling.iter().map(|(_, _, slot)| slot.ty.clone());
            let read_as_default = defaults
                .iter()
                .zip(&left)
                .filter(|(_, left)| **left > 0)
                .map(|((rest, _), _)| rest.map_or(Schema::Nothing, Schema::clone));
            let ty = Schema::meet(declared.chain(read_as_default));
            let absent = labeling.iter().all(|(_, _, slot)| slot.absent);
            Some((*name, Slot { ty, absent }))
        })
        .collect()
}

/// R◦ as [`record_of_maps`] builds it, owned, since each part and label is a
/// meet no map holds.
struct Met<'s> {
    parts: [Option<Schema>; PARTS],
    named: Vec<(&'s str, Slot)>,
}

/// The two readings' shared body: the subject as `Φ` reads it, its parts and
/// labels, the members of the union it is asked below, and a schema holding
/// the subject, which a member set aside is held disjoint from -- the record
/// itself, or one of the maps R◦ is the meet of, which holds R◦. The subject is
/// the record [Cas23, (17)] narrows, and the maps among the members are its
/// union.
fn split_across<'s>(
    subject: &Labels<'_>,
    parts: &Parts<'_>,
    members: impl Iterator<Item = &'s Schema>,
    schema: &Schema,
    cx: &mut Cx<'_>,
) -> Relation {
    let mut branches = Vec::new();
    let mut set_aside_hold_none = true;
    for member in members {
        let read = match member {
            Schema::KeyedMap { fields, defaults } => parts_of(defaults, cx).and_then(|theirs| {
                Some(Branch {
                    labels: Labels::of(fields, names_read(&theirs))?,
                    defaults: defaults_against(parts, &theirs, cx),
                })
            }),
            _ => None,
        };
        match read {
            Some(branch) => branches.push(branch),
            // A member of another kind shares no value with the subject
            // [FCB08, (5)], which is what lets it drop out of a refutation.
            None => set_aside_hold_none &= schema.disjoint_with(member, cx.oracle),
        }
    }
    if branches.is_empty() {
        return Relation::Unknown;
    }
    let answer = phi(subject, &branches, cx);
    if set_aside_hold_none {
        answer
    } else {
        answer.proof_only()
    }
}

/// What a key of the `str` part no field names reads: the part a record's
/// field names fall in.
fn names_read<'s>(parts: &Parts<'s>) -> Option<Cow<'s, Schema>> {
    parts.get(key_slot(Some(Kind::Str))?)?.clone()
}

/// Whether `part` holds finitely many keys -- `None`'s one and `bool`'s two --
/// where the else-branch of `Φ` keeps only its proof, since (22) is proved for
/// infinite key types [Cas23, §4.4] and the proof uses it [Cas23, App. C.1].
fn finite(part: usize) -> bool {
    keys_of(part).is_some()
}

/// How many keys `part` holds, or `None` where there is no end of them.
fn keys_of(part: usize) -> Option<usize> {
    [(Kind::NoneType, 1), (Kind::Bool, 2)]
        .into_iter()
        .find_map(|(kind, keys)| (key_slot(Some(kind)) == Some(part)).then_some(keys))
}

/// What each part of the key partition maps to, and `None` for one that holds no key: a
/// clause's own value, or the join of the clauses that read the part.
type Parts<'s> = [Option<Cow<'s, Schema>>; PARTS];

/// What each part of the key partition maps to under `defaults`: the value of
/// the clause holding every key of it, the part's default [Cas23, Def. 4.6]
/// with a union of key types filling each part it covers [Cas23, fn. 15], or
/// `None` where no clause holds one and a key there is absent. The paper's clauses are
/// pairwise disjoint [Cas23, §4.4] and a map's may overlap, a key then held under any of
/// those that read it, so a part two of them read maps to the join of their values:
/// `{str: int, object: None}` holds a name under `int | None`. `None` overall
/// where a clause names a constant or holds part of a kind.
fn parts_of<'s>(defaults: &'s [MapClause], cx: &Cx<'_>) -> Option<Parts<'s>> {
    let mut parts: Parts<'s> = [const { None }; PARTS];
    for clause in defaults {
        let (labels, covered) = key_cover(&clause.key, cx.oracle)?;
        if !labels.is_empty() {
            return None;
        }
        for part in covered {
            let slot = parts.get_mut(key_slot(part)?)?;
            *slot = Some(match slot.take() {
                None => Cow::Borrowed(&clause.value),
                Some(held) => Cow::Owned(Schema::union_within(
                    [held.into_owned(), clause.value.clone()],
                    cx.defs,
                )),
            });
        }
    }
    Some(parts)
}

/// How a subject's defaults stand against a branch's, which is the condition
/// [Cas23, (22)] branches on.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Defaults {
    /// Every part's default is within the branch's: split across its labels.
    Within,
    /// Some part's default holds a value the branch's does not, so a value of
    /// the subject escapes the branch under a key no label names. `exact` where
    /// one such part is infinite, which is where a refutation stands.
    Exceed { exact: bool },
    /// Neither is proved.
    Unknown,
}

/// The guard of [Cas23, (22)], part by part, read once per branch since
/// narrowing a label never moves a default.
fn defaults_against(mine: &Parts<'_>, theirs: &Parts<'_>, cx: &mut Cx<'_>) -> Defaults {
    #[cfg(test)]
    let _crossing = super::goal_tests::goals::crossing();
    let mut exceeds: Option<bool> = None;
    let mut declined = false;
    for (part, (mine, theirs)) in mine.iter().zip(theirs).enumerate() {
        let Some(mine) = mine else {
            continue;
        };
        let answer = match theirs {
            Some(theirs) => mine.is_subtype_rec(theirs, cx),
            // The branch admits no key here, so the default escapes it exactly
            // where it holds a value.
            None => Relation::of_mismatch(mine.verdict_rec(cx)),
        };
        match answer {
            Relation::Holds => {}
            Relation::Fails => {
                let exact = !finite(part);
                exceeds = Some(exceeds.unwrap_or(false) || exact);
            }
            Relation::Unknown => declined = true,
        }
    }
    match exceeds {
        Some(exact) => Defaults::Exceed { exact },
        None if declined => Defaults::Unknown,
        None => Defaults::Within,
    }
}

/// One label as `Φ` reads it: the values its key may hold, and whether the key
/// may be absent -- `T⊥` [Cas23, §4.1], where an optional field holds `⊥`.
#[derive(Clone, Debug)]
struct Slot {
    ty: Schema,
    absent: bool,
}

impl Slot {
    /// `self ≤ theirs` in `T⊥`, the label disjunct of [Cas23, (19)]. Absence
    /// the other slot does not allow is a value outside it [Cas23, §3.2.1],
    /// whatever the types say of each other.
    fn below(&self, theirs: &Slot, cx: &mut Cx<'_>) -> Relation {
        #[cfg(test)]
        let _crossing = super::goal_tests::goals::crossing();
        if self.absent && !theirs.absent {
            return Relation::Fails;
        }
        self.ty.is_subtype_rec(&theirs.ty, cx)
    }

    /// `self ∖ theirs` in `T⊥`, the narrowing `R(ℓ) ∧ not(B(ℓ))` of
    /// [Cas23, (13)], absent where this allows it and that does not, since
    /// `not` flips `⊥` [Cas23, §4.1], and whether it is that or holds more
    /// ([`Cx::split_past`]).
    fn without(&self, theirs: &Slot, cx: &Cx<'_>) -> (Slot, bool) {
        let (ty, exact) = cx.split_past(&self.ty, &theirs.ty);
        let absent = self.absent && !theirs.absent;
        (Slot { ty, absent }, exact)
    }

    /// Whether the two slots share no value, absence included: their meet in
    /// `T⊥` holds `⊥` where both allow it [Cas23, §4.1].
    fn apart(&self, theirs: &Slot, cx: &mut Cx<'_>) -> bool {
        if self.absent && theirs.absent {
            return false;
        }
        self.ty
            .shares_no_value_with_a_part_of_the_supertype(&theirs.ty, cx)
    }
}

/// A keyed map's labels in name order, and what a key of the `str` part no
/// label names reads: the clause there, or absence.
#[derive(Clone, Debug)]
struct Labels<'s> {
    named: Vec<(&'s str, Slot)>,
    rest: Option<Cow<'s, Schema>>,
}

impl<'s> Labels<'s> {
    /// The record as `Φ` reads it, a required field holding its type and an
    /// optional one its type or `⊥` [Cas23, §3.2].
    ///
    /// `None` where two fields share a name, which the frontend never builds and
    /// a label cannot hold twice.
    fn of(fields: &'s [Field], rest: Option<Cow<'s, Schema>>) -> Option<Self> {
        let mut named: Vec<(&'s str, Slot)> = fields
            .iter()
            .map(|field| {
                let slot = Slot {
                    ty: field.schema.clone(),
                    absent: !field.required,
                };
                (&*field.name, slot)
            })
            .collect();
        named.sort_by(|a, b| a.0.cmp(b.0));
        if named
            .windows(2)
            .any(|pair| matches!(pair, [(a, _), (b, _)] if a == b))
        {
            return None;
        }
        Some(Self { named, rest })
    }

    /// The slot a key of this name reads: its label's, or the `str` part's
    /// default where the record names none [Cas23, Def. 4.6].
    fn slot(&self, name: &str) -> Slot {
        let named = self
            .named
            .binary_search_by(|(label, _)| (*label).cmp(name))
            .ok()
            .and_then(|at| self.named.get(at));
        match named {
            Some((_, slot)) => slot.clone(),
            None => Slot {
                ty: self.rest.as_deref().map_or(Schema::Nothing, Schema::clone),
                absent: true,
            },
        }
    }

    /// The names either map labels, in order and once: the labels (18) ranges
    /// over [Cas23, (18)], cut to the two maps a step compares.
    fn names_with(&self, other: &Labels<'s>) -> Vec<&'s str> {
        let mut names: Vec<&'s str> = self
            .named
            .iter()
            .chain(&other.named)
            .map(|(name, _)| *name)
            .collect();
        names.sort_unstable();
        names.dedup();
        names
    }

    /// The same map with `name` read as `slot`.
    fn with(&self, name: &'s str, slot: Slot) -> Labels<'s> {
        let mut named = self.named.clone();
        match named.binary_search_by(|(label, _)| (*label).cmp(name)) {
            Ok(at) => {
                if let Some(entry) = named.get_mut(at) {
                    entry.1 = slot;
                }
            }
            Err(at) => named.insert(at, (name, slot)),
        }
        Labels {
            named,
            rest: self.rest.clone(),
        }
    }

    /// `Φ(R, [])`, the paper's `false` [Cas23, (18)] with the `R ≤ 0` of
    /// [Cas23, (17)] folded in: refuted where every key the map requires holds
    /// a value, proved where one holds none [Cas23, (11)].
    fn base_case(&self, cx: &mut Cx<'_>) -> Relation {
        #[cfg(test)]
        let _crossing = super::goal_tests::goals::crossing();
        let mut verdict = Verdict::Inhabited;
        for (_, slot) in &self.named {
            if slot.absent {
                continue;
            }
            match slot.ty.verdict_rec(cx) {
                Verdict::Empty => return Relation::Holds,
                Verdict::Unknown => verdict = Verdict::Unknown,
                Verdict::Inhabited => {}
            }
        }
        Relation::of_mismatch(verdict)
    }
}

/// A map of the union, read for `Φ`.
struct Branch<'s> {
    labels: Labels<'s>,
    defaults: Defaults,
}

/// `Φ(subject, branches)` in three values, as [Cas23, (22)] defines it.
///
/// Each conjunct a label asks is the paper's: covered where the label is below
/// the branch's or where the record narrowed there is below the rest. It
/// refutes where both refute, since the characterization is exact
/// [Cas23, Thm. 4.5], so the label's refutation stands on a value the narrowed
/// record holds and the rest's on that record having one outside them, and the
/// first conjunct that does not hold is the answer. Each branch narrowed by is
/// a level of the query's depth, as in the product rule.
fn phi(subject: &Labels<'_>, branches: &[Branch<'_>], cx: &mut Cx<'_>) -> Relation {
    #[cfg(test)]
    let _crossing = super::goal_tests::goals::crossing();
    if !spend(cx.budget) {
        return Relation::Unknown;
    }
    let mut refutes = true;
    let mut remaining = branches;
    let (branch, rest) = loop {
        let Some((branch, rest)) = remaining.split_first() else {
            let answer = subject.base_case(cx);
            return if refutes { answer } else { answer.proof_only() };
        };
        remaining = rest;
        match branch.defaults {
            Defaults::Within => {
                let apart = subject
                    .names_with(&branch.labels)
                    .into_iter()
                    .any(|name| subject.slot(name).apart(&branch.labels.slot(name), cx));
                if !apart {
                    break (branch, rest);
                }
            }
            Defaults::Exceed { exact } => refutes &= exact,
            Defaults::Unknown => refutes = false,
        }
    };
    let answer = 'labels: {
        for name in subject.names_with(&branch.labels) {
            let mine = subject.slot(name);
            let theirs = branch.labels.slot(name);
            let here = mine.below(&theirs, cx);
            if here == Relation::Holds {
                continue;
            }
            let (narrowed, exact) = mine.without(&theirs, cx);
            // A required key narrowed to no value empties the record
            // [Cas23, (11)], which
            // every union covers; asked here, for the one slot that moved,
            // rather than of every slot at every level.
            let covered = if !narrowed.absent && narrowed.ty.verdict_rec(cx).is_empty() {
                Relation::Holds
            } else {
                let narrowed = subject.with(name, narrowed);
                descending(cx.budget, Relation::Unknown, || phi(&narrowed, rest, cx))
            };
            let covered = if exact { covered } else { covered.proof_only() };
            match (here, covered) {
                (_, Relation::Holds) => {}
                (Relation::Fails, Relation::Fails) => break 'labels Relation::Fails,
                _ => break 'labels Relation::Unknown,
            }
        }
        Relation::Holds
    };
    if refutes { answer } else { answer.proof_only() }
}

/// Whether the attribute record `fa` is a subtype of `fb`: width and depth.
///
/// Every attribute the supertype declares must be one the subtype declares, and
/// no less narrowly. There is no class in it -- a record denotes every value
/// carrying its attributes, whatever the value is -- so a nominal question is a
/// conjunct of its own, and two records read off unrelated classes relate.
///
/// The rule is set inclusion read off the denotation, record containment
/// [Cas23, Lem. 2.3] with one record on each side, where an unnamed attribute
/// is unconstrained, an open record's default [Cas23, §3.2]. An attribute the
/// supertype does not name constrains nothing, and one it names constrains
/// every value of the subtype exactly when the subtype names it too, at least
/// as narrowly.
pub(super) fn attr_record_subtype(fa: &[Attribute], fb: &[Attribute], cx: &mut Cx<'_>) -> Relation {
    #[cfg(test)]
    let _crossing = super::goal_tests::goals::crossing();
    let order = Cell::new(None);
    let mut a_by_name = FieldCursor::over(fa, fb, &order);
    Relation::all(fb.iter().map(|b| {
        match a_by_name.named(&b.name) {
            // An attribute the supertype names and the subtype does not: the
            // subtype holds values without it, and those are outside the
            // supertype.
            None => Relation::Fails,
            Some(a) => a.schema.is_subtype_rec(&b.schema, cx),
        }
    }))
}

/// What a cursor finds by name: a record's field, or an attribute record's
/// attribute. The two lists are kept in name order alike and looked up alike;
/// what differs is what the caller reads off the entry it found.
pub(super) trait Named {
    /// The entry's name.
    fn name(&self) -> &str;
}

impl Named for Field {
    fn name(&self) -> &str {
        &self.name
    }
}

impl Named for Attribute {
    fn name(&self) -> &str {
        &self.name
    }
}

/// Whether a field list is in name order, which is what lets a cursor over it
/// move forward only.
pub(super) fn sorted_by_name<T: Named>(list: &[T]) -> bool {
    list.is_sorted_by(|one, two| one.name() <= two.name())
}

/// One walk over a field list, finding each name of another list as it passes.
///
/// Both lists are in name order, so a partner is found by moving forward: no
/// allocation, and one string compare per field passed. A name table would be
/// built and freed once per side per comparison, which is a fifth of the
/// repeating workload.
///
/// **Unique names are the caller's invariant**, and the order is what makes it
/// load-bearing here: two fields of one name would let the cursor answer with
/// whichever it reached first, and the `required` and width readings that
/// consume the answer would decide on a field the other shadows. The frontend
/// refuses a duplicate; the `debug_assert` names the dependency and catches a
/// malformed IR in debug rather than deciding on the wrong field.
pub(super) struct FieldCursor<'a, 'o, T> {
    fields: &'a [T],
    rest: &'a [T],
    /// The list this cursor is asked the names of, kept so the order can be
    /// read later rather than now.
    queries: &'a [T],
    /// Whether both lists are in name order, once that has been asked --
    /// shared with the sibling cursor over the same pair, which asks the
    /// identical question. `None` until a lookup misses, because until then
    /// nothing depends on the answer.
    order: &'o Cell<Option<bool>>,
}

impl<'a, 'o, T: Named> FieldCursor<'a, 'o, T> {
    /// A cursor over `fields`, to be asked for the names of `queries` in turn.
    ///
    /// Neither list is read for order here. The cursor never moves back, so a
    /// list out of order can make it look past a field that is behind it --
    /// but only into answering that the list does not carry the name, never
    /// into answering with the wrong field: names are unique, and the cursor
    /// stops on an *equal* name. So a lookup that finds something is right
    /// whatever the order is, and the order matters to a lookup that finds
    /// nothing. That is where it is read ([`missed`](Self::missed)), once, and
    /// through a cell the sibling cursor over the same pair shares -- each of
    /// the two needs *both* lists sorted, which is one question.
    fn over(
        fields: &'a [T],
        queries: &'a [T],
        order: &'o Cell<Option<bool>>,
    ) -> FieldCursor<'a, 'o, T> {
        debug_assert!(
            !sorted_by_name(fields)
                || fields
                    .windows(2)
                    .filter_map(|pair| Some((pair.first()?, pair.get(1)?)))
                    .all(|(one, two)| one.name() != two.name()),
            "record has duplicate field names; the frontend must reject them"
        );
        FieldCursor {
            fields,
            rest: fields,
            queries,
            order,
        }
    }

    /// The field called `name`.
    ///
    /// One *ordering* comparison per field the cursor passes, and one for the
    /// field it stops on: the walk forward and the test that the field it
    /// stopped on is the one wanted are the same question asked once, where a
    /// `take_while` on `<` followed by a `filter` on `==` asks the stopping
    /// field twice. Each of those is a string compare, which is a call.
    fn named(&mut self, name: &str) -> Option<&'a T> {
        if self.order.get() == Some(false) {
            return self.fields.iter().find(|field| field.name() == name);
        }
        while let Some((first, rest)) = self.rest.split_first() {
            match first.name().cmp(name) {
                core::cmp::Ordering::Less => self.rest = rest,
                core::cmp::Ordering::Equal => return Some(first),
                core::cmp::Ordering::Greater => break,
            }
        }
        self.missed(name)
    }

    /// The field called `name`, for a walk that reached no such name.
    ///
    /// The one answer the cursor cannot give without knowing the order, so the
    /// order is read here and nowhere else. Read once: both lists in order
    /// makes every later miss a real one, and either out of order puts this
    /// cursor and its sibling on the scan for the rest of the comparison.
    fn missed(&mut self, name: &str) -> Option<&'a T> {
        if self.order.get().is_some() {
            return None;
        }
        let ordered = sorted_by_name(self.fields) && sorted_by_name(self.queries);
        self.order.set(Some(ordered));
        if ordered {
            return None;
        }
        self.rest = self.fields;
        self.fields.iter().find(|field| field.name() == name)
    }
}

#[cfg(test)]
mod tests;
