//! What the tags of a refused value say of the records of a union.
//!
//! A tag is a key every record of a union pins to constants. The value's entry there
//! tells which record it is meant for, or that it is meant for none, whatever its
//! other entries hold, so the report is chosen by it ([`read_the_tags`]). It is read
//! only where the union has refused.

use std::cell::Cell;
use std::sync::Arc;

use pyo3::prelude::*;
use pyo3::types::{PyDict, PyString};
use valgebra_core::{Constraint, DefIx, Field, MapClause, PathSegment, Schema, Violation};

use super::record::{field_holds, missing_key, refused_by_each};
use super::{
    CLOSEST_BRANCH_PROBE_LIMIT, Frame, Refused, Unwritten, class_at, decided_quietly, is_fatal,
    made_by_type, record_fatal, reported_enough,
};
use crate::check::ctx::Ctx;
use crate::check::index::{in_its_records, pinned_to};
use crate::input::Value;

/// What a refused value's tags say of the records of a union.
pub(super) struct Tags {
    /// The position of the branch the report is at: the one whose records alone hold
    /// the value's entry at a key, or the first of the union where none does.
    pub(super) at: usize,
    /// Where no branch holds it, the failure at each key every one refuses.
    pub(super) report: Option<Vec<Violation>>,
    /// A bit for each probed branch that refuses the value at the tag, whose own
    /// failures say nothing more of it.
    pub(super) refused_there: u64,
}

/// Read a refused value's tags, the keys every record of the union pins to
/// constants, or `None` where they tell nothing: the value is no dict, a record
/// leaves each key free, or two branches hold the entry. The records are those
/// the branches' dicts are in ([`Records`]), so a union written as a union of
/// unions, by name or not, reads as the one union it is.
///
/// Where one branch alone holds the entry, every other refuses it whatever the
/// rest of the value holds, so that one is the only branch the value can be made a
/// member of, and its failures are the ones to report, however many fields
/// another admitted. A branch that is a union reads the tag again among its own.
/// The design reference is `pydantic-core`'s tagged union, which reports the
/// branch its tag selects and no other, and flattens a tagged union inside
/// another. A key one record leaves free names nothing: a value carrying another
/// constant may be meant for the record that reads it as any value.
///
/// Where none holds it, the entry alone refuses the value. The least field type a
/// union of records keeps at a key is the union of its records' fields there
/// [Cas23, (14)], so the union is inside the record that holds the key under all
/// their constants, and a value outside that record is told so: one failure naming
/// the constants, where a record's own report would hold the value to fields no tag
/// of its chose. A key the value leaves out is outside it too where every record
/// requires the key. Each such key is a failure of its own, and all are reported.
///
/// A mapping, as `dict[str, int]` is, pins no key and keeps at each the values of the
/// clauses that claim it, and a meet keeps no more than each of its members, so both are
/// asked of the entry too ([`Keeps`]). Beside a branch that may hold a dict outside every
/// record, or a mapping its kind does not answer for, a key names a branch or tells
/// nothing, and that branch stands beside the one named.
///
/// Read off the members rather than off a [`TaggedPlan`](crate::check::index::TaggedPlan),
/// which a union holds only where it is three records or more and nothing else, and
/// asked only once the union has refused, so a member pays nothing for it. The walk
/// asks the constants, so a constant of any type names its record. A document is built
/// before it is explained, so the value is a Python one.
#[inline(never)]
pub(super) fn read_the_tags(
    members: &[Schema],
    refused: &[(usize, Refused<'_>)],
    value: &Value<'_, '_>,
    frame: &mut Frame<'_, '_>,
) -> Option<Tags> {
    let ctx = frame.ctx;
    let Value::Py(object) = value else {
        return None;
    };
    let dict = object.cast::<PyDict>().ok()?;
    // The level the record's own walk opens, as its deciding pass held it, and
    // the one its field's constant is asked at: with none free no constant
    // answers, and the record's own walk reports the bound.
    let _level = ctx.descend()?;
    if !ctx.room_to_descend() {
        return None;
    }
    let records = Records::of_the_branches(members, refused, value, ctx);
    // The one record of a union is explained whatever its tag says, so the tag is not looked
    // up. A rule over one refuses at the union's own location, where the tag tells which
    // branch was meant.
    let is_lone = records.alone + records.held.len() == 1;
    if is_lone && records.held.is_empty() {
        return None;
    }
    let mut outside = Vec::new();
    for key in records.tags() {
        #[cfg(test)]
        super::taken::note(super::taken::Reading::TagLookup);
        // A lookup that raises tells nothing of the key, and a fatal signal it raised
        // unwinds the walk.
        let entry = match dict.get_item(&**key) {
            Ok(entry) => entry,
            Err(err) => {
                if is_fatal(&err, dict.py()) {
                    record_fatal(err, ctx);
                }
                continue;
            }
        };
        let mut kept = Vec::new();
        match records.holder_of(key, entry.as_ref(), &mut kept) {
            // An absent key names no record, though one alone may leave it out.
            Some(Holder::Branch { at, stands }) if entry.is_some() => {
                return Some(Tags {
                    at,
                    report: None,
                    refused_there: !stands,
                });
            }
            Some(Holder::NoBranch) => outside.push((key, entry, kept)),
            _ => {}
        }
    }
    // The theorem is of a union below the records [Cas23, (14)], and one of them alone tells
    // the rest of what refuses the value too.
    if is_lone || outside.is_empty() || ctx.state.signals.fatal_seen.get() {
        return None;
    }
    let mut report = Vec::new();
    let mut explaining = Frame::new(&mut *frame.path, &mut report, ctx);
    for (key, entry, mut kept) in outside {
        if reported_enough(&explaining) {
            break;
        }
        let Some(tag) = entry else {
            explaining.out.push(missing_key(explaining.path, key));
            continue;
        };
        // Each type once, in the order a union of them holds.
        kept.sort_unstable();
        kept.dedup();
        explaining.path.push(PathSegment::Key(Arc::clone(key)));
        refused_by_each(&kept, &Value::Py(&tag), &mut explaining);
        explaining.path.pop();
    }
    Some(Tags {
        at: 0,
        report: Some(report),
        refused_there: u64::MAX,
    })
}

/// Which branch of a union holds a value's entry at a key.
enum Holder {
    /// None: every one refuses it.
    NoBranch,
    /// The one at `at` alone, beside a bit for each probed branch whose kind does not
    /// answer for the entry.
    Branch { at: usize, stands: u64 },
}

/// What a set of dicts keeps at a key, asked of a value's entry there: the least field type
/// it keeps, its projection on the key [Cas23, (14)]. In order: a union keeps the greatest
/// of what its members do, and a meet no more than the least.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Keeps {
    /// No set the entry is in.
    Others,
    /// A set that may hold the entry: its kind does not answer.
    Unanswered,
    /// A set that holds the entry.
    TheEntry,
    /// What a record leaves free: a value may be meant for it whatever its entry.
    Free,
}

/// One of the sets the dicts of a branch, or of a member of a meet, are in, beside the
/// position of that branch or member.
type Held<'s> = (usize, Part<'s>);

/// A set the dicts of a branch are in.
enum Part<'s> {
    /// A record, or a mapping, which names no field.
    Dicts(&'s [Field], &'s [MapClause]),
    /// A meet, as the sets the dicts of each of its members are in.
    Meet(Vec<Held<'s>>),
    /// Every dict there is.
    Every,
}

/// What a branch of a union is in.
enum Branch<'p, 's> {
    /// One record or mapping, which it often is itself.
    Alone(&'s [Field], &'s [MapClause]),
    /// Those its schema was read to hold.
    Read(&'p [Held<'s>]),
}

/// The bit of the branch at `at`, or none past the probe.
fn bit(at: usize) -> u64 {
    u32::try_from(at)
        .ok()
        .and_then(|at| 1_u64.checked_shl(at))
        .unwrap_or(0)
}

/// The definitions one report unfolds to read the records of a union
/// ([`Records`]).
///
/// **This bound is cost.** A definition is unfolded again for each branch that names
/// it, so a union of a hundred names of unions of a hundred would unfold ten
/// thousand for a report. Past it the branch is one that may hold a dict outside
/// every record, and the report is chosen as with no tag.
pub(super) const DEFINITIONS_UNFOLDED: usize = 256;

/// The records and mappings the dicts of a union's branches are in, read of a refused
/// `value`, each beside the position of its branch.
///
/// A rule, a definition and a union inside another add no dict to what their records hold:
/// a definition is its body, and the records of a union are those of its branches
/// [FCB08, Def. 4.1]. The dicts of a meet are in each of its members. A definition met inside
/// its own body adds none, its set being the least one its body holds.
struct Records<'v, 'py, 's> {
    value: &'v Value<'v, 'py>,
    ctx: Ctx<'s>,
    /// The union's branches. One that is a record itself is asked where it stands.
    members: &'s [Schema],
    /// How many of them are.
    alone: usize,
    /// What the others are in.
    held: Vec<Held<'s>>,
    /// The definitions the union being read has unfolded, whose dicts it holds.
    unfolded: Vec<DefIx>,
    /// The unfoldings left to the report.
    left: Cell<usize>,
}

impl<'v, 'py, 's> Records<'v, 'py, 's> {
    /// The records of `members`, a union's, whose `refused` branches were walked.
    fn of_the_branches(
        members: &'s [Schema],
        refused: &[(usize, Refused<'_>)],
        value: &'v Value<'v, 'py>,
        ctx: Ctx<'s>,
    ) -> Self {
        let mut records = Self {
            value,
            ctx,
            members,
            alone: 0,
            held: Vec::new(),
            unfolded: Vec::new(),
            left: Cell::new(DEFINITIONS_UNFOLDED),
        };
        for (at, branch) in members.iter().enumerate() {
            if let Schema::KeyedMap { .. } = branch {
                records.alone += 1;
                continue;
            }
            if let Some((fields, clauses)) = records.the_record_met(branch) {
                #[cfg(test)]
                super::taken::note(super::taken::Reading::MetRecord);
                records.held.push((at, Part::Dicts(fields, clauses)));
                continue;
            }
            // One inside the probe and not walked was refused by its kind, unless it is a
            // record its class refused.
            if at < CLOSEST_BRANCH_PROBE_LIMIT
                && !holds_a_record(branch)
                && !refused.iter().any(|(walked, _)| *walked == at)
            {
                continue;
            }
            records.unfolded.clear();
            records.read(at, branch);
        }
        records
    }

    /// The branches that may hold a dict, in the union's order.
    fn branches(&self) -> impl Iterator<Item = (usize, Branch<'_, 's>)> {
        let mut read = by_member(&self.held).peekable();
        let members = self.members.iter().enumerate();
        members.filter_map(move |(at, member)| {
            if let Schema::KeyedMap { fields, defaults } = member {
                return Some((at, Branch::Alone(fields, defaults)));
            }
            let parts = read.next_if(|parts| parts.first().is_some_and(|(of, _)| *of == at))?;
            if let [(_, Part::Dicts(fields, clauses))] = parts {
                return Some((at, Branch::Alone(fields, clauses)));
            }
            Some((at, Branch::Read(parts)))
        })
    }

    /// The one record with a key pinned among the members of a meet of records and mappings,
    /// which tells the meet's tags alone ([`read_a_meet`](Self::read_a_meet)).
    fn the_record_met(&self, branch: &'s Schema) -> Option<(&'s [Field], &'s [MapClause])> {
        let Schema::Intersection(members) = branch else {
            return None;
        };
        let mut told = None;
        for member in members.iter() {
            let Schema::KeyedMap { fields, defaults } = member else {
                return None;
            };
            let tells = pins(fields, self.ctx).next().is_some();
            if tells && told.replace((&**fields, &**defaults)).is_some() {
                return None;
            }
        }
        told
    }

    /// The keys a tag of the union is among, in order. A record with a key pinned tells no
    /// other, so the first there is names them all. A closed one that pins none leaves every
    /// key free, and names none. Where there are only meets, whose members may each pin
    /// their own, they are the keys of every one.
    fn tags(&self) -> impl Iterator<Item = &'s Arc<str>> + use<'s> {
        let ctx = self.ctx;
        let record = self.branches().find_map(|(_, branch)| match branch {
            Branch::Alone(fields, clauses) => {
                let is_closed = !fields.is_empty() && clauses.is_empty();
                (is_closed || pins(fields, ctx).next().is_some()).then_some(fields)
            }
            Branch::Read(parts) => parts.iter().find_map(|(_, part)| {
                let Part::Dicts(fields, _) = part else {
                    return None;
                };
                pins(fields, ctx).next().map(|_| *fields)
            }),
        });
        let mut met = Vec::new();
        if record.is_none() {
            pinned_in_meets(&self.held, ctx, &mut met);
            met.sort_unstable();
            met.dedup();
        }
        let own = record.into_iter().flat_map(move |fields| pins(fields, ctx));
        own.chain(met)
    }

    /// Whether each of `parts` is told by its own records, which pin a key.
    fn are_records(&self, parts: &[Held<'s>]) -> bool {
        parts.iter().all(|(_, part)| match part {
            Part::Dicts(fields, _) => pins(fields, self.ctx).next().is_some(),
            Part::Meet(met) => by_member(met).any(|parts| self.are_records(parts)),
            Part::Every => false,
        })
    }

    /// Which branch holds `entry` at the key `name`, the projection of each
    /// [Cas23, (14)] asked of it, or `None` where the key tells nothing: a record leaves it
    /// free, two branches hold the entry, or none does beside one its kind does not answer
    /// for. Where none does, `kept` is what they keep there.
    fn holder_of(
        &self,
        name: &str,
        entry: Option<&Bound<'_, PyAny>>,
        kept: &mut Vec<&'s Schema>,
    ) -> Option<Holder> {
        let (mut holder, mut stands, mut is_answered) = (None, 0, true);
        for (at, branch) in self.branches() {
            let keeps = match branch {
                Branch::Alone(fields, clauses) => {
                    self.kept_by_a_dict(fields, clauses, name, entry, kept)
                }
                Branch::Read(parts) => self.kept_by_a_union(parts, name, entry, kept),
            };
            match keeps {
                Keeps::Others => {}
                Keeps::Unanswered => {
                    is_answered = false;
                    stands |= bit(at);
                }
                Keeps::TheEntry if holder.is_none() => holder = Some(at),
                Keeps::TheEntry | Keeps::Free => return None,
            }
        }
        if let Some(at) = holder {
            return Some(Holder::Branch { at, stands });
        }
        if !is_answered {
            return None;
        }
        for (_, branch) in self.branches() {
            match branch {
                Branch::Alone(fields, _) => kept.extend(self.constants_at(fields, name)),
                Branch::Read(parts) => self.add_the_constants(parts, name, kept),
            }
        }
        // A union of empty meets may keep nothing there, and no type is the one to name.
        (!kept.is_empty()).then_some(Holder::NoBranch)
    }

    /// What the union of `parts` keeps at the key `name`, the union of what each does
    /// [Cas23, (14)]. The types of clauses and meets are added to `kept`, and the constants
    /// of fields once the union is known to refuse the entry
    /// ([`add_the_constants`](Self::add_the_constants)).
    fn kept_by_a_union(
        &self,
        parts: &[Held<'s>],
        name: &str,
        entry: Option<&Bound<'_, PyAny>>,
        kept: &mut Vec<&'s Schema>,
    ) -> Keeps {
        let mut keeps = Keeps::Others;
        for (_, part) in parts {
            keeps = keeps.max(match part {
                Part::Dicts(fields, clauses) => {
                    self.kept_by_a_dict(fields, clauses, name, entry, kept)
                }
                Part::Meet(met) => self.kept_by_a_meet(met, name, entry, kept),
                Part::Every => Keeps::Unanswered,
            });
        }
        keeps
    }

    /// What a meet keeps at the key `name`: no more than each member does, a set being
    /// below the record that holds the key under its projection there [Cas23, (14)]. The
    /// first that refuses the entry refuses it for the meet, and what that one keeps is
    /// left in `kept`.
    fn kept_by_a_meet(
        &self,
        met: &[Held<'s>],
        name: &str,
        entry: Option<&Bound<'_, PyAny>>,
        kept: &mut Vec<&'s Schema>,
    ) -> Keeps {
        let before = kept.len();
        let mut keeps = Keeps::Free;
        for parts in by_member(met) {
            kept.truncate(before);
            keeps = keeps.min(self.kept_by_a_union(parts, name, entry, kept));
            if keeps == Keeps::Others {
                self.add_the_constants(parts, name, kept);
                break;
            }
        }
        keeps
    }

    /// Add to `kept` the constants the records among `parts` pin the key `name` to.
    fn add_the_constants(&self, parts: &[Held<'s>], name: &str, kept: &mut Vec<&'s Schema>) {
        for (_, part) in parts {
            if let Part::Dicts(fields, _) = part {
                kept.extend(self.constants_at(fields, name));
            }
        }
    }

    /// The constants the record of `fields` pins the key `name` to, or none.
    fn constants_at(&self, fields: &'s [Field], name: &str) -> &'s [Schema] {
        let field = fields.iter().find(|field| &*field.name == name);
        field
            .and_then(|field| pinned(&field.schema, self.ctx))
            .unwrap_or_default()
    }

    /// What the dicts of `fields` and `clauses` keep at the key `name`: the constants a field
    /// pins it to, or the values of the clauses that claim it, which are added to `kept`
    /// [Cas23, (14)]. An absent entry is held by a record that may leave the key out, and by
    /// a mapping.
    ///
    /// A record that pins no key and does not name this one tells it as a mapping does
    /// where a clause claims it and refuses the entry. One that forbids the key tells
    /// nothing: the value may be meant for it without the key.
    fn kept_by_a_dict(
        &self,
        fields: &'s [Field],
        clauses: &'s [MapClause],
        name: &str,
        entry: Option<&Bound<'_, PyAny>>,
        kept: &mut Vec<&'s Schema>,
    ) -> Keeps {
        if let Some(field) = fields.iter().find(|field| &*field.name == name) {
            let Some(constants) = pinned(&field.schema, self.ctx) else {
                return Keeps::Free;
            };
            let holds = entry.map_or(!field.required, |tag| {
                constants.iter().any(|constant| {
                    let mut unwritten = Unwritten::default();
                    let frame = &mut unwritten.frame(self.ctx);
                    field_holds(constant, &Value::Py(tag), true, frame)
                })
            });
            return if holds {
                Keeps::TheEntry
            } else {
                Keeps::Others
            };
        }
        let before = kept.len();
        let holds = entry.map_or(Some(true), |tag| self.claimed(clauses, name, tag, kept));
        if !fields.is_empty() {
            let is_told = holds == Some(false) && kept.len() > before;
            return if is_told && pins(fields, self.ctx).next().is_none() {
                Keeps::Others
            } else {
                Keeps::Free
            };
        }
        match holds {
            Some(false) => Keeps::Others,
            Some(true) => Keeps::TheEntry,
            None => Keeps::Unanswered,
        }
    }

    /// Hold what the dicts of `branch` are in, or nothing where the value is refused
    /// whatever its entries are.
    fn read(&mut self, at: usize, branch: &'s Schema) {
        if let Schema::KeyedMap { fields, defaults } = branch {
            self.held.push((at, Part::Dicts(fields, defaults)));
            return;
        }
        let Some(_level) = self.ctx.descend() else {
            self.held.push((at, Part::Every));
            return;
        };
        match branch {
            Schema::Union(members) => members.iter().for_each(|member| self.read(at, member)),
            Schema::Refine { base, .. } => self.read(at, base),
            Schema::Intersection(members) => self.read_a_meet(at, members),
            Schema::Ref(id) if self.unfolded.contains(id) => {}
            Schema::Ref(id) => {
                self.unfolded.push(*id);
                match self.body_of(*id) {
                    Some(body) => self.read(at, body),
                    None => self.held.push((at, Part::Every)),
                }
            }
            _ if self.by_its_kind(branch, self.value) == Some(false) => {}
            _ => self.held.push((at, Part::Every)),
        }
    }

    /// Hold the members of a meet, whose dicts are in each. Those that are records with a
    /// key pinned tell the meet's tags, and the others are held only where none is: a
    /// mapping would tell of a key that is no tag of theirs. A member that refuses the value
    /// whatever its entries are, as a class does, refuses it for the meet, and is told by the
    /// branch the records' tag names.
    ///
    /// Each member is read as if alone: a definition one unfolds holds more dicts than the
    /// meet does, so the next to name it unfolds it again.
    fn read_a_meet(&mut self, at: usize, members: &'s [Schema]) {
        let (held, unfolded) = (self.held.len(), self.unfolded.len());
        let (mut is_refused, mut is_told) = (false, false);
        for (one, member) in members.iter().enumerate() {
            let from = self.held.len();
            self.read(one, member);
            self.unfolded.truncate(unfolded);
            let parts = self.held.get(from..).unwrap_or_default();
            is_refused |= parts.is_empty();
            let is_every = parts.iter().all(|(_, part)| matches!(part, Part::Every));
            let tells = !is_every && self.are_records(parts);
            if tells && !is_told {
                self.held.drain(held..from);
                is_told = true;
            } else if is_every || is_told && !tells {
                self.held.truncate(from);
            }
        }
        let met = self.held.split_off(held);
        if is_refused && !is_told {
            return;
        }
        // A set of every dict tells no key.
        let part = if met.is_empty() {
            Part::Every
        } else {
            Part::Meet(met)
        };
        self.held.push((at, part));
    }

    /// The body of the definition `id`, or `None` once the report has unfolded all it may.
    fn body_of(&self, id: DefIx) -> Option<&'s Schema> {
        self.left.set(self.left.get().checked_sub(1)?);
        self.ctx.defs.get(id.get())
    }

    /// What `schema` answers of `value` by its kind, or `None` where it would take a walk of
    /// the value or a caller's code: a metaclass whose instance test is code has run it
    /// once. One member of a union that holds the value decides it, and one of a meet that
    /// does not [FCB08, Def. 4.1].
    fn by_its_kind(&self, schema: &'s Schema, value: &Value<'_, '_>) -> Option<bool> {
        let _level = self.ctx.descend()?;
        match schema {
            Schema::Union(members) | Schema::Intersection(members) => {
                let decides = matches!(schema, Schema::Union(_));
                let mut answer = Some(!decides);
                for member in members.iter() {
                    match self.by_its_kind(member, value) {
                        Some(holds) if holds == decides => return Some(decides),
                        Some(_) => {}
                        None => answer = None,
                    }
                }
                answer
            }
            Schema::Refine { base, .. } => self.by_its_kind(base, value).filter(|holds| !holds),
            Schema::Complement(inner) => self.by_its_kind(inner, value).map(|holds| !holds),
            Schema::Ref(id) => self.by_its_kind(self.body_of(*id)?, value),
            Schema::Instance(index)
                if !class_at(self.ctx, *index, value.py()).is_some_and(made_by_type) =>
            {
                None
            }
            _ => decided_quietly(schema, value, self.ctx),
        }
    }

    /// Whether some of `clauses` claims the key `name` and holds `entry`, by its kind, the
    /// values of those that claim it added to `kept`, a union as its members.
    fn claimed(
        &self,
        clauses: &'s [MapClause],
        name: &str,
        entry: &Bound<'_, PyAny>,
        kept: &mut Vec<&'s Schema>,
    ) -> Option<bool> {
        let key = PyString::new(entry.py(), name).into_any();
        let mut answer = Some(false);
        for clause in clauses {
            match self.by_its_kind(&clause.key, &Value::Py(&key)) {
                Some(false) => {}
                Some(true) => {
                    match &clause.value {
                        Schema::Union(members) => kept.extend(members.iter()),
                        value => kept.push(value),
                    }
                    match self.by_its_kind(&clause.value, &Value::Py(entry)) {
                        Some(false) => {}
                        Some(true) => return Some(true),
                        None => answer = None,
                    }
                }
                None => answer = None,
            }
        }
        answer
    }
}

/// Whether every value of `branch` is one of a record's: it is a record, or a
/// rule or a meet over one.
fn holds_a_record(branch: &Schema) -> bool {
    in_its_records(branch, &mut |_| Some(())).is_some()
}

/// The parts of each member of a union or a meet, in its order.
fn by_member<'p, 's>(parts: &'p [Held<'s>]) -> impl Iterator<Item = &'p [Held<'s>]> {
    parts.chunk_by(|one, next| one.0 == next.0)
}

/// Add to `keys` those the records of `parts` pin.
fn pinned_in_meets<'s>(parts: &[Held<'s>], ctx: Ctx<'s>, keys: &mut Vec<&'s Arc<str>>) {
    for (_, part) in parts {
        match part {
            Part::Dicts(fields, _) => keys.extend(pins(fields, ctx)),
            Part::Meet(met) => pinned_in_meets(met, ctx, keys),
            Part::Every => {}
        }
    }
}

/// The keys a record of `fields` pins to constants.
fn pins<'s>(fields: &'s [Field], ctx: Ctx<'s>) -> impl Iterator<Item = &'s Arc<str>> {
    let is_pinned = move |field: &&Field| pinned(&field.schema, ctx).is_some();
    fields.iter().filter(is_pinned).map(|field| &field.name)
}

/// The constants a field's value is one of, where its schema pins it to some:
/// literals, `None`, which is a set of one value as a literal is, and `str`s under
/// a pattern that lists its words ([`pinned_to`]).
fn pinned<'s>(schema: &'s Schema, ctx: Ctx<'_>) -> Option<&'s [Schema]> {
    pinned_to(schema, &|one| match one {
        Schema::Literal(_) | Schema::NoneType => true,
        Schema::Refine { base, constraints } => match (base.as_ref(), &constraints[..]) {
            (Schema::Str, [Constraint::Regex(pattern)]) => ctx
                .index
                .regexes
                .get(&(pattern.as_ptr() as usize))
                .is_some_and(|program| program.holds_its_words()),
            _ => false,
        },
        _ => false,
    })
}
