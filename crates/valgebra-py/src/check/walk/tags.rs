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
    /// the value's entry at a key, or the first of them all where none does.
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
/// clauses that claim it, so it is asked of the entry too ([`Records::kept_by`]). Beside a branch that
/// may hold a dict outside every record, or a mapping its kind does not answer for, a
/// key names a branch or tells nothing, and that branch stands beside the one named.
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
    let first = records.held.first()?.0;
    let is_lone = records.held.last()?.0 == first;
    // The one record of a union is explained whatever its tag says. A rule over one refuses
    // at the union's own location, where the tag tells which branch was meant.
    if is_lone && matches!(members.get(first), Some(Schema::KeyedMap { .. })) {
        return None;
    }
    // Every record pins a tag, so any one of them names them all.
    let leading = records
        .held
        .iter()
        .find(|(_, one)| mapping(one).is_none())?;
    let mut outside: Vec<(&Arc<str>, Option<Bound<'_, PyAny>>)> = Vec::new();
    let named = in_its_records(leading.1, &mut |fields| {
        fields
            .iter()
            .filter(|field| pinned(&field.schema, ctx).is_some())
            .find_map(|key| {
                // A lookup that raises tells nothing of the key, and a fatal
                // signal it raised unwinds the walk.
                let entry = match dict.get_item(&*key.name) {
                    Ok(entry) => entry,
                    Err(err) => {
                        if is_fatal(&err, dict.py()) {
                            record_fatal(err, ctx);
                        }
                        return None;
                    }
                };
                match records.holder_of(&key.name, entry.as_ref())? {
                    // An absent key names no record, though one alone may leave it out.
                    Holder::Branch { at, unanswered } => entry.and(Some((at, unanswered))),
                    Holder::NoBranch => {
                        // Two records of one meet may each pin the key.
                        if outside.iter().all(|(told, _)| *told != &key.name) {
                            outside.push((&key.name, entry));
                        }
                        None
                    }
                }
            })
    });
    if let Some((at, unanswered)) = named {
        return Some(Tags {
            at,
            report: None,
            refused_there: records.whole & !unanswered,
        });
    }
    // The theorem is of a union below the records [Cas23, (14)], and a lone branch of them
    // tells it itself.
    if is_lone || !records.are_all || outside.is_empty() || ctx.state.signals.fatal_seen.get() {
        return None;
    }
    let mut report = Vec::new();
    let mut explaining = Frame::new(&mut *frame.path, &mut report, ctx);
    for (key, entry) in outside {
        if reported_enough(&explaining) {
            break;
        }
        let Some(tag) = entry else {
            explaining.out.push(missing_key(explaining.path, key));
            continue;
        };
        explaining.path.push(PathSegment::Key(Arc::clone(key)));
        let kept = records.kept_at(key, tag.py());
        refused_by_each(&kept, &Value::Py(&tag), &mut explaining);
        explaining.path.pop();
    }
    Some(Tags {
        at: first,
        report: Some(report),
        refused_there: records.whole,
    })
}

/// Which branch of a union holds a value's entry at a key.
enum Holder {
    /// None: every record refuses it.
    NoBranch,
    /// The one at `at` alone, beside a bit for each probed branch that holds a mapping
    /// its kind does not answer for.
    Branch { at: usize, unanswered: u64 },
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

/// The records the dicts of a union's branches are in, read of a refused `value`,
/// each beside the position of its branch.
///
/// A rule, a meet, a definition and a union inside another add no dict to what their
/// records hold: `R & P` is inside `R`, a definition is its body, and the records of a
/// union are those of its branches [FCB08, Def. 4.1]. A definition met inside its own
/// body adds none, its set being the least one its body holds.
struct Records<'v, 'py, 's> {
    value: &'v Value<'v, 'py>,
    ctx: Ctx<'s>,
    held: Vec<(usize, &'s Schema)>,
    /// A bit for each probed branch whose every dict is in the records held of it.
    whole: u64,
    /// Whether every branch is so.
    are_all: bool,
    /// The definitions the branch being read has unfolded.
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
            held: Vec::with_capacity(members.len()),
            whole: 0,
            are_all: true,
            unfolded: Vec::new(),
            left: Cell::new(DEFINITIONS_UNFOLDED),
        };
        // The refused branches are in the union's order, each asked of once.
        let mut walked = refused.iter().map(|(at, _)| *at).peekable();
        for (at, branch) in members.iter().enumerate() {
            // One inside the probe and not walked was refused by its kind, unless it is a
            // record its class refused.
            if walked.next_if_eq(&at).is_none()
                && at < CLOSEST_BRANCH_PROBE_LIMIT
                && !holds_a_record(branch)
            {
                continue;
            }
            if records.hold_the_dicts_of(at, branch) {
                records.whole |= bit(at);
            } else {
                records.are_all = false;
            }
        }
        records
    }

    /// Which branch's records hold `entry` at the key `name`, the projection of each
    /// [Cas23, (14)] asked of it, or `None` where the key tells nothing: a record leaves it free, two branches hold the entry, or none does beside a
    /// mapping its kind does not answer for. An absent entry is held by a record that may
    /// leave the key out, and by every mapping.
    fn holder_of(&self, name: &str, entry: Option<&Bound<'_, PyAny>>) -> Option<Holder> {
        let mut holder = None;
        let (mut unanswered, mut is_answered) = (0, true);
        for (at, record) in &self.held {
            let holds = if let Some(clauses) = mapping(record) {
                let held = entry.map_or(Some(true), |tag| self.kept_by(clauses, name, tag));
                if held.is_none() {
                    unanswered |= bit(*at);
                    is_answered = false;
                }
                held == Some(true)
            } else {
                let (constants, required) = pinned_at(record, name, self.ctx)?;
                entry.map_or(!required, |tag| {
                    constants.iter().any(|constant| {
                        let mut unwritten = Unwritten::default();
                        let frame = &mut unwritten.frame(self.ctx);
                        field_holds(constant, &Value::Py(tag), true, frame)
                    })
                })
            };
            if holds && holder.replace(*at).is_some_and(|held| held != *at) {
                return None;
            }
        }
        match holder {
            Some(at) => Some(Holder::Branch { at, unanswered }),
            None => is_answered.then_some(Holder::NoBranch),
        }
    }

    /// The types the records keep at the key `name`, whose union is what theirs keeps there
    /// [Cas23, (14)], each once and in the order a union of them holds.
    fn kept_at(&self, name: &str, py: Python<'_>) -> Vec<&'s Schema> {
        let mut kept = Vec::new();
        for (_, record) in &self.held {
            if let Some(clauses) = mapping(record) {
                self.claimed(clauses, name, py, &mut kept);
            } else if let Some((constants, _)) = pinned_at(record, name, self.ctx) {
                kept.extend(constants);
            }
        }
        kept.sort_unstable();
        kept.dedup();
        kept
    }

    /// Hold the records the dicts of the branch at `at` are in, and answer whether every one
    /// is in them. A union that holds some outside holds its records all the same.
    fn hold_the_dicts_of(&mut self, at: usize, branch: &'s Schema) -> bool {
        if matches!(branch, Schema::KeyedMap { .. }) {
            self.held.push((at, branch));
            return true;
        }
        self.unfolded.clear();
        self.read(at, branch)
    }

    fn read(&mut self, at: usize, branch: &'s Schema) -> bool {
        let ctx = self.ctx;
        let mut pins_a_key = |fields: &'s [Field]| {
            let pins = |field: &Field| pinned(&field.schema, ctx).is_some();
            fields.iter().any(pins).then_some(())
        };
        if matches!(branch, Schema::KeyedMap { .. })
            || in_its_records(branch, &mut pins_a_key).is_some()
        {
            self.held.push((at, branch));
            return true;
        }
        let Some(_level) = ctx.descend() else {
            return false;
        };
        match branch {
            Schema::Union(members) => {
                let mut are_all = true;
                for member in members.iter() {
                    are_all &= self.read(at, member);
                }
                are_all
            }
            Schema::Refine { base, .. } => self.read(at, base),
            Schema::Intersection(members) => self.read_a_meet(at, members),
            Schema::Ref(id) if self.unfolded.contains(id) => true,
            Schema::Ref(id) => {
                self.unfolded.push(*id);
                self.body_of(*id).is_some_and(|body| self.read(at, body))
            }
            // Refused by its kind, whatever the entries of the dict are.
            _ => self.by_its_kind(branch, self.value) == Some(false),
        }
    }

    /// Hold the records of the first member whose dicts are all in them, which are the
    /// meet's too, or none. A mapping met with a union of records, as `dict[str, Any]` is,
    /// pins no key of theirs, so it is read after them.
    fn read_a_meet(&mut self, at: usize, members: &'s [Schema]) -> bool {
        let is_plain = |member: &&Schema| matches!(member, Schema::KeyedMap { .. });
        let (plain, other): (Vec<_>, Vec<_>) = members.iter().partition(is_plain);
        let (held, unfolded) = (self.held.len(), self.unfolded.len());
        other.into_iter().chain(plain).any(|member| {
            let is_whole = self.read(at, member);
            if !is_whole {
                self.held.truncate(held);
                self.unfolded.truncate(unfolded);
            }
            is_whole
        })
    }

    /// The body of the definition `id`, or `None` once the report has unfolded all it may.
    fn body_of(&self, id: DefIx) -> Option<&'s Schema> {
        self.left.set(self.left.get().checked_sub(1)?);
        self.ctx.defs.get(id.get())
    }

    /// What `schema` answers of `value` by its kind, or `None` where it would take a walk of the
    /// value or a caller's code: a metaclass whose instance test is code has run it once.
    fn by_its_kind(&self, schema: &'s Schema, value: &Value<'_, '_>) -> Option<bool> {
        match schema {
            Schema::Union(members) => {
                let mut answer = Some(false);
                for member in members.iter() {
                    match self.by_its_kind(member, value) {
                        Some(false) => {}
                        Some(true) => return Some(true),
                        None => answer = None,
                    }
                }
                answer
            }
            Schema::Ref(id) => self.by_its_kind(self.body_of(*id)?, value),
            Schema::Instance(index)
                if !class_at(self.ctx, *index, value.py()).is_some_and(made_by_type) =>
            {
                None
            }
            _ => decided_quietly(schema, value, self.ctx),
        }
    }

    /// Whether a mapping of `clauses` holds `entry` at the key `name`, by its kind: some
    /// clause claims the key and holds the value.
    fn kept_by(
        &self,
        clauses: &'s [MapClause],
        name: &str,
        entry: &Bound<'_, PyAny>,
    ) -> Option<bool> {
        let key = PyString::new(entry.py(), name).into_any();
        let mut answer = Some(false);
        for clause in clauses {
            match self.by_its_kind(&clause.key, &Value::Py(&key)) {
                Some(false) => {}
                Some(true) => match self.by_its_kind(&clause.value, &Value::Py(entry)) {
                    Some(false) => {}
                    Some(true) => return Some(true),
                    None => answer = None,
                },
                None => answer = None,
            }
        }
        answer
    }

    /// Add to `kept` the values of the `clauses` that claim the key `name`, a union as its
    /// members.
    fn claimed(
        &self,
        clauses: &'s [MapClause],
        name: &str,
        py: Python<'_>,
        kept: &mut Vec<&'s Schema>,
    ) {
        let key = PyString::new(py, name).into_any();
        for clause in clauses {
            if self.by_its_kind(&clause.key, &Value::Py(&key)) == Some(true) {
                match &clause.value {
                    Schema::Union(members) => kept.extend(members.iter()),
                    value => kept.push(value),
                }
            }
        }
    }
}

/// The clauses of a mapping, a keyed map that names no field.
fn mapping(schema: &Schema) -> Option<&[MapClause]> {
    match schema {
        Schema::KeyedMap { fields, defaults } if fields.is_empty() => Some(defaults),
        _ => None,
    }
}

/// The constants a record branch pins the key `name` to, and whether it requires
/// the key, or `None` where it leaves the key free.
fn pinned_at<'s>(record: &'s Schema, name: &str, ctx: Ctx<'_>) -> Option<(&'s [Schema], bool)> {
    in_its_records(record, &mut |fields| {
        fields
            .iter()
            .filter(|field| &*field.name == name)
            .find_map(|field| {
                pinned(&field.schema, ctx).map(|constants| (constants, field.required))
            })
    })
}

/// Whether every value of `branch` is one of a record's: it is a record, or a
/// rule or a meet over one.
fn holds_a_record(branch: &Schema) -> bool {
    in_its_records(branch, &mut |_| Some(())).is_some()
}

/// The constants a field's value is one of, where its schema pins it to some:
/// literals, and `str`s under a pattern that lists its words ([`pinned_to`]).
fn pinned<'s>(schema: &'s Schema, ctx: Ctx<'_>) -> Option<&'s [Schema]> {
    pinned_to(schema, &|one| match one {
        Schema::Literal(_) => true,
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
