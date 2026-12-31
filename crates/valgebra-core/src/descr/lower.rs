//! Lowering a schema to a descriptor.
//!
//! A schema is a *term*: a tree the walk reads and the printer renders. A
//! descriptor is a *set*. Lowering is the map between them, and the two live
//! side by side rather than one replacing the other -- the walk still decides
//! membership, and the descriptor is what the algebra reasons in.
//!
//! **The map is partial, and the type says so.** A form the descriptor cannot
//! yet hold lowers to `None` rather than to something close: a descriptor that
//! stood for a schema it does not denote would be complemented into one that is
//! wrong the other way, and a refusal is the only sound answer to give.
//!
//! The core holds no Python objects, so the constants a schema names are indices
//! into a pool the bindings keep. [`Constants`] is the way in: the caller reads
//! the pool and answers what a comparison operand or a literal carries.

use super::budget;
use super::classes::Class;
use super::floats::{FloatMultiples, FloatSet};
use super::maps::{KEY_KINDS, Label};
use super::regular::{Alphabet, RegularSet};
use super::wide::WideInt;
use super::{BoolSet, Descr, EVERY_PART, KINDLESS_PART, Parts, integers::IntSet, part};
use crate::ir::{
    ClassIx, CollKind, ConstIx, Constraint, Field, MapClause, OperandIx, Polarity, Schema, SeqKind,
    SeqShape,
};
use crate::kind::Kind;
use crate::{held_joined_in_rounds, joined_in_rounds};
use std::cell::Cell;

/// A pooled value, as far as a descriptor can read one.
#[derive(Debug, Clone, PartialEq)]
pub enum Operand {
    /// One of the two booleans.
    Boolean(bool),
    /// An integer, which is never a boolean: `bool` is its own kind here.
    Integer(i64),
    /// A float, `nan` included.
    Float(f64),
    /// A word, under the kind that reads it -- a `str` as its UTF-8 bytes.
    Word(Vec<u8>, Kind),
    /// `None`.
    NoneType,
    /// An instance of a pure class.
    Instance(Class),
    /// A bound's `Fraction` or finite `Decimal`, or an `int` past the range an
    /// [`Operand::Integer`] holds, as the integers at its floor and at its
    /// ceiling, one integer where it is whole, and the floats beside it, one
    /// float where it is one. Python compares an `int` and a `float` with each
    /// exactly, so a bound over the integers reads the first two, one over the
    /// floats the last two, and nothing else reads it. The integers take at
    /// most [`WIDE_BITS`] bits.
    Rational {
        /// The greatest integer at or below the value.
        floor: WideInt,
        /// The least integer at or above the value.
        ceil: WideInt,
        /// The greatest float at or below the value.
        below: f64,
        /// The least float at or above the value.
        above: f64,
    },
}

/// What a lowering needs from the pool the core does not hold.
///
/// The core stays free of Python objects, so a schema names its constants by
/// index. Answering `None` is the honest reading of an operand this cannot see
/// -- an impure class, a callable, an object with a custom `__eq__` -- and it
/// refuses the lowering rather than guessing.
pub trait Constants {
    /// What a comparison or `MultipleOf` operand carries.
    ///
    /// Every question here defaults to `None`, the answer of a pool that cannot
    /// see this one. That is the conservative direction -- it refuses the
    /// lowering rather than describing a set the schema does not denote -- and it
    /// is what lets an oracle that holds no objects be written as an empty impl
    /// instead of three declines.
    fn operand(&self, _index: OperandIx) -> Option<Operand> {
        None
    }

    /// What a `Literal` names.
    fn constant(&self, _index: ConstIx) -> Option<Operand> {
        None
    }

    /// The class an `Instance` atom names, as the order snapshot the core reads.
    ///
    /// Only the bindings can walk an `__mro__`, and only they can tell a **pure**
    /// class from one whose metaclass answers `isinstance` by running code. A
    /// hooked class is not a set this algebra holds, so answering `None` for one
    /// refuses the lowering rather than describing a set the class does not have.
    fn class(&self, _index: ClassIx) -> Option<Class> {
        None
    }
}

/// The nodes this will lower before refusing.
///
/// A schema is a tree the caller writes, and lowering both recurses over it and
/// *builds* at every node -- a sequence node determinizes an automaton, a set
/// node takes a powerset. Without a bound a deep enough schema exhausts the
/// stack and a wide one exhausts the clock, which is why the procedure beside
/// this one carries a work budget too.
///
/// A refusal past the bound is the same refusal as for a form with nowhere to
/// land, and it reaches the same place: the caller decides by the rules. It is a
/// bound on the *lowering*, not on the algebra -- the components have their own,
/// and those are limits of what they can represent rather than of what they will
/// spend.
///
/// A node is one of the schema's, and [`NUMBERS_A_NODE`] of the numbers of a list of
/// constants are one.
///
/// Sized by what can be *built* rather than by what can be parsed. Complementing
/// a descriptor complements the guards inside it, so a chain of complements
/// deepens the descriptor as well as the schema, and the operations recurse
/// through that nesting: past roughly a hundred the stack goes rather than the
/// clock.
///
/// **The figure is a meet of ranges.** A JSON integer range, an `int` that is no
/// `bool` or a float that is a multiple of one, reads about nine nodes, so a cell
/// of a model checker, one range with others taken out of it, is read up to 112 of
/// them and declined at 120 against any set but `Nothing`. Each one taken out adds
/// a span to a component, which is linear in them: 112 take 2.5 ms.
/// `tests/test_universe.py` holds both widths, so a commit moving the figure either
/// way fails there.
///
/// **It is not what stops a product.** A record whose fields each take two types,
/// against the union of the records that fix every field, reads 22 nodes at two
/// fields, 45 at three and 96 at four, and it is [`WORK`] that refuses the fourth.
/// A tree that doubles a level reads alike under any figure here, past [`WORK`] or
/// [`DEPTH`] first.
///
/// **It is what stops a wide union**, at what reading that union costs. Records told
/// apart by a tag read three nodes each, so this stops a union of them at 341, past
/// the 256 atoms a map lattice holds. [`descend`] joins a union's members in rounds
/// ([`joined_in_rounds`]), so a relation between two such unions declines in 37 ms
/// on a release build, where folding the members takes 5.9 s: a fold's every join
/// admits what it holds again, and a member past the lattice's bound retries the full
/// line. `--decision-unions` in `scripts/perf_gate.py` counts the refusal.
///
/// **It is a cost, and no memo retires it.** A lowering ends without it: a schema
/// is a finite tree, and a reference is unfolded once before the cut. A memo keyed by
/// the handle construction shares (`ir/intern.rs`) reads as what would replace the
/// figure, and it has nothing to hit: over 149,741 lowerings of two drawn families,
/// 0.9% of the nodes read were a subtree with parts the same lowering had read at
/// the same depth, and the members of a wide union are distinct. What repeats a
/// lowering is a query asking for it again, which is the query's to answer.
///
/// **A meet holding complements below `Nothing` reads it a complement**
/// ([`nodes_for_complements`]): read a complement at a time, it would lower each
/// complement's rest under this figure, so the whole meet read once under that
/// many nodes reads no more of the schema than the reading after it.
pub(crate) const BUDGET: u32 = 1024;

/// The set a schema denotes, or `None` where the descriptor cannot yet hold it.
///
/// # Errors
///
/// Refuses rather than approximating. It refuses a recursive reference, which a
/// finite descriptor has no room for; a predicate, which runs code the core
/// cannot read; a key or a bound with no component to land in, such as a length
/// over a set or a dict; an operand or a class the pool could not read; and a
/// schema past the bounds one lowering spends.
pub fn lower(schema: &Schema, pool: &dyn Constants) -> Option<Descr> {
    lower_within(Bounds::DEFAULT, schema, pool)
}

/// The nodes the set reading of a meet holding `complements` complements reads
/// below `Nothing`: [`BUDGET`] a complement, and never fewer than [`BUDGET`].
///
/// Where every other reading declines, `is_empty` and the relation read such a
/// meet a complement at a time, each complement's rest asked of the sets and so
/// lowered under [`BUDGET`]; one lowering of the whole meet under this many
/// reads no more of the schema than that reading would, and settles a meet it
/// would spend each asking's allowance on. A model checker's cell spelling every
/// bound per kind reads eighteen nodes a complement, so sixty are past
/// [`BUDGET`] whole.
pub(crate) fn nodes_for_complements(complements: usize) -> u32 {
    BUDGET
        .saturating_mul(u32::try_from(complements).unwrap_or(u32::MAX))
        .max(BUDGET)
}

/// How many times a reference is unfolded before the descriptor is built.
///
/// One. A single unfolding puts the fixpoint's own body in front of the
/// representation, which settles every relation that turns on *what kinds* a
/// recursive schema admits -- a meet with a disjoint kind, an inclusion in a
/// wider union -- and that is the whole of what the structural rules cannot
/// read. Each further unfolding multiplies the schema this must build against
/// [`BUDGET`]'s nodes, for relations nobody has asked for.
///
/// A bound like the three in [`Bounds`], and unlike them in one way worth
/// stating: those three say what a build may spend, and this says what it is
/// given to build *from*. A `Ref` has no component to land in, so without the
/// unfolding a recursive schema does not lower at all.
pub(crate) const UNFOLDS: u32 = 1;

/// [`lower`], resolving a recursive schema's references through `definitions`.
///
/// `polarity` is the side the schema is read on, and it is the caller's to
/// know: unfolding grows the set on one side and shrinks it on the other, so a
/// difference stays sound only when the two sides are unfolded in opposite
/// directions, and each pairing answers in one direction: the subject widened
/// proves the difference empty, and the subject narrowed finds a value of it.
///
/// # Errors
///
/// Refuses what [`lower`] refuses. A reference `definitions` does not resolve
/// is one of those: the unfolding leaves it in place and no component holds it.
pub(crate) fn lower_unfolded(
    schema: &Schema,
    definitions: &[Schema],
    polarity: Polarity,
    pool: &dyn Constants,
) -> Option<Descr> {
    // The empty check first: it is one comparison, and it is true for every
    // schema that carries no fixpoint at all -- which is almost all of them, and
    // all of the ones on the workload the decision budget is measured over.
    if definitions.is_empty() {
        return lower(schema, pool);
    }
    lower_unfolded_times(schema, definitions, UNFOLDS, polarity, pool)
}

/// [`lower_unfolded`], each reference unfolded `unfolds` times.
///
/// **A schema the depth refuses is refused before it is unfolded** ([`Folded`]): one of 330
/// nodes that unfolds to 55,000 is refused at the first container past the depth, which the
/// walk reaches with nothing built.
pub(crate) fn lower_unfolded_times(
    schema: &Schema,
    definitions: &[Schema],
    unfolds: u32,
    polarity: Polarity,
    pool: &dyn Constants,
) -> Option<Descr> {
    let folded = Folded {
        definitions,
        unfolds,
    };
    if reach(schema, folded, DEPTH, &Cell::new(BUDGET)) == Reach::Container {
        return None;
    }
    let build =
        |schema: &Schema| budget::under(WORK, || descend(schema, pool, &Room::new(BUDGET), DEPTH));
    if schema.has_reference() {
        build(&schema.unfolded(definitions, unfolds, polarity))
    } else {
        build(schema)
    }
}

/// The definitions a schema's references are read through where it stands folded, and how
/// many times each is.
///
/// A walk that follows a reference into its body reads the nodes [`Schema::unfolded`] would
/// write, a cut reference as the one node of its bound, and writes none.
#[derive(Clone, Copy)]
struct Folded<'a> {
    definitions: &'a [Schema],
    unfolds: u32,
}

impl<'a> Folded<'a> {
    /// A schema whose references stand for themselves, as an unfolded one's do.
    const FLAT: Folded<'static> = Folded {
        definitions: &[],
        unfolds: 0,
    };

    /// The node `schema` is once its reference is unfolded, and what is left to unfold
    /// below it. A reference the unfolding cuts is itself, a leaf as its bound is.
    fn at(mut self, mut schema: &'a Schema) -> (&'a Schema, Self) {
        while let Schema::Ref(index) = schema
            && let Some(unfolds) = self.unfolds.checked_sub(1)
            && let Some(body) = self.definitions.get(index.get())
        {
            schema = body;
            self.unfolds = unfolds;
        }
        (schema, self)
    }

    /// `schema` with its references unfolded, widened as every thinned reading is.
    fn unfold(self, schema: &Schema) -> Schema {
        if self.definitions.is_empty() || !schema.has_reference() {
            schema.clone()
        } else {
            schema.unfolded(self.definitions, self.unfolds, Polarity::Widen)
        }
    }
}

/// The parts of the universe whose values the unfolding of `schema` cuts a
/// reference beneath: for each cut, what the node nearest the root that says
/// so holds ([`parts_built_by`]), or every part for a cut beneath none.
///
/// A constructor builds values of its one kind, and a union, a meet and a
/// complement are read a kind at a time [FCB08, §6.2, (4)], so a cut beneath a
/// `list[...]` widens or narrows the lists and leaves every other kind's values
/// as the schema denotes them: a finite approximation of a recursive type is
/// exact up to the depth it cuts at [AC93, §3.4], and the depth starts at the
/// constructor. A refinement and a meet's member are no constructor of a kind.
/// An attribute record holds values of every kind, so a cut anywhere beneath
/// one reaches every part, whatever constructor stands between the two: `x`
/// being a list says nothing of the kind of the value carrying it.
///
/// The unfolding is [`lower_unfolded`]'s and [`read_widened`]'s, [`UNFOLDS`]
/// deep, and a reference to a definition `definitions` does not hold is cut
/// where it stands, as theirs is. The walk reads at most [`CUT_WALK`] nodes,
/// past which it answers every part, which refutes nothing.
pub(crate) fn parts_a_cut_reaches(schema: &Schema, definitions: &[Schema]) -> Parts {
    let mut reached = 0;
    let mut left = CUT_WALK;
    let mut pending = vec![(schema, None, UNFOLDS)];
    while let Some((node, under, unfolds)) = pending.pop() {
        let Some(rest) = left.checked_sub(1) else {
            return EVERY_PART;
        };
        left = rest;
        let cut = || under.unwrap_or(EVERY_PART);
        match node {
            Schema::Ref(index) => match definitions.get(index.get()) {
                Some(body) if unfolds > 0 => pending.push((body, under, unfolds - 1)),
                _ => reached |= cut(),
            },
            Schema::SelfRef(_) => reached |= cut(),
            _ => {
                let below = under.or_else(|| parts_built_by(node));
                let mut children = Vec::new();
                node.push_children(&mut children);
                pending.extend(children.into_iter().map(|child| (child, below, unfolds)));
            }
        }
    }
    reached
}

/// The nodes [`parts_a_cut_reaches`] reads before it answers every part.
///
/// **This bound is cost.** The walk unfolds each reference once and so ends
/// without it; what it caps is the walk of a schema far past any a lowering
/// reads -- one the set representation lowers whole is read in [`BUDGET`]
/// nodes of the lowering's own count, which reads fewer children than this
/// walk does, and is far inside the figure.
const CUT_WALK: u32 = 1 << 16;

/// The parts holding the values a node builds, or `None` for a node that leaves
/// them to the nodes beside and beneath it: a constructor's one kind, and every
/// part for an attribute record, whose denotation names no kind.
fn parts_built_by(schema: &Schema) -> Option<Parts> {
    Some(match schema {
        Schema::Seq {
            container: SeqKind::List,
            ..
        } => part(Kind::List),
        Schema::Seq {
            container: SeqKind::Tuple,
            ..
        } => part(Kind::Tuple),
        Schema::Coll {
            container: CollKind::Set,
            ..
        } => part(Kind::Set),
        Schema::Coll {
            container: CollKind::FrozenSet,
            ..
        } => part(Kind::FrozenSet),
        Schema::KeyedMap { .. } => part(Kind::Dict),
        Schema::AttrRecord { .. } => EVERY_PART,
        _ => return None,
    })
}

/// [`lower_unfolded`] on the widened side, decided by the caller one reading
/// at a time: the schema built whole, and the schema without the conjuncts at
/// its top a lowering cannot read -- a predicate among a refinement's
/// constraints, at the top or as a member, and a meet's member holding a
/// predicate below its top or nested deeper than the meet leaves room for.
///
/// A meet is below each of its members, and a refinement below the one its
/// constraints are a subset of, so the thinned schema denotes a superset,
/// which is what a widened reading may be: proving it empty proves the schema
/// empty [FCB08, Def. 4.1]. That makes emptiness monotone in a meet's members:
/// `A & B` proved empty stays proved beside a predicate, or beside a member an
/// unfolding has nested past [`DEPTH`]. Nothing below a union, a complement or
/// a container is thinned, since a member there is no conjunct of the whole.
///
/// `decide` is asked of each reading in turn, with the conjuncts it kept --
/// `None` for the schema read whole -- and the first answer it gives is the
/// answer. A reading it answers nothing of is no answer, so the next reading
/// is asked, and since each reading is sound on its own the order is a matter
/// of cost alone. **Each is decided under an allowance of its own**, [`WORK`]
/// as the build was: reading a descriptor is a build ([`budget`]), and a
/// negated union's emptiness expands it by a product -- a complemented meet of
/// three records, read unbudgeted, multiplies out for minutes where the
/// allowance refuses at once.
///
/// A schema nesting a container past [`DEPTH`] is read thinned and never
/// built whole -- [`reach`] reads that off the schema -- whatever else in it
/// the build would have refused first. One holding a scalar past the depth is
/// read thinned first: the readings that leave the scalar's member out build
/// less, a meet beside a pattern's automata being the product they skip, and
/// where they answer nothing -- a scalar tower whose deep member is what decides
/// it -- the schema is built whole. Any other schema is built whole first, so
/// one the lowering takes pays a walk and nothing more, and one refused for a
/// predicate is read thinned. A refusal of any other kind -- a class the pool
/// cannot read, a key in part of a kind, a bound on what a build spends --
/// refuses the reading as it refuses the schema, unless it sits in a conjunct
/// the reading leaves out. **A thinned reading widens like a cut**, so an
/// inhabited answer refutes nothing.
///
/// **A reading that can only be inhabited is not built for a caller that
/// cannot read one.** A thinned reading of conjuncts whose meet the rules find a
/// value of is an inhabited set, which proves nothing empty. It answers one
/// question, a relation's subject below a supertype that lowers, so `answers`
/// is the caller's word, given the conjuncts kept, on whether their reading
/// can answer it -- the rules being the caller's to ask -- and the reading is
/// refused where it says no. The whole build a scalar past the depth defers is
/// asked the same of the whole schema: an emptiness the rules already find
/// inhabited is asked of every meet the rules reach, and would build the same
/// schema each time to read a value the rules have.
#[inline]
pub(crate) fn read_widened<T>(
    schema: &Schema,
    definitions: &[Schema],
    pool: &dyn Constants,
    nodes: u32,
    answers: impl FnMut(&[Schema]) -> bool,
    mut decide: impl FnMut(&Descr, Option<&[Schema]>) -> Option<T>,
) -> Option<T> {
    // Read where it stands folded, so what the depth refuses is unfolded for the members
    // a thinned reading keeps alone.
    let folded = Folded {
        definitions,
        unfolds: UNFOLDS,
    };
    let past = reach(schema, folded, DEPTH, &Cell::new(nodes));
    let mut answers = answers;
    if past != Reach::Within
        && let Some(answer) =
            thinned_readings(schema, folded, pool, nodes, &mut answers, &mut decide)
    {
        return Some(answer);
    }
    if past == Reach::Container {
        return None;
    }
    let unfolded;
    let schema = if definitions.is_empty() || !schema.has_reference() {
        schema
    } else {
        unfolded = schema.unfolded(definitions, UNFOLDS, Polarity::Widen);
        &unfolded
    };
    if past == Reach::Scalar && !answers(core::slice::from_ref(schema)) {
        return None;
    }
    // Decided where it is built: a set returned out of here to be decided
    // would be copied, and the copy is most of what this costs a schema that
    // lowers.
    let room = Room::new(nodes);
    if let Some(set) = budget::under(WORK, || descend(schema, pool, &room, DEPTH)) {
        return budget::under(WORK, || decide(&set, None));
    }
    if past == Reach::Scalar || !room.unread.get() {
        return None;
    }
    thinned_readings(schema, Folded::FLAT, pool, nodes, answers, decide)
}

/// The first reading [`read_widened`] builds, and the conjuncts it kept: what
/// a test reads of one reading.
#[cfg(test)]
pub(crate) fn lower_widened(
    schema: &Schema,
    definitions: &[Schema],
    pool: &dyn Constants,
    kept: &mut Option<Vec<Schema>>,
    answers: impl FnMut(&[Schema]) -> bool,
) -> Option<Descr> {
    read_widened(schema, definitions, pool, BUDGET, answers, |set, read| {
        *kept = read.map(<[Schema]>::to_vec);
        Some(set.clone())
    })
}

/// The thinned half of [`read_widened`], out of line so the schemas that lower
/// whole carry none of it.
///
/// Three times at most, keeping less each time: the members a lowering reads
/// whole -- no predicate, no container past the depth -- then the members
/// nested within the depth counting every node, a scalar included, which is
/// the reading a schema holding a scalar past the depth is decided by where
/// the build that holds it is not, and last the same counting a clause's key
/// as a level, which the build does not spend. A member at the edge of the
/// depth by its key alone is kept by the first two and is the one the meet's
/// emptiness is not proved beside, where the meet without it is proved empty;
/// a reading of fewer members holds more values, so the proof stands. A
/// thinning that keeps what the one before kept is skipped. One look at each
/// member first, allocating nothing: most refusals leave here as they came.
#[inline(never)]
fn thinned_readings<T>(
    schema: &Schema,
    folded: Folded<'_>,
    pool: &dyn Constants,
    nodes: u32,
    mut answers: impl FnMut(&[Schema]) -> bool,
    mut decide: impl FnMut(&Descr, Option<&[Schema]>) -> Option<T>,
) -> Option<T> {
    let mut kept_before = None;
    for (every_node, keys) in [(false, false), (true, false), (true, true)] {
        // Each thinning keeps a part of what the one before kept, so as many
        // members are the same members.
        let Some(read) = thinned_members(schema, folded, every_node, keys)
            .filter(|read| Some(read.len()) != kept_before)
        else {
            continue;
        };
        kept_before = Some(read.len());
        // Fewer members hold more values, so a reading the caller refuses for
        // the first thinning is refused for the second.
        if !answers(&read) {
            return None;
        }
        let bounds = Bounds {
            nodes,
            ..Bounds::DEFAULT
        };
        let Some(set) = lower_within(bounds, &Schema::Intersection(read.clone().into()), pool)
        else {
            continue;
        };
        if let Some(answer) = budget::under(WORK, || decide(&set, Some(&read))) {
            return Some(answer);
        }
    }
    None
}

/// The members of `schema` a thinned reading keeps, or `None` where it would
/// keep them all: each one [`readable`] as it is or with its predicates left
/// out. A meet keeping none reads as the universe, which a relation against a
/// supertype the reading proves universal still decides.
fn thinned_members(
    schema: &Schema,
    folded: Folded<'_>,
    every_node: bool,
    keys: bool,
) -> Option<Vec<Schema>> {
    let read = |member: &Schema, folded: Folded<'_>, room: u32| {
        readable(member, folded, room, every_node, keys)
    };
    let (schema, folded) = folded.at(schema);
    match schema {
        Schema::Intersection(members) => {
            let room = DEPTH.checked_sub(1)?;
            if members.iter().all(|member| read(member, folded, room)) {
                return None;
            }
            let mut kept: Vec<Schema> = members
                .iter()
                .filter_map(|member| {
                    if read(member, folded, room) {
                        return Some(folded.unfold(member));
                    }
                    let (member, folded) = folded.at(member);
                    without_predicates(member)
                        .filter(|thinned| read(thinned, folded, room))
                        .map(|thinned| folded.unfold(&thinned))
                })
                .collect();
            // Two members may unfold to one set, and in another order.
            if !folded.definitions.is_empty() {
                kept.sort_unstable();
                kept.dedup();
            }
            Some(kept)
        }
        schema => {
            let thinned = without_predicates(schema)?;
            read(&thinned, folded, DEPTH).then(|| vec![folded.unfold(&thinned)])
        }
    }
}

/// A refinement with its predicates left out, or `None` where `schema` is no
/// refinement carrying one.
fn without_predicates(schema: &Schema) -> Option<Schema> {
    let Schema::Refine { base, constraints } = schema else {
        return None;
    };
    if !constraints
        .iter()
        .any(|constraint| matches!(constraint, Constraint::Predicate(_)))
    {
        return None;
    }
    Some(Schema::Refine {
        base: base.clone(),
        constraints: constraints
            .iter()
            .filter(|constraint| !matches!(constraint, Constraint::Predicate(_)))
            .cloned()
            .collect::<Vec<_>>()
            .into(),
    })
}

/// Whether `schema` is one a lowering can read at all: its containers nested
/// within the `room` it descends -- a level for each node and the rest for what
/// it holds -- or, where `every_node`, every node of it, a clause's key
/// counted too where `keys`, and holding no predicate.
fn readable(schema: &Schema, folded: Folded<'_>, room: u32, every_node: bool, keys: bool) -> bool {
    let (schema, folded) = folded.at(schema);
    let room = match room.checked_sub(1) {
        Some(room) => room,
        None if every_node || starts_a_build(schema) => return false,
        None => 0,
    };
    if let Schema::Refine { constraints, .. } = schema
        && constraints
            .iter()
            .any(|constraint| matches!(constraint, Constraint::Predicate(_)))
    {
        return false;
    }
    every_child_read(schema, keys, |child| {
        readable(child, folded, room, every_node, keys)
    })
}

/// Whether a build of `schema` under `bounds` reaches a container past their
/// depth before it has read their nodes: a refusal read off the schema before
/// anything is built.
///
/// The walk is the build's without the building. It spends a node and a level
/// where [`descend`] spends one, and reads the schemas it reads in the order it
/// reads them, so a schema found past the depth is one the build refuses, at
/// that node or before it, and one cleared is one the build never refuses for
/// depth. What the walk saves is everything ahead of the deep node: the build
/// reaches it only after constructing the sets before it -- an automaton at a
/// sequence, a powerset at a set, a product at a meet -- and a walk of the
/// same nodes allocates nothing.
fn nests_past_the_depth(schema: &Schema, bounds: Bounds) -> bool {
    reach(schema, Folded::FLAT, bounds.depth, &Cell::new(bounds.nodes)) == Reach::Container
}

/// The farthest a build reads past the depth: nowhere, a scalar, or a
/// container, which refuses it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Reach {
    Within,
    Scalar,
    Container,
}

/// [`nests_past_the_depth`] one node down, and what it found on the way: the
/// farthest past `depth` the nodes it read reach.
///
/// One walk answers both questions [`read_widened`] asks: whether the schema
/// is refused for depth, and whether a reading that leaves a scalar past the
/// depth out could decide what the whole one does not. It stops at a
/// container past the depth, and where the node bound runs out it reports
/// what it read before: a node past the bound is read as within the depth
/// and nothing below it is walked, so a member past the node bound is refused
/// for its nodes, as the build refuses it.
fn reach(schema: &Schema, folded: Folded<'_>, depth: u32, nodes: &Cell<u32>) -> Reach {
    // A constant spends no node here, as a list of them is read for less than one apiece
    // ([`NUMBERS_A_NODE`]): counted, a long list hid what stands past it.
    if matches!(schema, Schema::Literal(_)) {
        return if depth == 0 {
            Reach::Scalar
        } else {
            Reach::Within
        };
    }
    let Some(left) = nodes.get().checked_sub(1) else {
        return Reach::Within;
    };
    nodes.set(left);
    let (schema, folded) = folded.at(schema);
    let (depth, mut far) = match depth.checked_sub(1) {
        Some(depth) => (depth, Reach::Within),
        None if starts_a_build(schema) => return Reach::Container,
        None => (0, Reach::Scalar),
    };
    every_child_read(schema, false, |child| {
        far = far.max(reach(child, folded, depth, nodes));
        far != Reach::Container
    });
    far
}

/// Whether `read` holds of every schema [`descend`] reads below `schema`,
/// asked in the order it reads them, up to the first it does not hold of.
///
/// Every child but a clause's key: [`map`] reads a key through [`key_cover`],
/// which names the labels and parts the key covers without descending into
/// it. A walk over [`Schema::children`] counts the key's nesting, and would
/// refuse a map whose key is its deepest node, which the build reads. Where
/// `keys`, the key is read as well, for the last thinned reading
/// ([`thinned_readings`]).
fn every_child_read(schema: &Schema, keys: bool, mut read: impl FnMut(&Schema) -> bool) -> bool {
    match schema {
        Schema::Union(members) | Schema::Intersection(members) => members.iter().all(&mut read),
        Schema::Complement(inner)
        | Schema::Coll { element: inner, .. }
        | Schema::Refine { base: inner, .. } => read(inner),
        Schema::Seq { shape, .. } => shape.elements().all(&mut read),
        Schema::KeyedMap { fields, defaults } => {
            fields.iter().all(|field| read(&field.schema))
                && defaults
                    .iter()
                    .all(|clause| (!keys || read(&clause.key)) && read(&clause.value))
        }
        Schema::AttrRecord { fields } => fields.iter().all(|field| read(&field.schema)),
        // The leaves, listed as `Schema::push_children` lists them, so a
        // variant that holds a schema is a compile error here too.
        Schema::Anything(_)
        | Schema::Nothing
        | Schema::NoneType
        | Schema::Bool
        | Schema::Int
        | Schema::Float
        | Schema::Str
        | Schema::Bytes
        | Schema::Literal(_)
        | Schema::Instance(_)
        | Schema::Ref(_)
        | Schema::SelfRef(_) => true,
    }
}

/// Whether lowering `schema` starts a build of its own, the cost [`DEPTH`]
/// bounds: a container, whose set is an automaton, a powerset or a record
/// lattice built over its parts. A meet, a union, a complement and a
/// refinement are operations on the sets below them, whose products
/// [`WORK`] charges, and a scalar is an interval or a word set.
fn starts_a_build(schema: &Schema) -> bool {
    matches!(
        schema,
        Schema::Seq { .. }
            | Schema::Coll { .. }
            | Schema::KeyedMap { .. }
            | Schema::AttrRecord { .. }
    )
}

/// What a lowering may spend, in the three quantities it can run out of.
///
/// They are three because a build can be too big in three ways, and no one of
/// them implies another: a schema of a dozen nodes can nest ten deep, a shallow
/// one can be a hundred wide, and either can build a whole product and then
/// refuse anyway. Named together so a caller measuring one can
/// lift the other two, which is what the benchmark behind these numbers does --
/// a bound whose figure lives only in a comment cannot be re-derived on another
/// machine, and cannot fail when the shape it guards against changes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Bounds {
    /// The schema nodes a lowering will read.
    pub(crate) nodes: u32,
    /// The schema nesting a lowering will descend.
    pub(crate) depth: u32,
    /// The units of multiplying work a build may spend.
    pub(crate) work: u64,
}

impl Bounds {
    /// The bounds every relation lowers under. See the three constants for what
    /// each number is measured from.
    pub(crate) const DEFAULT: Bounds = Bounds {
        nodes: BUDGET,
        depth: DEPTH,
        work: WORK,
    };

    /// Bounds no build reaches, for measuring what one costs unheld.
    ///
    /// Not a mode the library runs in: an unheld build is the thing the three
    /// numbers above exist to prevent, and this exists so a benchmark can show
    /// what they prevent.
    pub const UNHELD: Bounds = Bounds {
        nodes: u32::MAX,
        depth: u32::MAX,
        work: u64::MAX,
    };
}

/// The work a build may spend before it refuses.
///
/// `BUDGET` bounds the schema this reads; this bounds what reading it costs,
/// and the two are different quantities. A schema of a dozen nodes can build a
/// whole product and then refuse anyway, because the bounds on a descriptor say
/// how large a result may be and say nothing about the work of reaching one.
///
/// Sized from the shapes on both sides of the question. The differences the
/// descriptor decides and the structural rules do not -- a container meet, a
/// meet of two tuples, one regular language inside another -- each
/// spend under
/// 256 units. The shapes that blow up spend tens or hundreds of thousands: a
/// record nested eight deep spends 22,806, and a union of four records nested
/// three deep minus a union of its siblings spends 170,597.
///
/// On the shapes measured above, `DEPTH` refuses first for anything deep, so
/// this number stops a build only where a shape is shallow and wide -- which is
/// the one nesting cannot catch, and what it is kept for.
///
/// **The figure is what a dict split across a union of dict shapes costs**,
/// which is the widest shallow shape the sets are asked to decide. A two-field
/// record against the four records that fix both keys spends 1,137 units, and
/// the three-field record against its eight corners 2,234. A dict below the
/// complement of three dict shapes -- an open record whose field refuses a
/// constant, a mapping to that constant, and a mapping keyed by one name --
/// spends 4,885: the product admits each pair into a list kept in canonical
/// form, which holds more summands there than one list compacted at the end
/// would, and builds the same set. Each is a relation a caller writes and the
/// rules decline, so each is the sets' to answer, and a bound below them
/// refuses an ordinary question. The blow-ups the number exists to stop are
/// further out still, so the margin is real rather than nominal.
///
/// The field after the third is outside: four fields against sixteen corners
/// spend 10,132 units, though they read 96 nodes of `BUDGET`'s. That is the width
/// of the decided fragment, and `docs/explanation/decidability.md` states it as one.
///
/// `tests/test_completeness_ledger.py` carries the record shapes and the dict
/// shapes as rows, which is what makes this figure re-derivable: the row fails
/// on the commit that lowers it.
///
/// **This bound is cost.** A build multiplies finitely many atoms and ends
/// without it; what it caps is how long a caller waits on a product that is
/// finite and exponential, which a memo over equal subtrees would not shrink.
pub const WORK: u64 = 8192;

/// The schema nesting this will descend before refusing a container.
///
/// [`WORK`] bounds what a build spends once it has started, and it cannot bound
/// what starting costs: a lowering builds an automaton at every sequence node
/// and a powerset at every set node, and none of that is a product to charge
/// for. On the shapes a relation is asked about, that floor is around a hundred
/// times what the structural rules spend answering the whole question -- so a
/// build that will not pay for itself has to be refused *before* it is walked,
/// and depth is what says which. [`nests_past_the_depth`] reads it off the
/// schema, so a refusal for depth costs a walk of the nodes ahead of the deep
/// one rather than the sets built from them.
///
/// **A container is what it refuses.** Every node above one counts, a meet, a
/// union, a complement or a refinement as much as another container, so a
/// container more than this deep is refused as it always was; a node past the
/// depth that starts no build ([`starts_a_build`]) is read, since an interval,
/// a word set or an operation on them is what [`WORK`] charges. A scalar
/// tower -- `int & ~(int & ~(Literal[0, 1]))`, six deep at its constants --
/// lowers, and where the reading holding the deep scalar decides nothing, the
/// one leaving it out is asked ([`read_widened`]).
///
/// Nesting is the exponential, and `benches/core.rs` measures it:
/// `lower_nested_records_depth{0,2,4,6}`, run under [`Bounds::UNHELD`]. Breadth
/// is not the exponential and is bounded by [`BUDGET`] instead.
///
/// Set from both sides. The shapes `benches/core.rs` times because the descriptor
/// decides them and the rules do not nest their containers five deep or less --
/// `lower_container_meet`, `lower_tuple_meet`, `lower_regular_language` and
/// `lower_step_divides` -- and the shapes that blow up nest ten and deeper. A drawn
/// relation between the two may be one a deeper build decides and this one declines.
/// `lower_sibling_union_difference_{unheld,held}` is the pair that shows what
/// the bound buys, on one shape, from this number alone.
///
/// **This bound is cost.** A lowering is a recursion over a finite tree and ends
/// without it; nesting multiplies what it builds, over distinct levels, which a
/// memo over equal subtrees would not shrink, so the bound caps the exponential
/// rather than standing in for a termination argument.
pub(crate) const DEPTH: u32 = 5;

/// [`lower`] under explicit bounds, for a caller measuring one of them.
///
/// # Errors
///
/// Refuses what [`lower`] refuses, and also a build that would exceed any of
/// `bounds`. That refusal is not a statement about the schema: the same schema
/// lowers under larger bounds. It is what makes the cost of asking bounded,
/// which is the only thing that makes asking safe.
///
/// Inline, so [`lower`]'s copy folds its default bounds into the build: a
/// thinned reading of a meet below `Nothing` calls this under the nodes it is
/// allowed, and out of line one body read its bounds from every call, two
/// instructions a lowering, `--decision-sets` +0.01% over the release before.
#[inline]
pub fn lower_within(bounds: Bounds, schema: &Schema, pool: &dyn Constants) -> Option<Descr> {
    if nests_past_the_depth(schema, bounds) {
        return None;
    }
    budget::under(bounds.work, || {
        descend(schema, pool, &Room::new(bounds.nodes), bounds.depth)
    })
}

/// What one lowering has left of the nodes it may read, and whether it refused
/// at a predicate, the constraint no lowering reads.
///
/// The second is what [`read_widened`] asks before it thins a refused schema,
/// so a refusal of any other kind costs it nothing. The depth bound, the other
/// refusal a thinned reading answers, is read off the schema before the build
/// ([`reach`]), so a build that starts never reaches it. The
/// flag is set on that one refusal alone, which leaves the paths that lower
/// untouched but for the store that clears it: the matrix decision workload,
/// whose subjects are refused for a class and an operand its pool cannot read,
/// measures the whole reading at +0.03%, where a syntactic look at every
/// refused schema measured +0.2%.
struct Room {
    nodes: Cell<u32>,
    unread: Cell<bool>,
}

impl Room {
    fn new(nodes: u32) -> Self {
        Self {
            nodes: Cell::new(nodes),
            unread: Cell::new(false),
        }
    }

    /// Spend `nodes`, or `None` where fewer are left.
    fn take(&self, nodes: usize) -> Option<()> {
        let nodes = u32::try_from(nodes).ok()?;
        self.nodes.set(self.nodes.get().checked_sub(nodes)?);
        Some(())
    }
}

/// Whether a union's members hold the top, a member that is a union read as
/// its members at any depth.
fn holds_the_top(members: &[Schema]) -> bool {
    let mut unread: Vec<&Schema> = members.iter().collect();
    while let Some(member) = unread.pop() {
        match member {
            Schema::Anything(_) => return true,
            Schema::Union(inner) => unread.extend(inner.iter()),
            _ => {}
        }
    }
    false
}

/// [`lower`] with the nodes left to spend, which every node spends one of.
///
/// Each node lowers to the set it denotes: the bounds to the universe and the
/// empty set, and a union, a meet and a complement to the union, intersection
/// and complement of their members' sets [FCB08, Def. 4.1].
fn descend(schema: &Schema, pool: &dyn Constants, budget: &Room, depth: u32) -> Option<Descr> {
    budget.take(1)?;
    let depth = match depth.checked_sub(1) {
        Some(depth) => depth,
        None if starts_a_build(schema) => return None,
        None => 0,
    };
    match schema {
        Schema::Anything(_) => Some(Descr::anything()),
        Schema::Nothing => Some(Descr::nothing()),
        Schema::NoneType => Some(Descr::of_kind(Kind::NoneType)),
        Schema::Bool => Some(Descr::of_kind(Kind::Bool)),
        // `bool` subclasses `int`, so every boolean is an integer. The two are
        // separate *kinds* here, which is what makes their components
        // independent -- so the schema that denotes both spells both.
        Schema::Int => Descr::of_kind(Kind::Int).union(&Descr::of_kind(Kind::Bool)),
        Schema::Float => Some(Descr::of_kind(Kind::Float)),
        Schema::Str => Some(Descr::of_kind(Kind::Str)),
        Schema::Bytes => Some(Descr::of_kind(Kind::Bytes)),
        Schema::Literal(index) => singleton(&pool.constant(*index)?),
        Schema::Seq { container, shape } => sequence(*container, shape, pool, budget, depth),
        Schema::Coll { container, element } => {
            let kind = match container {
                CollKind::Set => Kind::Set,
                CollKind::FrozenSet => Kind::FrozenSet,
            };
            Descr::set(&descend(element, pool, budget, depth)?, kind)
        }
        // A union holding the top is the top whatever its other members are,
        // so a member the lowering refuses refuses no such union. The
        // constructors fold one; a term built raw carries it, and is read on a
        // refusal alone, so a union that lowers pays nothing for the look.
        Schema::Union(members) => {
            let mut constants = members.iter().filter(|m| matches!(m, Schema::Literal(_)));
            if constants.nth(1).is_some() {
                a_union_of_constants(members.iter(), pool, budget, depth)
            } else {
                joined_in_rounds(
                    members,
                    |member| descend(member, pool, budget, depth),
                    Descr::nothing,
                    |a, b| a.union(&b),
                )
            }
            .or_else(|| holds_the_top(members).then(Descr::anything))
        }
        // A meet starts from its first member: met with every value it is itself,
        // and the top of every kind is what building that value costs.
        Schema::Intersection(members) => {
            if members
                .iter()
                .filter_map(constant_left_out)
                .nth(1)
                .is_some()
            {
                return a_meet_leaving_constants_out(members, pool, budget, depth)
                    .or_else(|| refinements_within_the_rest(members, pool, budget, depth));
            }
            let mut rest = members.iter();
            let Some(first) = rest.next() else {
                return Some(Descr::anything());
            };
            descend(first, pool, budget, depth)
                .and_then(|first| {
                    rest.try_fold(first, |whole, member| {
                        whole.intersect(&descend(member, pool, budget, depth)?)
                    })
                })
                .or_else(|| refinements_within_the_rest(members, pool, budget, depth))
        }
        Schema::Complement(inner) => Some(descend(inner, pool, budget, depth)?.complement()),
        Schema::Refine { base, constraints } => {
            refine(base, constraints, None, pool, budget, depth)
        }
        // Every attribute narrows the same value, so the record is their meet.
        // Each attribute's type is a descriptor in its own right, which is what
        // makes the attribute half recursive, and each is required: the value
        // carries it.
        Schema::AttrRecord { fields } => {
            fields.iter().try_fold(Descr::anything(), |whole, field| {
                let ty = descend(&field.schema, pool, budget, depth)?;
                whole.intersect(&Descr::attribute(&field.name, &ty, false))
            })
        }
        Schema::KeyedMap { fields, defaults } => map(fields, defaults, pool, budget, depth),
        Schema::Instance(index) => Some(Descr::instance_of(pool.class(*index)?)),
        // A reference is a cycle a finite descriptor has no room for.
        Schema::Ref(_) | Schema::SelfRef(_) => None,
    }
}

/// The dicts a keyed map spells.
///
/// A record's field and a mapping's literal key both name a key and say what
/// it maps to, so both become labels -- and they differ in one thing the atom
/// has to be told. A field is read *instead of* the clauses: a key a field
/// names is governed by the field alone. A literal-keyed clause is read
/// *beside* them: clauses are a disjunction, so a key the clause names is
/// admitted when it or any other clause covering that key admits the value,
/// and the label's type is the join of every clause that reads it. A clause
/// whose key is a *kind* opens that part of the key partition [Cas23, §4.4].
/// What no clause opens stays shut, which is what makes a record with no
/// catch-all closed [Cas23, §3.2].
fn map(
    fields: &[Field],
    defaults: &[MapClause],
    pool: &dyn Constants,
    budget: &Room,
    depth: u32,
) -> Option<Descr> {
    let mut labels: Vec<(Label, Descr, bool)> = Vec::with_capacity(fields.len());
    for field in fields {
        let ty = descend(&field.schema, pool, budget, depth)?;
        labels.push((Label::str(&field.name), ty, !field.required));
    }
    // Every clause first -- what it names, what it opens, what it maps to --
    // because a named key's type is read off all of them.
    let mut clauses: Vec<ReadClause> = Vec::with_capacity(defaults.len());
    for clause in defaults {
        let value = descend(&clause.value, pool, budget, depth)?;
        let (named, parts, words) = if let Some((named, parts)) = key_cover(&clause.key, pool) {
            (named, parts, None)
        } else {
            let (parts, words) = narrowed_cover(&clause.key)?;
            (Vec::new(), parts, Some(words))
        };
        clauses.push((named, parts, words, value));
    }
    let mut opened: Vec<(Option<Kind>, Descr)> = Vec::new();
    let mut narrowed: Vec<(RegularSet, Descr)> = Vec::new();
    for (index, (named, parts, words, value)) in clauses.iter().enumerate() {
        for label in named {
            // A field of this name is read instead of the clause.
            if fields.iter().any(|field| Label::str(&field.name) == *label) {
                continue;
            }
            // A clause names a key without requiring it: `dict[Literal["a"], V]`
            // admits the dict that carries no `a` at all. And the key is read
            // by every clause that covers it, so its type is the join.
            let mut ty = value.clone();
            for (other, (other_named, other_parts, other_words, other_value)) in
                clauses.iter().enumerate()
            {
                let holds_it = other_words.as_ref().is_some_and(
                    |keys| matches!(label, Label::Word(word, Kind::Str) if keys.holds(word)),
                );
                let covers = other != index
                    && (other_named.contains(label)
                        || other_parts.iter().any(|part| *part == Some(label.kind()))
                        || holds_it);
                if covers {
                    ty = ty.union(other_value)?;
                }
            }
            labels.push((label.clone(), ty, true));
        }
        for part in parts {
            opened.push((*part, value.clone()));
        }
        if let Some(words) = words {
            narrowed.push((words.clone(), value.clone()));
        }
    }
    Descr::keyed_map(labels, opened, narrowed)
}

/// A clause as a map reads it: the constants it names, the parts it opens, the
/// words it holds, and what it maps them to.
type ReadClause = (Vec<Label>, Vec<Option<Kind>>, Option<RegularSet>, Descr);

/// What a clause's key reads as where it narrows the `str` keys: the whole parts
/// it holds, and a regular language of `str` keys, a part of a partition finer than
/// the kinds [Cas23, Def. 4.6].
///
/// Only the connectives and a refinement by what a language can read: a pattern and
/// a length bound. A refinement over a base holding more than `str` holds some of
/// each other kind, which no language reads, and a meet reads that part away where
/// another member holds none of the kind: `intersection(str, Annotated[object,
/// MinLen(2)])` is the words of two symbols or more. A literal keeps `key_cover`'s
/// reading, which is its value and not its type, so a union holding one beside a
/// narrowing is left to the rules, and the walk answers its values exactly.
fn narrowed_cover(key: &Schema) -> Option<(Vec<Option<Kind>>, RegularSet)> {
    if !narrows(key) {
        return None;
    }
    let (held, words) = narrowed_parts(key)?;
    let mut whole = Vec::new();
    for (part, held) in KEY_KINDS.iter().copied().map(Some).chain([None]).zip(held) {
        if held? {
            whole.push(part);
        }
    }
    Some((whole, words))
}

/// Whether a map reads `key` as words.
///
/// Words are the parts of the key partition the key holds whole and a regular
/// language of `str` keys, which a map splits its `str` part by. The frontend's
/// key guard asks it of a meet it would refuse member by member, so a key the
/// decision reads is a key that builds.
#[must_use]
pub fn reads_as_words(key: &Schema) -> bool {
    narrowed_cover(key).is_some()
}

/// The words of `schema` that are a `str`, where it narrows the strings and a regular
/// language reads what it leaves, as a key's are read ([`narrowed_cover`]). Every one is
/// a value of it, whatever else it holds, so they are cut to text: a complement holds
/// every other string of bytes ([`RegularSet::complement`]).
pub(crate) fn words_narrowed_to(schema: &Schema) -> Option<RegularSet> {
    if !narrows(schema) {
        return None;
    }
    let (_, words) = narrowed_parts(schema)?;
    words.intersect(&RegularSet::all(Alphabet::Text))
}

/// Whether a key holds a refinement under its connectives. A meet of whole kinds, as
/// `int & ~bool`, stays out of a split: no language is asked for, and a clause over one
/// is the rules' to read, as it is where a key holds any other part of a kind.
fn narrows(key: &Schema) -> bool {
    match key {
        Schema::Refine { .. } => true,
        Schema::Union(members) | Schema::Intersection(members) => members.iter().any(narrows),
        Schema::Complement(inner) => narrows(inner),
        _ => false,
    }
}

/// How much of one part of the key partition a key holds: all of it, none of it,
/// or `None`, some of it, which no language reads.
type Held = Option<bool>;

/// The texts a pattern or a length admits, or `None` for any other constraint and for
/// one whose table is past the build's limit.
fn texts_of(constraint: &Constraint) -> Option<RegularSet> {
    match constraint {
        Constraint::Regex(pattern) => RegularSet::pattern(pattern, Alphabet::Text),
        Constraint::MinLen(least) => RegularSet::at_least(*least, Alphabet::Text),
        Constraint::MaxLen(most) => RegularSet::at_most(*most, Alphabet::Text),
        _ => None,
    }
}

/// [`crate::a_text_apart`] under the allowance in force: the patterns and the lengths of a
/// group of strings meet in one language, those it has to miss complemented first
/// [ABC+22, §3.4.2], and a word of that language is one of the group.
///
/// The kept ones are read first and the reading ends where they leave no word, so a pattern
/// missed is read only beside a word it may refuse.
pub(crate) fn a_text_apart(
    kept: &[&Constraint],
    missed: &[&[Constraint]],
    excluded: &[&str],
) -> Option<String> {
    let is_of_texts = |constraint: &&&Constraint| {
        matches!(
            constraint,
            Constraint::Regex(_) | Constraint::MinLen(_) | Constraint::MaxLen(_)
        )
    };
    let mut kept = kept.iter().filter(is_of_texts);
    let mut texts = match kept.next() {
        Some(constraint) => texts_of(constraint)?,
        None => RegularSet::all(Alphabet::Text),
    };
    for constraint in kept {
        texts = texts.intersect(&texts_of(constraint)?)?;
    }
    for constraints in missed {
        if texts.is_empty() {
            return None;
        }
        // A constraint left unread leaves the meet of the others wider than the refinement,
        // and a text outside that is outside the refinement.
        let mut read = constraints.iter().filter_map(texts_of);
        let Some(first) = read.next() else { continue };
        let held = read.try_fold(first, |held, set| held.intersect(&set))?;
        texts = texts.intersect(&held.complement())?;
    }
    for text in excluded {
        texts = texts.intersect(&RegularSet::word(text.as_bytes())?.complement())?;
    }
    String::from_utf8(texts.a_shortest_word()?).ok()
}

/// [`narrowed_cover`] as one [`Held`] per part beside the language, the shape the
/// connectives are pointwise over [FCB08, Def. 4.1]. The `str` part is held by
/// none: the language says what it holds.
fn narrowed_parts(key: &Schema) -> Option<(Vec<Held>, RegularSet)> {
    let of_parts = |held: fn(Kind) -> bool, others: bool| {
        KEY_KINDS
            .iter()
            .map(|kind| Some(held(*kind)))
            .chain([Some(others)])
            .collect::<Vec<Held>>()
    };
    let none = RegularSet::empty;
    let every = || RegularSet::all(Alphabet::Text);
    let but_str = |kind: Kind| kind != Kind::Str;
    let fold = |members: &[Schema],
                unit: (Vec<Held>, RegularSet),
                held: fn(Held, Held) -> Held,
                words: fn(&RegularSet, &RegularSet) -> Option<RegularSet>| {
        members
            .iter()
            .try_fold(unit, |(parts, words_so_far), member| {
                let (their_parts, theirs) = narrowed_parts(member)?;
                let parts = parts
                    .iter()
                    .zip(&their_parts)
                    .map(|(a, b)| held(*a, *b))
                    .collect();
                Some((parts, words(&words_so_far, &theirs)?))
            })
    };
    match key {
        Schema::Nothing => Some((of_parts(|_| false, false), none())),
        Schema::Anything(_) => Some((of_parts(but_str, true), every())),
        Schema::Str => Some((of_parts(|_| false, false), every())),
        Schema::NoneType => Some((of_parts(|kind| kind == Kind::NoneType, false), none())),
        Schema::Bool => Some((of_parts(|kind| kind == Kind::Bool, false), none())),
        // A `bool` key is an `int` key, as [`key_cover`] reads it.
        Schema::Int => Some((
            of_parts(|kind| matches!(kind, Kind::Int | Kind::Bool), false),
            none(),
        )),
        Schema::Float => Some((of_parts(|kind| kind == Kind::Float, false), none())),
        Schema::Bytes => Some((of_parts(|kind| kind == Kind::Bytes, false), none())),
        Schema::Refine { base, constraints } => {
            let (parts, mut words) = narrowed_parts(base)?;
            for constraint in constraints.iter() {
                words = words.intersect(&texts_of(constraint)?)?;
            }
            // Of every part but `str` the base holds any of, the constraints keep
            // some: a length of a tuple, a pattern no value of the kind has.
            let parts = parts
                .into_iter()
                .map(|held| (held == Some(false)).then_some(false))
                .collect();
            Some((parts, words))
        }
        Schema::Union(members) => fold(
            members,
            (of_parts(|_| false, false), none()),
            |a, b| match (a, b) {
                (Some(true), _) | (_, Some(true)) => Some(true),
                (Some(false), Some(false)) => Some(false),
                _ => None,
            },
            RegularSet::union,
        ),
        Schema::Intersection(members) => fold(
            members,
            (of_parts(but_str, true), every()),
            |a, b| match (a, b) {
                (Some(false), _) | (_, Some(false)) => Some(false),
                (Some(true), Some(true)) => Some(true),
                _ => None,
            },
            RegularSet::intersect,
        ),
        Schema::Complement(inner) => {
            let (parts, words) = narrowed_parts(inner)?;
            let held = KEY_KINDS.iter().map(|kind| but_str(*kind)).chain([true]);
            let parts = parts
                .iter()
                .zip(held)
                .map(|(a, b)| a.map(|a| !a && b))
                .collect();
            Some((parts, words.complement()))
        }
        _ => None,
    }
}

/// The keys a clause governs: the constants it names, and the parts of the key
/// partition it covers whole.
///
/// `None` where it is neither. A key schema covering *part* of a kind holds a set
/// of keys rather than a part of the partition, which [`narrowed_cover`] reads where
/// a regular language of `str` keys spells it and a map splits its `str` part by
/// that language. Any other part of a kind has no split to land in, so the default
/// stays a function, as the paper keeps it by refusing overlapping domains
/// [Cas23, §4.5].
///
/// A complement of whole parts is the other parts. The parts are a partition of
/// the keys, so a key outside every part `inner` opens is in one of the rest,
/// the part for a key of no listed kind among them: `~str` opens seven kinds
/// and the classes, `~int` neither `int` nor `bool`, and `~bool` opens `int`,
/// whose part holds no boolean. That is a union of key types, which
/// [Cas23, fn. 15] lets a domain be, and the remaining parts are a complement's
/// keys because the key types cover the keys [Cas23, §4.4], each part with its
/// own default [Cas23, Def. 4.6]. A complement of a constant cuts a part, so it
/// is refused with the constant.
pub(crate) fn key_cover(
    key: &Schema,
    pool: &dyn Constants,
) -> Option<(Vec<Label>, Vec<Option<Kind>>)> {
    let part = |kind: Kind| Some((Vec::new(), vec![Some(kind)]));
    let every_part = || KEY_KINDS.iter().copied().map(Some).chain([None]);
    match key {
        Schema::Nothing => Some((Vec::new(), Vec::new())),
        // Every part, the one for a key of no listed kind included.
        Schema::Anything(_) => Some((Vec::new(), every_part().collect())),
        Schema::NoneType => part(Kind::NoneType),
        Schema::Bool => part(Kind::Bool),
        // A `bool` key **is** an `int` key: `{True: 1}` is a dict whose key is
        // an integer, and the walk admits it under `dict[int, V]`. Opening only
        // the `Int` part would name a set smaller than the schema denotes.
        Schema::Int => Some((Vec::new(), vec![Some(Kind::Int), Some(Kind::Bool)])),
        Schema::Float => part(Kind::Float),
        Schema::Str => part(Kind::Str),
        Schema::Bytes => part(Kind::Bytes),
        // A tuple or a frozenset of anything is every key of its kind: a key
        // is hashable, and a hashable tuple is still a tuple. Any other shape
        // holds part of the kind or none of it: `tuple[list[int]]` is no key.
        Schema::Seq {
            container: SeqKind::Tuple,
            shape,
        } if shape.prefix.is_empty()
            && matches!(shape.tail.as_deref(), Some(Schema::Anything(_))) =>
        {
            part(Kind::Tuple)
        }
        Schema::Coll {
            container: CollKind::FrozenSet,
            element,
        } if matches!(**element, Schema::Anything(_)) => part(Kind::FrozenSet),
        Schema::Complement(inner) => {
            let (named, opened) = key_cover(inner, pool)?;
            named.is_empty().then(|| {
                let rest = every_part().filter(|slot| !opened.contains(slot));
                (Vec::new(), rest.collect())
            })
        }
        Schema::Literal(index) => Some((vec![label_of(&pool.constant(*index)?)?], Vec::new())),
        Schema::Union(members) => {
            let mut labels = Vec::new();
            let mut parts = Vec::new();
            for member in members.iter() {
                let (mine, theirs) = key_cover(member, pool)?;
                labels.extend(mine);
                parts.extend(theirs);
            }
            Some((labels, parts))
        }
        _ => None,
    }
}

/// The constant a pooled operand is, where a map atom could name it as a key.
///
/// A label is a key's value and not its type: the label `"a"` is every `str`
/// key equal to `"a"`, a subclass's included, which is the key a record's field
/// names, since the walk looks the name up. A literal key is the exact type
/// alone, so reading one as a label reads it wider; [`an_empty_reading_stands`] says
/// where that costs a proof.
fn label_of(operand: &Operand) -> Option<Label> {
    match operand {
        Operand::NoneType => Some(Label::NoneType),
        Operand::Boolean(value) => Some(Label::Bool(*value)),
        Operand::Integer(value) => Some(Label::Int(*value)),
        Operand::Word(word, kind) => Some(Label::Word(word.clone(), *kind)),
        // A float or a rational is not a `Literal` the typing spec allows, and
        // an instance is not a constant.
        Operand::Float(_) | Operand::Instance(_) | Operand::Rational { .. } => None,
    }
}

/// Whether an empty reading of a difference stands, where literal keys were
/// read as labels.
///
/// `widened` are the schemas the difference holds the values of, and
/// `narrowed` the ones it subtracts: `a ≤ b` reads `a` widened and `b`
/// narrowed, or `a` and `c` both widened where `b` is `¬c`.
///
/// A literal key of a kind with subclasses -- an `int`, a `str`, a `bytes` --
/// becomes a label, which also holds the subclass keys equal to it
/// (`label_of`). No descriptor tells such a key from the exact one, so
/// swapping one for the other moves no value in or out of any descriptor, and
/// on a dict whose keys are exact a label and its literal agree. A difference
/// read *inhabited* therefore holds a value with exact keys, which is a value
/// of the real difference: a refutation stands wherever the label is.
///
/// A difference read *empty* is a proof where every such label widens it,
/// which is the widened side. On the narrowed side the label subtracts a
/// subclass key's dict the real set keeps, and the proof stands only where
/// the difference holds no such dict: every narrowed label acts on the dict at
/// the top of the value, and a widened schema, read as a meet, has a member
/// whose every key a literal names -- every value of the difference then has
/// exact keys at the top. A label on a dict nested in another value, or a top
/// a record's field or a kind's part can key, leaves the reading undecided.
///
/// Unfolds a reference as [`lower_unfolded`] does, so it reads the schemas
/// that were lowered; a reference no definition resolves is cut, as lowering
/// one refuses.
#[must_use]
pub(crate) fn an_empty_reading_stands(
    widened: &[&Schema],
    narrowed: &[&Schema],
    definitions: &[Schema],
    pool: &dyn Constants,
) -> bool {
    let unfold = |schema: &Schema, side| schema.unfolded(definitions, UNFOLDS, side);
    let widened: Vec<Schema> = widened
        .iter()
        .map(|schema| unfold(schema, Polarity::Widen))
        .collect();
    let narrowed: Vec<Schema> = narrowed
        .iter()
        .map(|schema| unfold(schema, Polarity::Narrow))
        .collect();
    let reach = widened
        .iter()
        .map(|schema| narrowed_labels(schema, Polarity::Widen, pool))
        .chain(
            narrowed
                .iter()
                .map(|schema| narrowed_labels(schema, Polarity::Narrow, pool)),
        )
        .max()
        .unwrap_or(Labels::None);
    match reach {
        Labels::None => true,
        Labels::Top => widened.iter().any(|schema| keys_are_literals(schema, pool)),
        Labels::Nested => false,
    }
}

/// Where a schema read on one side subtracts a literal key read as a label.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Labels {
    /// Nowhere.
    None,
    /// On the dict at the top of the value, and nowhere deeper.
    Top,
    /// On a dict nested in another value.
    Nested,
}

/// The farthest a literal key read as a label is subtracted, reading `schema`
/// on `side`: a complement flips the side, and a node holding other values --
/// a container's element, a field, a clause's value -- puts them below the top.
/// A refinement is read as such a node: over a map it lowers to nothing, so
/// what it holds is never a top the reading could keep.
fn narrowed_labels(schema: &Schema, side: Polarity, pool: &dyn Constants) -> Labels {
    let mut reach = Labels::None;
    let mut pending = vec![(schema, side, true)];
    while let Some((node, side, top)) = pending.pop() {
        match node {
            Schema::Complement(inner) => pending.push((inner, side.flipped(), top)),
            Schema::Union(members) | Schema::Intersection(members) => {
                pending.extend(members.iter().map(|member| (member, side, top)));
            }
            _ => {
                if let Schema::KeyedMap { defaults, .. } = node
                    && side == Polarity::Narrow
                    && defaults
                        .iter()
                        .any(|clause| names_a_wide_key(&clause.key, pool))
                {
                    reach = reach.max(if top { Labels::Top } else { Labels::Nested });
                }
                pending.extend(node.children().map(|child| (child, side, false)));
            }
        }
    }
    reach
}

/// Whether every value of `schema`, read as a meet, is a dict whose every key
/// a literal clause names: a keyed map with no field and only literal keys, or
/// a meet holding one. Such a dict's keys are exact.
fn keys_are_literals(schema: &Schema, pool: &dyn Constants) -> bool {
    match schema {
        Schema::KeyedMap { fields, defaults } => {
            fields.is_empty()
                && defaults
                    .iter()
                    .all(|clause| names_only_literals(&clause.key, pool))
        }
        Schema::Intersection(members) => {
            members.iter().any(|member| keys_are_literals(member, pool))
        }
        _ => false,
    }
}

/// Whether a clause's key is literals and nothing else, each one a label.
fn names_only_literals(key: &Schema, pool: &dyn Constants) -> bool {
    match key {
        Schema::Literal(index) => pool.constant(*index).as_ref().and_then(label_of).is_some(),
        Schema::Union(members) => members
            .iter()
            .all(|member| names_only_literals(member, pool)),
        _ => false,
    }
}

/// Whether a clause's key names a literal its label reads wider.
fn names_a_wide_key(key: &Schema, pool: &dyn Constants) -> bool {
    match key {
        Schema::Literal(index) => matches!(
            pool.constant(*index),
            Some(Operand::Integer(_) | Operand::Word(..))
        ),
        Schema::Union(members) => members.iter().any(|member| names_a_wide_key(member, pool)),
        _ => false,
    }
}

/// The numbers of a list one node of [`BUDGET`] reads.
///
/// **This bound is cost.** A list's numbers are read into one sorted set
/// ([`a_union_of_constants`]), at some 300 instructions a number where a node alone takes
/// up to twenty thousand, so a list spends by what it costs and one of thousands is read.
pub(crate) const NUMBERS_A_NODE: usize = 64;

/// The union of `members`, two of them constants or more, the constants of a kind among
/// them read as one set: an enumeration of names is one table built once
/// ([`Descr::of_words`]), where a table a name, joined two at a time, minimizes about four
/// a name; and one of numbers is one sorted list of intervals [LN26, §6.1], where a
/// list a number is sorted again at every join.
///
/// The same set spelled the same way: every constant is met with the one class its kind's
/// values are exactly, so the lines of two words, or of two numbers, differ in their
/// structure alone and are one line of the union.
#[inline(never)]
fn a_union_of_constants<'a>(
    members: impl ExactSizeIterator<Item = &'a Schema>,
    pool: &dyn Constants,
    budget: &Room,
    depth: u32,
) -> Option<Descr> {
    let mut held = Vec::with_capacity(members.len().min(BUDGET as usize));
    let mut words: Vec<(Kind, Vec<Vec<u8>>)> = Vec::new();
    let (mut integers, mut floats) = (Vec::new(), Vec::new());
    for member in members {
        let Schema::Literal(index) = member else {
            held.push(descend(member, pool, budget, depth)?);
            continue;
        };
        let constant = pool.constant(*index)?;
        match constant {
            Operand::Integer(value) => integers.push(value),
            Operand::Float(value) => floats.push(value),
            constant => {
                budget.take(1)?;
                match constant {
                    Operand::Word(word, kind) => match words.iter_mut().find(|(of, _)| *of == kind)
                    {
                        Some((_, beside)) => beside.push(word),
                        None => words.push((kind, vec![word])),
                    },
                    constant => held.push(singleton(&constant)?),
                }
            }
        }
    }
    budget.take((integers.len() + floats.len()).div_ceil(NUMBERS_A_NODE))?;
    if !integers.is_empty() {
        held.push(exactly(&Descr::of_integers(&integers), Kind::Int)?);
    }
    if !floats.is_empty() {
        held.push(exactly(&Descr::of_floats(&floats), Kind::Float)?);
    }
    for (kind, mut of_the_kind) in words {
        of_the_kind.sort_unstable();
        held.push(exactly(&words_in_halves(&of_the_kind, kind)?, kind)?);
    }
    held_joined_in_rounds(held, |a, b| a.union(&b))
}

/// The constant a member of a meet leaves out, where it is the complement of one.
fn constant_left_out(member: &Schema) -> Option<&Schema> {
    match member {
        Schema::Complement(inner) if matches!(**inner, Schema::Literal(_)) => Some(inner),
        _ => None,
    }
}

/// The meet of `members`, two of them complements of a constant or more: the others met,
/// and the constants left out of that at once.
///
/// `¬k₁ ∩ … ∩ ¬kₙ` is `¬(k₁ ∪ … ∪ kₙ)` [FCB08, Lem. 6.2], one complement of the one set
/// their list is, where a complement each splits the line it meets and meets the pieces.
#[inline(never)]
fn a_meet_leaving_constants_out(
    members: &[Schema],
    pool: &dyn Constants,
    budget: &Room,
    depth: u32,
) -> Option<Descr> {
    let left_out: Vec<&Schema> = members.iter().filter_map(constant_left_out).collect();
    let left_out = a_union_of_constants(left_out.into_iter(), pool, budget, depth)?.complement();
    let mut beside = members
        .iter()
        .filter(|member| constant_left_out(member).is_none());
    let Some(first) = beside.next() else {
        return Some(left_out);
    };
    let first = descend(first, pool, budget, depth)?;
    beside
        .try_fold(first, |whole, member| {
            whole.intersect(&descend(member, pool, budget, depth)?)
        })?
        .intersect(&left_out)
}

/// The set of `words`, in order, in as few tables as hold them: past the
/// state bound the two halves are two sets joined, whose lines stay apart where one table
/// holds no union of the two. `None` where one word is past the bound alone.
fn words_in_halves(words: &[Vec<u8>], kind: Kind) -> Option<Descr> {
    Descr::of_words(words, kind).or_else(|| {
        let (low, high) = words.split_at_checked(words.len().div_ceil(2))?;
        if high.is_empty() {
            return None;
        }
        words_in_halves(low, kind)?.union(&words_in_halves(high, kind)?)
    })
}

/// The values of `value` whose class is exactly `kind`'s builtin.
fn exactly(value: &Descr, kind: Kind) -> Option<Descr> {
    value.intersect(&Descr::instance_of(Class::exact(kind)))
}

/// The set holding one pooled value and nothing else, the model's singleton
/// [FCB08, §4.2].
///
/// The value at its exact type: a pooled constant is an exact `int`, `float`,
/// `str` or `bytes`, and a kind also holds the builtin's subclasses, so the
/// value is met with [`Class::exact`]. `bool` and `None` have no subclass.
fn singleton(constant: &Operand) -> Option<Descr> {
    match constant {
        Operand::Boolean(value) => Some(Descr::boolean(*value)),
        Operand::Integer(value) => exactly(&Descr::integer(*value), Kind::Int),
        Operand::Float(value) => exactly(&Descr::float(*value), Kind::Float),
        Operand::Word(word, kind) => exactly(&Descr::word(word, *kind)?, *kind),
        Operand::NoneType => Some(Descr::of_kind(Kind::NoneType)),
        // A class is a set of objects, not one value; a literal naming an
        // instance also pins *which* instance, which the descriptor cannot say.
        // A rational is only ever a bound's operand.
        Operand::Instance(_) | Operand::Rational { .. } => None,
    }
}

/// The sequences a shape spells, under the kind that reads them.
fn sequence(
    container: SeqKind,
    shape: &SeqShape,
    pool: &dyn Constants,
    budget: &Room,
    depth: u32,
) -> Option<Descr> {
    let kind = match container {
        SeqKind::List => Kind::List,
        SeqKind::Tuple => Kind::Tuple,
    };
    let prefix: Option<Vec<Descr>> = shape
        .prefix
        .iter()
        .map(|element| descend(element, pool, budget, depth))
        .collect();
    let tail = match &shape.tail {
        Some(element) => Some(descend(element, pool, budget, depth)?),
        None => None,
    };
    Descr::sequence(&prefix?, tail.as_ref(), kind)
}

/// A meet whose members do not lower one at a time, read with each refinement
/// met with the members that do, and `None` where a member that is no
/// refinement does not lower.
///
/// A refinement is its base met with its constraints' set [JV20, §3.2], and a
/// meet is associative and commutative [FCB08, Def. 4.1]. For `R` the meet of
/// the members that lower, `R ∩ (B ∩ C)` is `R ∩ ((B ∩ R) ∩ C)`, and
/// `R ∩ ¬(B ∩ C)` is `R ∩ ¬((B ∩ R) ∩ C)`, since a value of `R` lies in `R`
/// either way. So a length over `object` met with `str` reads as a length over
/// `str`, which [`lengths`] counts, where over `object` it refuses for the sets
/// and dicts the base also holds. The reading is exact: it gives no value and
/// takes none away, so a meet it lowers is the set the meet denotes, and a meet
/// whose members together still reach those kinds refuses as before.
///
/// Out of line, asked only after the meet failed to lower member by member, so
/// a meet that lowers carries none of it.
#[inline(never)]
fn refinements_within_the_rest(
    members: &[Schema],
    pool: &dyn Constants,
    budget: &Room,
    depth: u32,
) -> Option<Descr> {
    if !members.iter().any(|member| a_refinement(member).is_some()) {
        return None;
    }
    let mut rest: Option<Descr> = None;
    let mut within = Vec::new();
    for member in members {
        if bounds_patterns_keep_to(member, members) {
            continue;
        }
        match descend(member, pool, budget, depth) {
            Some(set) => {
                rest = Some(match rest {
                    Some(whole) => whole.intersect(&set)?,
                    None => set,
                });
            }
            None => within.push(a_refinement(member)?),
        }
    }
    let mut whole = rest?;
    for (base, constraints, negated) in within {
        let set = refine(base, constraints, Some(&whole), pool, budget, depth)?;
        whole = whole.intersect(&if negated { set.complement() } else { set })?;
    }
    Some(whole)
}

/// Whether `member` is a `str` under length bounds alone that the patterns of
/// another member, a `str` refinement too, keep every word to
/// ([`a_pattern_keeps_to`]). Such a member changes no value of the meet, `R ∩ L`
/// being `R` where `R` lies within `L`, so the meet is read without it, where
/// lowered on its own its bound may pass the counted automaton's states.
fn bounds_patterns_keep_to(member: &Schema, members: &[Schema]) -> bool {
    let Schema::Refine { base, constraints } = member else {
        return false;
    };
    matches!(&**base, Schema::Str)
        && constraints.iter().all(|bound| {
            matches!(bound, Constraint::MinLen(_) | Constraint::MaxLen(_))
                && members.iter().any(|other| match other {
                    Schema::Refine {
                        base,
                        constraints: patterns,
                    } => matches!(&**base, Schema::Str) && a_pattern_keeps_to(patterns, bound),
                    _ => false,
                })
        })
}

/// A meet member [`refinements_within_the_rest`] reads within the others: a
/// refinement's base and constraints, and whether the member is its complement.
fn a_refinement(member: &Schema) -> Option<(&Schema, &[Constraint], bool)> {
    let (inner, negated) = match member {
        Schema::Complement(inner) => (&**inner, true),
        member => (member, false),
    };
    match inner {
        Schema::Refine { base, constraints } => Some((base, constraints, negated)),
        _ => None,
    }
}

/// The base narrowed by every constraint, which is a meet, as a refined base
/// type is its base cut down by its refinement [JV20, §3.2].
///
/// Each constraint is a *set* here rather than a test, so narrowing is
/// intersection and the order the constraints are written in carries no meaning
/// -- which is what makes `Ge(0) ∧ Lt(0)` decide rather than run.
///
/// A constraint is asked of one value at a time, so a refinement of a union is
/// the union of its refined branches, as a meet distributes over a union
/// [FCB08, Def. 4.1]. `Annotated[int | float, Ge(0)]` is the non-negative ints
/// and the non-negative floats, each in the component that holds it, where the
/// union as one base lands in neither. And a constraint is Python's own
/// operation, whose error the walk reads as a non-match, so the base is read
/// outside the kinds no constraint of these can be asked of ([`unanswered`]):
/// `Annotated[int | str, Ge(0)]` holds no string, and a `str` met with
/// `Annotated[object, Ge(0)]` holds nothing.
///
/// `within` is a set the base is met with before a constraint is read, where a
/// meet reads the refinement within its other members
/// ([`refinements_within_the_rest`]).
fn refine(
    base: &Schema,
    constraints: &[Constraint],
    within: Option<&Descr>,
    pool: &dyn Constants,
    budget: &Room,
    depth: u32,
) -> Option<Descr> {
    if let Schema::Union(branches) = base {
        return branches.iter().try_fold(Descr::nothing(), |whole, branch| {
            whole.union(&refine(branch, constraints, within, pool, budget, depth)?)
        });
    }
    let mut narrowed = descend(base, pool, budget, depth)?;
    if let Some(within) = within {
        narrowed = narrowed.intersect(within)?;
    }
    narrowed.leave_out(
        constraints
            .iter()
            .fold(0, |parts, constraint| parts | unanswered(constraint, pool)),
    );
    // A base of kinds the constraints leave out holds no line, and a predicate
    // beside them is asked of nothing.
    if narrowed.holds_no_line() {
        return Some(narrowed);
    }
    for constraint in constraints {
        // A length bound the refinement's patterns keep to changes no value of it,
        // since a pattern admits only the strings it matches, and is left out: past
        // the counted automaton's states (`RegularSet::counted`) it would refuse the
        // lowering of a set it does not narrow.
        if a_pattern_keeps_to(constraints, constraint) {
            continue;
        }
        let Some(set) = constrained(constraint, &narrowed, pool) else {
            if matches!(constraint, Constraint::Predicate(_)) {
                budget.unread.set(true);
            }
            return None;
        };
        narrowed = narrowed.intersect(&set)?;
    }
    Some(narrowed)
}

/// Whether the patterns among `constraints` keep every string to the length bound
/// `bound`: a pattern's least length at or past a `MinLen`, or its
/// most at or below a `MaxLen` ([`RegularSet::lengths`]). Such a bound changes no
/// value of the refinement, so a reading may leave it out, and a refinement whose
/// patterns keep to a supertype's bound is below it on that bound.
pub(crate) fn a_pattern_keeps_to(constraints: &[Constraint], bound: &Constraint) -> bool {
    if !matches!(bound, Constraint::MinLen(_) | Constraint::MaxLen(_)) {
        return false;
    }
    constraints.iter().any(|constraint| {
        let Constraint::Regex(pattern) = constraint else {
            return false;
        };
        let Some(lengths) = RegularSet::pattern(pattern, Alphabet::Text)
            .and_then(|set| set.lengths(Alphabet::Text))
        else {
            return false;
        };
        match bound {
            Constraint::MinLen(least) => lengths.least >= *least,
            Constraint::MaxLen(most) => lengths.most.is_some_and(|longest| longest <= *most),
            _ => false,
        }
    })
}

/// Every kind, and no value outside them.
const EVERY_KIND: Parts = KINDLESS_PART - 1;

/// The kinds Python orders and divides with one another, the sum of their parts
/// being their union.
const NUMBERS: Parts = part(Kind::Bool) + part(Kind::Int) + part(Kind::Float);

/// The kinds `constraint` holds of no value of, whatever the value.
///
/// Python orders a number with numbers, a `str` with strings and a `bytes` with
/// `bytes`, takes a remainder of a number alone, and raises across the kinds,
/// which the walk reads as a non-match. It reads a value of a builtin kind at
/// the builtin, whatever a subclass writes ([`Constraint`]), so the kinds the
/// operand's own type does not order hold no value under the bound. The
/// operand's type is asked too, reflected, so the claim is made for a builtin's
/// exact value, a `Fraction` and a `Decimal`, the ones an [`Operand`] carries,
/// and for no other. A value of no kind answers for itself, and is never
/// claimed.
///
/// A length is claimed of `None` and the two `bool`s alone, whose types no class
/// derives from: an `int` and a `float` have none, and a class deriving from one
/// may write a `__len__`, which is the length of its values. A pattern is read
/// by [`words`], and a predicate may hold of anything.
fn unanswered(constraint: &Constraint, pool: &dyn Constants) -> Parts {
    match constraint {
        Constraint::Ge(index)
        | Constraint::Gt(index)
        | Constraint::Le(index)
        | Constraint::Lt(index)
        | Constraint::MultipleOf(index) => match pool.operand(*index) {
            Some(
                Operand::Boolean(_)
                | Operand::Integer(_)
                | Operand::Float(_)
                | Operand::Rational { .. },
            ) => EVERY_KIND & !NUMBERS,
            Some(Operand::Word(_, kind)) => EVERY_KIND & !part(kind),
            Some(Operand::NoneType) => EVERY_KIND,
            Some(Operand::Instance(_)) | None => 0,
        },
        Constraint::MinLen(_) | Constraint::MaxLen(_) => part(Kind::NoneType) + part(Kind::Bool),
        Constraint::Regex(_) | Constraint::Predicate(_) => 0,
    }
}

/// The set one constraint denotes, read under the kinds the base admits.
///
/// A bound is a set of *numbers* and a length bound a set of *words* or
/// *sequences*, so which component a constraint lands in depends on what it is
/// narrowing. A constraint the descriptor cannot read refuses: a predicate, a
/// bound over a base that is not whole numbers alone or floats alone, an
/// operand the base's component cannot spell, a length bound over a base
/// admitting a set, a dict or a value with no length, and a pattern whose
/// automaton is past its bound.
fn constrained(constraint: &Constraint, base: &Descr, pool: &dyn Constants) -> Option<Descr> {
    // A bound is a set of whole numbers, and `bool` is a kind of its own here,
    // so the set has to be spelled in both slots: `True` is `1` to every
    // comparison Python makes, and a bound that admits `1` admits it.
    //
    // **Refuses unless the base is whole numbers and nothing else**, for the
    // reason [`lengths`] refuses a length bound over a set or a dict. A bound
    // orders whatever a value's type orders -- a float, a string, a date -- and
    // these two components speak for two of those. Narrowing a float base to a
    // set of integers gives a *smaller* set than the schema denotes, and a
    // smaller set has a larger complement, which is a subtype proof no value
    // supports.
    let integers = |set: IntSet| {
        if !base.within(&[Kind::Int, Kind::Bool]) {
            return None;
        }
        let mut descr = Descr::nothing();
        descr.integers(set.clone());
        descr.booleans(
            [false, true]
                .into_iter()
                .filter(|boolean| set.holds(i64::from(*boolean)))
                .fold(BoolSet::EMPTY, |held, boolean| {
                    held.union(BoolSet::just(boolean))
                }),
        );
        Some(descr)
    };
    // The same shape for a float base, so a relation needing the descriptor
    // and mentioning `Annotated[float, Gt(0)]` is decided rather than declined.
    //
    // **Refuses unless the base is floats and nothing else**, for the reason the
    // integer side refuses: narrowing a wider base to a set of floats gives a
    // smaller set than the schema denotes, and a smaller set has a larger
    // complement. `nan` is outside every interval, which is what `FloatSet`'s
    // constructors already say and what Python's own comparisons do.
    let floats = |set: FloatSet| {
        if !base.within(&[Kind::Float]) {
            return None;
        }
        let mut descr = Descr::nothing();
        descr.floats(set);
        Some(descr)
    };
    // A bound's operand is whatever the caller wrote: `Annotated[float, Gt(0)]`
    // carries the *integer* zero, and it orders the floats all the same. So the
    // side a bound lands on is chosen by the **base**, not by the operand's own
    // type, and the operand is read as a number either way -- an integer past
    // 2^53 against its neighbors, as [`float_bound`] says.
    let float_bound = |constraint: &Constraint, index: &OperandIx| {
        float_bound(constraint, &pool.operand(*index)?)
    };
    let base_is_floats = base.within(&[Kind::Float]);
    // A word orders the words of its own kind, which the word component holds
    // as an automaton: read where the bound is a word and the base holds no
    // value but of that word's kind.
    if let Constraint::Ge(index)
    | Constraint::Gt(index)
    | Constraint::Le(index)
    | Constraint::Lt(index) = constraint
        && let Some(Operand::Word(bound, kind)) = pool.operand(*index)
        && base.within(&[kind])
    {
        let above = matches!(constraint, Constraint::Ge(_) | Constraint::Gt(_));
        let inclusive = matches!(constraint, Constraint::Ge(_) | Constraint::Le(_));
        return Descr::words_ordered(&bound, kind, above, inclusive);
    }
    match constraint {
        Constraint::Ge(index) | Constraint::Gt(index) if base_is_floats => {
            floats(float_bound(constraint, index)?)
        }
        Constraint::Le(index) | Constraint::Lt(index) if base_is_floats => {
            floats(float_bound(constraint, index)?)
        }
        Constraint::Ge(index)
        | Constraint::Gt(index)
        | Constraint::Le(index)
        | Constraint::Lt(index) => integers(integer_bound(constraint, &pool.operand(*index)?)?),
        Constraint::MultipleOf(index) => {
            let step = match pool.operand(*index)? {
                // A float reads a whole float step as the integer it equals. An
                // integer does not: it is rounded to a float first, so `2.0`
                // over an `int` base is left to the rules.
                Operand::Float(_) if !base_is_floats => return None,
                operand => step_over_floats(&operand)?,
            };
            if base_is_floats {
                floats(FloatSet::multiples_of(step)?)
            } else {
                integers(IntSet::multiple_of(step)?)
            }
        }
        Constraint::MinLen(least) => {
            lengths(base, &|kind| Descr::words_at_least(*least, kind), &|kind| {
                Descr::sequences_at_least(*least, kind)
            })
        }
        Constraint::MaxLen(most) => {
            lengths(base, &|kind| Descr::words_at_most(*most, kind), &|kind| {
                Descr::sequences_at_most(*most, kind)
            })
        }
        Constraint::Regex(pattern) => words(pattern, base),
        // A callback is a leaf the core cannot read, which is what makes it
        // opaque to the procedure beside this one too.
        Constraint::Predicate(_) => None,
    }
}

/// The integer a step over a base of floats is read as: an integer, a boolean, which
/// is the integer it is to `%` as to a comparison, or a whole float. A zero step is
/// refused before it is read.
fn step_over_floats(operand: &Operand) -> Option<i64> {
    match *operand {
        Operand::Integer(step) => Some(step),
        Operand::Boolean(step) => Some(i64::from(step)),
        Operand::Float(step) => whole_step(step),
        _ => None,
    }
}

/// The integer a whole float step equals, inside the `i64` range.
fn whole_step(step: f64) -> Option<i64> {
    #[expect(
        clippy::cast_possible_truncation,
        reason = "an integral float inside the i64 range converts exactly"
    )]
    (step.fract() == 0.0 && (-I64_EDGE..I64_EDGE).contains(&step)).then_some(step as i64)
}

/// Where an integer bound falls among the floats.
///
/// Every integer up to 2^53 is a float. Past that a bound may have *no* float
/// equal to it, and then the set it cuts is bounded by a neighbor rather than
/// by the bound itself -- which is a different set from the one the nearest
/// float would cut, in whichever direction that rounding went.
///
/// The neighbor is the one on the side the bound keeps, so the type has no
/// reading for the other side and no caller has a crossed case to answer.
enum Straddle {
    /// A float equals the bound.
    Exact(f64),
    /// No float does; this is the nearest one on the side the bound keeps --
    /// the smallest above it for a lower bound, the largest below it for an
    /// upper one.
    Beside(f64),
}

/// Which floats an integer bound cuts between.
///
/// `lower` picks the side: a lower bound is answered by the smallest float above
/// an inexact value, an upper bound by the largest below it, and both by the
/// value itself where it is exact.
fn straddle(value: i64, lower: bool) -> Straddle {
    #[expect(
        clippy::cast_precision_loss,
        reason = "the rounding is the thing measured: its direction picks the neighbor"
    )]
    let nearest = value as f64;
    #[expect(
        clippy::cast_possible_truncation,
        reason = "an integral float inside the i64 range converts exactly"
    )]
    let round_trip = nearest as i128;
    match round_trip.cmp(&i128::from(value)) {
        core::cmp::Ordering::Equal => Straddle::Exact(nearest),
        // The nearest float overshot, so it *is* the one above.
        core::cmp::Ordering::Greater if lower => Straddle::Beside(nearest),
        core::cmp::Ordering::Greater => Straddle::Beside(nearest.next_down()),
        core::cmp::Ordering::Less if lower => Straddle::Beside(nearest.next_up()),
        core::cmp::Ordering::Less => Straddle::Beside(nearest),
    }
}

/// The integers a comparison bound admits, for a base that is not the floats.
///
/// Python compares an `int` with a `float`, a `Fraction` or a `Decimal`
/// exactly, so such an operand is read as the integer on the near side of it,
/// and then as an integer bound is: `n > x` is `n > floor(x)` and `n >= x` is
/// `n >= ceil(x)`, so `n > 0.5` and `n > 0.0` are both `n >= 1`; the upper
/// bounds mirror them. The integer is held exactly at any width
/// ([`WideInt`]), so `n <= 1e100` admits every integer up to the one `1e100`
/// is. An infinite operand admits every integer or none, and `nan`, which
/// orders nothing, declines, as does a bound past [`WIDE_BITS`].
fn integer_bound(constraint: &Constraint, operand: &Operand) -> Option<IntSet> {
    Some(match whole_bound(constraint, operand)? {
        WholeBound::From(least) => IntSet::between(Some(least), None),
        WholeBound::To(most) => IntSet::between(None, Some(most)),
        WholeBound::Every => IntSet::all(),
        WholeBound::None => IntSet::empty(),
    })
}

/// The integers an order bound admits.
pub(crate) enum WholeBound {
    /// Those from this one up.
    From(WideInt),
    /// Those from this one down.
    To(WideInt),
    /// Every one, the bound being an infinity past them all.
    Every,
    /// None of them, the bound being the other infinity.
    None,
}

/// The integers `constraint`, an order bound at `operand`, admits: read as
/// [`integer_bound`] says, and `None` where that declines.
pub(crate) fn whole_bound(constraint: &Constraint, operand: &Operand) -> Option<WholeBound> {
    let lower = matches!(constraint, Constraint::Ge(_) | Constraint::Gt(_));
    let strict = matches!(constraint, Constraint::Gt(_) | Constraint::Lt(_));
    let bound = match operand {
        Operand::Integer(value) => WideInt::from(*value),
        Operand::Boolean(value) => WideInt::from(*value),
        Operand::Float(value) if value.is_infinite() => {
            return Some(if value.is_sign_positive() == lower {
                WholeBound::None
            } else {
                WholeBound::Every
            });
        }
        // `nan` is no integer, and declines here.
        Operand::Float(value) => WideInt::from_float(if lower == strict {
            value.floor()
        } else {
            value.ceil()
        })?,
        Operand::Rational { floor, ceil, .. } => {
            if lower == strict {
                floor.clone()
            } else {
                ceil.clone()
            }
        }
        _ => return None,
    };
    if bound.bits() > WIDE_BITS {
        return None;
    }
    Some(match (lower, strict) {
        (true, false) => WholeBound::From(bound),
        (true, true) => WholeBound::From(bound.succ()),
        (false, false) => WholeBound::To(bound),
        (false, true) => WholeBound::To(bound.pred()),
    })
}

/// `2^63`, the first float past the integers an `i64` holds; `-2^63` is the
/// least one it holds. `nan` is inside no range, so it declines here too.
const I64_EDGE: f64 = 9_223_372_036_854_775_808.0;

/// The bits an integer bound's magnitude may take.
///
/// Every finite float's integer takes at most 1024, so a bound written as a
/// float is never past it. An `int`, a `Fraction` or a `Decimal` past it
/// declines, so that a bound of a million digits builds no integer of a million
/// digits.
pub const WIDE_BITS: u64 = 1024;

/// The floats a comparison bound admits, for a base that is the floats.
///
/// An integer operand past 2^53 has no float equal to it, and rounding it to the
/// nearest one moves the boundary whichever way that rounding went -- naming a
/// set of floats the schema does not denote, in either direction. It is read
/// against its neighbors instead: a float is `>= n` exactly when it is at or
/// above the smallest float above `n`, and `<= n` exactly when it is at or below
/// the largest float below `n`. Strictness costs nothing there, since no float
/// equals the bound for `>` or `<` to exclude. A `Fraction` or a `Decimal` no
/// float equals is the same case, and the pool hands over its two neighbors.
/// Python compares each with a `float` exactly, and so does this.
fn float_bound(constraint: &Constraint, operand: &Operand) -> Option<FloatSet> {
    let lower = matches!(constraint, Constraint::Ge(_) | Constraint::Gt(_));
    let strict = matches!(constraint, Constraint::Gt(_) | Constraint::Lt(_));
    let value = float_edge(lower, operand)?;
    // No float equals an inexact bound, so `>` and `>=` admit the same ones and
    // the neighbor carries what the strictness would have.
    Some(match value {
        Straddle::Exact(bound) if strict => {
            if lower {
                FloatSet::above(bound)
            } else {
                FloatSet::below(bound)
            }
        }
        Straddle::Exact(bound) | Straddle::Beside(bound) => {
            if lower {
                FloatSet::at_least(bound)
            } else {
                FloatSet::at_most(bound)
            }
        }
    })
}

/// Where a bound's operand falls among the floats, on the side `lower` keeps.
fn float_edge(lower: bool, operand: &Operand) -> Option<Straddle> {
    Some(match *operand {
        Operand::Float(value) => Straddle::Exact(value),
        Operand::Integer(value) => straddle(value, lower),
        Operand::Boolean(value) => straddle(i64::from(value), lower),
        #[expect(
            clippy::float_cmp,
            reason = "one float handed over twice is the value, with no arithmetic between"
        )]
        Operand::Rational { below, above, .. } if below == above => Straddle::Exact(below),
        Operand::Rational { below, above, .. } => {
            Straddle::Beside(if lower { above } else { below })
        }
        _ => return None,
    })
}

/// The floats a list of order bounds and steps admits, each read as Python reads it of a
/// `float`: `None` where one is neither, or its operand is one the floats do not order or
/// `%` does not read as a float, and for an empty list, which admits `nan`.
///
/// A bound is read at its edge, a strict one at the float beside it, and the steps as the
/// one whose multiples they share, with no set built. So a step of any size is read, whole or
/// not, where the sets hold a whole one to [`MAX_PERIOD`](super::integers::MAX_PERIOD).
pub(crate) fn float_multiples(
    constraints: &[Constraint],
    pool: &dyn Constants,
) -> Option<FloatMultiples> {
    if constraints.is_empty() {
        return None;
    }
    let (mut least, mut most) = (f64::NEG_INFINITY, f64::INFINITY);
    let mut step = None;
    for constraint in constraints {
        let (Constraint::Ge(index)
        | Constraint::Gt(index)
        | Constraint::Le(index)
        | Constraint::Lt(index)) = constraint
        else {
            let Constraint::MultipleOf(index) = constraint else {
                return None;
            };
            let next = step_read_as_a_float(&pool.operand(*index)?)?;
            step = Some(FloatMultiples::step_beside(step, next));
            continue;
        };
        let lower = matches!(constraint, Constraint::Ge(_) | Constraint::Gt(_));
        let edge = match float_edge(lower, &pool.operand(*index)?)? {
            Straddle::Exact(bound) if bound.is_nan() => return None,
            // No float lies past an infinity, so a strict bound on one holds none.
            Straddle::Exact(bound) if matches!(constraint, Constraint::Gt(_)) => {
                if bound == f64::INFINITY {
                    return Some(FloatMultiples::between(
                        f64::INFINITY,
                        f64::NEG_INFINITY,
                        None,
                    ));
                }
                bound.next_up()
            }
            Straddle::Exact(bound) if matches!(constraint, Constraint::Lt(_)) => {
                if bound == f64::NEG_INFINITY {
                    return Some(FloatMultiples::between(
                        f64::INFINITY,
                        f64::NEG_INFINITY,
                        None,
                    ));
                }
                bound.next_down()
            }
            Straddle::Exact(bound) | Straddle::Beside(bound) => bound,
        };
        if lower {
            least = least.max(edge);
        } else {
            most = most.min(edge);
        }
    }
    Some(FloatMultiples::between(least, most, step))
}

/// The positive float `%` reads a step of a `float` as: an `int` or a `bool` at the float
/// nearest it, as Python converts it, and a `float` as itself. The multiples of a negative
/// step are its positive one's. A step of another type answers for itself, a `Decimal` by
/// raising, and is not read.
fn step_read_as_a_float(operand: &Operand) -> Option<f64> {
    #[expect(
        clippy::cast_precision_loss,
        reason = "`%` rounds an integer beside a float to the nearest one, as the cast does"
    )]
    let step = match *operand {
        Operand::Integer(step) => step as f64,
        Operand::Boolean(step) => f64::from(u8::from(step)),
        Operand::Float(step) => step,
        _ => return None,
    };
    (step.abs() > 0.0).then_some(step.abs())
}

/// The values of the base's kinds whose length the bound admits.
///
/// A length is not a word's alone, and for two of the kinds that have one it is
/// a property the representation can state: a word's length is a pattern over
/// its alphabet, and a sequence's is "any element, that many times", which is
/// as regular as any other shape the automaton holds. Both are built here and
/// unioned, so a base admitting words *and* sequences is bounded on each.
///
/// **Refuses for a base admitting anything else.** A set and a dict have a
/// length their components do not count, and a value with no length at all
/// fails the bound by raising -- which the walk reads as a non-member and this
/// cannot express. Lowering the bound while ignoring those kinds would give a
/// set larger than the schema denotes, and a larger set has a smaller
/// complement: a subtype proof no value supports.
fn lengths(
    base: &Descr,
    words: &dyn Fn(Kind) -> Option<Descr>,
    sequences: &dyn Fn(Kind) -> Option<Descr>,
) -> Option<Descr> {
    const WORDS: [Kind; 2] = [Kind::Str, Kind::Bytes];
    const SEQUENCES: [Kind; 2] = [Kind::List, Kind::Tuple];

    if !base.within(&[Kind::Str, Kind::Bytes, Kind::List, Kind::Tuple]) {
        return None;
    }
    // The first kind's part is the union so far, rather than a union with the
    // empty set: that union is a product of automata, one state per element
    // of a sequence bound, spent to rebuild the part it was given.
    let mut whole: Option<Descr> = None;
    let parts = WORDS
        .iter()
        .map(|kind| (*kind, words))
        .chain(SEQUENCES.iter().map(|kind| (*kind, sequences)));
    for (kind, part) in parts {
        if base.reaches(kind) {
            let part = part(kind)?;
            whole = Some(match whole {
                Some(whole) => whole.union(&part)?,
                None => part,
            });
        }
    }
    // The base lies within the counted kinds, so no part is built exactly when
    // the base is empty -- and a bound over an empty base denotes the empty
    // set, which is an answer rather than a refusal.
    Some(whole.unwrap_or_else(Descr::nothing))
}

/// The strings a pattern matches whole, whatever else the base admits.
///
/// A pattern matches the text of a string, and no other value has any: the
/// set is the pattern's language over `str`, `bytes` included among the kinds
/// it leaves out. [`refine`] meets it with the base, which drops the strings
/// the base does not hold and every value of another kind, so no kind beside
/// `str` needs reading here. Read over `bytes` as well, the set would be
/// larger than the schema denotes, and a larger set on the supertype side is
/// a subtype proof that no value supports: `Annotated[bytes, MaxLen(0)]`
/// below `Annotated[str | bytes, Regex("a*")]`, with `b""` standing against
/// it.
///
/// A base holding no string meets the pattern in nothing. That is an answer,
/// given before the automaton is built, so a pattern past its size bound
/// still decides it. A pattern listing more words than one table holds is their
/// union, as a union of as many constants is ([`words_in_halves`]).
fn words(pattern: &str, base: &Descr) -> Option<Descr> {
    if !base.reaches(Kind::Str) {
        return Some(Descr::nothing());
    }
    Descr::pattern(pattern, Kind::Str)
        .or_else(|| words_in_halves(&RegularSet::listed(pattern)?, Kind::Str))
}

#[cfg(test)]
mod tests;
