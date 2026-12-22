//! Rewriting a schema into another schema.
//!
//! Everything here takes a node and gives back a node with one thing changed:
//! an index moved to another validator's pool, a definition renumbered, a
//! reference unfolded once, a record opened, a definitions table pruned of what
//! nothing reaches. None of it decides anything about a value -- the shapes and
//! the questions asked of them are the parent module's -- and none of it edits
//! in place: a rewrite that changes nothing gives back `None` (or the node it
//! was handed), which is what lets an unchanged subtree keep its `Arc` instead
//! of being rebuilt beside itself.
//!
//! Every rewrite below is written against the child set
//! [`Schema::map_children`] maps rather than against the variants a second
//! time.

use std::cell::{Cell, RefCell};
use std::sync::Arc;

use rustc_hash::FxHashMap;

use super::{
    Attribute, Clauses, Constraint, Constraints, DefIx, DefShift, Field, Fields, MapClause,
    Members, Openness, OperandIx, Remap, Schema, SeqShape, already_said, canonical_clauses,
    clauses_over, share_attributes, share_clauses, share_fields, share_members, share_node,
    with_field_buffer, with_member_buffer,
};

/// An atom of a schema, which says of a value by itself whether it is in: a node no other
/// schema makes up, or one constraint of a refinement ([`Schema::materialized`]).
#[derive(Debug, Clone, Copy)]
pub enum Atom<'a> {
    /// A constant, a class, an attribute record or a reference.
    Node(&'a Schema),
    /// One constraint of a refinement.
    Constraint(&'a Constraint),
}

#[cfg(test)]
thread_local! {
    /// The bodies [`Schema::unfolded`] has built on this thread. The interner
    /// hands two equal constructions one handle, so the tree an unfolding
    /// returns looks alike with its memo or without; what the memo saves is the
    /// constructions, and this count is how a test reads them.
    pub(crate) static BODIES_UNFOLDED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Move a constraint list's indices, rebuilding it only where one moves -- and
/// rebuilding it in the order [`Schema::refine`] gives it.
///
/// A refinement's constraints are a set, sorted by a key that reads the pool
/// slot, so `Ge(3), Ge(5)` and `Ge(5), Ge(3)` are one list once each is built
/// in its own pool. Interning one pool into another can send two slots past
/// each other, and a list left in the order it held is then a second spelling
/// of the refinement: `==` reads through the slots and calls the two equal,
/// while a union compares terms and keeps both. Sorted again here, as
/// [`mapped_member_set`] sorts a member set.
fn remapped_constraints(constraints: &Constraints, remap: Remap<'_>) -> Option<Constraints> {
    let mut rebuilt: Option<Vec<Constraint>> = None;
    for (at, constraint) in constraints.iter().enumerate() {
        match constraint.remapped_where_moved(remap) {
            None => {
                if let Some(buffer) = rebuilt.as_mut() {
                    buffer.push(constraint.clone());
                }
            }
            Some(moved) => {
                let buffer = rebuilt.get_or_insert_with(|| {
                    constraints.iter().take(at).cloned().collect::<Vec<_>>()
                });
                buffer.push(moved);
            }
        }
    }
    rebuilt.map(|mut buffer| {
        buffer.sort();
        buffer.dedup();
        Constraints::from(&buffer[..])
    })
}

/// Map a member list, rebuilding it only where `f` changed a member.
///
/// Nothing is allocated until a member actually changes: a list `f` has nothing
/// to say about costs one call per member and no memory at all, which is the
/// whole point of asking whether it changed.
fn mapped_members(members: &Members, f: &impl Fn(&Schema) -> Option<Schema>) -> Option<Members> {
    // An empty list has nothing to map and needs no buffer: a homogeneous
    // sequence's prefix is one, and every pass over one reaches here.
    if members.is_empty() {
        return None;
    }
    with_member_buffer(|buffer| {
        // Shared rather than allocated: a list this walk has assembled before
        // -- which a repeated transform over a repeated subtree assembles again
        // -- is the handle the table gives back, and the buffer is dropped.
        fill_mapped(buffer, members, f).then(|| share_members(buffer))
    })
}

/// Fill `buffer` with `members` mapped through `f`, and say whether `f` changed
/// any. Nothing is written until a member changes: a list `f` has nothing to
/// say about costs one call per member and no memory at all.
fn fill_mapped(
    buffer: &mut Vec<Schema>,
    members: &Members,
    f: &impl Fn(&Schema) -> Option<Schema>,
) -> bool {
    let mut changed = false;
    for (at, member) in members.iter().enumerate() {
        match f(member) {
            None => {
                if changed {
                    buffer.push(member.clone());
                }
            }
            Some(mapped) => {
                if !changed {
                    buffer.extend(members.iter().take(at).cloned());
                    changed = true;
                }
                buffer.push(mapped);
            }
        }
    }
    changed
}

/// Map a member **set**, rebuilding it only where `f` changed a member -- and
/// rebuilding it canonical.
///
/// A join's or a meet's members are a set: the constructor sorts and
/// deduplicates them, and a reader is entitled to that order -- a table of
/// literals is read as the set it denotes by searching the list, and a search
/// over an unordered one answers by where a member happens to sit. Renumbering
/// is the one operation that puts a canonical list out of order: two
/// validators' pools are interned into one, each constant takes the position
/// it already has there or is given on arrival, and a table written the other
/// way round arrives with its indices descending. So a list this rebuilt is
/// sorted and deduplicated again, where the order it held is what `f` moved.
///
/// **Order is all a renumbering moves.** The table interning builds is
/// one-to-one, because a pool holds one slot per constant, so two members are
/// equal after it exactly when they were before, and a member stands beside
/// its own complement after it exactly when it did before. No law construction
/// settles has a new pair to fold, and putting each list back in order -- this
/// one, a refinement's constraints and a map's clauses -- leaves the term the
/// constructors would have built.
///
/// [`mapped_members`] is the positional half, for a sequence's prefix, where
/// order *is* the shape and may not be touched.
fn mapped_member_set(members: &Members, f: &impl Fn(&Schema) -> Option<Schema>) -> Option<Members> {
    if members.is_empty() {
        return None;
    }
    with_member_buffer(|buffer| {
        if !fill_mapped(buffer, members, f) {
            return None;
        }
        buffer.sort();
        buffer.dedup();
        Some(share_members(buffer))
    })
}

/// Map a field list, rebuilding it only where `f` changed a field's schema.
///
/// `f` is asked once per field, and the list is allocated only once a field has
/// answered: asking twice -- once to find out and once to build -- would run a
/// recursive transform twice per level, which is exponential in the depth.
fn mapped_fields(fields: &Fields, f: &impl Fn(&Schema) -> Option<Schema>) -> Option<Fields> {
    with_field_buffer(|buffer| {
        let mut changed = false;
        for (at, field) in fields.iter().enumerate() {
            match f(&field.schema) {
                None => {
                    if changed {
                        buffer.push(field.clone());
                    }
                }
                Some(schema) => {
                    if !changed {
                        buffer.extend(fields.iter().take(at).cloned());
                        changed = true;
                    }
                    buffer.push(field.with_schema(schema));
                }
            }
        }
        changed.then(|| share_fields(buffer))
    })
}

/// Map an attribute list, rebuilding it only where `f` changed an attribute's
/// schema, asked once per attribute for the reason [`mapped_fields`] gives.
fn mapped_attributes(
    attributes: &Arc<[Attribute]>,
    f: &impl Fn(&Schema) -> Option<Schema>,
) -> Option<Arc<[Attribute]>> {
    let mut rebuilt: Option<Vec<Attribute>> = None;
    for (at, attribute) in attributes.iter().enumerate() {
        match f(&attribute.schema) {
            None => {
                if let Some(buffer) = rebuilt.as_mut() {
                    buffer.push(attribute.clone());
                }
            }
            Some(schema) => {
                let buffer = rebuilt
                    .get_or_insert_with(|| attributes.iter().take(at).cloned().collect::<Vec<_>>());
                buffer.push(attribute.with_schema(schema));
            }
        }
    }
    rebuilt.map(|mut buffer| share_attributes(&mut buffer))
}

/// Map a clause list, rebuilding it only where `f` changed a key or a value --
/// and rebuilding it canonical.
///
/// Asked once per key and once per value, for the same reason as
/// [`mapped_fields`]. A map's clauses are a set ordered by their schemas, a
/// `Literal` key by its pool slot, so a rebuilt list is sorted and
/// deduplicated again for the reason [`mapped_member_set`] gives.
fn mapped_clauses(clauses: &Clauses, f: &impl Fn(&Schema) -> Option<Schema>) -> Option<Clauses> {
    let mut rebuilt: Option<Vec<MapClause>> = None;
    for (at, clause) in clauses.iter().enumerate() {
        let key = f(&clause.key);
        let value = f(&clause.value);
        if key.is_none() && value.is_none() {
            if let Some(buffer) = rebuilt.as_mut() {
                buffer.push(clause.clone());
            }
            continue;
        }
        let buffer =
            rebuilt.get_or_insert_with(|| clauses.iter().take(at).cloned().collect::<Vec<_>>());
        buffer.push(MapClause::of(
            key.unwrap_or_else(|| clause.key.clone()),
            value.unwrap_or_else(|| clause.value.clone()),
        ));
    }
    rebuilt.map(|mut buffer| {
        canonical_clauses(&mut buffer);
        share_clauses(&mut buffer)
    })
}

impl SeqShape {
    /// The same, rebuilding only what `f` changed, and `None` when it changed
    /// nothing: the sequence half of [`Schema::mapped_children`].
    pub(crate) fn mapped_elems(&self, f: &impl Fn(&Schema) -> Option<Schema>) -> Option<SeqShape> {
        let prefix = mapped_members(&self.prefix, f);
        let tail = self.tail.as_deref().map(f);
        match (&prefix, &tail) {
            (None, None | Some(None)) => None,
            _ => Some(SeqShape {
                prefix: prefix.unwrap_or_else(|| self.prefix.clone()),
                tail: match (tail, &self.tail) {
                    (Some(Some(mapped)), _) => Some(share_node(mapped)),
                    (_, held) => held.clone(),
                },
            }),
        }
    }
}

/// Which side of an inclusion a schema is read on.
///
/// An unfolding cuts the reference no finite representation holds, and a reading of an
/// atom nothing is known of cuts the atom ([`Schema::materialized`]). Which
/// lattice bound a part is cut to depends on the side [AC93, §3.4]. Named rather than
/// spelled as a `bool`, because the two members are what the soundness of a
/// difference turns on and a call site reading `true` says nothing about which
/// side that is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Polarity {
    /// A cut part becomes the top, so the set read is at least the one
    /// the schema denotes: the subject's side of a difference read for its
    /// emptiness, and the supertype's of one read for a value.
    Widen,
    /// A cut part becomes the bottom, so the set read is at most the
    /// one the schema denotes: the supertype's side of a difference read for
    /// its emptiness, and the subject's of one read for a value.
    Narrow,
}

impl Polarity {
    /// The side a complement puts the schema under it on, the polarity a
    /// finite approximation reads off a path [AC93, §3.4].
    #[must_use]
    pub(crate) fn flipped(self) -> Polarity {
        match self {
            Polarity::Widen => Polarity::Narrow,
            Polarity::Narrow => Polarity::Widen,
        }
    }

    /// The lattice bound a part cut on this side is read as.
    const fn cut(self) -> Schema {
        match self {
            Polarity::Widen => Schema::ANYTHING,
            Polarity::Narrow => Schema::Nothing,
        }
    }
}

/// The unfolded bodies of definitions, by the definition, the unfoldings left at the
/// reference and the polarity.
type Bodies = FxHashMap<(DefIx, u32, Polarity), Schema>;

/// The bodies [`Schema::unfolded`] built of the definitions it was last asked under.
///
/// An unfolding is a function of the definitions, so the bodies stand while those are the
/// same and are dropped with them: a thread holds one table's. The tables are compared
/// whole, which ends at the first node two bodies share, as those of one relation do.
#[derive(Default)]
struct Unfolded {
    definitions: Vec<Schema>,
    bodies: RefCell<Bodies>,
}

thread_local! {
    static UNFOLDED: RefCell<Unfolded> = RefCell::default();
}

impl Schema {
    /// This schema with its references unfolded, and the cut replaced by the
    /// bound the position makes sound: an unfolding denotes what the reference
    /// does [AC93, §3.2], and the cut is a finite approximation [AC93, §3.4].
    ///
    /// A set representation holds no cycle, so without this a recursive schema
    /// could not be lowered at all and every relation over one would be left to
    /// the structural rules -- including relations a single unfolding settles,
    /// like a meet with a kind the body never admits. Unfolding `unfolds` times
    /// and putting a *bound* where the reference would have been gives a schema
    /// the descriptor can hold and an answer that still holds of the original,
    /// provided the bound is chosen for the position.
    ///
    /// [`Polarity`] says which. Widening cuts to the top, so the result denotes
    /// a superset: proving *that* empty proves the original empty. Narrowing --
    /// under a complement -- cuts to the bottom and the result denotes a subset,
    /// which is what keeps a difference sound. `Complement` is the only node
    /// that flips the polarity: every other one is monotone in what it holds, a
    /// map clause included, since widening a clause only makes more dicts
    /// covered by it.
    ///
    /// **A difference cut one way answers one way.** With the subject widened,
    /// an inhabited reading names a value of the widened set rather than of the
    /// real one, and refutes nothing; with the subject narrowed, an empty
    /// reading proves nothing. The caller that reads the difference is where
    /// that condition is held.
    ///
    /// A schema with no reference is returned as it stands, so the caller pays
    /// nothing for the common case.
    ///
    /// **One body is unfolded once a level.** What a reference unfolds to is a
    /// function of its definition, the unfoldings left and the polarity alone,
    /// so each such triple is built once and every reference to it holds that
    /// one handle. A body naming its definition `m` times unfolded twice is
    /// then two copies of the body, where a copy per reference is `m` copies of
    /// `m`: a fixpoint of thousands of keys built that many million nodes, which
    /// the lowering then refused past its budget unread. The bodies outlast the call
    /// ([`Unfolded`]): a relation unfolds schema after schema over one table of
    /// definitions.
    #[must_use]
    pub(crate) fn unfolded(
        &self,
        definitions: &[Schema],
        unfolds: u32,
        polarity: Polarity,
    ) -> Schema {
        UNFOLDED.with_borrow_mut(|held| {
            if held.definitions != definitions {
                *held = Unfolded {
                    definitions: definitions.to_vec(),
                    bodies: RefCell::default(),
                };
            }
            self.unfolded_sharing(definitions, unfolds, polarity, &held.bodies)
        })
    }

    /// [`unfolded`](Self::unfolded), with the bodies already unfolded, by
    /// definition, unfoldings left at the reference and polarity.
    fn unfolded_sharing(
        &self,
        definitions: &[Schema],
        unfolds: u32,
        polarity: Polarity,
        bodies: &RefCell<Bodies>,
    ) -> Schema {
        match self {
            Schema::Ref(index) => match definitions.get(index.get()) {
                Some(body) if unfolds > 0 => {
                    let key = (*index, unfolds, polarity);
                    if let Some(done) = bodies.borrow().get(&key) {
                        return done.clone();
                    }
                    let done = body.unfolded_sharing(definitions, unfolds - 1, polarity, bodies);
                    #[cfg(test)]
                    BODIES_UNFOLDED.with(|built| built.set(built.get() + 1));
                    bodies.borrow_mut().insert(key, done.clone());
                    done
                }
                // Out of unfoldings, or a reference to a definition this caller
                // does not hold: the bound stands in for what is not read.
                _ => polarity.cut(),
            },
            // A marker for a definition still being built. Nothing can be read
            // from it, so the bound stands in for it too.
            Schema::SelfRef(_) => polarity.cut(),
            Schema::Complement(inner) => Schema::Complement(share_node(inner.unfolded_sharing(
                definitions,
                unfolds,
                polarity.flipped(),
                bodies,
            ))),
            other => other.map_children(&|child| {
                child.unfolded_sharing(definitions, unfolds, polarity, bodies)
            }),
        }
    }

    /// This schema with every definition index rewritten by `table`.
    ///
    /// An index the table drops cannot be reached from a schema this is called
    /// on -- that is what made it droppable -- so it is left as it stands rather
    /// than guessed at. A set is sorted and deduplicated again where an index
    /// in it moved, so a table that sends no two indices to one keeps every set
    /// canonical (`a_renumbered_set_is_canonical`).
    #[must_use]
    pub fn renumbered(&self, table: &[Option<DefIx>]) -> Schema {
        if let Schema::Ref(index) = self {
            return match table.get(index.get()).copied().flatten() {
                Some(moved) => Schema::Ref(moved),
                None => self.clone(),
            };
        }
        self.map_children(&|child| child.renumbered(table))
    }

    /// Rebuild this node with every child schema mapped through `f`, leaving the
    /// node's own payloads -- the container kind, a field's name and
    /// required-ness, a pooled index, a constraint -- exactly as they are.
    ///
    /// **This is where a rewrite reads the child set of each variant**, and
    /// `push_children` is where a reading does: the two walks that state it,
    /// which `the_functor_and_the_traversal_describe_the_same_children` holds
    /// to one set. A walk that only descends -- moving indices, resolving a
    /// self-reference -- inherits the child set from here instead of spelling
    /// the descent out per pass. Spelled per pass, the compiler forces an arm
    /// without being able to check that the arm recursed into everything, and a
    /// forgotten child is a silent stale subtree.
    ///
    /// A new variant carrying a child schema must map it here, or every pass
    /// built on this drops it. A new variant carrying a *pooled index* must also
    /// be handled in `remapped_where_moved`, behind
    /// [`remapped_by`](Self::remapped_by), which is why that match takes no
    /// wildcard.
    pub(crate) fn map_children(&self, f: &impl Fn(&Schema) -> Schema) -> Schema {
        self.mapped_children(&|child| Some(f(child)))
            .unwrap_or_else(|| self.clone())
    }

    /// The schema with each complement of complements read as what it denotes, and each
    /// member of a meet or a union read beside the others, or `None` where nothing is.
    ///
    /// `~(~A & ~B)` is `A | B`, `A & ~(A & B)` is `A & ~B`, and `A | (~A & B)` is `A | B`,
    /// and so are their duals, since union, meet and complement are those of sets
    /// [FCB08, Def. 4.1]. Where a value is in `A`, a member standing inside another is the
    /// top, and the bottom where the value is in none. `settled` says which members a
    /// caller's code cannot answer two ways, which alone are read beside another.
    ///
    /// **Each reading takes nodes away**, the bound that stands for a member folded by the
    /// constructor that holds it, so the rewriting ends with nothing left to read, or past
    /// [`BESIDE_STEPS`] with the schema read so far, which is the same set.
    ///
    /// Not a law the constructors apply: `~(~A & ~B)` keeps its spelling, and with it
    /// `~~X == X` for `X` the meet.
    pub(crate) fn complements_canceled(&self, settled: &dyn Fn(&Schema) -> bool) -> Option<Schema> {
        Beside {
            settled,
            left: Cell::new(BESIDE_STEPS),
        }
        .read(self)
    }

    /// The schema with every complement of a union or of a meet pushed past it, down to the
    /// atoms a complement stands on: the meet of the complements of a union's branches,
    /// and the union of those of a meet's members [FCB08, Lem. 6.2]. `None` where it holds
    /// no complement of either.
    ///
    /// The unions, meets and complements a schema is built of at its top are read and not
    /// what a container holds, which a rule asks as a question of its own. Read through
    /// every container as well, the relations between 6,312 real JSON Schemas and edits of
    /// them take a tenth longer and no more of them are decided.
    pub(crate) fn complements_pushed_to_atoms(&self) -> Option<Schema> {
        let outside = |member: &Schema| {
            let outside = member.clone().complement();
            outside.complements_pushed_to_atoms().unwrap_or(outside)
        };
        match self {
            Schema::Union(members) => mapped_members(members, &Schema::complements_pushed_to_atoms)
                .map(|read| Schema::union(read.iter().cloned())),
            Schema::Intersection(members) => {
                mapped_members(members, &Schema::complements_pushed_to_atoms)
                    .map(|read| Schema::meet(read.iter().cloned()))
            }
            Schema::Complement(inner) => match &**inner {
                Schema::Union(members) => Some(Schema::meet(members.iter().map(outside))),
                Schema::Intersection(members) => Some(Schema::union(members.iter().map(outside))),
                _ => None,
            },
            _ => None,
        }
    }

    /// [`complements_pushed_to_atoms`](Self::complements_pushed_to_atoms) of a set a root
    /// question is asked of: a meet keeps each complement of a meet it holds. `R & ~(A & B)`
    /// is read as `R` below `A & B`, where pushed it is a meet holding a union
    /// [FCB08, Lem. 6.2], and a meet of twenty-five is left open in three times the time.
    pub(crate) fn complements_pushed_to_ask(&self) -> Option<Schema> {
        let Schema::Intersection(members) = self else {
            return self.complements_pushed_to_atoms();
        };
        mapped_members(members, &|member| match member {
            Schema::Complement(inner) if matches!(**inner, Schema::Intersection(_)) => None,
            member => member.complements_pushed_to_atoms(),
        })
        .map(|read| Schema::meet(read.iter().cloned()))
    }

    /// The set this schema denotes at the most, or at the least, where `known` declines some
    /// of its atoms, whatever set each of those is: the maximal and the minimal
    /// materialization of a type whose unknown parts are its `?` [CD24, §2.2]. `None` where
    /// every atom is known, so the schema is its own bound.
    ///
    /// Every position is covariant but the inside of a complement, a key a clause governs
    /// among them, since the clauses of a mapping cover its keys between them. So an unknown
    /// atom is read as the top where the schema is widened and as the bottom where it is
    /// narrowed, turned over by each complement above it. A refinement is a meet with its
    /// constraints, so widened it drops the ones unknown, and narrowed it is empty where
    /// one is, as a sequence is with a position no value fills and a record with a required
    /// key no value stands under [Cas23, (11)]. Two places naming one atom are read apart,
    /// which leaves the bound a bound.
    pub fn materialized(
        &self,
        side: Polarity,
        known: &impl Fn(Atom<'_>) -> bool,
    ) -> Option<Schema> {
        let read = |child: &Schema| child.materialized(side, known);
        match self {
            Schema::Literal(_)
            | Schema::Instance(_)
            | Schema::AttrRecord { .. }
            | Schema::Ref(_)
            | Schema::SelfRef(_)
                if !known(Atom::Node(self)) =>
            {
                Some(side.cut())
            }
            Schema::Complement(inner) => inner
                .materialized(side.flipped(), known)
                .map(Schema::complement),
            Schema::Union(members) => {
                mapped_members(members, &read).map(|read| Schema::union(read.iter().cloned()))
            }
            Schema::Intersection(members) => {
                mapped_members(members, &read).map(|read| Schema::meet(read.iter().cloned()))
            }
            Schema::Refine { base, constraints } => {
                let is_known = |constraint: &&Constraint| known(Atom::Constraint(constraint));
                if constraints.iter().all(|constraint| is_known(&constraint)) {
                    return read(base).map(|base| Schema::refine(base, constraints.to_vec()));
                }
                Some(match side {
                    Polarity::Narrow => Schema::Nothing,
                    Polarity::Widen => Schema::refine(
                        read(base).unwrap_or_else(|| (**base).clone()),
                        constraints.iter().filter(is_known).cloned().collect(),
                    ),
                })
            }
            _ => self.mapped_children(&read).map(|read| {
                if read.lacks_a_part() {
                    Schema::Nothing
                } else {
                    read
                }
            }),
        }
    }

    /// Whether a part every value of this container holds is written as the bottom: a
    /// position of a sequence, or the value under a record's required key.
    fn lacks_a_part(&self) -> bool {
        match self {
            Schema::Seq { shape, .. } => shape.prefix.contains(&Schema::Nothing),
            Schema::KeyedMap { fields, .. } => fields
                .iter()
                .any(|field| field.required && field.schema == Schema::Nothing),
            _ => false,
        }
    }

    /// The same descent, rebuilding only what `f` actually changed.
    ///
    /// `f` answers `None` for a child it leaves alone, and this answers `None`
    /// for a node every child of which came back that way -- so a pass over a
    /// subtree it has nothing to say about allocates nothing and the caller
    /// keeps the handle it already had. The pass that has something to say
    /// about every node pays one comparison per child for the privilege, which
    /// is the trade the shared representation makes worth taking: what it
    /// saves is a rebuild of everything beneath the node, and what it costs is
    /// an `Option` the optimizer sees through.
    ///
    /// [`map_children`](Self::map_children) is this with `f` that always
    /// answers `Some`, so a rewrite of either kind reads one statement of the
    /// child set.
    fn mapped_children(&self, f: &impl Fn(&Schema) -> Option<Schema>) -> Option<Schema> {
        match self {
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
            | Schema::SelfRef(_) => None,
            Schema::Seq { container, shape } => shape.mapped_elems(f).map(|shape| Schema::Seq {
                container: *container,
                shape,
            }),
            Schema::Coll { container, element } => f(element).map(|element| Schema::Coll {
                container: *container,
                element: share_node(element),
            }),
            Schema::Complement(inner) => {
                f(inner).map(|inner| Schema::Complement(share_node(inner)))
            }
            Schema::Union(members) => mapped_member_set(members, f).map(Schema::Union),
            Schema::Intersection(members) => {
                mapped_member_set(members, f).map(Schema::Intersection)
            }
            Schema::KeyedMap { fields, defaults } => {
                let mapped_fields = mapped_fields(fields, f);
                let mapped_clauses = mapped_clauses(defaults, f);
                if mapped_fields.is_none() && mapped_clauses.is_none() {
                    return None;
                }
                Some(Schema::KeyedMap {
                    fields: mapped_fields.unwrap_or_else(|| fields.clone()),
                    defaults: mapped_clauses.unwrap_or_else(|| defaults.clone()),
                })
            }
            Schema::AttrRecord { fields } => {
                mapped_attributes(fields, f).map(|fields| Schema::AttrRecord { fields })
            }
            Schema::Refine { base, constraints } => f(base).map(|base| Schema::Refine {
                base: share_node(base),
                constraints: constraints.clone(),
            }),
        }
    }

    /// Rebuild this schema against another validator's pools, moving every
    /// payload the way `remap` moves its index space.
    ///
    /// The arms here are exactly the nodes that *carry* an index; the structural
    /// descent is [`map_children`](Self::map_children). The match in
    /// [`remapped_where_moved`](Self::remapped_where_moved) deliberately takes
    /// **no wildcard**: a variant that carries a pooled index and reaches
    /// this by a catch-all would keep its index and read a real object of the
    /// wrong kind, which is a plausible wrong verdict rather than a crash. Listing
    /// the structural variants costs a line each and makes a new variant a
    /// compile error here, where the decision belongs.
    fn remapped_by(&self, remap: Remap<'_>) -> Schema {
        self.remapped_where_moved(remap)
            .unwrap_or_else(|| self.clone())
    }

    /// The same rebuild, answering `None` where no index below this node moves.
    ///
    /// Combining two validators shifts one side's indices and leaves the
    /// other's where they are, so a rebuild of both would spend half of every
    /// composition arriving at the tree it started from. An index that does not
    /// move says so, and a node all of whose children said so is returned as
    /// the handle the caller already held.
    fn remapped_where_moved(&self, remap: Remap<'_>) -> Option<Schema> {
        match self {
            Schema::Literal(index) => {
                let moved = index.remapped_by(remap);
                (moved != *index).then_some(Schema::Literal(moved))
            }
            Schema::Instance(index) => {
                let moved = index.remapped_by(remap);
                (moved != *index).then_some(Schema::Instance(moved))
            }
            Schema::Ref(index) => {
                let moved = index.remapped_by(remap);
                (moved != *index).then_some(Schema::Ref(moved))
            }
            Schema::Refine { base, constraints } => {
                let moved_base = base.remapped_where_moved(remap);
                let moved_constraints = remapped_constraints(constraints, remap);
                if moved_base.is_none() && moved_constraints.is_none() {
                    return None;
                }
                Some(Schema::Refine {
                    base: moved_base.map_or_else(|| Arc::clone(base), share_node),
                    constraints: moved_constraints.unwrap_or_else(|| Arc::clone(constraints)),
                })
            }
            // No payload of its own: descend through the child set the rewrite
            // walk states. Spelled out rather than caught by `_` so a new
            // variant with an index cannot arrive here silently.
            Schema::Anything(_)
            | Schema::Nothing
            | Schema::NoneType
            | Schema::Bool
            | Schema::Int
            | Schema::Float
            | Schema::Str
            | Schema::Bytes
            | Schema::SelfRef(_)
            | Schema::Seq { .. }
            | Schema::Coll { .. }
            | Schema::Complement(_)
            | Schema::Union(_)
            | Schema::Intersection(_)
            | Schema::KeyedMap { .. }
            | Schema::AttrRecord { .. } => self.mapped_children(&|s| s.remapped_where_moved(remap)),
        }
    }

    /// Return a copy with pool indices remapped through `lit_map` and
    /// definition references offset by `def_offset`.
    ///
    /// Used when composing two compiled validators: the second pool is
    /// interned into the first, `lit_map` the old->new table that interning
    /// builds, so identity-shared constants collapse to one index and the second
    /// schema's `Literal`/`Instance`/`Refine` indices move to theirs, and the
    /// definitions tables are concatenated, so its `Ref` indices move past the
    /// first table's length.
    #[must_use]
    pub fn reindexed(&self, lit_map: &[usize], def_offset: DefShift) -> Schema {
        self.remapped_by(Remap {
            lit_map,
            defs: def_offset,
        })
    }

    /// Replace each `SelfRef(token)` with `Ref(ref_id)`, leaving other tokens
    /// (from enclosing `recursive` definitions) untouched.
    #[must_use]
    pub fn resolve_self(&self, token: u64, ref_id: DefIx) -> Schema {
        self.self_resolved(token, ref_id)
            .unwrap_or_else(|| self.clone())
    }

    /// The same rewrite, answering `None` where no `SelfRef(token)` lies below
    /// this node.
    ///
    /// A fixpoint's marker sits at the few places the body names it, so a
    /// rewrite of every node would copy the whole body to change those places.
    /// A subtree holding no marker says so, and a node all of whose children
    /// said so is kept as the handle the caller already held; the caller reads
    /// whether the fixpoint is named at all off `is_some`, with no comparison of
    /// the trees.
    #[must_use]
    pub fn self_resolved(&self, token: u64, ref_id: DefIx) -> Option<Schema> {
        match self {
            Schema::SelfRef(t) if *t == token => Some(Schema::Ref(ref_id)),
            // Every other node keeps its payloads and passes the rewrite down. A
            // wildcard is right here, unlike in `remapped_by`: this pass rewrites
            // one marker and touches nothing else, so it is already correct for a
            // variant that does not exist yet -- provided that variant's children
            // are mapped in `mapped_children`, which is the one place to add them.
            other => other.mapped_children(&|s| s.self_resolved(token, ref_id)),
        }
    }

    /// Return a copy with every [`Schema::KeyedMap`] in the tree set to `open`:
    /// under a field, a clause's key or value, a union, a meet or a complement.
    ///
    /// This backs the `open`/`close` methods. **Openness is the default of the
    /// region no clause claims**, the open and closed records of [Cas23, §3.2]
    /// read over key types [Cas23, §4.4], where a clause is a key-type region
    /// carrying its own default, so the operators rewrite that one region and
    /// leave every claimed one alone. A record claims none, which is why
    /// opening it frees every key and closing it refuses every key -- the
    /// record is the special case, not the general one. A mapping claims one,
    /// so `dict[str, int]` opened still says what a `str` key maps to and frees
    /// only the key-types beside it.
    ///
    /// It is a rewrite of the term, not an operation on the set: two terms for
    /// one set may open, or close, to two. A meet of two open records and the
    /// record of their fields are one set, and closing the meet closes each
    /// record on its own, to two records no dict belongs to both of.
    ///
    /// **The labels are read on the semantic `dom` first.** Naming a key and
    /// giving it exactly what the record already gives every key it does not
    /// name says nothing, so `{"a?": nothing}` and `{}` are one record -- and
    /// unless the redundant name is dropped they open to different ones, which
    /// would part one record by how it was written.
    #[must_use]
    pub fn with_records_open(&self, open: Openness) -> Schema {
        self.records_opened(open).unwrap_or_else(|| self.clone())
    }

    /// The same transform, answering `None` for a subtree it leaves alone.
    ///
    /// A schema with no record under it is returned to the caller as the handle
    /// it already had: opening a list of integers rebuilt every node of it to
    /// arrive back where it started, and a record whose catch-all already says
    /// what the openness asks for is in the same position.
    fn records_opened(&self, open: Openness) -> Option<Schema> {
        match self {
            // The one node this transform is about: every keyed map rewrites
            // the default of the region its clauses leave over. Having no field
            // does not make one a mapping, and having one does not exempt it --
            // what a clause claims is a region, and the operator is about the
            // rest.
            Schema::KeyedMap { fields, defaults } => {
                // The clauses are part of the tree as well: a mapping's value may
                // be a record, `dict[str, {"b": int}]`, and that record is opened
                // with the rest. Read first, because the region the clauses leave
                // over is a property of the clauses as they stand afterwards.
                let inner = mapped_clauses(defaults, &|schema| schema.records_opened(open));
                let current = inner.as_ref().unwrap_or(defaults);
                let wanted = clauses_over(current, open);
                let opened = mapped_fields(fields, &|schema| schema.records_opened(open));
                let updated = opened.as_ref().unwrap_or(fields);
                // A name is judged as it stands afterwards too, against those
                // clauses, and this one test decides both whether the node is
                // rebuilt and which names the rebuilt node keeps. So whether a
                // name survives turns on what that name says alone, never on
                // another name beside it. It is judged against the clauses the
                // rewrite leaves as well: a name they say is said twice in the
                // result, and judged on a second pass it would be dropped there,
                // so the operators would not be idempotent by `==`.
                let said =
                    |field: &Field| already_said(field, current) || already_said(field, &wanted);
                let dropping = updated.iter().any(said);
                if !dropping && opened.is_none() && *defaults == wanted {
                    return None;
                }
                let updated = opened.unwrap_or_else(|| fields.clone());
                if !dropping {
                    // The names and their order are the ones this node already
                    // had, so the list is canonical without being sorted again.
                    return Some(Schema::KeyedMap {
                        fields: updated,
                        defaults: wanted,
                    });
                }
                // A field a name says twice -- once as its own and once through
                // the catch-all the openness adds -- is dropped, and the list
                // has to be assembled again around the hole.
                Some(with_field_buffer(|kept| {
                    kept.extend(updated.iter().filter(|field| !said(field)).cloned());
                    Schema::keyed_map_from(kept, Arc::clone(&wanted))
                }))
            }
            // Every other node carries the transform to its children and keeps
            // its own payloads. Spelling the descent out here again is what let
            // it end in a wildcard, where a new child-carrying variant would be
            // cloned unopened rather than failing to compile.
            // Refolded, because this transform can *make* a shape the
            // constructors promise never survives them: opening the records in
            // `{a: int} | ~{a: int}` maps both sides to one schema beside its own
            // complement, and a rule downstream is entitled to assume no such
            // shape exists. [`map_children`] itself stays raw -- reindexing uses
            // it to relabel pool slots, and a relabeling that changed the shape
            // would not be one.
            _ => self
                .mapped_children(&|s| s.records_opened(open))
                .map(Schema::refolded),
        }
    }

    /// This node rebuilt through its own smart constructor.
    ///
    /// The children are already whatever they should be; only the node itself
    /// may have become a shape construction folds. Written as one step so a
    /// transform can descend with [`map_children`](Self::map_children) and
    /// still leave the tree in the shape the constructors guarantee.
    fn refolded(self) -> Schema {
        match self {
            Schema::Union(members) => Schema::union(members.iter().cloned()),
            Schema::Intersection(members) => Schema::meet(members.iter().cloned()),
            Schema::Complement(inner) => Arc::unwrap_or_clone(inner).complement(),
            other => other,
        }
    }
}

impl Constraint {
    /// This constraint against another validator's pool.
    ///
    /// A length bound and a regex pattern are not pool indices and are carried
    /// through untouched. The type says so for the length: a `usize` has no
    /// `remapped_by`, so an arm that must not move an index cannot.
    fn remapped_where_moved(&self, remap: Remap<'_>) -> Option<Constraint> {
        let moved = |index: OperandIx| {
            let moved = index.remapped_by(remap);
            (moved != index).then_some(moved)
        };
        match self {
            Constraint::Ge(index) => moved(*index).map(Constraint::Ge),
            Constraint::Gt(index) => moved(*index).map(Constraint::Gt),
            Constraint::Le(index) => moved(*index).map(Constraint::Le),
            Constraint::Lt(index) => moved(*index).map(Constraint::Lt),
            // Neither carries an index, so neither can move.
            Constraint::MinLen(_) | Constraint::MaxLen(_) | Constraint::Regex(_) => None,
            Constraint::MultipleOf(index) => moved(*index).map(Constraint::MultipleOf),
            Constraint::Predicate(index) => {
                let moved = index.remapped_by(remap);
                (moved != *index).then_some(Constraint::Predicate(moved))
            }
        }
    }
}

/// A schema and the definitions it can still reach, with the rest dropped.
///
/// A fold can leave a definition behind: `json | ~json` is the top and carries
/// the fixpoint's body no reference names any more. Dead weight in itself, and
/// worse than that for equality -- the definitions are part of what two
/// validators are compared on, so the top built that way would not be the top
/// built any other way if it were kept. Two schemas differ when their
/// *reachable* definitions differ, which is what this makes true by leaving
/// nothing else.
///
/// The traversal is the reachability of a graph whose edges are `Ref` nodes:
/// what the schema names, what those name, and no further. It stops at the
/// last definition it reaches, since a walk that has reached every one has
/// nothing left to find: a validator holding no definition, which is most of
/// them, is not walked at all, and one whose references sit near the root is
/// walked that far. Every validator a build or a composition makes passes
/// through here and then through the measure, which walks the whole tree, so a
/// walk past the last reference would be a second pass that answers alike.
#[must_use]
pub fn pruned(schema: Schema, definitions: Vec<Schema>) -> (Schema, Vec<Schema>) {
    let mut unreached = definitions.len();
    let mut reachable = vec![false; unreached];
    // The root is held apart from the stack, so a schema holding no definition
    // allocates none.
    let mut pending = Vec::new();
    let mut next = Some(&schema);
    while unreached > 0
        && let Some(node) = next
    {
        // A definition's body may name another, so reaching one puts its body on
        // the stack and the walk continues from there.
        if let Schema::Ref(index) = node
            && let Some(seen) = reachable.get_mut(index.get())
            && !*seen
        {
            *seen = true;
            unreached -= 1;
            if let Some(body) = definitions.get(index.get()) {
                pending.push(body);
            }
        }
        node.push_children(&mut pending);
        next = pending.pop();
    }
    if reachable.iter().all(|kept| *kept) {
        return (schema, definitions);
    }
    // The kept definitions keep their relative order, so a validator that loses
    // none is untouched and one that loses some reads the same way.
    let mut next = 0;
    let renumbered: Vec<Option<DefIx>> = reachable
        .iter()
        .map(|kept| {
            kept.then(|| {
                let moved = DefIx::new(next);
                next += 1;
                moved
            })
        })
        .collect();
    let bodies: Vec<Schema> = definitions
        .iter()
        .zip(&reachable)
        .filter(|(_, kept)| **kept)
        .map(|(body, _)| body.renumbered(&renumbered))
        .collect();
    (schema.renumbered(&renumbered), bodies)
}

/// The nodes one schema's members are compared with while they are read beside one another
/// ([`Schema::complements_canceled`]).
///
/// **This bound is cost.** Each member that holds others is compared with every other member
/// of its list, so a union of a thousand meets would ask a million comparisons of a question
/// that already ends undecided. Sixteen meets of sixteen members ask under four thousand.
const BESIDE_STEPS: usize = 1 << 16;

/// One schema read by [`Schema::complements_canceled`], and the comparisons it has left.
struct Beside<'a> {
    settled: &'a dyn Fn(&Schema) -> bool,
    left: Cell<usize>,
}

impl Beside<'_> {
    /// `schema` read from its parts up, and again while a reading changes it.
    fn read(&self, schema: &Schema) -> Option<Schema> {
        let below = schema.mapped_children(&|child| self.read(child));
        let here = below.as_ref().unwrap_or(schema);
        let read = match here {
            Schema::Complement(inner) => match &**inner {
                Schema::Intersection(members) => complemented(members).map(Schema::union),
                Schema::Union(members) => complemented(members).map(Schema::meet),
                _ => None,
            },
            Schema::Intersection(members) => self.members(members, true).map(Schema::meet),
            Schema::Union(members) => self.members(members, false).map(Schema::union),
            _ => None,
        };
        match read {
            Some(read) => Some(self.read(&read).unwrap_or(read)),
            None => below,
        }
    }

    /// The members of a `meet`, or of a union, each read beside the others, or `None`
    /// where no member stands inside another.
    ///
    /// Each is read beside the others as they are written: a member is larger than one
    /// standing inside it, so no two stand on each other.
    fn members(&self, members: &Members, meet: bool) -> Option<Vec<Schema>> {
        mapped_members(members, &|member| self.beside(member, members, meet))
            .map(|read| read.to_vec())
    }

    /// `member` read where each of the `others` of its `meet` holds, or of its union fails.
    fn beside(&self, member: &Schema, others: &[Schema], meet: bool) -> Option<Schema> {
        if !holds_members(member) {
            return None;
        }
        let mut read = None;
        for other in others.iter().filter(|other| *other != member) {
            // A member known by its complement holds where that fails.
            let (known, holds) = match other {
                Schema::Complement(inner) => (&**inner, !meet),
                other => (other, meet),
            };
            if let Some(next) = self.standing(read.as_ref().unwrap_or(member), known, holds)
                && (self.settled)(known)
            {
                read = Some(next);
            }
        }
        read
    }

    /// `member` with `known` read as the top where it `holds` and as the bottom where it
    /// does not, through its unions, meets and complements, or `None` where it holds none.
    fn standing(&self, member: &Schema, known: &Schema, holds: bool) -> Option<Schema> {
        self.left.set(self.left.get().checked_sub(1)?);
        if member == known {
            return Some(if holds {
                Schema::ANYTHING
            } else {
                Schema::Nothing
            });
        }
        let each = |members: &Members| {
            mapped_members(members, &|member| self.standing(member, known, holds))
                .map(|read| read.to_vec())
        };
        match member {
            Schema::Union(members) => each(members).map(Schema::union),
            Schema::Intersection(members) => each(members).map(Schema::meet),
            Schema::Complement(inner) => self.standing(inner, known, holds).map(Schema::complement),
            _ => None,
        }
    }
}

/// What `members` are the complements of, where every one is a complement.
fn complemented(members: &[Schema]) -> Option<Vec<Schema>> {
    members
        .iter()
        .map(|member| match member {
            Schema::Complement(inner) => Some((**inner).clone()),
            _ => None,
        })
        .collect()
}

/// Whether `member` is a union, a meet or a complement of one, which alone hold others.
fn holds_members(member: &Schema) -> bool {
    let inner = match member {
        Schema::Complement(inner) => inner,
        member => member,
    };
    matches!(inner, Schema::Union(_) | Schema::Intersection(_))
}
