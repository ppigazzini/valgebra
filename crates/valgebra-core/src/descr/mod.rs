//! The set-theoretic descriptor: a set of values held one component per kind.
//!
//! The structural decision procedure reads a schema's *syntax* and applies
//! inclusion rules to it. That is why it is sound but incomplete: a relation it
//! has no rule for is declined, and the shape a caller happened to write decides
//! which rules fire. The descriptor is the other approach, the one Frisch,
//! Castagna and Benzaken take [FCB08, §4.1] and Castagna and Duboc implement
//! [CD24, §7.1]. It gives the *set* a representation closed under union,
//! intersection and complement, and decides every relation by emptiness of one
//! combination.
//!
//! The value universe is partitioned by [`Kind`], so a set of values is a set
//! per kind and nothing more. Union, intersection and complement are then
//! componentwise, the kinds being disjoint [CD24, §7.1], which is the whole
//! reason to partition first: no rule relates a list to an int, because they
//! live in components that never meet.
//!
//! **This is built beside the structural procedure, not in place of it**, and
//! it is the second decider a caller reaches: `subtype_relation_under` asks the
//! rules and then asks here where they decline, and `is_empty_with` does the
//! same for emptiness. What this cannot *hold* -- a predicate, a recursive
//! schema, a shape past a bound -- it refuses to lower, and a caller reads the
//! refusal as no answer rather than as a wrong one. `Component` says which
//! representation each kind has, so what the descriptor can see is read off
//! the type rather than inferred.

mod automaton;
pub mod budget;
pub mod classes;
pub(crate) mod floats;
pub(crate) mod integers;
pub(crate) mod interval;
#[cfg(test)]
mod lattice_tests;
mod lines;
pub mod lower;
pub(crate) mod maps;
mod polar;
pub(crate) mod records;
pub(crate) mod regular;
pub(crate) mod sets;
pub(crate) mod symbolic;
pub(crate) mod values;
pub mod wide;

use std::sync::{Arc, OnceLock};

use crate::kind::Kind;
use crate::verdict::Verdict;
use classes::Class;
use floats::FloatSet;
use integers::IntSet;
use lines::Lines;
#[cfg(test)]
use maps::Entry;
use maps::{Label, MapLattice};
use records::RecordLattice;
use regular::{Alphabet, RegularSet};
use sets::SetLattice;
use symbolic::{Guard, SymbolicDfa};

/// The two booleans, as a subset.
///
/// `bool` is a kind with exactly two values, so a *finite set* over it is exact:
/// `Literal[True]` is `{True}`, and `Literal[True] | Literal[False]` is the
/// whole kind rather than a union the procedure must recognize. A two-bit set is
/// the smallest thing closed under the three operations here.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct BoolSet(u8);

impl BoolSet {
    /// Neither boolean.
    pub(crate) const EMPTY: BoolSet = BoolSet(0);
    /// Both booleans: the whole `bool` kind.
    pub(crate) const BOTH: BoolSet = BoolSet(0b11);

    /// The singleton holding just this boolean.
    ///
    /// The bit *is* the boolean: `false` takes bit zero and `true` bit one, so
    /// the two are related in one expression rather than by a named constant
    /// each. Two constants would be two more things to keep in step, and their
    /// disjointness -- which is what makes the union of the singletons the whole
    /// kind -- would be a fact about two literals rather than about the shift.
    #[must_use]
    pub(crate) fn just(value: bool) -> BoolSet {
        BoolSet(1 << u8::from(value))
    }

    /// Whether this set holds `value`.
    #[must_use]
    pub(crate) fn holds(self, value: bool) -> bool {
        self.0 & BoolSet::just(value).0 != 0
    }

    pub(crate) const fn union(self, other: BoolSet) -> BoolSet {
        BoolSet(self.0 | other.0)
    }

    const fn intersect(self, other: BoolSet) -> BoolSet {
        BoolSet(self.0 & other.0)
    }

    const fn complement(self) -> BoolSet {
        BoolSet(BoolSet::BOTH.0 & !self.0)
    }

    const fn is_empty(self) -> bool {
        self.0 == 0
    }
}

/// The values of one kind that a [`Descr`] admits.
///
/// One variant per representation, not per kind: `str` and `bytes` share one,
/// as `list` and `tuple` do, and [`Coarse`](Component::Coarse) serves the two
/// slots that need no structure.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Component {
    /// Every value of the kind, or none.
    ///
    /// Exact for `None`, which has one value, and the kindless slot's
    /// structure: a value of no listed kind has none this representation reads,
    /// so that slot's lines are told apart by their classes and attributes
    /// alone ([`Descr`]).
    Coarse(bool),
    /// The booleans this descriptor admits.
    Booleans(BoolSet),
    /// The integers this descriptor admits.
    ///
    /// `bool` is a separate kind, so this is the integers that are not booleans
    /// -- which is what makes the two components independent. A schema that
    /// admits both spells that as a descriptor holding a component in each.
    Integers(IntSet),
    /// The floats this descriptor admits, `nan` included.
    Floats(FloatSet),
    /// The words this descriptor admits, as a regular language.
    ///
    /// Serves `str` and `bytes` both: a word is a byte string either way, and
    /// which alphabet a *pattern* is read over is settled where the language is
    /// built rather than carried here.
    Words(RegularSet),
    /// The sequences this descriptor admits, as an automaton over value sets.
    ///
    /// Serves `list` and `tuple` both, and the difference between them is the
    /// kind rather than the language: `list[int]` is a loop and `tuple[int, str]`
    /// is a chain, which one constructor spells. The letters are descriptors, so
    /// the component is recursive -- through the automaton's *states*, where the
    /// cycle is an edge and every guard stays a finite descriptor.
    Sequences(SymbolicDfa<Arc<Descr>>),
    /// The sets this descriptor admits, as a union of powerset lines.
    ///
    /// Serves `set` and `frozenset` both. A set is its *members* and nothing
    /// else -- there is no order for an automaton to walk -- so the component is
    /// the powerset of a descriptor rather than a language over it.
    Sets(SetLattice<Arc<Descr>>),
    /// The dicts this descriptor admits, as a union of map atoms.
    ///
    /// A dict is a *quasi K-step function* from keys to values, so the
    /// component names the finitely many keys it constrains and says what every
    /// other key of each kind maps to ([`maps`]).
    Maps(MapLattice<Arc<Descr>>),
}

impl Component {
    /// Every value of the kind, in the representation the kind holds: a
    /// descriptor is a record mapping each kind of atom to its own
    /// [CD24, §7.1].
    fn top(kind: Kind) -> Component {
        match kind {
            Kind::Bool => Component::Booleans(BoolSet::BOTH),
            Kind::Int => Component::Integers(IntSet::all()),
            Kind::Float => Component::Floats(FloatSet::all()),
            Kind::Str => Component::Words(RegularSet::all(Alphabet::Text)),
            Kind::Bytes => Component::Words(RegularSet::all(Alphabet::Bytes)),
            Kind::List | Kind::Tuple => Component::Sequences(SymbolicDfa::all()),
            Kind::Set | Kind::FrozenSet => Component::Sets(SetLattice::all()),
            Kind::Dict => Component::Maps(MapLattice::all()),
            // `None` has one value, so all-or-nothing is exact for it.
            Kind::NoneType => Component::Coarse(true),
        }
    }

    /// What is known about this component admitting a value.
    ///
    /// Exact for every representation whose emptiness is a computation over a
    /// finite structure: the coarse slot, the booleans, the integers, the floats
    /// and the words. The three whose letters or members are descriptors --
    /// sequences, sets and maps -- can answer `Unknown`, since one of those
    /// descriptors can: a class constraint can rest on a subclass the core
    /// cannot enumerate, and past a bound there is no union to read.
    fn emptiness(&self) -> Verdict {
        let exact = |empty: bool| {
            if empty {
                Verdict::Empty
            } else {
                Verdict::Inhabited
            }
        };
        match self {
            Component::Coarse(present) => exact(!present),
            Component::Booleans(set) => exact(set.is_empty()),
            Component::Integers(set) => exact(set.is_empty()),
            Component::Floats(set) => exact(set.is_empty()),
            Component::Words(set) => exact(set.is_empty()),
            Component::Sequences(set) => set.emptiness(),
            Component::Sets(set) => set.emptiness(),
            Component::Maps(set) => set.emptiness(),
        }
    }

    /// The three operations, each on two components of the *same* kind.
    ///
    /// Mixing representations is a bug in the caller, not a case to handle: a
    /// descriptor holds one component per kind and combines them positionally,
    /// so both sides of every call are that kind's representation. The mismatch
    /// arm keeps the crate free of a panic across the boundary and is asserted
    /// unreachable in debug.
    fn combine(&self, other: &Component, op: Op) -> Option<Component> {
        Some(match (self, other) {
            (Component::Coarse(a), Component::Coarse(b)) => Component::Coarse(match op {
                Op::Union => *a || *b,
                Op::Intersect => *a && *b,
            }),
            (Component::Booleans(a), Component::Booleans(b)) => Component::Booleans(match op {
                Op::Union => a.union(*b),
                Op::Intersect => a.intersect(*b),
            }),
            (Component::Integers(a), Component::Integers(b)) => {
                // Refused for the reason the languages below are, one
                // representation over: two steps a caller writes independently
                // meet at their least common multiple, which can be past the
                // period this holds even when each step is far inside it. A
                // rounded period describes a different set, so the descriptor
                // becomes unbuildable and the relation stays undecided.
                let combined = match op {
                    Op::Union => a.union(b),
                    Op::Intersect => a.intersect(b),
                };
                Component::Integers(combined?)
            }
            (Component::Floats(a), Component::Floats(b)) => {
                // Refused for the reason the integers above are: two steps meet
                // at a period past what this holds.
                let combined = match op {
                    Op::Union => a.union(b),
                    Op::Intersect => a.intersect(b),
                };
                Component::Floats(combined?)
            }
            (Component::Words(a), Component::Words(b)) => {
                // A language operation can pass the automaton bound, and there
                // is no sound set to substitute -- one too wide is complemented
                // into one too narrow. The whole descriptor becomes unbuildable
                // rather than quietly wrong, which is what the `Option` on the
                // three operations carries up.
                let combined = match op {
                    Op::Union => a.union(b),
                    Op::Intersect => a.intersect(b),
                };
                Component::Words(combined?)
            }
            (Component::Sequences(a), Component::Sequences(b)) => {
                // Refused for the same reason, one alphabet up: a product of two
                // automata can pass the bound, and a language too wide is
                // complemented into one too narrow.
                let combined = match op {
                    Op::Union => a.union(b),
                    Op::Intersect => a.intersect(b),
                };
                Component::Sequences(combined?)
            }
            (Component::Maps(a), Component::Maps(b)) => {
                // A union of map atoms multiplies under a meet and grows by a
                // label and a key part under a difference, and refuses past the
                // bound for the reason the others do.
                let combined = match op {
                    Op::Union => a.union(b),
                    Op::Intersect => a.intersect(b),
                };
                Component::Maps(combined?)
            }
            (Component::Sets(a), Component::Sets(b)) => {
                // Refused for the same reason again: a union of powerset lines
                // multiplies under a meet, and past the bound there is no sound
                // union to substitute.
                let combined = match op {
                    Op::Union => a.union(b),
                    Op::Intersect => a.intersect(b),
                };
                Component::Sets(combined?)
            }
            // Two components of one kind take one representation, so this pair
            // cannot arise: `Descr` indexes by `Kind` and combines slot with
            // slot. Refusing rather than answering is what keeps a broken
            // invariant from becoming a set the caller acts on -- returning one
            // side names a set neither operand denotes.
            (mine, theirs) => {
                debug_assert!(false, "combining {mine:?} with {theirs:?} of another kind");
                return None;
            }
        })
    }

    /// Every value of the kind this component does not admit.
    fn complement(&self) -> Component {
        match self {
            Component::Coarse(present) => Component::Coarse(!present),
            Component::Booleans(set) => Component::Booleans(set.complement()),
            Component::Integers(set) => Component::Integers(set.complement()),
            Component::Floats(set) => Component::Floats(set.complement()),
            Component::Words(set) => Component::Words(set.complement()),
            Component::Sequences(set) => Component::Sequences(set.complement()),
            Component::Sets(set) => Component::Sets(set.complement()),
            Component::Maps(set) => Component::Maps(set.complement()),
        }
    }
}

/// The constant a value is, where a map atom could name it as a key.
///
/// `None` for a value no `Literal` names -- a float, a tuple, an object -- which
/// a map reads through the default for its part rather than by name.
#[cfg(test)]
fn label_of(value: &Value) -> Option<Label> {
    match value.kind? {
        Kind::NoneType => Some(Label::NoneType),
        Kind::Bool => value.boolean.map(Label::Bool),
        Kind::Int => value.integer.map(Label::Int),
        kind @ (Kind::Str | Kind::Bytes) => value.word.map(|word| Label::Word(word.to_vec(), kind)),
        _ => None,
    }
}

/// Which alphabet a word kind's patterns are read over, or `None` for a kind
/// that has no words.
///
/// The one place the two word kinds differ: `str` patterns are Unicode, so `.`
/// is a code point and a length bound counts code points; `bytes` patterns are
/// not, so both count bytes.
fn alphabet_of(kind: Kind) -> Option<Alphabet> {
    match kind {
        Kind::Str => Some(Alphabet::Text),
        Kind::Bytes => Some(Alphabet::Bytes),
        _ => None,
    }
}
/// Whether a kind's values are sets of values, which is what the powerset
/// component reads.
fn is_set(kind: Kind) -> bool {
    matches!(kind, Kind::Set | Kind::FrozenSet)
}

/// Whether a kind's values are sequences of values, which is what the automaton
/// component reads.
///
/// A dict is a container too, but its elements are pairs, so it wants its own
/// rule. A set has no order for an automaton to walk and gets [`is_set`].
fn is_sequence(kind: Kind) -> bool {
    matches!(kind, Kind::List | Kind::Tuple)
}

/// Which way two components combine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Op {
    Union,
    Intersect,
}

/// A set of values, held as one component per [`Kind`] plus everything else.
///
/// **Equality is equality of the values, with exceptions.** There is exactly
/// one component per kind, so two descriptors that differ in a component that
/// compares as a set admit different values. Nothing needs normalizing
/// afterwards, which is what makes the operations' laws structural rather than
/// up-to-equivalence.
///
/// This doc owns the list of exceptions, and they are of two shapes. The first
/// is a lattice held as a union of summands under a polarity
/// (`descr/polar.rs`): `sets`, `records` and `maps`. A union can hold the
/// same values two ways -- `P(A ∪ B)` is also the union of `P(A)`, `P(B)` and
/// the line subtracting both -- and recognizing that costs a search for
/// coverings none of them runs; the polarity gives one set a positive and a
/// negated spelling besides. `symbolic` has the same shape once its letters
/// are descriptors: minimization asks the guards to join and to say what they
/// leave, and a descriptor cannot always answer, because answering rebuilds the
/// very automata being minimized. Each such refusal leaves a coarser table for
/// the same language.
///
/// `integers` is the other shape: its *equality* lifts two tables to the
/// period they share and so answers for the integers, but its form is not
/// canonical and its **order** reads the form. So two spellings of one integer
/// set are one set to equality and two positions in a sorted table, which is a
/// line of a union rather than an answer. `descr::integers` says why no
/// canonical spelling is available. The booleans, the floats and the words
/// (`regular`) are canonical, and so is the coarse slot.
///
/// So equality is *finer* than agreeing on values once one of these is
/// involved: equal descriptors still admit the same values, but two that admit
/// the same values may compare unequal. Every law over a descriptor that can
/// hold one is therefore checked against the values, and the laws checked by
/// equality are the ones over the components that compare as sets.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Descr {
    /// One union of lines per kind, indexed by that kind's position in
    /// [`Kind::ALL`].
    kinds: [Lines; Kind::ALL.len()],
    /// The values of no listed kind -- a callable, a generator, an instance of a
    /// class that derives from none of the builtins.
    ///
    /// One more union of lines, over a structure this representation does not
    /// distinguish, so its lines are told apart by their classes and attributes
    /// alone. The slot exists so a complement means what it says: the complement
    /// of `int` holds every non-int value, not merely the ones this partition
    /// names.
    other: Lines,
}

/// Field by field, a descriptor being equal to itself at its own address: a product
/// sorts what it keeps, and its atoms hold their fields by handle, so most of what a
/// comparison reaches is one allocation read on both sides.
impl Ord for Descr {
    fn cmp(&self, other: &Descr) -> core::cmp::Ordering {
        if core::ptr::eq(self, other) {
            return core::cmp::Ordering::Equal;
        }
        self.kinds
            .cmp(&other.kinds)
            .then_with(|| self.other.cmp(&other.other))
    }
}

impl PartialOrd for Descr {
    fn partial_cmp(&self, other: &Descr) -> Option<core::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

/// A set of the parts of the universe a descriptor holds a slot for: one bit
/// per kind, at its place in [`Kind::ALL`], and [`KINDLESS_PART`] for the
/// values of no kind.
pub(crate) type Parts = u16;

/// The values of no kind, the part past every kind's.
pub(crate) const KINDLESS_PART: Parts = 1 << Kind::ALL.len();

/// Every part of the universe.
pub(crate) const EVERY_PART: Parts = (KINDLESS_PART << 1) - 1;

/// The part a kind's values are.
pub(crate) const fn part(kind: Kind) -> Parts {
    1 << kind.position()
}

/// The whole of the kindless slot, which its complements are taken against.
///
/// A value of no listed kind has no structure this representation distinguishes,
/// so the slot's every line carries the same coarse one and the classes and
/// attributes do the work.
const KINDLESS: Component = Component::Coarse(true);

/// The whole a component is a part of, **named** rather than built.
///
/// Every operation over a descriptor runs all twelve slots -- the eleven kinds
/// and the kindless one -- and each of them needs the whole of its own only
/// where it has to complement: a negated union is read back by complementing
/// it, and a positive one is read where it lies. Eleven of the twelve name a
/// kind, and nine of those eleven allocate to say what their whole is: an
/// interval set, a span list, two automata, a set lattice, a map atom. Building
/// all of them per operation is that many sets constructed to be dropped, for
/// the one or two a shape actually negates.
///
/// So the slot is named by its kind and the component is built where it is
/// wanted. `Copy`, because a name is a name.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Whole {
    /// The whole of one listed kind.
    Kind(Kind),
    /// The whole of the kindless slot.
    Kindless,
}

impl Whole {
    /// The component this names, built now.
    fn component(self) -> Component {
        match self {
            Whole::Kind(kind) => Component::top(kind),
            Whole::Kindless => KINDLESS,
        }
    }

    /// The kind this names, or `None` for the slot that has none.
    const fn kind(self) -> Option<Kind> {
        match self {
            Whole::Kind(kind) => Some(kind),
            Whole::Kindless => None,
        }
    }
}

impl Descr {
    /// The empty set.
    #[must_use]
    pub(crate) fn nothing() -> Descr {
        Descr {
            kinds: Descr::no_lines(),
            other: Lines::bottom(),
        }
    }

    /// Every value.
    #[must_use]
    pub(crate) fn anything() -> Descr {
        Descr {
            kinds: Kind::ALL.map(|kind| Lines::everything(Component::top(kind))),
            other: Lines::everything(KINDLESS),
        }
    }

    /// Every value of `kind` and nothing else.
    #[must_use]
    pub(crate) fn of_kind(kind: Kind) -> Descr {
        let mut descr = Descr::nothing();
        descr.put(kind, Component::top(kind));
        descr
    }

    /// Every value the objects `constraint` admits, of **any** kind.
    ///
    /// A class and an attribute record constrain a value within its kind rather
    /// than instead of it, so the constraint goes on one line of every kind --
    /// including the kindless slot. Meeting the result with a kind keeps that
    /// kind's line and empties the rest, which is how a dataclass deriving from
    /// `int` keeps both halves of what it is.
    fn objects(constraint: &RecordLattice<Arc<Descr>>) -> Descr {
        Descr {
            kinds: Kind::ALL.map(|kind| Lines::objects(&Component::top(kind), constraint.clone())),
            other: Lines::objects(&KINDLESS, constraint.clone()),
        }
    }

    /// The singleton holding one boolean.
    #[must_use]
    pub(crate) fn boolean(value: bool) -> Descr {
        let mut descr = Descr::nothing();
        descr.put(Kind::Bool, Component::Booleans(BoolSet::just(value)));
        descr
    }

    /// The singleton holding one integer.
    #[must_use]
    pub(crate) fn integer(value: i64) -> Descr {
        let mut descr = Descr::nothing();
        descr.put(Kind::Int, Component::Integers(IntSet::just(value)));
        descr
    }

    /// The singleton holding one float [FCB08, §4.2], which is empty for `nan`,
    /// a value equal to nothing.
    #[must_use]
    pub(crate) fn float(value: f64) -> Descr {
        let mut descr = Descr::nothing();
        descr.put(Kind::Float, Component::Floats(FloatSet::just(value)));
        descr
    }

    /// The set of `values`, each an integer: [`integer`](Self::integer) of many, read once.
    #[must_use]
    pub(crate) fn of_integers(values: &[i64]) -> Descr {
        let mut descr = Descr::nothing();
        descr.put(Kind::Int, Component::Integers(IntSet::of_points(values)));
        descr
    }

    /// The set of `values`, each a float: [`float`](Self::float) of many, read once.
    #[must_use]
    pub(crate) fn of_floats(values: &[f64]) -> Descr {
        let mut descr = Descr::nothing();
        descr.put(Kind::Float, Component::Floats(FloatSet::of_points(values)));
        descr
    }

    /// The words one pattern matches whole, for a word kind.
    ///
    /// `None` where the pattern does not build, where its automaton is past the
    /// bound, or where the kind is not a word kind: a pattern over a kind that
    /// has no words is a caller error rather than a set.
    #[must_use]
    pub(crate) fn pattern(pattern: &str, kind: Kind) -> Option<Descr> {
        let language = RegularSet::pattern(pattern, alphabet_of(kind)?)?;
        let mut descr = Descr::nothing();
        descr.put(kind, Component::Words(language));
        Some(descr)
    }

    /// The words of at least `least` symbols, for a word kind.
    ///
    /// A symbol is what the kind's alphabet counts: a code point for `str`, a
    /// byte for `bytes`. Built by [`RegularSet::at_least`] rather than from a
    /// pattern written here, because a bound counts every symbol a word has and
    /// a pattern's `.` skips the newline unless it is told not to.
    #[must_use]
    pub(crate) fn words_at_least(least: usize, kind: Kind) -> Option<Descr> {
        let language = RegularSet::at_least(least, alphabet_of(kind)?)?;
        let mut descr = Descr::nothing();
        descr.put(kind, Component::Words(language));
        Some(descr)
    }

    /// The words of a word kind ordered against `bound`, its bytes as the
    /// kind spells a value: past it where `above`, short of it otherwise, and
    /// `bound` itself where `inclusive` ([`RegularSet::ordered`]).
    #[must_use]
    pub(crate) fn words_ordered(
        bound: &[u8],
        kind: Kind,
        above: bool,
        inclusive: bool,
    ) -> Option<Descr> {
        let language = RegularSet::ordered(bound, above, inclusive, alphabet_of(kind)?)?;
        let mut descr = Descr::nothing();
        descr.put(kind, Component::Words(language));
        Some(descr)
    }

    /// The words of at most `most` symbols, for a word kind.
    ///
    /// The upper half of [`Descr::words_at_least`], on the same alphabet.
    #[must_use]
    pub(crate) fn words_at_most(most: usize, kind: Kind) -> Option<Descr> {
        let language = RegularSet::at_most(most, alphabet_of(kind)?)?;
        let mut descr = Descr::nothing();
        descr.put(kind, Component::Words(language));
        Some(descr)
    }

    /// The one-word set, for a word kind, or `None` past the state bound. A
    /// `str` is its UTF-8 bytes.
    #[must_use]
    pub(crate) fn word(word: &[u8], kind: Kind) -> Option<Descr> {
        alphabet_of(kind)?;
        let mut descr = Descr::nothing();
        descr.put(kind, Component::Words(RegularSet::word(word)?));
        Some(descr)
    }

    /// The set of `words`, in order, for a word kind, or `None` past the
    /// state bound ([`RegularSet::of_words`]).
    #[must_use]
    pub(crate) fn of_words(words: &[Vec<u8>], kind: Kind) -> Option<Descr> {
        alphabet_of(kind)?;
        let mut descr = Descr::nothing();
        descr.put(kind, Component::Words(RegularSet::of_words(words)?));
        Some(descr)
    }

    /// The sequences a shape spells, for a sequence kind.
    ///
    /// One constructor for the three spellings, because they are one shape with
    /// different parts filled in. `tuple[A, B]` is a prefix and no tail;
    /// `list[T]` is no prefix and a tail; `tuple[A, *tuple[B, ...], C]` is a
    /// prefix, a tail and a prefix, which is the same chain with a loop in it.
    ///
    /// `None` where the kind's values are not sequences, which is a caller error
    /// rather than a set, and past the state bound.
    #[must_use]
    pub(crate) fn sequence(prefix: &[Descr], tail: Option<&Descr>, kind: Kind) -> Option<Descr> {
        if !is_sequence(kind) {
            return None;
        }
        // The shape's letters become the automaton's guards, so they are moved
        // behind a handle here -- once each, at the one place a caller's
        // descriptor becomes a letter.
        let prefix: Vec<Arc<Descr>> = prefix.iter().cloned().map(Arc::new).collect();
        let tail = tail.cloned().map(Arc::new);
        Descr::shaped(&prefix, tail.as_ref(), kind)
    }

    /// [`sequence`](Self::sequence) with its letters already behind handles.
    fn shaped(prefix: &[Arc<Descr>], tail: Option<&Arc<Descr>>, kind: Kind) -> Option<Descr> {
        if !is_sequence(kind) {
            return None;
        }
        let sequences = SymbolicDfa::shape(prefix, tail)?;
        let mut descr = Descr::nothing();
        descr.put(kind, Component::Sequences(sequences));
        Some(descr)
    }

    /// The sequences of `kind` holding at least `least` elements.
    ///
    /// A length is a *regular* property of a sequence -- "any letter, at least
    /// this many times" -- so the component that already holds sequences holds
    /// this too, and a length bound over a list stops being opaque. The letters
    /// are the top because the bound says nothing about what the elements are;
    /// the caller meets this with the shape that does.
    ///
    /// Refuses past the state bound rather than building an automaton with one
    /// state per element a caller asked for: `MinLen(100_000)` is a schema
    /// nobody writes and an automaton nobody can hold.
    ///
    /// **The state bound is what stops a relation.** Built, the bound spends one
    /// unit of the build's allowance; met with an element's shape, it spends about
    /// two an element, since the product holds two states an element: one where
    /// every element so far is the shape's, and one where some element is not. So
    /// the allowance ([`lower::WORK`]) reaches past four thousand elements, and a
    /// relation over a list of integers declines past 2,046, at the state bound.
    /// `a_length_bound_costs_two_units_an_element` holds the figures.
    #[must_use]
    pub(crate) fn sequences_at_least(least: usize, kind: Kind) -> Option<Descr> {
        // Asked before the shape asks it, because the letters come first: one
        // handle an element, and a bound of a trillion is eight terabytes of
        // them.
        if !automaton::chain_fits(least) {
            return None;
        }
        // One handle at every position: the letter is one set throughout, and
        // the automaton reads a run of one handle's guard once, by pointer,
        // where a copy per element is a descriptor compared per element.
        let anything = Arc::new(Descr::anything());
        Descr::shaped(&vec![Arc::clone(&anything); least], Some(&anything), kind)
    }

    /// The sequences of `kind` holding at most `most` elements.
    ///
    /// The complement of "at least one more", taken inside the kind so the other
    /// ten kinds are not swept in with it.
    #[must_use]
    pub(crate) fn sequences_at_most(most: usize, kind: Kind) -> Option<Descr> {
        let longer = Descr::sequences_at_least(most.checked_add(1)?, kind)?;
        Descr::of_kind(kind).intersect(&longer.complement())
    }

    /// The sets whose members all lie in `elements`, for a set kind.
    ///
    /// The members are `elements` as given. **Hashability is a property of a
    /// value, not of its kind**, and the walk decides membership by the kind: a
    /// `list` subclass that defines `__hash__` is a list and a legal member, so
    /// `{L([1])}` is a value of `set[list[int]]`. Cutting the unhashable kinds
    /// out of the members would name a set *smaller* than the schema denotes,
    /// and a smaller set is what a proof rests on -- `set[list[int]]` would be
    /// proved equal to `set[nothing]` while a value stands against it.
    ///
    /// `None` where the kind's values are not sets.
    #[must_use]
    pub(crate) fn set(elements: &Descr, kind: Kind) -> Option<Descr> {
        if !is_set(kind) {
            return None;
        }
        let mut descr = Descr::nothing();
        descr.put(
            kind,
            Component::Sets(SetLattice::of(Arc::new(elements.clone()))),
        );
        Some(descr)
    }

    /// The dicts whose `key` maps into `ty`, every other key free.
    ///
    /// One constructor for a record's field and a mapping's literal key, because
    /// they are one thing: `{"a": int}` and `dict[Literal["a"], int]` name one
    /// key and say what it maps to.
    ///
    /// `optional` admits the dicts without the key at all, which is the `⊥` in
    /// the field's type rather than a rule beside it.
    #[cfg(test)]
    #[must_use]
    pub(crate) fn label(key: Label, ty: &Descr, optional: bool) -> Descr {
        let mut descr = Descr::nothing();
        descr.put(
            Kind::Dict,
            Component::Maps(MapLattice::label(key, Arc::new(ty.clone()), optional)),
        );
        descr
    }

    /// The dicts every one of whose keys of `kind` maps into `ty`.
    ///
    /// One part of the key partition at a time, which is what makes the default
    /// a function: `dict[str, int]` says what a `str` key maps to and leaves
    /// every other kind of key alone, and the two spellings meet rather than
    /// overlapping.
    #[cfg(test)]
    #[must_use]
    pub(crate) fn mapping(kind: Kind, ty: &Descr) -> Descr {
        let mut descr = Descr::nothing();
        descr.put(
            Kind::Dict,
            Component::Maps(MapLattice::keyed(kind, Arc::new(ty.clone()))),
        );
        descr
    }

    /// The dicts a keyed map spells: the keys it names, and what a key of each
    /// part may hold besides them.
    ///
    /// One atom rather than a meet of one-aspect maps, because closing and
    /// naming are not independent: "no keys at all" met with `{"a": int}` is
    /// empty, since the closing default governs `a` too.
    #[must_use]
    pub(crate) fn keyed_map(
        labels: impl IntoIterator<Item = (Label, Descr, bool)>,
        opened: impl IntoIterator<Item = (Option<Kind>, Descr)>,
        narrowed: impl IntoIterator<Item = (RegularSet, Descr)>,
    ) -> Option<Descr> {
        let lattice = MapLattice::narrowed_record(
            labels
                .into_iter()
                .map(|(label, ty, optional)| (label, Arc::new(ty), optional)),
            opened.into_iter().map(|(part, ty)| (part, Arc::new(ty))),
            narrowed.into_iter().map(|(keys, ty)| (keys, Arc::new(ty))),
        )?;
        let mut descr = Descr::nothing();
        descr.put(Kind::Dict, Component::Maps(lattice));
        Some(descr)
    }

    /// The dicts carrying no key outside `parts`, which is what closes a map.
    ///
    /// `None` in `parts` is the part for a key of no listed kind: an object with
    /// a `__hash__` is a key, and a closed record has to shut it too.
    #[cfg(test)]
    #[must_use]
    pub(crate) fn keys_among(parts: &[Option<Kind>]) -> Descr {
        let mut descr = Descr::nothing();
        descr.put(Kind::Dict, Component::Maps(MapLattice::keys_among(parts)));
        descr
    }

    /// The values carrying `label`, whose value is in `ty`.
    ///
    /// The record is always **open**: an object may carry attributes no schema
    /// mentions, so naming one constrains that attribute and no other. That is
    /// what makes a complement finite -- an object fails by holding a *named*
    /// attribute outside its type, so the complement splits over the labels.
    ///
    /// `optional` admits the values that do not carry the attribute at all,
    /// which is membership of the undefined value rather than a rule beside the
    /// type.
    #[must_use]
    pub(crate) fn attribute(label: &str, ty: &Descr, optional: bool) -> Descr {
        Descr::objects(&RecordLattice::attribute(
            label,
            Arc::new(ty.clone()),
            optional,
        ))
    }

    /// The values that are instances of `class`.
    ///
    /// Only a **pure** class belongs here -- one whose metaclass leaves
    /// `isinstance` and `issubclass` alone. A class with a hook answers
    /// arbitrary code and is not a set this algebra holds.
    #[must_use]
    pub(crate) fn instance_of(class: Class) -> Descr {
        // A class that confines its instances to a kind belongs on that kind's
        // line alone, which is exact: every instance of a `str` subclass is a
        // string, so the class narrows the `Str` kind rather than standing
        // outside it, and that is where `MyStr <= str` is decided. A class that
        // confines nothing stays on every line, because a subclass of it may lay
        // down any layout at all. Between the two, a class laying down a layout
        // that is no builtin's -- its own `__slots__`, over `object` -- confines
        // its instances to the kindless slot: no subclass of it can take on a
        // builtin's layout, so none of its instances is ever of a listed kind.
        let Some(kind) = class.kind() else {
            if class.lays_down_a_layout() {
                let mut descr = Descr::nothing();
                descr.other = Lines::objects(&KINDLESS, RecordLattice::instance_of(class));
                return descr;
            }
            return Descr::objects(&RecordLattice::instance_of(class));
        };
        let lattice = RecordLattice::instance_of(class);
        let mut descr = Descr::nothing();
        if let Some(slot) = descr.kinds.get_mut(kind.position()) {
            *slot = Lines::objects(&Component::top(kind), lattice);
        }
        descr
    }

    /// The values that do not carry `label` at all.
    #[cfg(test)]
    #[must_use]
    pub(crate) fn without_attribute(label: &str) -> Descr {
        Descr::objects(&RecordLattice::without(label))
    }

    /// The integers that are multiples of `step`, or `None` where the integer
    /// set cannot hold that step.
    ///
    /// The refusal is carried up rather than absorbed: a descriptor that
    /// silently widened here would be complemented into one that is wrong the
    /// other way, and the caller is the one that can decide to keep the step
    /// opaque instead.
    #[cfg(test)]
    #[must_use]
    pub(crate) fn multiple_of(step: i64) -> Option<Descr> {
        let mut descr = Descr::nothing();
        descr.put(Kind::Int, Component::Integers(IntSet::multiple_of(step)?));
        Some(descr)
    }

    fn component(&self, kind: Kind) -> &Lines {
        static EMPTY: OnceLock<Lines> = OnceLock::new();
        self.kinds
            .get(kind.position())
            .unwrap_or_else(|| EMPTY.get_or_init(Lines::bottom))
    }

    /// Put an integer set in the `int` slot, leaving every other kind empty.
    ///
    /// The one place a caller outside this module builds a component directly:
    /// a refinement is a set of integers before it is anything else, and the
    /// lowering meets it with whatever the base admits.
    pub(crate) fn integers(&mut self, set: IntSet) {
        self.put(Kind::Int, Component::Integers(set));
    }

    /// Put a float set in the `float` slot, leaving every other kind empty.
    ///
    /// Beside [`integers`](Self::integers), for a bound that orders floats. The
    /// two cannot be folded together: a float bound orders `nan` out of every
    /// side of itself, and an integer bound says nothing about a float at all.
    pub(crate) fn floats(&mut self, set: FloatSet) {
        self.put(Kind::Float, Component::Floats(set));
    }

    /// Put a boolean set in the `bool` slot, leaving every other kind empty.
    ///
    /// Beside [`integers`](Self::integers) and for the same caller: `bool` is a
    /// kind of its own here, so a bound that orders the integers orders these
    /// two as well and has to say so in both slots.
    pub(crate) fn booleans(&mut self, set: BoolSet) {
        self.put(Kind::Bool, Component::Booleans(set));
    }

    fn put(&mut self, kind: Kind, structure: Component) {
        if let Some(slot) = self.kinds.get_mut(kind.position()) {
            *slot = Lines::everything(structure);
        }
    }

    /// Every value in either set, or `None` where a component cannot hold the
    /// result.
    ///
    /// Fallible because one component is: a regular language has an automaton
    /// bound, and past it there is no sound set to substitute -- one too wide is
    /// complemented into one too narrow. The refusal reaches the caller rather
    /// than being absorbed into a descriptor that is quietly wrong.
    #[must_use]
    pub(crate) fn union(&self, other: &Descr) -> Option<Descr> {
        self.zip(other, Op::Union)
    }

    /// Every value in both sets, or `None` where a component cannot hold the
    /// result.
    #[must_use]
    pub fn intersect(&self, other: &Descr) -> Option<Descr> {
        self.zip(other, Op::Intersect)
    }

    /// Every value this set holds and `other` does not, or `None` where a
    /// component cannot hold the result: the meet with `other`'s complement.
    ///
    /// Each kind is its own question [FCB08, §6.2, (4)], so a kind this set holds no line
    /// of holds no line of the difference, whatever `other` holds there, and its
    /// complement is not built. A subject holds a kind or two, and a complement
    /// builds a top for every kind `other` leaves out.
    #[must_use]
    pub(crate) fn minus(&self, other: &Descr) -> Option<Descr> {
        if !budget::spend() {
            return None;
        }
        let mut kinds = Descr::no_lines();
        let pairs = self.kinds.iter().zip(&other.kinds);
        for ((slot, (mine, theirs)), kind) in kinds.iter_mut().zip(pairs).zip(Kind::ALL) {
            *slot = mine.minus(theirs, Whole::Kind(kind))?;
        }
        Some(Descr {
            kinds,
            other: self.other.minus(&other.other, Whole::Kindless)?,
        })
    }

    /// Every value this set does not hold.
    ///
    /// Componentwise, which is what makes it *saturate*, as the negation of an
    /// atomic type saturates the others [CD24, §7.1]. Complementing a
    /// descriptor that holds only ints gives one holding every value of every
    /// other kind, because each of those components was empty and is now full.
    /// A representation that carried only the kinds it mentions would have to
    /// name the rest here, and would name the wrong set the day a kind is added.
    #[must_use]
    pub fn complement(&self) -> Descr {
        let mut kinds = Descr::no_lines();
        for ((slot, mine), kind) in kinds.iter_mut().zip(&self.kinds).zip(Kind::ALL) {
            *slot = mine.complement(Whole::Kind(kind));
        }
        Descr {
            kinds,
            other: self.other.complement(Whole::Kindless),
        }
    }

    /// Eleven empty components, for a result to be written into slot by slot.
    ///
    /// An empty union allocates nothing, so this is the cheap starting point
    /// for the two operations that produce every component: cloning the eleven
    /// line lists of one operand to overwrite every one of them would make the
    /// clones the largest leaf of the lowering.
    fn no_lines() -> [Lines; Kind::ALL.len()] {
        core::array::from_fn(|_| Lines::bottom())
    }

    /// The union or the meet of two descriptors, kind by kind, the kinds being
    /// disjoint [CD24, §7.1].
    ///
    /// Charges the build's allowance: a meet of two descriptors multiplies each
    /// kind's lines against the other's, and a union then has both to carry.
    fn zip(&self, other: &Descr, op: Op) -> Option<Descr> {
        if !budget::spend() {
            return None;
        }
        let mut kinds = Descr::no_lines();
        let pairs = self.kinds.iter().zip(&other.kinds);
        for ((slot, (mine, theirs)), kind) in kinds.iter_mut().zip(pairs).zip(Kind::ALL) {
            *slot = mine.combine(theirs, op, Whole::Kind(kind))?;
        }
        Some(Descr {
            kinds,
            other: self.other.combine(&other.other, op, Whole::Kindless)?,
        })
    }

    /// Whether this set is **proved** to admit no value.
    ///
    /// The reduction every relation makes, named once: `Unknown` is not a proof,
    /// so it answers `false`. [`emptiness`](Descr::emptiness) is what tells a
    /// proof of inhabitation apart from a failure to prove emptiness.
    #[must_use]
    pub(crate) fn is_empty(&self) -> bool {
        self.emptiness() == Verdict::Empty
    }

    /// Whether every value this set holds is of one of `kinds`.
    ///
    /// The question a constraint asks of the base it narrows, and it is a
    /// **read** of the components rather than a set built to ask it: every
    /// component outside `kinds`, and the kindless slot beside them, proved to
    /// hold nothing, each kind a question of its own [FCB08, §6.2, (4)].
    ///
    /// Asked the other way -- meet the base with the complement of a union of
    /// those kinds and test the result for emptiness -- it costs two thirds of
    /// the relation matrix. A complement walks all eleven components and
    /// turns each empty one into a full one; a meet clones eleven line lists
    /// and multiplies each against the other side's. Both build a descriptor
    /// whose only use is to be asked whether it is empty, and the components
    /// already answer that one at a time.
    ///
    /// It builds nothing a meet would not, which is the one difference worth
    /// stating: a meet builds a descriptor to ask it one question, while this
    /// asks each component that question where it stands. A component held as
    /// a complement still has to be expanded to answer, and that expansion is
    /// charged to the allowance like any other product, so a read can run out
    /// as a build can -- and where it does, the component reads as not empty
    /// and the kinds are not all within, which is the answer that declines.
    pub(crate) fn within(&self, kinds: &[Kind]) -> bool {
        self.kinds.iter().zip(Kind::ALL).all(|(lines, kind)| {
            kinds.contains(&kind) || lines.emptiness(Whole::Kind(kind)) == Verdict::Empty
        }) && self.other.emptiness(Whole::Kindless) == Verdict::Empty
    }

    /// Whether this set is not proved to hold every value of `kind` away.
    ///
    /// The companion of [`within`](Descr::within), and the reason both are
    /// reads: a constraint that has established its base lies within a handful
    /// of kinds then asks which of them it actually reaches, once per kind,
    /// rather than meeting the base with each kind in turn.
    pub(crate) fn reaches(&self, kind: Kind) -> bool {
        self.component(kind).emptiness(Whole::Kind(kind)) != Verdict::Empty
    }

    /// Whether a part of the universe outside `reached` is proved to hold a
    /// value of this set: a kind whose place in [`Kind::ALL`] is no bit of it,
    /// or the values of no kind where [`KINDLESS_PART`] is none.
    ///
    /// The parts are read one at a time, each a question of its own
    /// [FCB08, §6.2, (4)], so a value found in one is a value of the set whatever
    /// the others are read as.
    pub(crate) fn holds_a_value_outside(&self, reached: Parts) -> bool {
        self.kinds.iter().zip(Kind::ALL).any(|(lines, kind)| {
            reached & part(kind) == 0 && lines.emptiness(Whole::Kind(kind)) == Verdict::Inhabited
        }) || (reached & KINDLESS_PART == 0
            && self.other.emptiness(Whole::Kindless) == Verdict::Inhabited)
    }

    /// Leave the values of this set outside the kinds in `parts`: each of those
    /// emptied, the rest as they stand, since the kinds share no value
    /// [FCB08, §6.2, (4)]. In place, a descriptor being twelve slots to move.
    pub(crate) fn leave_out(&mut self, parts: Parts) {
        for (lines, kind) in self.kinds.iter_mut().zip(Kind::ALL) {
            if parts & part(kind) != 0 && !lines.is_bottom() {
                *lines = Lines::bottom();
            }
        }
    }

    /// Whether no part of the universe holds a line here, so the set is empty as
    /// it is written, with no component asked.
    pub(crate) fn holds_no_line(&self) -> bool {
        self.kinds.iter().chain([&self.other]).all(Lines::is_bottom)
    }

    /// Whether some part of the universe holds no line here.
    fn misses_a_part(&self) -> bool {
        self.kinds.iter().chain([&self.other]).any(Lines::is_bottom)
    }

    /// What is known about this set admitting a value.
    ///
    /// The kinds partition the universe, so a value the descriptor admits is a
    /// value some component admits [FCB08, §6.2, (4)], and the verdict is the
    /// union's, empty only when every component is proved empty and inhabited
    /// as soon as one is proved inhabited. `Unknown` is what is left -- no
    /// component proved either way, and one of them could not say.
    #[must_use]
    pub fn emptiness(&self) -> Verdict {
        Verdict::any(
            self.kinds
                .iter()
                .zip(Kind::ALL)
                .map(|(lines, kind)| lines.emptiness(Whole::Kind(kind)))
                .chain([self.other.emptiness(Whole::Kindless)]),
        )
    }

    /// Whether this set admits `value`.
    #[cfg(test)]
    #[must_use]
    pub(crate) fn admits(&self, value: Value) -> bool {
        let lines = match value.kind {
            Some(kind) => self.component(kind),
            None => &self.other,
        };
        lines.admits(
            &|structure| match structure {
                Component::Coarse(present) => *present,
                Component::Booleans(set) => value.boolean.is_some_and(|b| set.holds(b)),
                Component::Integers(set) => value.integer.is_some_and(|i| set.holds(i)),
                Component::Floats(set) => value.float.is_some_and(|f| set.holds(f)),
                Component::Words(set) => value.word.is_some_and(|w| set.holds(w)),
                Component::Sequences(set) => value.elements.is_some_and(|e| set.holds(e)),
                Component::Sets(set) => value.elements.is_some_and(|e| set.holds(e)),
                Component::Maps(set) => value.entries.is_some_and(|entries| {
                    // The component is generic over its guard and cannot read a
                    // value, so the key is decomposed here: the constant it is
                    // where an atom could name it, and the part it falls in.
                    let decomposed: Vec<Entry<Value>> = entries
                        .iter()
                        .map(|(key, mapped)| Entry {
                            label: label_of(key),
                            kind: key.kind,
                            value: *mapped,
                        })
                        .collect();
                    set.holds(&decomposed)
                }),
            },
            // A value the core was told no attributes for is read as one
            // carrying none, which is what an *open* record already means by an
            // absent label. So a line with no object constraint admits it and
            // one naming a class or an attribute declines it -- declines, rather
            // than admits, being the safe direction for a value nothing is known
            // about.
            &|objects| objects.holds(value.class, value.attributes.unwrap_or(&[])),
        )
    }
}

/// A descriptor is a letter of the sequence automaton, which is what makes the
/// component recursive -- and it is held **by handle**, which is what keeps that
/// recursion affordable.
///
/// A `Descr` is one component per kind, stored inline, so it is the same size
/// whatever it describes; an edge holding one by value is that size again, and
/// an edge's guard has its own automaton with its own edges. Nesting multiplied
/// rather than added, and cloning a descriptor deep-copied every level of it --
/// which is what a product of two automata does to their guards, once per pair
/// of states. Behind an [`Arc`] an edge holds a pointer, a clone is a reference
/// count, and two guards that came from one are one allocation. Equality gets
/// the same discount: `Arc` compares pointers before contents, so a guard
/// compared with itself is settled without a walk.
///
/// The three operations and emptiness are the ones above; the trait is the
/// interface the automaton asks a letter for, and nothing here is new work. It
/// is the *fallibility* that shows through: a guard that cannot join leaves the
/// table coarser rather than wrong, which is why the automaton's minimization
/// asks for a join and accepts a refusal.
impl Guard for Arc<Descr> {
    #[cfg(test)]
    type Value = Value;

    fn none() -> Arc<Descr> {
        // The empty guard is asked for once per edge that needs a sink, so it is
        // built once and shared rather than allocated per ask.
        static NONE: OnceLock<Arc<Descr>> = OnceLock::new();
        Arc::clone(NONE.get_or_init(|| Arc::new(Descr::nothing())))
    }

    /// The allowance is charged by the descriptor meet underneath, so descending a
    /// level of nesting costs a unit whether it is spent here or one deeper.
    /// The shortcut above it is why an idempotent meet costs nothing: there is
    /// no product to take.
    fn meet(&self, other: &Arc<Descr>) -> Option<Arc<Descr>> {
        if let Some(same) = idempotent(self, other) {
            return Some(same);
        }
        self.intersect(other).map(Arc::new)
    }

    fn join(&self, other: &Arc<Descr>) -> Option<Arc<Descr>> {
        if let Some(same) = idempotent(self, other) {
            return Some(same);
        }
        self.union(other).map(Arc::new)
    }

    /// Charges a unit of its own, because complementing is the one operation
    /// that recurses through every guard without taking a product.
    /// It cannot refuse -- the [`Guard`] contract has it total -- so the charge
    /// is what makes the *next* operation refuse instead.
    fn complement(&self) -> Arc<Descr> {
        // The answer is not read here: an allowance this exhausts refuses the
        // next charge, which is the one that can refuse.
        let _ = budget::spend();
        Arc::new(Descr::complement(self))
    }

    fn is_empty(&self) -> bool {
        Descr::is_empty(self)
    }

    fn emptiness(&self) -> Verdict {
        Descr::emptiness(self)
    }

    fn minus(&self, other: &Arc<Descr>) -> Option<Arc<Descr>> {
        Descr::minus(self, other).map(Arc::new)
    }

    /// Read a part at a time, since they partition the universe [FCB08, §6.2, (4)]. One
    /// holding no line here stands whole in the complement, and a whole part holds
    /// a value whatever the others hold. Most letters hold a kind or two, and a
    /// complement builds a top for every kind they miss, so those are asked first;
    /// past them, the first part proved to leave a value is the answer.
    fn leaves(&self) -> Verdict {
        if self.misses_a_part() {
            return Verdict::Inhabited;
        }
        // The charge is the complement's: see `complement` above.
        let _ = budget::spend();
        let parts = self.kinds.iter().zip(Kind::ALL.map(Whole::Kind));
        let mut read = Verdict::Empty;
        for (lines, whole) in parts.chain([(&self.other, Whole::Kindless)]) {
            match lines.complement(whole).emptiness(whole) {
                Verdict::Inhabited => return Verdict::Inhabited,
                Verdict::Unknown => read = Verdict::Unknown,
                Verdict::Empty => {}
            }
        }
        read
    }

    #[cfg(test)]
    fn holds(&self, value: &Value) -> bool {
        self.admits(*value)
    }
}

/// The result of meeting or joining a guard with itself, which is the guard.
///
/// Both laws are idempotent, and the automaton's product asks them of every pair
/// of states that reach on the same letter -- where the two sides are usually
/// the *same handle*, because they came from one. Reading that off the pointer
/// settles the pair without walking either side and without allocating a third
/// descriptor to hold an answer one of them already is.
///
/// Sharing rather than equality on purpose: two guards that are equal but
/// separately allocated are still two sets to compare, and comparing them is the
/// work this is avoiding.
fn idempotent(left: &Arc<Descr>, right: &Arc<Descr>) -> Option<Arc<Descr>> {
    Arc::ptr_eq(left, right).then(|| Arc::clone(left))
}

/// A value, at the resolution the descriptor distinguishes.
///
/// Not a Python object: the core cannot see one. It is the *questions* a
/// descriptor can answer about a value -- which kind it belongs to, and, where
/// the kind's component distinguishes its values, which value it is. A
/// component made exact widens this alongside it.
#[cfg(test)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Value {
    /// The kind, or `None` for a value of no listed kind.
    pub(crate) kind: Option<Kind>,
    /// Which boolean, where the kind is [`Kind::Bool`].
    pub(crate) boolean: Option<bool>,
    /// Which integer, where the kind is [`Kind::Int`].
    pub(crate) integer: Option<i64>,
    /// Which float, where the kind is [`Kind::Float`].
    pub(crate) float: Option<f64>,
    /// Which word, where the kind is [`Kind::Str`] or [`Kind::Bytes`]. A `str`
    /// is its UTF-8 bytes, which is the same alphabet the language is over.
    pub(crate) word: Option<&'static [u8]>,
    /// The elements, where the kind is a sequence or a set kind.
    ///
    /// A value again, which is what makes the question recursive: whether a
    /// sequence is admitted is asked of its elements, one letter at a time.
    /// For a set kind these are its *members*, in no particular order -- a set
    /// is its members and the powerset rule reads them as a whole rather than
    /// as a word.
    pub(crate) elements: Option<&'static [Value]>,
    /// The class, where the value is of no listed kind.
    ///
    /// What the value *is*, as far as the snapshot of the class order can say.
    /// A value with none is one whose class the core was never told, which every
    /// class constraint declines rather than admits.
    pub(crate) class: Option<&'static Class>,
    /// The attributes, where the value is of no listed kind.
    ///
    /// What an object *is*, at this resolution: the names it carries and what
    /// each one holds. An attribute absent from the list is one the object does
    /// not carry, which an open record reads as the undefined value.
    pub(crate) attributes: Option<&'static [(&'static str, Value)]>,
    /// The entries, where the kind is [`Kind::Dict`]: each key beside what it
    /// maps to.
    ///
    /// A key is a value again, which is what lets the component read its *kind*
    /// -- the part of the key partition it falls in -- and, where it is a
    /// string, the label it may be named by.
    pub(crate) entries: Option<&'static [(Value, Value)]>,
}

#[cfg(test)]
impl Value {
    /// A representative value of `kind`, for a kind whose component is coarse.
    #[must_use]
    pub(crate) const fn of_kind(kind: Kind) -> Value {
        Value {
            kind: Some(kind),
            boolean: None,
            integer: None,
            float: None,
            word: None,
            elements: None,
            attributes: None,
            class: None,
            entries: None,
        }
    }

    /// One of the two booleans.
    #[must_use]
    pub(crate) const fn boolean(value: bool) -> Value {
        Value {
            kind: Some(Kind::Bool),
            boolean: Some(value),
            integer: None,
            float: None,
            word: None,
            elements: None,
            attributes: None,
            class: None,
            entries: None,
        }
    }

    /// One integer. `bool` is a kind of its own, so this is never a boolean.
    #[must_use]
    pub(crate) const fn integer(value: i64) -> Value {
        Value {
            kind: Some(Kind::Int),
            boolean: None,
            integer: Some(value),
            float: None,
            word: None,
            elements: None,
            attributes: None,
            class: None,
            entries: None,
        }
    }

    /// One word, for a word kind. A `str` is its UTF-8 bytes, which is the
    /// alphabet the language is over.
    #[must_use]
    pub(crate) const fn word(word: &'static [u8], kind: Kind) -> Value {
        Value {
            kind: Some(kind),
            boolean: None,
            integer: None,
            float: None,
            word: Some(word),
            elements: None,
            attributes: None,
            class: None,
            entries: None,
        }
    }

    /// One float, `nan` included.
    #[must_use]
    pub(crate) const fn float(value: f64) -> Value {
        Value {
            kind: Some(Kind::Float),
            boolean: None,
            integer: None,
            float: Some(value),
            word: None,
            elements: None,
            attributes: None,
            class: None,
            entries: None,
        }
    }

    /// A value of no listed kind carrying no attribute anyone named.
    #[must_use]
    pub(crate) const fn other() -> Value {
        Value::object(&[])
    }

    /// The same value, also carrying `attributes`.
    ///
    /// A value has a kind *and* the attributes it carries: an object deriving
    /// from `int` is an integer and carries its fields both, and the descriptor
    /// holds the two on one line. This is what lets one be written down to ask a
    /// law about.
    #[must_use]
    pub(crate) const fn carrying(self, attributes: &'static [(&'static str, Value)]) -> Value {
        Value {
            attributes: Some(attributes),
            ..self
        }
    }

    /// The same value, also seen as an instance of `class`.
    #[must_use]
    pub(crate) const fn of_class(
        self,
        class: &'static Class,
        attributes: &'static [(&'static str, Value)],
    ) -> Value {
        Value {
            class: Some(class),
            ..self.carrying(attributes)
        }
    }

    /// An instance of `class`, described by that and the attributes it carries.
    #[must_use]
    pub(crate) const fn instance(
        class: &'static Class,
        attributes: &'static [(&'static str, Value)],
    ) -> Value {
        Value {
            class: Some(class),
            ..Value::object(attributes)
        }
    }

    /// A value of no listed kind -- a class instance, a callable -- described by
    /// the attributes it carries.
    #[must_use]
    pub(crate) const fn object(attributes: &'static [(&'static str, Value)]) -> Value {
        Value {
            kind: None,
            boolean: None,
            integer: None,
            float: None,
            word: None,
            elements: None,
            attributes: Some(attributes),
            class: None,
            entries: None,
        }
    }

    /// One dict, as its entries: each key beside what it maps to.
    #[must_use]
    pub(crate) const fn dict(entries: &'static [(Value, Value)]) -> Value {
        Value {
            kind: Some(Kind::Dict),
            boolean: None,
            integer: None,
            float: None,
            word: None,
            elements: None,
            attributes: None,
            class: None,
            entries: Some(entries),
        }
    }
    /// One sequence, for a sequence kind. The elements are values again, which
    /// is the letters the automaton reads.
    #[must_use]
    pub(crate) const fn sequence(elements: &'static [Value], kind: Kind) -> Value {
        Value {
            kind: Some(kind),
            boolean: None,
            integer: None,
            float: None,
            word: None,
            elements: Some(elements),
            attributes: None,
            class: None,
            entries: None,
        }
    }
}

#[cfg(test)]
mod tests;
