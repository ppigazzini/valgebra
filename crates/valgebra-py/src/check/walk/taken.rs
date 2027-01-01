//! The readings a walk took, noted for the tests that hold a value to the
//! reading chosen for it.
//!
//! A reading chosen for its cost answers as the reading beside it does -- a
//! list read through a snapshot or in place, a mapping by the loop written for
//! its two kinds or by the general one -- so no answer shows which one ran,
//! and a change that sends a value to the other passes every test of answers.
//! Each such site notes itself here behind `cfg(test)`, so the shipped
//! extension carries none of it, and `taken_tests.rs` asks how often a walk
//! took each.

use std::cell::RefCell;

use rustc_hash::FxHashMap;

/// A reading the walk takes in place of another that answers alike.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum Reading {
    /// A list copied into a tuple, whose elements are then read borrowed.
    Snapshot,
    /// A mapping of `str` keys to `int` values read by the loop over those
    /// two type tests.
    StrIntMap,
    /// A mapping of `str` keys to `str` values read by the loop over those
    /// two type tests.
    StrStrMap,
    /// A mapping of `str` keys to a value no leaf reads, each key's type test
    /// and each value's walk asked in place of the clause.
    StrKeyedMap,
    /// An open mapping, `{K: V, complement(K): anything}`, read by one test a key.
    OpenedMap,
    /// A mapping whose `str` keys a pattern narrows read with the program
    /// found once for the dict.
    NarrowedKeyMap,
    /// A parsed object read as a record through the record's plan rather than
    /// by a search of the object per field.
    PlannedRecord,
    /// An explained record's scan for the keys it does not declare.
    UndeclaredScan,
    /// A parsed object's keys found among a small record's names by comparing
    /// them in turn, rather than through the plan's map.
    NamesScanned,
    /// The reader of a list of leaves, asked.
    LeafList,
    /// The reader of a list of a tree's reference, asked.
    TreeList,
    /// A leaf standing in a field or an attribute, answered by the value's type and number.
    LeafAlone,
    /// A scalar a definition alone reads, answered by its type with no walk of the
    /// definition.
    ScalarTold,
    /// A scalar of a list or a mapping of a tree, in a walk a memo keeps, read
    /// by its type.
    KeptScalar,
    /// The record a tagged union's tag names, decided before the other
    /// branches in a walk that explains.
    NamedRecord,
    /// An explained union's branches asked what they answer without a walk, before the
    /// function its report needs is entered.
    OneTestFirst,
    /// The one branch of an explained union left to a walk, walked in place, before that
    /// function is entered.
    LoneBranch,
    /// An explained union's table of tags looked up, before that function is entered.
    TagFirst,
    /// The table of a union that may hold one, asked where its walk ends.
    TableAsked,
    /// The first branch of a union no scalar's type test decides, reached by the walk of
    /// the branches, which reads the definitions entered.
    BranchesWalked,
    /// An instance a union's class made, told by its type with no walk of the class.
    ClassTold,
    /// The function an explained union's report needs, entered.
    UnionReport,
    /// A tagged union's tag found by its address among the plan's pooled
    /// constants, rather than by its text.
    PooledTag,
    /// A `str` answered by the table of a union of patterns that list their
    /// words, rather than by each pattern in turn.
    ListedUnion,
    /// A parsed string or machine integer answered by a union of literals'
    /// table, rather than built and compared with each literal.
    ParsedLiteral,
    /// A parsed array of a union of literals read by the union's table, found
    /// once for the array, rather than each item walked to the union.
    ParsedLiteralArray,
    /// A parsed object wider than the look forward, its every undeclared value
    /// held by a scalar's test, answered without finding the entries it means.
    ScalarEntries,
    /// What admits a container's values with no walk, read once for the container.
    SettledOnce,
    /// A value it admits, which no walk is made of.
    SettledValue,
    /// The same, asked of a union that may have it.
    SettledUnion,
    /// The same, asked for a tuple of any length or a mapping whose values may have it.
    SettledAsked,
    /// The bounds of one scalar kind read once, for a list, a mapping or a parsed
    /// container, rather than at each of its values.
    BoundsOnce,
    /// A parsed value asked its refinement's bounds where it lies, rather than built.
    ParsedBounds,
    /// A narrow parsed object's undeclared values, under a clause whose value is
    /// no scalar, walked by a loop of their own rather than asked a scalar's
    /// test first.
    WalkedEntries,
    /// A tagged union's record found by a parsed object's tag, rather than by
    /// walking the records in turn.
    ParsedTag,
    /// A tagged union's record found by a list element's tag, read across the
    /// list, rather than each element walked to the union.
    ListTag,
    /// A pair of a list of tuples of scalar positions tested by the two kinds
    /// read once for the list, rather than by each position's schema.
    PairKinds,
    /// A tuple of a list of tuples of scalar positions, of another arity than
    /// two, tested by each position's kind rather than walked.
    PositionKinds,
    /// A meet of mappings and one record with a key pinned, told as that record where a
    /// refused union's tags are read, rather than by a reading of its members.
    MetRecord,
    /// The entry at a key of a refused union's tags, looked up. None is where no key tells
    /// a record: the union has one, or its first is closed and pins none.
    TagLookup,
}

thread_local! {
    /// How many times this thread's walks took each reading.
    static TAKEN: RefCell<FxHashMap<Reading, usize>> = RefCell::default();
}

/// Note that the walk took `reading`.
pub(super) fn note(reading: Reading) {
    TAKEN.with_borrow_mut(|taken| *taken.entry(reading).or_default() += 1);
}

/// What `walk` answers, and how many times it took `reading`.
#[cfg(feature = "interpreter-tests")]
pub(super) fn counted<R>(reading: Reading, walk: impl FnOnce() -> R) -> (R, usize) {
    let taken = || TAKEN.with_borrow(|taken| taken.get(&reading).copied().unwrap_or(0));
    let before = taken();
    let answer = walk();
    (answer, taken() - before)
}
