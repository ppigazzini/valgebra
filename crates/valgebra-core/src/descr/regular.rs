//! Sets of strings and byte strings as regular languages.
//!
//! A `str` refinement can pin (`Literal["a"]`), bound its length
//! (`MinLen`/`MaxLen`) and match a pattern (`Regex`). All three denote regular
//! languages, and regular languages are closed under union, intersection and
//! complement -- which is exactly what a descriptor component has to be. The
//! structural procedure relates two patterns only when they are written
//! identically; here `Regex("a")` is below `Regex("ab?")` because the automaton
//! says so.
//!
//! **The representation is a minimal deterministic automaton, canonically
//! numbered.** A regular language has one minimal DFA up to isomorphism
//! [DV14, Thm. 1], so minimizing and then renumbering the states in a fixed
//! order makes the representation canonical: two sets hold the same words
//! exactly when their tables are equal. That is what lets a decision compare
//! representations instead of running a language-equivalence check at every
//! step; `Descr` names the components that are not canonical.
//!
//! **The alphabet is bytes, in equivalence classes.** A word is a byte string --
//! UTF-8 for `str`, arbitrary for `bytes` -- so one machine serves both, and the
//! only difference is whether a pattern is read in Unicode mode. Transitions are
//! stored per *class* rather than per byte: a pattern like `[a-z]+` distinguishes
//! two classes out of 256, and the classes are recomputed after every operation
//! so the partition is as coarse as the language allows, which is what keeps it
//! canonical.
//!
//! The automaton comes from `regex-automata`, which the binding's `regex`
//! already depends on, so the core shares a version rather than adding a
//! dependency. What is taken from it is the *parser and determinizer* for one
//! pattern; the three set operations and the emptiness decision are here, the
//! classical construction [HVP05, §4.1], because the crate builds automata for
//! searching and offers no complement. The determinizer is asked for every
//! match rather than for the one a search prefers, since a set of words has no
//! preference among its members.

use regex_automata::dfa::{Automaton, dense};
use regex_automata::nfa::thompson::{self, pikevm};
use regex_automata::util::syntax;
use regex_automata::{Anchored, Input};
use regex_syntax::hir::{self, Hir, HirKind, Look};
use rustc_hash::{FxHashMap, FxHashSet};
use std::cell::RefCell;
use std::cmp::Ordering;
use std::hash::{Hash, Hasher};
use std::rc::Rc;
use std::sync::{Arc, OnceLock};

use super::automaton::{MAX_STATES, Reached, canonical_order, chain_fits, reaches};
use super::budget;
use crate::verdict::Verdict;

/// What `regex-automata` may spend building one pattern's table, in bytes.
///
/// [`MAX_STATES`] bounds the automaton this module keeps; this bounds the one
/// the builder makes on the way to it, which is a different quantity and the
/// larger of the two. A dense table's row holds four-byte state identifiers,
/// one per byte class plus one for the end of input, rounded up to a power of
/// two: 512 at the widest. The limit is `MAX_STATES` rows of 514: the widest
/// row, and two identifiers a state for what the builder keeps beside its rows
/// -- its start table and its match states, 4,160 bytes at the widest, against
/// the 32 KiB the two leave -- so at every width the state bound is what
/// refuses a table, and this never refuses one the state bound admits. Written
/// as a product alone, so no mistyped operator can raise it past what it
/// says. A pattern of few classes has narrow rows, so this bounds the
/// memory a build spends rather than its states: `(a|b)*a(a|b){k}` has eight a
/// row (the bytes below `a`, `a`, `b`, the bytes above, the end of input), and
/// at `k = 15` the builder makes a table of 65,536 states, sixteen times
/// `MAX_STATES`, which `Dfa::from_automaton` then refuses; at 16 the subset
/// construction's scratch passes the limit first. Without it, a pattern whose
/// determinization is exponential passes right through `MAX_STATES` because
/// it never reaches the check.
///
/// Three limits are set: `nfa_size_limit` bounds the automaton the compiler
/// unrolls a pattern into before any table is built -- a counted repetition is
/// that many copies, and `.{1000000,}` is three gigabytes of them, an
/// allocation that fails by aborting the interpreter --
/// `determinize_size_limit` the scratch space the subset construction uses,
/// and `dfa_size_limit` the table it produces. A pattern past any is `None`
/// here, which is a refusal every caller of a descriptor operation already
/// handles -- the relation stays undecided and the walk still matches the
/// pattern, since the walk runs the regex rather than the automaton.
pub(crate) const BUILD_SIZE_LIMIT: usize = MAX_STATES * 514 * 4;

/// Which end of a text an assertion sits at.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Side {
    /// Before the first character.
    First,
    /// After the last.
    Last,
}

/// A word-boundary assertion at either end of a pattern, read as the
/// character it asks about: what lies between the two ends, as a tree, and the
/// language each end asks for.
///
/// The walk matches a pattern against the whole text, so an assertion leading
/// the pattern sits before the first character, where the text has nothing
/// behind it, and one trailing it sits after the last. There `\b` asks only
/// that the character on the other side be a word character, and `\B` that
/// it be none or that there be none, which is a regular language of its own:
/// a word character and then anything, or anything and then a word character.
/// The automaton builder has no Unicode word boundary, so without this a
/// pattern opening or closing on one has no set; with it, the pattern's set is
/// the set between, met with one language per end. `\bab\b` is `ab`, and
/// `\Bab` holds nothing.
///
/// The part between is handed back as the parsed tree and never as text printed
/// off it: `regex-syntax`'s printer writes a repetition of a repetition as two
/// suffixes with no group between, so `(?:b+)?` prints as `b+?`, which reads
/// back as the lazy `+` -- one `b` or more, the empty word gone.
///
/// `None` for a pattern with no such assertion at an end. One inside a pattern
/// is left where it is, which the build refuses.
fn word_ends(pattern: &Hir) -> Option<(Hir, Vec<&'static str>)> {
    let parts: &[Hir] = match pattern.kind() {
        HirKind::Concat(parts) => parts,
        HirKind::Look(_) => core::slice::from_ref(pattern),
        _ => return None,
    };
    let mut between = parts;
    let mut ends = Vec::new();
    if let Some((first, rest)) = between.split_first()
        && let Some(end) = boundary(first, Side::First)
    {
        ends.push(end);
        between = rest;
    }
    if let Some((last, rest)) = between.split_last()
        && let Some(end) = boundary(last, Side::Last)
    {
        ends.push(end);
        between = rest;
    }
    if ends.is_empty() {
        return None;
    }
    Some((Hir::concat(between.to_vec()), ends))
}

/// The language a Unicode word-boundary assertion at one end of the text asks
/// for, or `None` for any other part. An ASCII boundary is the builder's own,
/// read wherever it sits.
fn boundary(part: &Hir, side: Side) -> Option<&'static str> {
    let HirKind::Look(look) = part.kind() else {
        return None;
    };
    Some(match (look, side) {
        (Look::WordUnicode, Side::First) => r"\w(?s:.)*",
        (Look::WordUnicode, Side::Last) => r"(?s:.)*\w",
        (Look::WordUnicodeNegate, Side::First) => r"(?:\W(?s:.)*)?",
        (Look::WordUnicodeNegate, Side::Last) => r"(?:(?s:.)*\W)?",
        _ => return None,
    })
}

/// A byte's equivalence class. Two bytes share a class when no state's
/// transition tells them apart.
type Class = u16;

/// A deterministic, complete, minimal automaton over byte classes.
///
/// State zero is the start. Every state has a transition for every class, so a
/// walk never falls off the table and a complement is a flip of the accepting
/// flags rather than a construction.
///
/// **The lookups below answer a miss with state or class zero rather than
/// refusing.** A well-formed table has no miss -- [`well_formed`](Self::well_formed)
/// says what that means -- and the operations that read one are total: a
/// complement, a membership walk, the three passes of a minimization. Read as
/// zero, a miss would be another language, so [`minimal`](Self::minimal),
/// which every table here passes through or is built as, asserts the table it
/// reads and each one it builds: a malformed table stops a debug build where it
/// is made.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct Dfa {
    /// The class of each byte.
    classes: Vec<Class>,
    /// How many classes the alphabet has.
    class_count: usize,
    /// Row-major, `state * class_count + class`.
    transitions: Vec<u32>,
    accepting: Vec<bool>,
    /// The lengths of its words over text, once asked ([`lengths`](Self::lengths)).
    text_lengths: ReadOnce,
}

/// What a table's lengths read as, kept on the table it is read of: a relation over
/// records asks the lengths of its few key languages at every goal, and reading them
/// visits every transition. No part of what the table is, so two tables of one language
/// are equal, in order and in hash whichever has been read, and a copy is read anew.
#[derive(Debug)]
struct ReadOnce(OnceLock<Option<Lengths>>);

impl ReadOnce {
    /// Nothing read yet.
    const fn unread() -> Self {
        Self(OnceLock::new())
    }
}

impl Clone for ReadOnce {
    fn clone(&self) -> Self {
        Self::unread()
    }
}

impl PartialEq for ReadOnce {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

impl Eq for ReadOnce {}

impl PartialOrd for ReadOnce {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for ReadOnce {
    fn cmp(&self, _: &Self) -> Ordering {
        Ordering::Equal
    }
}

impl Hash for ReadOnce {
    fn hash<H: Hasher>(&self, _: &mut H) {}
}

/// The transitions a reading of a word takes before it declines. A [`Matcher`] reads at most
/// its states at each letter. A search for a word of a length ([`Dfa::a_word_in`]) reads the
/// states each length reaches, which repeat, but only after the least common multiple of the
/// cycles they stand in, which no size of the table bounds well.
pub(crate) const LENGTH_STEPS: usize = 1 << 18;

/// The states the words of one length lead to, read a length at a time
/// ([`Dfa::a_word_in`]).
struct Layers {
    /// The transitions from each state to a live one, with what each counts.
    steps: Vec<Vec<(u32, usize)>>,
    /// The last round each state was reached in, and the round being read.
    reached: Vec<usize>,
    round: usize,
    /// How many transitions were read.
    read: usize,
}

impl Layers {
    /// The states the empty word leads to, or `None` past [`LENGTH_STEPS`].
    fn start(&mut self) -> Option<Vec<u32>> {
        self.round += 1;
        *self.reached.first_mut()? = self.round;
        self.closed(vec![0])
    }

    /// The states one symbol more leads to from `from`, or `None` past [`LENGTH_STEPS`].
    fn past(&mut self, from: &[u32]) -> Option<Vec<u32>> {
        self.round += 1;
        let mut states = Vec::new();
        for &state in from {
            self.take(state, 1, &mut states)?;
        }
        self.closed(states)
    }

    /// `states` and the ones this round's transitions counting nothing lead to from them, in
    /// order.
    fn closed(&mut self, mut states: Vec<u32>) -> Option<Vec<u32>> {
        let mut at = 0;
        while let Some(&state) = states.get(at) {
            at += 1;
            self.take(state, 0, &mut states)?;
        }
        states.sort_unstable();
        Some(states)
    }

    /// Add to `states` each state one transition of `state` counting `count` leads to and no
    /// other has in this round.
    fn take(&mut self, state: u32, count: usize, states: &mut Vec<u32>) -> Option<()> {
        for &(target, counted) in self.steps.get(state as usize)? {
            self.read += 1;
            let reached = self.reached.get_mut(target as usize)?;
            if counted == count && *reached != self.round {
                *reached = self.round;
                states.push(target);
            }
        }
        (self.read <= LENGTH_STEPS).then_some(())
    }
}

impl Dfa {
    fn state_count(&self) -> usize {
        self.accepting.len()
    }

    /// The bytes the table's rows, classes and accepting flags hold.
    fn bytes(&self) -> usize {
        size_of_val(self.classes.as_slice())
            + size_of_val(self.transitions.as_slice())
            + size_of_val(self.accepting.as_slice())
    }

    /// Whether every lookup on this table lands inside it: a class for each of
    /// the 256 bytes and each below the class count, a row of transitions per
    /// state, each to a state of the table, and a state to start from. A class
    /// below the count is what makes the count positive, so no clause of its
    /// own says so.
    fn well_formed(&self) -> bool {
        let states = self.state_count();
        states > 0
            && self.classes.len() == 256
            && self
                .classes
                .iter()
                .all(|class| usize::from(*class) < self.class_count)
            && Some(self.transitions.len()) == states.checked_mul(self.class_count)
            && self
                .transitions
                .iter()
                .all(|target| (*target as usize) < states)
    }

    fn class_of(&self, byte: u8) -> Class {
        self.classes.get(usize::from(byte)).copied().unwrap_or(0)
    }

    fn step(&self, state: u32, class: Class) -> u32 {
        let index = (state as usize)
            .checked_mul(self.class_count)
            .and_then(|row| row.checked_add(usize::from(class)));
        index
            .and_then(|i| self.transitions.get(i))
            .copied()
            .unwrap_or(0)
    }

    fn accepts(&self, state: u32) -> bool {
        self.accepting.get(state as usize).copied().unwrap_or(false)
    }

    /// The state no word leads from to acceptance, where the table has one.
    ///
    /// A minimal table has one at most: every state that accepts nothing is
    /// equivalent to every other such state [DV14, Def. 3], so they merge, and
    /// the one left leads only to states that accept nothing -- to itself.
    fn dead_state(&self) -> Option<u32> {
        (0..self.state_count()).find_map(|state| {
            let state = u32::try_from(state).ok()?;
            (!self.accepts(state)
                && (0..self.class_count)
                    .all(|class| self.step(state, Class::try_from(class).unwrap_or(0)) == state))
            .then_some(state)
        })
    }

    /// Every word this minimal table accepts, where it accepts `limit` or
    /// fewer, or `None` where it accepts more or infinitely many.
    ///
    /// Read a length at a time from the start, through every state but the
    /// dead one, each of which leads on to acceptance. Two prefixes of one
    /// length begin two words, so a length holding more than `limit` of them is
    /// a language past `limit`; and a prefix longer than the table has states
    /// has passed one state twice, a cycle that repeats into infinitely many
    /// words.
    fn words(&self, limit: usize) -> Option<Vec<Vec<u8>>> {
        let dead = self.dead_state();
        let mut bytes_of: Vec<Vec<u8>> = vec![Vec::new(); self.class_count];
        for byte in 0..=u8::MAX {
            if let Some(bytes) = bytes_of.get_mut(usize::from(self.class_of(byte))) {
                bytes.push(byte);
            }
        }
        let mut words = Vec::new();
        let mut level = if dead == Some(0) {
            Vec::new()
        } else {
            vec![(0, Vec::new())]
        };
        for _ in 0..=self.state_count() {
            let mut next: Vec<(u32, Vec<u8>)> = Vec::new();
            for (state, word) in level {
                if self.accepts(state) {
                    if words.len() == limit {
                        return None;
                    }
                    words.push(word.clone());
                }
                for (class, bytes) in bytes_of.iter().enumerate() {
                    let target = self.step(state, Class::try_from(class).unwrap_or(0));
                    if Some(target) == dead {
                        continue;
                    }
                    for byte in bytes {
                        if next.len() == limit {
                            return None;
                        }
                        let mut longer = word.clone();
                        longer.push(*byte);
                        next.push((target, longer));
                    }
                }
            }
            if next.is_empty() {
                return Some(words);
            }
            level = next;
        }
        None
    }

    /// The lengths of the words this table accepts ([`Lengths`]): the least
    /// and the most, counted in characters over text -- a byte counts where it
    /// opens a code point, not where it continues one -- and in bytes
    /// otherwise. `None` where it accepts no word, and where a live transition
    /// reads a class whose bytes count apart, one opening a code point beside
    /// one continuing it, which a table over every byte string has and a
    /// pattern's, over text, does not.
    ///
    /// Read off the states that lead on to acceptance, since a word is a path
    /// from the start to an accepting state through them: the least is the
    /// shortest such path, the most the longest, which a cycle among them
    /// makes unbounded. Each is the length of a word the table accepts.
    fn lengths(&self, text: bool) -> Option<Lengths> {
        if text {
            *self.text_lengths.0.get_or_init(|| self.lengths_read(text))
        } else {
            self.lengths_read(text)
        }
    }

    /// [`lengths`](Self::lengths), read off the table.
    fn lengths_read(&self, text: bool) -> Option<Lengths> {
        let counts = self.class_counts(text);
        let live = self.live_states()?;
        let least = self.shortest_word(&counts, &live)?;
        let most = match self.longest_word(&counts, &live)? {
            Longest::Of(length) => Some(length),
            Longest::Unbounded => None,
        };
        Some(Lengths { least, most })
    }

    /// What each class counts toward a word's length: one or none where its
    /// bytes agree, `None` where they count apart ([`lengths`](Self::lengths)).
    fn class_counts(&self, text: bool) -> Vec<Option<usize>> {
        let counts = |byte: u8| usize::from(!text || byte & 0xC0 != 0x80);
        let mut seen: Vec<Option<Option<usize>>> = vec![None; self.class_count];
        for byte in 0..=u8::MAX {
            if let Some(slot) = seen.get_mut(usize::from(self.class_of(byte))) {
                *slot = match *slot {
                    None => Some(Some(counts(byte))),
                    Some(Some(count)) if count == counts(byte) => Some(Some(count)),
                    Some(_) => Some(None),
                };
            }
        }
        seen.into_iter().map(Option::flatten).collect()
    }

    /// The states a word leads on from to acceptance, or `None` where the
    /// start is not one of them: the table accepts no word.
    fn live_states(&self) -> Option<Vec<bool>> {
        let states = self.state_count();
        let mut preceding: Vec<Vec<u32>> = vec![Vec::new(); states];
        let mut live = vec![false; states];
        let mut stack: Vec<u32> = Vec::new();
        for state in 0..states {
            let from = u32::try_from(state).ok()?;
            for class in 0..self.class_count {
                let target = self.step(from, Class::try_from(class).ok()?);
                preceding.get_mut(target as usize)?.push(from);
            }
            if self.accepts(from) {
                *live.get_mut(state)? = true;
                stack.push(from);
            }
        }
        while let Some(state) = stack.pop() {
            for &from in preceding.get(state as usize)? {
                let seen = live.get_mut(from as usize)?;
                if !*seen {
                    *seen = true;
                    stack.push(from);
                }
            }
        }
        live.first().copied().unwrap_or(false).then_some(live)
    }

    /// The transitions from `state` to a live state, each with what its class
    /// counts, or `None` where one reads a class whose bytes count apart.
    fn live_steps(
        &self,
        state: u32,
        counts: &[Option<usize>],
        live: &[bool],
    ) -> Option<Vec<(u32, usize)>> {
        let mut steps = Vec::new();
        for class in 0..self.class_count {
            let target = self.step(state, Class::try_from(class).ok()?);
            if live.get(target as usize).copied().unwrap_or(false) {
                steps.push((target, counts.get(class).copied().flatten()?));
            }
        }
        Some(steps)
    }

    /// The length of the shortest word: a zero-one search from the start
    /// through the live states, each settled at its first taking, which is at
    /// its least, so the first accepting state taken ends it.
    fn shortest_word(&self, counts: &[Option<usize>], live: &[bool]) -> Option<usize> {
        let mut settled = vec![false; self.state_count()];
        let mut queue = std::collections::VecDeque::from([(0u32, 0usize)]);
        while let Some((state, length)) = queue.pop_front() {
            let seen = settled.get_mut(state as usize)?;
            if *seen {
                continue;
            }
            *seen = true;
            if self.accepts(state) {
                return Some(length);
            }
            for (target, count) in self.live_steps(state, counts, live)? {
                if count == 0 {
                    queue.push_front((target, length));
                } else {
                    queue.push_back((target, length + count));
                }
            }
        }
        None
    }

    /// The length of the longest word, or [`Longest::Unbounded`] where a cycle
    /// among the live states repeats: the live states taken in an order of
    /// their transitions, which a cycle leaves some of out.
    fn longest_word(&self, counts: &[Option<usize>], live: &[bool]) -> Option<Longest> {
        let states = self.state_count();
        let mut steps: Vec<Vec<(u32, usize)>> = vec![Vec::new(); states];
        let mut entering = vec![0usize; states];
        for state in 0..states {
            if live.get(state).copied().unwrap_or(false) {
                let from = u32::try_from(state).ok()?;
                let out = self.live_steps(from, counts, live)?;
                for &(target, _) in &out {
                    *entering.get_mut(target as usize)? += 1;
                }
                *steps.get_mut(state)? = out;
            }
        }
        // The start is the one live state no word reaches but the empty one, unless a
        // cycle runs back into it, which leaves no order to start from.
        let mut ready: Vec<u32> = if entering.first() == Some(&0) {
            vec![0]
        } else {
            Vec::new()
        };
        let mut most: Vec<Option<usize>> = vec![None; states];
        *most.first_mut()? = Some(0);
        let mut ordered = 0usize;
        while let Some(state) = ready.pop() {
            ordered += 1;
            let here = most.get(state as usize).copied().flatten()?;
            for &(target, count) in steps.get(state as usize)? {
                let there = most.get_mut(target as usize)?;
                *there = Some(there.map_or(here + count, |seen| seen.max(here + count)));
                let left = entering.get_mut(target as usize)?;
                *left -= 1;
                if *left == 0 {
                    ready.push(target);
                }
            }
        }
        if ordered < live.iter().filter(|&&seen| seen).count() {
            return Some(Longest::Unbounded);
        }
        (0..states)
            .filter(|&state| u32::try_from(state).is_ok_and(|at| self.accepts(at)))
            .filter_map(|state| most.get(state).copied().flatten())
            .max()
            .map(Longest::Of)
    }

    /// Whether an accepted word has from `least` to `most` symbols, read off the states the
    /// words of each length lead to. Those of one length decide those of the next, so states
    /// met again repeat every length since [To09, §1], and the walk goes on from the last
    /// repeat before `least`: a length no walk could count to is answered as a short one is.
    ///
    /// `Unknown` past [`LENGTH_STEPS`], and where a class counts its bytes apart.
    #[inline(never)]
    fn a_word_in(&self, least: usize, mut most: usize, text: bool) -> Verdict {
        let Some(live) = self.live_states() else {
            return Verdict::Empty;
        };
        let Some(mut layers) = self.layers(&live, text) else {
            return Verdict::Unknown;
        };
        let Some(mut states) = layers.start() else {
            return Verdict::Unknown;
        };
        let mut length = 0usize;
        // The states a later length is compared with, and the length they are of: kept for
        // twice as many lengths each time, so a repeat of any period is met.
        let (mut kept, mut kept_at, mut span) = (states.clone(), 0usize, 1usize);
        loop {
            if length >= least && states.iter().any(|&state| self.accepts(state)) {
                return Verdict::Inhabited;
            }
            if length >= most || states.is_empty() {
                return Verdict::Empty;
            }
            let Some(next) = layers.past(&states) else {
                return Verdict::Unknown;
            };
            states = next;
            length += 1;
            if states == kept {
                let period = length - kept_at;
                length += least.saturating_sub(length) / period * period;
                most = most.min(length.max(least).saturating_add(period));
            } else if length - kept_at == span {
                (kept, kept_at) = (states.clone(), length);
                span *= 2;
            }
        }
    }

    /// A word of the fewest bytes this automaton accepts, or `None` where it accepts none:
    /// the states a byte leads to are read before the states two do, each kept with the
    /// step that first led to it, so the first that accepts is read back to the start.
    fn a_shortest_word(&self) -> Option<Vec<u8>> {
        let bytes: Vec<u8> = (0..self.class_count)
            .map(|class| representative(&self.classes, class))
            .collect::<Option<_>>()?;
        let mut led_by: Vec<Option<(u32, u8)>> = vec![None; self.state_count()];
        let mut queue = std::collections::VecDeque::from([0u32]);
        while let Some(state) = queue.pop_front() {
            if self.accepts(state) {
                let (mut word, mut at) = (Vec::new(), state);
                while at != 0 {
                    let (from, byte) = (*led_by.get(at as usize)?)?;
                    word.push(byte);
                    at = from;
                }
                word.reverse();
                return Some(word);
            }
            for &byte in &bytes {
                let target = self.step(state, self.class_of(byte));
                let led = led_by.get_mut(target as usize)?;
                if target != 0 && led.is_none() {
                    *led = Some((state, byte));
                    queue.push_back(target);
                }
            }
        }
        None
    }

    /// The transitions between live states ([`Layers`]), or `None` where a class counts its
    /// bytes apart.
    fn layers(&self, live: &[bool], text: bool) -> Option<Layers> {
        let counts = self.class_counts(text);
        let mut steps = Vec::with_capacity(live.len());
        for (state, &leads_on) in live.iter().enumerate() {
            let mut out = if leads_on {
                self.live_steps(u32::try_from(state).ok()?, &counts, live)?
            } else {
                Vec::new()
            };
            out.sort_unstable();
            out.dedup();
            steps.push(out);
        }
        Some(Layers {
            steps,
            reached: vec![0; live.len()],
            round: 0,
            read: 0,
        })
    }

    /// Whether this automaton accepts `word`.
    fn holds(&self, word: &[u8]) -> bool {
        let mut state = 0;
        for byte in word {
            state = self.step(state, self.class_of(*byte));
        }
        self.accepts(state)
    }

    /// Whether any reachable state accepts, the classical emptiness test
    /// [HVP05, §4.1].
    ///
    /// Read by a walk rather than off the minimal form, so it answers before
    /// minimization as well as after -- which is what the product construction
    /// needs when it stops early.
    fn is_empty(&self) -> bool {
        !reaches(
            |state| self.accepts(state),
            |state, pending| {
                for class in 0..self.class_count {
                    pending.push_back(self.step(state, class.try_into().unwrap_or(0)));
                }
            },
        )
    }

    /// The automaton accepting nothing, over the one-class alphabet.
    fn empty() -> Dfa {
        Dfa {
            classes: vec![0; 256],
            class_count: 1,
            transitions: vec![0],
            accepting: vec![false],
            text_lengths: ReadOnce::unread(),
        }
    }

    /// The automaton accepting every word.
    fn universal() -> Dfa {
        Dfa {
            classes: vec![0; 256],
            class_count: 1,
            transitions: vec![0],
            accepting: vec![true],
            text_lengths: ReadOnce::unread(),
        }
    }

    /// The automaton accepting the encodings of every Python `str`.
    ///
    /// A `str` is a sequence of code points, and a **lone surrogate is one of
    /// them**: `"\u{d800}"` is one character long and is a member of `str`. Its
    /// encoding is not valid UTF-8 -- no codec produces one -- so the language
    /// here is WTF-8, which is UTF-8 with the surrogate code points spelled the
    /// way the three-byte form spells everything else.
    ///
    /// That is the kind's *universe*, and it has to hold them. A pattern's
    /// language is built in UTF-8 and holds none, which is the walk's answer too
    /// (a `Regex` matches the text of a string and a lone surrogate has none),
    /// so a universe without them makes the difference between `str` and a
    /// catch-all pattern empty -- proving an inclusion `"\u{d800}"` refutes.
    ///
    /// Written out rather than compiled from a pattern, as a word's chain is,
    /// and for a reason of its own: it is asked for wherever a complement is
    /// taken, and a constructor that can refuse would leave a caller choosing
    /// between a wrong set and a panic. Thirteen byte classes, which is the
    /// standard decoder read as an acceptor:
    ///
    /// * `0x00..=0x7F` stands alone;
    /// * `0xC2..=0xDF` takes one continuation, `0xE0..=0xEF` two and
    ///   `0xF0..=0xF4` three;
    /// * `0xE0`, `0xF0` and `0xF4` narrow the *first* of those, which is what
    ///   rules out an overlong encoding and a code point above `U+10FFFF`;
    /// * `0xED` does **not** narrow it, which is what admits the surrogates;
    /// * `0xC0`, `0xC1` and `0xF5..=0xFF` begin nothing.
    ///
    /// What begins nothing, or breaks off, goes to a dead state looping on
    /// every class, so the table is complete [DV14, §2].
    fn wtf8() -> Dfa {
        // Class 0 is the catch-all, which here is the bytes no well-formed word
        // contains at all; the states are named by what they still expect, and
        // `DEAD` absorbs.
        const ASCII: Class = 1;
        const CONT_LOW: Class = 2;
        const CONT_MID: Class = 3;
        const CONT_HIGH: Class = 4;
        const LEAD_TWO: Class = 5;
        const LEAD_E0: Class = 6;
        const LEAD_THREE: Class = 7;
        const LEAD_ED: Class = 8;
        const LEAD_THREE_HIGH: Class = 9;
        const LEAD_F0: Class = 10;
        const LEAD_FOUR: Class = 11;
        const LEAD_F4: Class = 12;
        const CLASSES: usize = 13;
        const START: u32 = 0;
        const ONE: u32 = 1;
        const TWO: u32 = 2;
        const TWO_HIGH: u32 = 3;
        const TWO_LOW: u32 = 4;
        const THREE_MID_UP: u32 = 5;
        const THREE_LOW: u32 = 6;
        const THREE: u32 = 7;
        const DEAD: u32 = 8;
        const STATES: usize = 9;

        let mut classes: Vec<Class> = vec![0; 256];
        let mut put = |range: core::ops::RangeInclusive<u8>, class: Class| {
            for byte in range {
                if let Some(slot) = classes.get_mut(usize::from(byte)) {
                    *slot = class;
                }
            }
        };
        put(0x00..=0x7F, ASCII);
        put(0x80..=0x8F, CONT_LOW);
        put(0x90..=0x9F, CONT_MID);
        put(0xA0..=0xBF, CONT_HIGH);
        put(0xC2..=0xDF, LEAD_TWO);
        put(0xE0..=0xE0, LEAD_E0);
        put(0xE1..=0xEC, LEAD_THREE);
        put(0xED..=0xED, LEAD_ED);
        put(0xEE..=0xEF, LEAD_THREE_HIGH);
        put(0xF0..=0xF0, LEAD_F0);
        put(0xF1..=0xF3, LEAD_FOUR);
        put(0xF4..=0xF4, LEAD_F4);

        let mut transitions = vec![DEAD; STATES * CLASSES];
        let mut edge = |state: u32, class: Class, target: u32| {
            let index = (state as usize) * CLASSES + usize::from(class);
            if let Some(slot) = transitions.get_mut(index) {
                *slot = target;
            }
        };
        edge(START, ASCII, START);
        edge(START, LEAD_TWO, ONE);
        edge(START, LEAD_E0, TWO_HIGH);
        edge(START, LEAD_THREE, TWO);
        edge(START, LEAD_ED, TWO_LOW);
        edge(START, LEAD_THREE_HIGH, TWO);
        edge(START, LEAD_F0, THREE_MID_UP);
        edge(START, LEAD_FOUR, THREE);
        edge(START, LEAD_F4, THREE_LOW);
        for class in [CONT_LOW, CONT_MID, CONT_HIGH] {
            edge(ONE, class, START);
            edge(TWO, class, ONE);
            edge(THREE, class, TWO);
        }
        edge(TWO_HIGH, CONT_HIGH, ONE);
        edge(TWO_LOW, CONT_LOW, ONE);
        edge(TWO_LOW, CONT_MID, ONE);
        // `0xED 0xA0..0xBF` is `U+D800..U+DFFF`, the surrogates. A UTF-8
        // acceptor stops here and a `str` does not, so the edge is what makes
        // this the kind's universe rather than the codecs'.
        edge(TWO_LOW, CONT_HIGH, ONE);
        edge(THREE_MID_UP, CONT_MID, TWO);
        edge(THREE_MID_UP, CONT_HIGH, TWO);
        edge(THREE_LOW, CONT_LOW, TWO);

        let mut accepting = vec![false; STATES];
        if let Some(flag) = accepting.get_mut(START as usize) {
            *flag = true;
        }
        Dfa {
            classes,
            class_count: CLASSES,
            transitions,
            accepting,
            text_lengths: ReadOnce::unread(),
        }
        .minimal()
    }

    /// The words of `count` code points or bytes or fewer, or, `at_least`,
    /// of `count` or more, as the minimal table built directly.
    ///
    /// The pattern compiler unrolls a counted code point into a table of some
    /// sixteen states a count, which minimizing folds to seven: the state
    /// bound refused that table from 256 counts, after building it, 33 ms at
    /// 2,000. Built as a chain, each count of text is a code point's first
    /// byte and the six states its continuation bytes pass through -- one
    /// left, two, three, and the narrowed first continuation after `E0`, `F0`
    /// and `F4` -- and each count of bytes is one byte. A code point is UTF-8
    /// read as bytes, a lone surrogate among them, since a `str` may carry one
    /// and `"\u{d800}"` is one character long: the kind's universe
    /// ([`Dfa::wtf8`]) taken one character at a time. A test holds the table
    /// to the one the compiler builds from that expansion, at every count it
    /// can build.
    fn counted(count: usize, at_least: bool, alphabet: Alphabet) -> Dfa {
        // The byte classes of a code point, as rows of (first, last, class):
        // continuation bytes in three runs, ASCII, the leads, and the bytes no
        // code point holds.
        const TEXT: [(u8, u8, Class); 11] = [
            (0x80, 0x8F, 0),
            (0x90, 0x9F, 1),
            (0xA0, 0xBF, 2),
            (0x00, 0x7F, 3),
            (0xC2, 0xDF, 4),
            (0xE0, 0xE0, 5),
            (0xE1, 0xEF, 6),
            (0xF0, 0xF0, 7),
            (0xF1, 0xF3, 8),
            (0xF4, 0xF4, 9),
            (0xC0, 0xC1, 10),
        ];
        let (per_count, class_count) = match alphabet {
            Alphabet::Text => (7, 11),
            Alphabet::Bytes => (1, 1),
        };
        let mut classes: Vec<Class> = vec![10; 256];
        if let Alphabet::Text = alphabet {
            for (first, last, class) in TEXT {
                for byte in first..=last {
                    if let Some(slot) = classes.get_mut(usize::from(byte)) {
                        *slot = class;
                    }
                }
            }
        } else {
            classes.fill(0);
        }
        // Each count's states at `per_count * count`, then the dead state.
        let states = per_count * (count + 1) + 1;
        let dead = u32::try_from(states - 1).unwrap_or(0);
        let at =
            |level: usize, offset: usize| u32::try_from(per_count * level + offset).unwrap_or(0);
        let mut transitions = vec![dead; states * class_count];
        let mut set = |from: u32, class: Class, to: u32| {
            if let Some(slot) =
                transitions.get_mut(from as usize * class_count + usize::from(class))
            {
                *slot = to;
            }
        };
        for level in 0..=count {
            // Where a code point read at this level ends: the next count, the
            // same one past `count` where the language runs on, and nowhere
            // past `count` where it stops there.
            let next = if level < count {
                Some(at(level + 1, 0))
            } else if at_least {
                Some(at(level, 0))
            } else {
                None
            };
            let Some(next) = next else {
                continue;
            };
            let start = at(level, 0);
            if let Alphabet::Bytes = alphabet {
                set(start, 0, next);
                continue;
            }
            let (one, two, three) = (at(level, 1), at(level, 2), at(level, 3));
            set(start, 3, next);
            set(start, 4, one);
            set(start, 6, two);
            set(start, 8, three);
            for continuation in 0..3 {
                set(one, continuation, next);
                set(two, continuation, one);
                set(three, continuation, two);
            }
            // The leads whose first continuation is narrowed -- `E0` to
            // `A0..BF`, `F0` to `90..BF`, `F4` to `80..8F` -- each leaving the
            // continuations its width has left.
            for (lead, narrowed, allowed, then) in [
                (5, at(level, 4), &[2][..], one),
                (7, at(level, 5), &[1, 2][..], two),
                (9, at(level, 6), &[0][..], two),
            ] {
                set(start, lead, narrowed);
                for class in allowed {
                    set(narrowed, *class, then);
                }
            }
        }
        let mut accepting = vec![false; states];
        for level in 0..=count {
            if at_least && level < count {
                continue;
            }
            if let Some(flag) = accepting.get_mut(at(level, 0) as usize) {
                *flag = true;
            }
        }
        Dfa {
            classes,
            class_count,
            transitions,
            accepting,
            text_lengths: ReadOnce::unread(),
        }
        .minimal()
    }

    /// The one-word automaton, at any length. [`RegularSet::word`] holds it to
    /// the bound; a test reads a chain longer than the bound through this.
    /// Every state has an edge on every class, the stray ones to a dead state,
    /// so the table is complete [DV14, §2].
    fn word(word: &[u8]) -> Dfa {
        // Built as a chain rather than through the pattern parser: a literal is
        // not a pattern, and escaping one into a pattern is a second place the
        // two spellings could disagree.
        let states = word.len() + 1;
        let mut classes: Vec<Class> = vec![0; 256];
        let mut seen: FxHashMap<u8, Class> = FxHashMap::default();
        for byte in word {
            let count = Class::try_from(seen.len()).unwrap_or(0);
            seen.entry(*byte).or_insert(count + 1);
        }
        #[expect(
            clippy::iter_over_hash_type,
            reason = "each entry writes its own byte's slot, so no write reads the order"
        )]
        for (byte, class) in &seen {
            if let Some(slot) = classes.get_mut(usize::from(*byte)) {
                *slot = *class;
            }
        }
        let class_count = seen.len() + 1;
        // One extra state is the sink every wrong byte leads to.
        let mut transitions = vec![u32::try_from(states).unwrap_or(0); (states + 1) * class_count];
        for (position, byte) in word.iter().enumerate() {
            let class = classes.get(usize::from(*byte)).copied().unwrap_or(0);
            if let Some(slot) = transitions.get_mut(position * class_count + usize::from(class)) {
                *slot = u32::try_from(position + 1).unwrap_or(0);
            }
        }
        let mut accepting = vec![false; states + 1];
        if let Some(flag) = accepting.get_mut(word.len()) {
            *flag = true;
        }
        Dfa {
            classes,
            class_count,
            transitions,
            accepting,
            text_lengths: ReadOnce::unread(),
        }
        .minimal()
    }

    /// The automaton of `words`, in order, or `None` past [`MAX_STATES`].
    ///
    /// A table of finitely many words has no cycle but its sink, and an automaton with none
    /// is minimized in linear time [DV14, §8]. Two of its states accept the same words
    /// [DV14, Def. 3] exactly where they agree on acceptance and each byte leads them to one
    /// state, so a state whose steps are named is named by them ([`States`]). Words in order share their
    /// beginnings side by side, so the states a word opened past what the next one shares
    /// with it are closed, the last first, and a state is named when no word is left to
    /// lead from it. Each byte is read once, where a join of one word's table with
    /// another's builds and minimizes a table a word.
    fn of_words(words: &[Vec<u8>]) -> Option<Dfa> {
        let mut states = States::default();
        // The sink, which every byte no word reads next leads to.
        let sink = states.named(State::default())?;
        // The states on the path to the last word read, the start first.
        let mut open = vec![State::default()];
        let mut path: &[u8] = &[];
        for word in words {
            let shared = path.iter().zip(word).take_while(|(a, b)| a == b).count();
            states.close(&mut open, path, shared)?;
            open.resize_with(word.len() + 1, State::default);
            open.last_mut()?.accepts = true;
            path = word;
        }
        states.close(&mut open, path, 0)?;
        let start = states.named(open.pop()?)?;
        // A class for each byte some word holds, and one for the rest, whose every step
        // is to the sink.
        let mut classes: Vec<Class> = vec![0; 256];
        for byte in words.iter().flatten() {
            *classes.get_mut(usize::from(*byte))? = 1;
        }
        let mut class_count = 1;
        for class in classes.iter_mut().filter(|class| **class == 1) {
            *class = Class::try_from(class_count).ok()?;
            class_count += 1;
        }
        // State zero is the start, so the sink, which was named first, takes its name. No
        // step leads to the start of words that end, so none is renamed the other way.
        let place = |state: u32| if state == sink { start } else { state };
        states.held.swap(sink as usize, start as usize);
        let mut transitions = vec![place(sink); states.held.len() * class_count];
        for (row, state) in transitions.chunks_mut(class_count).zip(&states.held) {
            for (byte, target) in &state.steps {
                let class = classes.get(usize::from(*byte)).copied()?;
                *row.get_mut(usize::from(class))? = place(*target);
            }
        }
        let table = Dfa {
            classes,
            class_count,
            transitions,
            accepting: states.held.iter().map(|state| state.accepts).collect(),
            text_lengths: ReadOnce::unread(),
        };
        debug_assert!(table.well_formed(), "every state's steps are named");
        // No two states are one, so what is left of a minimization is the two passes that
        // make the form canonical ([`minimal`](Self::minimal)).
        Some(table.coarsen().renumber())
    }

    /// The words at or past `bound` in byte order, `bound` itself where
    /// `inclusive`: a word sharing a prefix with `bound` and then holding a
    /// greater byte, or holding the whole of `bound` and then anything.
    ///
    /// A chain over the bound's bytes, as [`Dfa::word`] is, beside two sinks:
    /// a greater byte than the bound's at its place leads to the one accepting
    /// every rest, and a smaller one to the one accepting none. Every byte is
    /// a class of its own, which the minimization merges. The table is
    /// complete [DV14, §2].
    fn ordered_from(bound: &[u8], inclusive: bool) -> Dfa {
        const CLASSES: usize = 256;
        let whole = bound.len();
        let above = u32::try_from(whole + 1).unwrap_or(0);
        let below = above + 1;
        let states = whole + 3;
        let mut transitions = vec![below; states * CLASSES];
        for (place, byte) in bound.iter().enumerate() {
            for symbol in 0..=u8::MAX {
                let target = match symbol.cmp(byte) {
                    core::cmp::Ordering::Less => below,
                    core::cmp::Ordering::Equal => u32::try_from(place + 1).unwrap_or(0),
                    core::cmp::Ordering::Greater => above,
                };
                if let Some(slot) = transitions.get_mut(place * CLASSES + usize::from(symbol)) {
                    *slot = target;
                }
            }
        }
        for state in [whole, whole + 1] {
            for symbol in 0..CLASSES {
                if let Some(slot) = transitions.get_mut(state * CLASSES + symbol) {
                    *slot = above;
                }
            }
        }
        let mut accepting = vec![false; states];
        for (state, accepts) in [(whole, inclusive), (whole + 1, true)] {
            if let Some(flag) = accepting.get_mut(state) {
                *flag = accepts;
            }
        }
        Dfa {
            classes: (0..=u8::MAX).map(Class::from).collect(),
            class_count: CLASSES,
            transitions,
            accepting,
            text_lengths: ReadOnce::unread(),
        }
        .minimal()
    }

    /// Every word this automaton does not accept.
    ///
    /// A flip of the accepting flags [HVP05, §4.1], which is only sound because
    /// the table is *complete* [DV14, §2], since a partial automaton rejects by
    /// falling off the end, and flipping its flags would accept those words
    /// instead of the ones it meant.
    ///
    /// **The flip of a minimal table is minimal**, so this re-minimizes nothing.
    /// A word distinguishes two states in `L` exactly when it distinguishes them
    /// in `¬L` -- it leads one to acceptance and the other not, either way round
    /// -- so the state partition is the same; and the transitions and the byte
    /// classes are untouched, so the canonical numbering a walk over them
    /// produces is too. Every constructor here returns a minimal table, which is
    /// what makes that precondition hold, and
    /// `a_complement_is_already_minimal` holds the conclusion.
    fn complement(&self) -> Dfa {
        Dfa {
            classes: self.classes.clone(),
            class_count: self.class_count,
            transitions: self.transitions.clone(),
            accepting: self.accepting.iter().map(|a| !a).collect(),
            text_lengths: ReadOnce::unread(),
        }
    }

    /// The product of two automata, accepting where `accept` says so, which is
    /// the classical intersection where both must accept [HVP05, §4.1].
    ///
    /// One walk over reachable state *pairs* ([`Reached`]), so the states built
    /// are the ones a word can reach rather than the whole cross product. The
    /// alphabets are refined together first: a class of the product is a pair
    /// of classes, one from each side, and only the pairs some byte realizes
    /// get an id.
    fn product(&self, other: &Dfa, accept: impl Fn(bool, bool) -> bool) -> Option<Dfa> {
        let (classes, class_count, pairs) = refine_alphabets(self, other);
        let mut reached = Reached::from((0, 0));
        let mut transitions: Vec<u32> = Vec::new();
        let mut accepting: Vec<bool> = Vec::new();
        while let Some((mine, theirs)) = reached.next() {
            accepting.push(accept(self.accepts(mine), other.accepts(theirs)));
            for pair in &pairs {
                let next = (self.step(mine, pair.0), other.step(theirs, pair.1));
                transitions.push(reached.id(next, || true)?);
            }
        }
        Some(
            Dfa {
                classes,
                class_count,
                transitions,
                accepting,
                text_lengths: ReadOnce::unread(),
            }
            .minimal(),
        )
    }

    /// The minimal automaton for the same language, canonically numbered.
    ///
    /// Three passes, and each is needed for the form to be canonical: merge the
    /// states no word can tell apart, coarsen the alphabet to the partition the
    /// merged states induce, and renumber by a walk that visits classes in
    /// order. Merging the equivalent states gives a minimal table
    /// [DV14, Thm. 2], unique up to isomorphism [DV14, Thm. 1], so fixing the
    /// numbering fixes the table.
    fn minimal(&self) -> Dfa {
        debug_assert!(self.well_formed(), "a table is minimized as it was built");
        let merged = self.merge_equivalent();
        debug_assert!(merged.well_formed(), "merging the states kept the table");
        let coarsened = merged.coarsen();
        debug_assert!(coarsened.well_formed(), "coarsening the alphabet kept it");
        let minimal = coarsened.renumber();
        debug_assert!(minimal.well_formed(), "renumbering the states kept it");
        minimal
    }

    /// Merge the states no word distinguishes, the quotient by the equivalence
    /// of [DV14, Def. 3], one state for each block of
    /// [`equivalent_states`](Self::equivalent_states).
    fn merge_equivalent(&self) -> Dfa {
        let block = self.equivalent_states();
        let count = block.iter().copied().max().map_or(1, |m| m as usize + 1);
        let mut transitions = vec![0u32; count * self.class_count];
        let mut accepting = vec![false; count];
        for state in 0..self.state_count() {
            let state = u32::try_from(state).unwrap_or(0);
            let Some(id) = block.get(state as usize).copied() else {
                continue;
            };
            if let Some(flag) = accepting.get_mut(id as usize) {
                *flag = self.accepts(state);
            }
            for class in 0..self.class_count {
                let target = self.step(state, class.try_into().unwrap_or(0));
                let target_block = block.get(target as usize).copied().unwrap_or(0);
                if let Some(slot) = transitions.get_mut(id as usize * self.class_count + class) {
                    *slot = target_block;
                }
            }
        }
        Dfa {
            // Merging states leaves the alphabet alone; `coarsen` is the pass
            // that reduces it, once the blocks are known.
            classes: self.classes.clone(),
            class_count: self.class_count,
            transitions,
            accepting,
            text_lengths: ReadOnce::unread(),
        }
    }

    /// The states no word tells apart: a block for each state, numbered from
    /// zero at state zero's, two states sharing one exactly when they accept
    /// the same words.
    ///
    /// Hopcroft's algorithm, as D'Antoni & Veanes lift it [DV14, Fig. 3], with
    /// the byte classes for the minterms [DV14, Prop. 1] and both initial
    /// blocks queued. The accepting states and the rest start as two blocks,
    /// and a block is cut wherever one class leads part of it into a block, the
    /// *splitter*, and the rest of it elsewhere. Each part a cut makes is a
    /// splitter in turn -- except that of the two parts only the smaller is
    /// queued: a block no class cuts against a set and against one part of it
    /// is one no class cuts against the other part either. So a state is in a
    /// queued block at most `log n` times, and the work is `k n log n` over `n`
    /// states and `k` classes.
    ///
    /// A pass that signs every state afresh each round until a round changes
    /// nothing reaches the same partition and spends a round per state on a
    /// chain. A literal is a chain, so one of four thousand bytes would sign its
    /// four thousand states four thousand times, and every product keeping the
    /// chain would spend that again. `the_halves_cut_where_the_rounds_do` holds
    /// the two to one partition.
    ///
    /// Each block is queued once, when it is made, and a block is a nonempty
    /// set of states apart from every other, so the queue drains within one
    /// pop per state. Bounding the loop by that is what makes a broken cut
    /// leave a wrong table, which the properties reject, rather than run
    /// without end.
    fn equivalent_states(&self) -> Vec<u32> {
        let predecessors = Predecessors::of(self);
        let mut partition = Partition::by_acceptance(&self.accepting);
        let mut queued: Vec<u32> = (0..partition.block_count())
            .filter_map(|block| u32::try_from(block).ok())
            .collect();
        let mut splitter: Vec<u32> = Vec::new();
        for _ in 0..self.state_count() {
            let Some(block) = queued.pop() else {
                break;
            };
            // A copy of the splitter's members: a cut below can move them, or
            // cut this very block, and every class still reads the set the
            // block was when it left the queue.
            splitter.clear();
            splitter.extend_from_slice(partition.members(block));
            for class in 0..self.class_count {
                for target in &splitter {
                    for source in predecessors.leading_to(class, *target) {
                        partition.mark(*source);
                    }
                }
                partition.cut_marked(&mut queued);
            }
        }
        // The merged table starts where state zero does, so that block trades
        // its number with block zero's.
        let start = partition.block.first().copied().unwrap_or(0);
        for block in &mut partition.block {
            if *block == start {
                *block = 0;
            } else if *block == 0 {
                *block = start;
            }
        }
        partition.block
    }

    /// Coarsen the alphabet to the partition this automaton's states induce.
    ///
    /// Two bytes belong together when no state's transition separates them,
    /// which makes the classes the minterms of the transitions [DV14, §4] and
    /// keeps every class one no state reads apart [DV14, Prop. 1].
    /// Without this pass a language could carry a finer partition than it needs
    /// -- a product refines the alphabet whether or not the result uses the
    /// distinction -- and two equal languages would have unequal tables.
    fn coarsen(&self) -> Dfa {
        let mut ids: FxHashMap<Vec<u32>, Class> = FxHashMap::default();
        let mut classes: Vec<Class> = Vec::with_capacity(256);
        let mut columns: Vec<Class> = Vec::new();
        // Every byte of an old class steps alike from every state, so a class's
        // column is read once, at its first byte, and its other bytes take the
        // class it was given: a column per class rather than per byte.
        let mut fresh: Vec<Option<Class>> = vec![None; self.class_count];
        for byte in u8::MIN..=u8::MAX {
            let old = self.class_of(byte);
            if let Some(&Some(id)) = fresh.get(usize::from(old)) {
                classes.push(id);
                continue;
            }
            let column: Vec<u32> = (0..self.state_count())
                .map(|state| self.step(u32::try_from(state).unwrap_or(0), old))
                .collect();
            let count = Class::try_from(ids.len()).unwrap_or(0);
            let id = *ids.entry(column).or_insert_with(|| {
                columns.push(old);
                count
            });
            if let Some(slot) = fresh.get_mut(usize::from(old)) {
                *slot = Some(id);
            }
            classes.push(id);
        }
        let class_count = columns.len().max(1);
        let mut transitions = vec![0u32; self.state_count() * class_count];
        for state in 0..self.state_count() {
            for (fresh, old) in columns.iter().enumerate() {
                let target = self.step(u32::try_from(state).unwrap_or(0), *old);
                if let Some(slot) = transitions.get_mut(state * class_count + fresh) {
                    *slot = target;
                }
            }
        }
        Dfa {
            classes,
            class_count,
            transitions,
            accepting: self.accepting.clone(),
            text_lengths: ReadOnce::unread(),
        }
    }

    /// Renumber the states by a walk that takes classes in order, dropping the
    /// ones no word reaches ([`canonical_order`]), which removes the renaming a
    /// minimal table is unique up to [DV14, Thm. 1].
    fn renumber(&self) -> Dfa {
        let (order, positions) = canonical_order(self.state_count(), |state| {
            (0..self.class_count).map(move |class| self.step(state, class.try_into().unwrap_or(0)))
        });
        let mut transitions = Vec::with_capacity(order.len() * self.class_count);
        let mut accepting = Vec::with_capacity(order.len());
        for state in &order {
            accepting.push(self.accepts(*state));
            for class in 0..self.class_count {
                let target = self.step(*state, class.try_into().unwrap_or(0));
                transitions.push(positions.get(target as usize).copied().unwrap_or(0));
            }
        }
        Dfa {
            classes: self.classes.clone(),
            class_count: self.class_count,
            transitions,
            accepting,
            text_lengths: ReadOnce::unread(),
        }
    }
}

/// A state of a finite language's table while its words are read: whether a word ends at
/// it, and where each byte some word holds next leads, in the bytes' order.
#[derive(Debug, Clone, Default, PartialEq, Eq, Hash)]
struct State {
    accepts: bool,
    steps: Vec<(u8, u32)>,
}

/// The states of a finite language, each once ([`Dfa::of_words`]).
#[derive(Default)]
struct States {
    held: Vec<State>,
    names: FxHashMap<State, u32>,
}

impl States {
    /// The name of `state`, whose steps are named: the one an equal state has, or the
    /// next. `None` past [`MAX_STATES`].
    fn named(&mut self, state: State) -> Option<u32> {
        if let Some(name) = self.names.get(&state) {
            return Some(*name);
        }
        if self.held.len() == MAX_STATES {
            return None;
        }
        let name = u32::try_from(self.held.len()).ok()?;
        self.held.push(state.clone());
        self.names.insert(state, name);
        Some(name)
    }

    /// Name the states `open` holds past the first `shared` bytes of `path`, the last
    /// first, each a step of the one before it.
    fn close(&mut self, open: &mut Vec<State>, path: &[u8], shared: usize) -> Option<()> {
        for byte in path.get(shared..)?.iter().rev() {
            let name = self.named(open.pop()?)?;
            open.last_mut()?.steps.push((*byte, name));
        }
        Some(())
    }
}

/// The alphabet two automata share: a class per pair of classes some byte
/// realizes, plus the byte-to-class map over it, the alphabet a product reads
/// [DV14, §4].
fn refine_alphabets(a: &Dfa, b: &Dfa) -> (Vec<Class>, usize, Vec<(Class, Class)>) {
    let mut ids: FxHashMap<(Class, Class), Class> = FxHashMap::default();
    let mut pairs: Vec<(Class, Class)> = Vec::new();
    let mut classes: Vec<Class> = Vec::with_capacity(256);
    for byte in u8::MIN..=u8::MAX {
        let pair = (a.class_of(byte), b.class_of(byte));
        let count = Class::try_from(ids.len()).unwrap_or(0);
        let id = *ids.entry(pair).or_insert_with(|| {
            pairs.push(pair);
            count
        });
        classes.push(id);
    }
    let class_count = pairs.len().max(1);
    (classes, class_count, pairs)
}

/// For each class and target state, the states the class leads there from:
/// the transitions read backwards, which is what a cut asks.
///
/// One run of `sources` for each pair of a class and a target, laid end to
/// end, so the whole reversal is two allocations however many states there
/// are.
struct Predecessors {
    /// Where each run begins in `sources`, and one entry past the last run, so
    /// a run ends where the next begins.
    starts: Vec<usize>,
    sources: Vec<u32>,
    /// How many runs one class has, which is the table's state count.
    states: usize,
}

impl Predecessors {
    /// Every state's sources under every class, the transitions read backwards
    /// that a cut needs [DV14, §4].
    fn of(dfa: &Dfa) -> Predecessors {
        let states = dfa.state_count();
        let run = |class: usize, target: u32| class * states + target as usize;
        let rows = || dfa.transitions.chunks(dfa.class_count.max(1)).enumerate();
        // Count each run's sources into the entry after it, so a running sum
        // turns the counts into where each run begins.
        let mut starts = vec![0usize; dfa.class_count * states + 1];
        for (_, row) in rows() {
            for (class, target) in row.iter().enumerate() {
                if let Some(count) = starts.get_mut(run(class, *target) + 1) {
                    *count += 1;
                }
            }
        }
        let mut sum = 0;
        for start in &mut starts {
            sum += *start;
            *start = sum;
        }
        // Then fill each run from where it begins.
        let mut next = starts.clone();
        let mut sources = vec![0u32; dfa.transitions.len()];
        for (state, row) in rows() {
            for (class, target) in row.iter().enumerate() {
                if let Some(at) = next.get_mut(run(class, *target)) {
                    if let Some(slot) = sources.get_mut(*at) {
                        *slot = u32::try_from(state).unwrap_or(0);
                    }
                    *at += 1;
                }
            }
        }
        Predecessors {
            starts,
            sources,
            states,
        }
    }

    /// The states `class` leads to `target` from, `δ⁻¹` of one minterm
    /// [DV14, §4].
    fn leading_to(&self, class: usize, target: u32) -> &[u32] {
        let run = class * self.states + target as usize;
        let begin = self.starts.get(run).copied().unwrap_or(0);
        let end = self.starts.get(run + 1).copied().unwrap_or(begin);
        self.sources.get(begin..end).unwrap_or(&[])
    }
}

/// A partition of a table's states into blocks, refined by marking the states
/// a splitter reaches and cutting each block between its marked and unmarked
/// members.
///
/// A block's members sit side by side in `members`, its marked ones first, so
/// a mark is a swap and a cut is a boundary moved: the work is in the states
/// marked and the states relabeled, never in the size of a block they leave.
struct Partition {
    /// The states, each block's members side by side.
    members: Vec<u32>,
    /// Where each state sits in `members`.
    position: Vec<usize>,
    /// Each state's block.
    block: Vec<u32>,
    /// Each block's run of `members`, from `start` to `end`.
    start: Vec<usize>,
    end: Vec<usize>,
    /// How many of each block's members are marked.
    marked: Vec<usize>,
    /// The blocks with a marked member, each once.
    touched: Vec<u32>,
}

impl Partition {
    /// The rejecting states and the accepting ones, each a block where it has
    /// a member: the cut a word of length zero already makes
    /// [DV14, Fig. 3, l. 2].
    fn by_acceptance(accepting: &[bool]) -> Partition {
        let mut partition = Partition {
            members: Vec::with_capacity(accepting.len()),
            position: vec![0; accepting.len()],
            block: vec![0; accepting.len()],
            start: Vec::new(),
            end: Vec::new(),
            marked: Vec::new(),
            touched: Vec::new(),
        };
        for side in [false, true] {
            let begin = partition.members.len();
            let id = u32::try_from(partition.block_count()).unwrap_or(0);
            for (state, accepts) in accepting.iter().enumerate() {
                if *accepts != side {
                    continue;
                }
                if let Some(slot) = partition.position.get_mut(state) {
                    *slot = partition.members.len();
                }
                if let Some(slot) = partition.block.get_mut(state) {
                    *slot = id;
                }
                partition.members.push(u32::try_from(state).unwrap_or(0));
            }
            if partition.members.len() > begin {
                partition.start.push(begin);
                partition.end.push(partition.members.len());
                partition.marked.push(0);
            }
        }
        partition
    }

    fn block_count(&self) -> usize {
        self.start.len()
    }

    fn members(&self, block: u32) -> &[u32] {
        let block = block as usize;
        let begin = self.start.get(block).copied().unwrap_or(0);
        let end = self.end.get(block).copied().unwrap_or(begin);
        self.members.get(begin..end).unwrap_or(&[])
    }

    /// Mark `state`, a member of the set leading into the splitter
    /// [DV14, Fig. 3, l. 8], which trades places with its block's first
    /// unmarked member.
    ///
    /// The lookups answer a miss with zero, as the table's do: every state has
    /// a block and a place, and every block a run, by construction.
    fn mark(&mut self, state: u32) {
        let index = state as usize;
        let block = self.block.get(index).copied().unwrap_or(0);
        let at = self.position.get(index).copied().unwrap_or(0);
        let marked = self.marked.get(block as usize).copied().unwrap_or(0);
        let boundary = self.start.get(block as usize).copied().unwrap_or(0) + marked;
        if at < boundary {
            return;
        }
        if let Some(count) = self.marked.get_mut(block as usize) {
            *count += 1;
        }
        if marked == 0 {
            self.touched.push(block);
        }
        let displaced = self.members.get(boundary).copied().unwrap_or(state);
        if let Some(slot) = self.members.get_mut(at) {
            *slot = displaced;
        }
        if let Some(slot) = self.members.get_mut(boundary) {
            *slot = state;
        }
        if let Some(slot) = self.position.get_mut(displaced as usize) {
            *slot = at;
        }
        if let Some(slot) = self.position.get_mut(index) {
            *slot = boundary;
        }
    }

    /// Cut each touched block between its marked and unmarked members, give
    /// the smaller part a new block, and queue it [DV14, Fig. 3, l. 9-10].
    ///
    /// The larger part keeps the block's id, and with it the block's place in
    /// the queue where it had one, so both parts of a queued block are queued
    /// [DV14, Fig. 3, l. 14] and only the smaller of an unqueued one
    /// [DV14, Fig. 3, l. 15]. A block whose members are all marked is not cut.
    /// The marks are cleared.
    fn cut_marked(&mut self, queued: &mut Vec<u32>) {
        for block in std::mem::take(&mut self.touched) {
            let block = block as usize;
            let begin = self.start.get(block).copied().unwrap_or(0);
            let end = self.end.get(block).copied().unwrap_or(begin);
            let count = self.marked.get_mut(block).map_or(0, std::mem::take);
            let size = end - begin;
            if count == size {
                continue;
            }
            // The marked members are the first `count`, and a tie moves them.
            let (moved, kept) = if count <= size - count {
                (begin..begin + count, begin + count..end)
            } else {
                (begin + count..end, begin..begin + count)
            };
            if let (Some(first), Some(last)) = (self.start.get_mut(block), self.end.get_mut(block))
            {
                (*first, *last) = (kept.start, kept.end);
            }
            let id = u32::try_from(self.block_count()).unwrap_or(0);
            self.start.push(moved.start);
            self.end.push(moved.end);
            self.marked.push(0);
            for state in self.members.get(moved).unwrap_or(&[]) {
                if let Some(slot) = self.block.get_mut(*state as usize) {
                    *slot = id;
                }
            }
            queued.push(id);
        }
    }
}

/// Which words a pattern is read over.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Alphabet {
    /// UTF-8 text, where `.` is one code point and a pattern may name a
    /// Unicode class. This is what a `str` refinement means.
    Text,
    /// Arbitrary bytes, where `.` is one byte. This is what a `bytes`
    /// refinement means, and it admits words no `str` can hold.
    Bytes,
}

/// The encodings of every Python `str`, which is that kind's universe.
static STR_WORDS: OnceLock<Arc<Dfa>> = OnceLock::new();

/// Every byte string, which is the `bytes` kind's universe.
static EVERY_WORD: OnceLock<Arc<Dfa>> = OnceLock::new();

/// The bytes the languages this thread built are kept up to: four tables at
/// the widest a table is, [`MAX_STATES`] rows of 256 classes at four bytes a
/// transition.
///
/// **This bound is memory.** The patterns a process meets have no count, so
/// the memo is bounded by what it holds rather than by its entries, the text
/// each is kept under included, and starts over where a new language would pass
/// the bound. A language heavier than the bound alone is built and not kept.
pub(crate) const COMPILED_BYTES: usize = 4 * MAX_STATES * 256 * 4;

/// The automaton of a pattern before its states are determinized, with no capture groups,
/// which nothing here has a use for, or `None` past [`BUILD_SIZE_LIMIT`].
fn nondeterministic(pattern: &Hir) -> Option<thompson::NFA> {
    let config = thompson::Config::new()
        .which_captures(thompson::WhichCaptures::None)
        .nfa_size_limit(Some(BUILD_SIZE_LIMIT));
    thompson::Compiler::new()
        .configure(config)
        .build_from_hir(pattern)
        .ok()
}

/// A pattern read a word at a time by its nondeterministic automaton.
///
/// A word of `n` bytes passes `n + 1` sets of states, of the exponentially many a table may
/// have to list, so whether `.*e.{12}` matches `code` is read with no table of it.
pub(crate) struct Matcher {
    automaton: pikevm::PikeVM,
    states: RefCell<pikevm::Cache>,
}

impl Matcher {
    /// The matcher of the words `pattern` matches whole.
    fn of(pattern: Hir) -> Option<Matcher> {
        let whole = Hir::concat(vec![pattern, Hir::look(Look::End)]);
        let automaton = pikevm::PikeVM::new_from_nfa(nondeterministic(&whole)?).ok()?;
        let states = RefCell::new(automaton.create_cache());
        Some(Matcher { automaton, states })
    }

    /// Whether the pattern matches `word` whole, or `None` where the states over its length
    /// pass [`LENGTH_STEPS`].
    pub(crate) fn holds(&self, word: &[u8]) -> Option<bool> {
        let states = self.automaton.get_nfa().states().len();
        if states.saturating_mul(word.len() + 1) > LENGTH_STEPS {
            return None;
        }
        let whole = Input::new(word).anchored(Anchored::Yes);
        Some(
            self.automaton
                .is_match(&mut self.states.borrow_mut(), whole),
        )
    }

    /// The bytes the automaton and its scratch space keep.
    fn bytes(&self) -> usize {
        self.automaton.get_nfa().memory_usage() + self.states.borrow().memory_usage()
    }
}

/// The bytes a list of words weighs in a memo.
fn weight_of(words: &[Vec<u8>]) -> usize {
    let each = |word: &Vec<u8>| size_of::<Vec<u8>>() + word.len();
    words.iter().map(each).sum()
}

/// The words a pattern lists, in order, as the memo of them hands them out.
pub(crate) type WordList = Rc<[Vec<u8>]>;

/// The languages this thread built, by the text built from: one map for text
/// read as UTF-8 and one for text read as bytes, beside the word each pattern
/// writes ([`RegularSet::word_written`]), the words each lists
/// ([`RegularSet::listed`]), the language of each list of words
/// ([`RegularSet::of_words`]) and the matcher of each ([`RegularSet::matcher`]), and the
/// bytes they hold together.
#[derive(Default)]
struct Compiled {
    utf8: FxHashMap<Box<str>, Option<RegularSet>>,
    raw: FxHashMap<Box<str>, Option<RegularSet>>,
    written: FxHashMap<Box<str>, Option<Rc<str>>>,
    listed: FxHashMap<Box<str>, Option<WordList>>,
    enumerated: FxHashMap<Box<[Vec<u8>]>, Option<RegularSet>>,
    matchers: FxHashMap<Box<str>, Option<Rc<Matcher>>>,
    held: usize,
}

impl Compiled {
    /// The languages built from text read as UTF-8, or as bytes.
    fn read_as(&mut self, utf8: bool) -> &mut FxHashMap<Box<str>, Option<RegularSet>> {
        if utf8 { &mut self.utf8 } else { &mut self.raw }
    }

    /// Keep `built` under `text`, starting over where it would pass
    /// [`COMPILED_BYTES`].
    fn keep(&mut self, utf8: bool, text: &str, built: Option<RegularSet>) {
        let weight = text.len() + built.as_ref().map_or(0, |set| set.dfa.bytes());
        if self.makes_room_for(weight) {
            self.read_as(utf8).insert(text.into(), built);
        }
    }

    /// Keep the `word` that `pattern` writes, weighed and bounded as
    /// [`keep`](Self::keep) keeps a language.
    fn keep_written(&mut self, pattern: &str, word: Option<Rc<str>>) {
        if self.makes_room_for(pattern.len() + word.as_ref().map_or(0, |word| word.len())) {
            self.written.insert(pattern.into(), word);
        }
    }

    /// Keep the language `built` of `words`, weighed and bounded as [`keep`](Self::keep)
    /// keeps a pattern's.
    fn keep_enumerated(&mut self, words: &[Vec<u8>], built: Option<RegularSet>) {
        let table = built.as_ref().map_or(0, |set| set.dfa.bytes());
        if self.makes_room_for(weight_of(words) + table) {
            self.enumerated.insert(words.into(), built);
        }
    }

    /// Keep the `words` that `pattern` lists, weighed and bounded as
    /// [`keep`](Self::keep) keeps a language.
    fn keep_listed(&mut self, pattern: &str, words: Option<WordList>) {
        let weight = words.as_ref().map_or(0, |words| weight_of(words));
        if self.makes_room_for(pattern.len() + weight) {
            self.listed.insert(pattern.into(), words);
        }
    }

    /// Keep the `matcher` of `pattern`, weighed by its automaton and bounded as
    /// [`keep`](Self::keep) keeps a language.
    fn keep_matcher(&mut self, pattern: &str, matcher: Option<Rc<Matcher>>) {
        let weight = matcher.as_ref().map_or(0, |matcher| matcher.bytes());
        if self.makes_room_for(pattern.len() + weight) {
            self.matchers.insert(pattern.into(), matcher);
        }
    }

    /// Whether an entry of `weight` bytes is to be kept, its bytes counted: the
    /// memo starts over where it would pass [`COMPILED_BYTES`], and one heavier
    /// than the bound alone is not.
    fn makes_room_for(&mut self, weight: usize) -> bool {
        if weight > COMPILED_BYTES {
            return false;
        }
        if self.held + weight > COMPILED_BYTES {
            self.utf8.clear();
            self.raw.clear();
            self.written.clear();
            self.listed.clear();
            self.enumerated.clear();
            self.matchers.clear();
            self.held = 0;
        }
        self.held += weight;
        true
    }
}

thread_local! {
    static COMPILED: RefCell<Compiled> = RefCell::new(Compiled::default());
    static HANDLES: RefCell<Handles> = RefCell::new(Handles::default());
    static PRODUCTS: RefCell<Products> = RefCell::new(Products::default());
}

/// The tables this thread built afresh, one handle a language.
///
/// [`Products`] finds a product again by the two tables' addresses, and a
/// complement, a word and an order bound are built anew on every ask. Each at
/// an address of its own, a product with one of them would never be found
/// again, nor any product built on it, and a lowering asked again would
/// minimize every table downstream of a complement again: a string bound beside
/// a pattern of `\w` spent 25 ms a relation asked again, against 4 ms with the
/// handles. Each table is minimal and canonically numbered, so two tables of one
/// language are equal, and a table built again is handed the handle the first
/// one got: one language is one address while the memo holds it, which is what
/// the product memo's key needs. Bounded by the bytes it holds, as [`Compiled`]
/// is.
#[derive(Default)]
struct Handles {
    tables: FxHashSet<Arc<Dfa>>,
    held: usize,
}

impl Handles {
    /// The handle this thread gave `dfa`'s language, or a new one it keeps.
    fn of(dfa: Dfa) -> Arc<Dfa> {
        if let Some(held) = HANDLES.with_borrow(|memo| memo.tables.get(&dfa).cloned()) {
            return held;
        }
        let table = Arc::new(dfa);
        let weight = table.bytes();
        HANDLES.with_borrow_mut(|memo| memo.keep(Arc::clone(&table), weight));
        table
    }

    /// Keep `table`, weighing `weight` bytes, starting over where it would pass
    /// [`COMPILED_BYTES`], as [`Compiled::keep`] does: a table heavier than the
    /// bound alone is handed out and not kept.
    fn keep(&mut self, table: Arc<Dfa>, weight: usize) {
        if weight > COMPILED_BYTES {
            return;
        }
        if self.held + weight > COMPILED_BYTES {
            self.tables.clear();
            self.held = 0;
        }
        self.held += weight;
        self.tables.insert(table);
    }
}

/// The products this thread built, by the two tables and the operation.
///
/// A product of two tables is a function of the two and of the operation: the
/// tables are minimal and canonically numbered, so one language is one table,
/// and the product is minimized the same way. Relations over records keyed by
/// strings meet the same few key sets over and over -- a relation between two
/// records nested past the depth the sets descend builds nine thousand products
/// of thirteen hundred pairs, one pair two thousand four hundred times -- and
/// each product refines two alphabets, walks the reachable pairs and minimizes.
///
/// Keyed by the tables' addresses, which name them while they live, and the
/// memo holds both tables: an address held here cannot be reused by another
/// table. Meet and join commute, so a pair is keyed in address order. What is
/// built is handed the handle of its language ([`Handles`]), so a language two
/// products reach is one table in the product built on it. Bounded
/// as [`Compiled`] is, by the bytes the tables held weigh, and started over
/// where a product would pass the bound; a product refused past [`MAX_STATES`]
/// is held as the refusal it is.
///
/// **A table is weighed once**, however many products hold it, since a chain of
/// products holds each table as the result of one and an operand of the next.
/// Weighed at each, four enumerations of some hundreds of names passed the bound
/// at two thousand products of the four thousand they ask for, and one relation
/// built every one of them six times.
#[derive(Default)]
struct Products {
    built: FxHashMap<(usize, usize, bool), Product>,
    weighed: FxHashSet<usize>,
    held: usize,
}

/// One product held: its two tables, kept alive so their addresses stay
/// theirs, and what the product built.
struct Product {
    _tables: [Arc<Dfa>; 2],
    built: Option<Arc<Dfa>>,
}

impl Products {
    /// The product of `a` and `b` under `union`, built once a pair while the
    /// memo holds it.
    ///
    /// Charged by its table whether built or found, so what a build answers is no
    /// function of what the thread asked before it: the memo saves the time and
    /// changes no allowance. A refusal past [`MAX_STATES`] charges nothing, since
    /// it ends the reading that asked.
    fn of(a: &Arc<Dfa>, b: &Arc<Dfa>, union: bool) -> Option<Arc<Dfa>> {
        let (mine, theirs) = (Arc::as_ptr(a) as usize, Arc::as_ptr(b) as usize);
        let key = (mine.min(theirs), mine.max(theirs), union);
        let held = PRODUCTS.with_borrow(|memo| memo.built.get(&key).map(|held| held.built.clone()));
        let built = held.unwrap_or_else(|| {
            let built = if union {
                a.product(b, |mine, theirs| mine || theirs)
            } else {
                a.product(b, |mine, theirs| mine && theirs)
            }
            .map(Handles::of);
            PRODUCTS.with_borrow_mut(|memo| {
                memo.keep(key, [Arc::clone(a), Arc::clone(b)], built.clone());
            });
            built
        });
        built.filter(|table| budget::spend_on_a_table(table.transitions.len()))
    }

    /// Keep `built` under `key`, each table it holds weighed once
    /// ([`keep_weighing`](Self::keep_weighing)).
    fn keep(&mut self, key: (usize, usize, bool), tables: [Arc<Dfa>; 2], built: Option<Arc<Dfa>>) {
        let mut weights: Vec<(usize, usize)> = tables
            .iter()
            .chain(&built)
            .map(|table| (Arc::as_ptr(table) as usize, table.bytes()))
            .collect();
        weights.sort_unstable();
        weights.dedup();
        let product = Product {
            _tables: tables,
            built,
        };
        self.keep_weighing(key, product, &weights);
    }

    /// Keep `product` under `key`, its tables' bytes in `weights` by their
    /// addresses, each once: the ones no product held weighs yet are counted, and
    /// the memo starts over where they would pass [`COMPILED_BYTES`], as
    /// [`Compiled::keep`] does. A product heavier than the bound alone is built and
    /// not kept.
    fn keep_weighing(
        &mut self,
        key: (usize, usize, bool),
        product: Product,
        weights: &[(usize, usize)],
    ) {
        let more = |weighed: &FxHashSet<usize>| -> usize {
            weights
                .iter()
                .filter(|(table, _)| !weighed.contains(table))
                .map(|(_, bytes)| bytes)
                .sum()
        };
        let mut fresh = more(&self.weighed);
        if self.held + fresh > COMPILED_BYTES {
            self.built.clear();
            self.weighed.clear();
            self.held = 0;
            fresh = more(&self.weighed);
            if fresh > COMPILED_BYTES {
                return;
            }
        }
        self.held += fresh;
        self.weighed.extend(weights.iter().map(|(table, _)| table));
        self.built.insert(key, product);
    }
}

/// The longest guess [`RegularSet::a_text_of`] writes: a repetition counted in
/// the thousands names no text a caller is waiting on.
const WITNESS_BYTES: usize = 4096;

/// [`RegularSet::a_text_of`] one node down, appending to `word`.
fn write_a_word(hir: &Hir, word: &mut Vec<u8>) -> Option<()> {
    match hir.kind() {
        HirKind::Empty | HirKind::Look(_) => {}
        HirKind::Literal(literal) => word.extend_from_slice(&literal.0),
        HirKind::Class(hir::Class::Unicode(class)) => {
            let first = class.ranges().first()?.start();
            word.extend_from_slice(first.encode_utf8(&mut [0; 4]).as_bytes());
        }
        HirKind::Class(hir::Class::Bytes(class)) => word.push(class.ranges().first()?.start()),
        HirKind::Repetition(repetition) => {
            let mut once = Vec::new();
            write_a_word(&repetition.sub, &mut once)?;
            for _ in 0..repetition.min {
                word.extend_from_slice(&once);
                if word.len() > WITNESS_BYTES {
                    return None;
                }
            }
        }
        HirKind::Capture(capture) => write_a_word(&capture.sub, word)?,
        HirKind::Concat(parts) => {
            for part in parts {
                write_a_word(part, word)?;
            }
        }
        HirKind::Alternation(branches) => {
            let shortest = branches
                .iter()
                .filter_map(|branch| {
                    let mut written = Vec::new();
                    write_a_word(branch, &mut written).map(|()| written)
                })
                .min_by_key(Vec::len)?;
            word.extend_from_slice(&shortest);
        }
    }
    (word.len() <= WITNESS_BYTES).then_some(())
}

/// The word [`write_a_word`] writes of a pattern that asserts nothing but `^` before
/// everything and `$` after it, so the pattern matches it
/// ([`RegularSet::word_written`]).
fn a_sure_word(pattern: &Hir) -> Option<String> {
    let mut word = Vec::new();
    for part in between_its_ends(pattern) {
        if !part.properties().look_set().is_empty() {
            return None;
        }
        write_a_word(part, &mut word)?;
    }
    String::from_utf8(word).ok()
}

/// The parts of `pattern` in order, without a `^` before them all and a `$` after, which
/// hold of every whole text.
///
/// A `^` holds before the first character alone, so what stands ahead of it and may match
/// the empty text matches that text there, and goes with it; `$` likewise. So a search for
/// an anchored pattern, `(?s:.*)(?:^circle$)(?s:.*)`, is the pattern.
fn between_its_ends(pattern: &Hir) -> &[Hir] {
    let asserts = |part: &Hir, look| matches!(part.kind(), HirKind::Look(held) if *held == look);
    let may_be_empty = |part: &&Hir| {
        let properties = part.properties();
        properties.minimum_len() == Some(0) && properties.look_set().is_empty()
    };
    let mut parts = match pattern.kind() {
        HirKind::Concat(parts) => parts,
        _ => core::slice::from_ref(pattern),
    };
    let ahead = parts.iter().take_while(may_be_empty).count();
    if let Some([first, rest @ ..]) = parts.get(ahead..)
        && asserts(first, Look::Start)
    {
        parts = rest;
    }
    let behind = parts.iter().rev().take_while(may_be_empty).count();
    if let Some([rest @ .., last]) = parts.get(..parts.len() - behind)
        && asserts(last, Look::End)
    {
        parts = rest;
    }
    parts
}

/// The bytes a list of words is written in for each byte of the pattern it is read off
/// ([`words_listed`]), a word costing its bytes and one more.
///
/// **This bound is time and memory.** An alternation of words is written in the bytes its
/// text holds and passes under it, whatever the number of words, and a product of classes
/// does not: `[a-z]{4}` is eight bytes for 456,976 words. What is written on the way to the
/// list counts with it, so a reading refused has cost no more than one that answers.
pub(crate) const LISTED_PER_BYTE: usize = 8;

/// Every word of `pattern`, whose text is `written` bytes, where the pattern lists them, or
/// `None`: [`words_listed`](crate::words_listed).
///
/// Read off the tree here rather than by `regex-syntax`'s own literal extractor, which looks
/// through its whole sequence again for each branch of an alternation -- ten thousand words
/// take it 155 ms and this reading 0.6 -- which reads an assertion as the empty word, so
/// `a\bb` as `ab`, and which bounds the words it holds by their number and not by what they
/// hold.
pub(crate) fn words_listed(pattern: &Hir, written: usize) -> Option<Vec<Box<str>>> {
    let mut left = (written + 1).saturating_mul(LISTED_PER_BYTE);
    words_in_order(between_its_ends(pattern), &mut left)?
        .into_iter()
        .map(|word| String::from_utf8(word).ok().map(Into::into))
        .collect()
}

/// Every word of `pattern` once, in order, where it lists them ([`words_listed`]).
fn words_in_a_list(pattern: &Hir, written: usize) -> Option<Vec<Vec<u8>>> {
    let mut words: Vec<Vec<u8>> = words_listed(pattern, written)?
        .into_iter()
        .map(|word| word.into_string().into_bytes())
        .collect();
    words.sort_unstable();
    words.dedup();
    Some(words)
}

/// Every word of `parts` one after another, the bytes written taken from `left`.
fn words_in_order(parts: &[Hir], left: &mut usize) -> Option<Vec<Vec<u8>>> {
    parts.iter().try_fold(vec![Vec::new()], |before, part| {
        let after = words_of_a_part(part, left)?;
        followed_by(&before, &after, left)
    })
}

/// Every word of `part`, the bytes written taken from `left`, or `None` where it has no such
/// list or `left` runs out.
fn words_of_a_part(part: &Hir, left: &mut usize) -> Option<Vec<Vec<u8>>> {
    match part.kind() {
        HirKind::Empty => Some(vec![Vec::new()]),
        HirKind::Look(_) => None,
        HirKind::Literal(text) => {
            *left = left.checked_sub(text.0.len() + 1)?;
            Some(vec![text.0.to_vec()])
        }
        HirKind::Class(class) => {
            let class = match class {
                hir::Class::Unicode(class) => class.clone(),
                hir::Class::Bytes(class) => class.to_unicode_class()?,
            };
            let mut words = Vec::new();
            for range in class.ranges() {
                for one in range.start()..=range.end() {
                    *left = left.checked_sub(one.len_utf8() + 1)?;
                    words.push(one.encode_utf8(&mut [0; 4]).as_bytes().to_vec());
                }
            }
            Some(words)
        }
        HirKind::Repetition(repeated) => {
            let once = words_of_a_part(&repeated.sub, left)?;
            let most = repeated.max?;
            let (mut words, mut power) = (Vec::new(), vec![Vec::new()]);
            for count in 0..=most {
                if count >= repeated.min {
                    words.extend_from_slice(&power);
                }
                // A part of no word repeats to none, however high the count.
                if count == most || power.is_empty() {
                    break;
                }
                power = followed_by(&power, &once, left)?;
            }
            Some(words)
        }
        HirKind::Capture(group) => words_of_a_part(&group.sub, left),
        HirKind::Concat(parts) => words_in_order(parts, left),
        HirKind::Alternation(branches) => {
            let mut words = Vec::new();
            for branch in branches {
                words.append(&mut words_of_a_part(branch, left)?);
            }
            Some(words)
        }
    }
}

/// Every word of `before` with every word of `after` behind it.
fn followed_by(before: &[Vec<u8>], after: &[Vec<u8>], left: &mut usize) -> Option<Vec<Vec<u8>>> {
    let mut words = Vec::new();
    for first in before {
        for second in after {
            *left = left.checked_sub(first.len() + second.len() + 1)?;
            words.push([first.as_slice(), second].concat());
        }
    }
    Some(words)
}

/// The most words of a finite language a count lists ([`RegularSet::holds_words`]): the
/// list costs a word a count, and a length a caller writes over a set or a dict is short.
const WORDS_COUNTED: usize = 64;

/// The longest word a table accepts ([`Dfa::lengths`]).
enum Longest {
    /// The longest word has this length.
    Of(usize),
    /// A cycle among the live states repeats: no word is the longest.
    Unbounded,
}

/// The lengths of a regular set's words: the least, and the most, `None` where
/// they grow without end. A word of the least length holds, and one of the most,
/// or of every length past some where there is none, so either proves a length
/// bound the set keeps to and refutes one it breaks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Lengths {
    pub(crate) least: usize,
    pub(crate) most: Option<usize>,
}

/// A set of words: a regular language.
///
/// The table sits behind a handle, so a copy is a reference count. A descriptor
/// carries one of these per word kind and is cloned wherever a line is built --
/// a kind's universe alone is rebuilt at every complement of every slot -- and
/// the table is immutable once built, which is the shape a shared handle is
/// for. Equality and order read the table through it, so two spellings of one
/// language stay one value: the table is minimal and canonically numbered, and
/// two minimal tables of one language are one up to that numbering
/// [DV14, Thm. 1].
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct RegularSet {
    dfa: Arc<Dfa>,
}

impl RegularSet {
    /// The empty set.
    #[must_use]
    pub(crate) fn empty() -> RegularSet {
        RegularSet {
            dfa: Arc::new(Dfa::empty()),
        }
    }

    /// Every word of an alphabet.
    ///
    /// The two differ, and the difference is the `str` kind's whole complement:
    /// every byte string is a `bytes`, and a `str` is one that encodes a
    /// sequence of code points. Reading the wider set as the `str` universe puts
    /// words in that kind's complement that no value of it takes, so a
    /// difference that holds only those reads as inhabited and refutes an
    /// inclusion nothing stands against.
    #[must_use]
    pub(crate) fn all(alphabet: Alphabet) -> RegularSet {
        // Both are built once and handed out as handles. A universe is asked for
        // wherever a slot is complemented -- which is every kind of every
        // descriptor -- and neither table depends on anything, so rebuilding one
        // per ask is a cost a constant has no business carrying.
        RegularSet {
            dfa: Arc::clone(match alphabet {
                Alphabet::Text => STR_WORDS.get_or_init(|| Arc::new(Dfa::wtf8())),
                Alphabet::Bytes => EVERY_WORD.get_or_init(|| Arc::new(Dfa::universal())),
            }),
        }
    }

    /// The language of one pattern, matched whole, or `None` where the pattern
    /// does not build, exceeds [`BUILD_SIZE_LIMIT`], or its automaton is past
    /// [`MAX_STATES`].
    ///
    /// Anchored at both ends, because that is what a `Regex` constraint means:
    /// the walk matches a pattern against the whole text, not a substring of it.
    ///
    /// The size limits are the load-bearing part. `MAX_STATES` is checked in
    /// `Dfa::from_automaton`, which runs *after* `regex-automata` has built
    /// the complete dense table -- so a pattern whose determinization is
    /// exponential allocated gigabytes and then refused, or aborted the process
    /// trying. `(a|b)*a(a|b){k}` is the family: every `k` doubles the states,
    /// and at 20 the build reached 668 MB before valgebra saw a single state.
    /// Handing the limits to the builder makes the refusal happen where the
    /// memory would be spent.
    #[must_use]
    pub(crate) fn pattern(pattern: &str, alphabet: Alphabet) -> Option<RegularSet> {
        // A caller's pattern is read over *text*, whichever kind it constrains,
        // which is what the walk does with it: a `Regex` matches the characters
        // of a string. So it compiles in UTF-8 mode for `str`, and its language
        // holds no surrogate -- as the kind's universe does and the walk's
        // answer says.
        let utf8 = alphabet == Alphabet::Text;
        // Found before it is parsed, since a lowering asks for one pattern again
        // for every difference and a parse is linear in the text. The memo holds
        // nothing else under a text that opens on `(?:` and closes on `)`, so
        // what it finds there this function built from the same pattern.
        RegularSet::memoized(&format!("(?:{pattern})"), utf8, || {
            // The pattern on its own first. One that does not parse alone can
            // parse wrapped -- `a)|(b` closes the group and opens one the
            // wrapper closes -- and would then be a language nobody wrote.
            let parsed = syntax::parse_with(pattern, &syntax::Config::new().utf8(utf8)).ok()?;
            // A list of words is its table already, minimal as it is built. Built past the
            // allowance a question draws on, which is no part of the text: a refusal it
            // ran out to would be kept for every question after.
            if let Some(words) = words_in_a_list(&parsed, pattern.len()) {
                return Some(RegularSet {
                    dfa: Handles::of(Dfa::of_words(&words)?),
                });
            }
            if utf8 && let Some((between, ends)) = word_ends(&parsed) {
                let between = RegularSet::determinize(&between)?;
                return ends.into_iter().try_fold(between, |set, end| {
                    set.intersect(&RegularSet::compile(end, utf8)?)
                });
            }
            RegularSet::determinize(&parsed)
        })
    }

    /// Every word of `pattern`, in order, where it lists them ([`words_listed`]),
    /// however many states their table takes. Kept by the pattern, a parse being linear in
    /// it: a relation between two lists of words asks for both at each reading of the pair.
    #[must_use]
    pub(crate) fn listed(pattern: &str) -> Option<WordList> {
        if let Some(held) = COMPILED.with_borrow(|memo| memo.listed.get(pattern).cloned()) {
            return held;
        }
        let words: Option<WordList> = syntax::parse_with(pattern, &syntax::Config::new())
            .ok()
            .and_then(|parsed| words_in_a_list(&parsed, pattern.len()))
            .map(Rc::from);
        COMPILED.with_borrow_mut(|memo| memo.keep_listed(pattern, words.clone()));
        words
    }

    /// The table of `pattern` over text where this thread has built it, `None` where it has
    /// not or was refused one: a caller with a few words to read has no use for a build.
    #[must_use]
    pub(crate) fn held(pattern: &str) -> Option<RegularSet> {
        let text = format!("(?:{pattern})");
        COMPILED.with_borrow(|memo| memo.utf8.get(&*text).cloned().flatten())
    }

    /// What reads one word of `pattern` whatever its table takes ([`Matcher`]), or `None`
    /// where the pattern does not parse alone or its automaton passes
    /// [`BUILD_SIZE_LIMIT`]. Kept by the pattern, as its table is.
    #[must_use]
    pub(crate) fn matcher(pattern: &str) -> Option<Rc<Matcher>> {
        if let Some(held) = COMPILED.with_borrow(|memo| memo.matchers.get(pattern).cloned()) {
            return held;
        }
        let matcher = syntax::parse_with(pattern, &syntax::Config::new())
            .ok()
            .and_then(Matcher::of)
            .map(Rc::new);
        COMPILED.with_borrow_mut(|memo| memo.keep_matcher(pattern, matcher.clone()));
        matcher
    }

    /// A text `pattern` may match, read off its parsed tree where its table is
    /// past the build's limit: the first character of each class, each
    /// repetition its least number of times, the shortest branch of each
    /// alternation, and nothing for an assertion.
    ///
    /// A guess, which the caller puts to the walk before it names a value, since
    /// an assertion can refuse it -- `a\bb` guesses `ab` and matches nothing.
    /// `None` where the pattern does not parse alone, or the guess passes
    /// [`WITNESS_BYTES`].
    #[must_use]
    pub(crate) fn a_text_of(pattern: &str) -> Option<String> {
        let parsed = syntax::parse_with(pattern, &syntax::Config::new()).ok()?;
        let mut word = Vec::new();
        write_a_word(&parsed, &mut word)?;
        String::from_utf8(word).ok()
    }

    /// One word `pattern` matches whole, read off its parsed tree with no table built, or
    /// `None` where the tree names none.
    ///
    /// The word is the one [`a_text_of`](Self::a_text_of) guesses, and it is a match
    /// where the pattern asserts nothing but `^` before everything and `$` after
    /// it, which hold of the whole text: each node then matches what is written for
    /// it, whatever stands beside it. Any other assertion reads `None`, and so does
    /// a class of no character. Kept by the pattern, a parse being linear in it.
    #[must_use]
    pub(crate) fn word_written(pattern: &str) -> Option<Rc<str>> {
        if let Some(held) = COMPILED.with_borrow(|memo| memo.written.get(pattern).cloned()) {
            return held;
        }
        let word: Option<Rc<str>> = syntax::parse_with(pattern, &syntax::Config::new())
            .ok()
            .and_then(|parsed| a_sure_word(&parsed))
            .map(Rc::from);
        COMPILED.with_borrow_mut(|memo| memo.keep_written(pattern, word.clone()));
        word
    }

    /// The language of a pattern this module writes, anchored as it is written.
    fn compile(anchored: &str, utf8: bool) -> Option<RegularSet> {
        RegularSet::memoized(anchored, utf8, || {
            let parsed = syntax::parse_with(anchored, &syntax::Config::new().utf8(utf8)).ok()?;
            RegularSet::determinize(&parsed)
        })
    }

    /// The language `text` denotes, as this thread built it already, or as
    /// `build` builds it.
    ///
    /// The build is a function of the text and the alphabet alone, and a
    /// lowering reads the same patterns and length bounds again for every
    /// difference it is asked: a relation between two schemas holding three
    /// patterns and three length bounds builds them 322 times without this,
    /// nearly all of its time. A refusal is kept as well as a table, since a
    /// pattern past the build's limit is the dearest one to build again.
    fn memoized(
        text: &str,
        utf8: bool,
        build: impl FnOnce() -> Option<RegularSet>,
    ) -> Option<RegularSet> {
        if let Some(held) = COMPILED.with_borrow_mut(|memo| memo.read_as(utf8).get(text).cloned()) {
            return held;
        }
        let language = build();
        COMPILED.with_borrow_mut(|memo| memo.keep(utf8, text, language.clone()));
        language
    }

    /// The subset construction of the classical algorithm [HVP05, §4.1], done
    /// by `regex-automata`, from a parsed pattern.
    ///
    /// The steps are the dense builder's own for a pattern's text -- its tree
    /// compiled to an automaton with no capture groups, which a table has no
    /// use for, then determinized -- with the parse left to the caller, which
    /// holds the tree already or rewrites it first.
    fn determinize(pattern: &Hir) -> Option<RegularSet> {
        let nfa = nondeterministic(pattern)?;
        // Every match, which is the classical construction. The builder's
        // default is leftmost-first, a search semantics: once the thread a
        // backtracking engine prefers has matched, the threads ranked below it
        // are dropped, so `a|ab` reaches no state past `a` and `a*?` stops at the
        // empty word. That table holds the matches a search reports, a smaller
        // set than the words the pattern matches whole -- which is what the walk
        // asks and what a `Regex` denotes -- and a relation read off it proves an
        // inclusion a value refutes.
        let config = dense::Config::new()
            .start_kind(regex_automata::dfa::StartKind::Anchored)
            .match_kind(regex_automata::MatchKind::All)
            .dfa_size_limit(Some(BUILD_SIZE_LIMIT))
            .determinize_size_limit(Some(BUILD_SIZE_LIMIT));
        let built = dense::Builder::new()
            .configure(config)
            .build_from_nfa(&nfa)
            .ok()?;
        Dfa::from_automaton(&built).map(|dfa| RegularSet {
            dfa: Arc::new(dfa.minimal()),
        })
    }

    /// The one-word language, or `None` past [`MAX_STATES`].
    ///
    /// A word of `n` bytes is a chain of `n + 2` states, and no two of them
    /// merge: the state after `i` bytes is `n - i` bytes from acceptance and
    /// the sink is never, so the table holds what `chain_fits` counts.
    #[must_use]
    pub(crate) fn word(word: &[u8]) -> Option<RegularSet> {
        if !chain_fits(word.len()) {
            return None;
        }
        Some(RegularSet {
            dfa: Handles::of(Dfa::word(word)),
        })
    }

    /// The language of `words`, in order, or `None` past [`MAX_STATES`]
    /// ([`Dfa::of_words`]). Built once a thread, since a relation lowers the same
    /// enumeration for each way it reads the pair, and charged by its table whether
    /// built or found, as a product is ([`Products::of`]).
    #[must_use]
    pub(crate) fn of_words(words: &[Vec<u8>]) -> Option<RegularSet> {
        let held = COMPILED.with_borrow(|memo| memo.enumerated.get(words).cloned());
        let built = held.unwrap_or_else(|| {
            let built = Dfa::of_words(words).map(|dfa| RegularSet {
                dfa: Handles::of(dfa),
            });
            COMPILED.with_borrow_mut(|memo| memo.keep_enumerated(words, built.clone()));
            built
        });
        built.filter(|set| budget::spend_on_a_table(set.dfa.transitions.len()))
    }

    /// The words of an alphabet ordered against `bound` as Python orders two
    /// of them: past it where `above`, short of it otherwise, and `bound`
    /// itself where `inclusive`; `None` past [`MAX_STATES`].
    ///
    /// Python orders two `bytes` byte by byte and two `str` code point by code
    /// point, a prefix before what extends it, and the byte order of two
    /// encodings is that order: UTF-8 orders as its code points do, and so
    /// does the surrogate range the kind's universe spells between `U+D7FF`
    /// and `U+E000`. So the bound is a chain over its bytes
    /// ([`Dfa::ordered_from`]), the words short of it are the complement of
    /// the words at or past it, and either is met with the alphabet's
    /// universe ([`RegularSet::all`]), which keeps a word of the kind.
    #[must_use]
    pub(crate) fn ordered(
        bound: &[u8],
        above: bool,
        inclusive: bool,
        alphabet: Alphabet,
    ) -> Option<RegularSet> {
        if !chain_fits(bound.len()) {
            return None;
        }
        let from = Dfa::ordered_from(bound, if above { inclusive } else { !inclusive });
        let side = if above { from } else { from.complement() };
        RegularSet {
            dfa: Handles::of(side),
        }
        .intersect(&RegularSet::all(alphabet))
    }

    /// The words of at least `length` symbols -- code points for
    /// [`Alphabet::Text`], bytes for [`Alphabet::Bytes`].
    ///
    /// A table counting to `length` holds the states each count tells apart,
    /// seven a code point and one a byte, and a dead state and one past the
    /// count, so a bound whose table passes [`MAX_STATES`] is refused before
    /// it is built, as a literal word and a sequence's bound are
    /// ([`chain_fits`]). Built directly ([`Dfa::counted`]), not compiled.
    #[must_use]
    pub(crate) fn at_least(length: usize, alphabet: Alphabet) -> Option<RegularSet> {
        RegularSet::counted(length, true, alphabet)
    }

    /// The words of at most `length` symbols, refused past [`MAX_STATES`] as
    /// [`at_least`](Self::at_least) is.
    #[must_use]
    pub(crate) fn at_most(length: usize, alphabet: Alphabet) -> Option<RegularSet> {
        RegularSet::counted(length, false, alphabet)
    }

    /// [`Dfa::counted`] within [`MAX_STATES`]: seven states a code point, one
    /// a byte, and the two [`chain_fits`] counts beside them.
    ///
    /// Built once a thread ([`memoized`](Self::memoized)), under the text the
    /// compiler would build the same table from -- [`code_point`] counted --
    /// whose table `a_counted_symbol_is_the_table_the_compiler_builds` holds
    /// to this one, so the key names one language whichever route reads it.
    /// A lowering reads a bound again for every difference it is asked, and a
    /// table counting to five hundred took most of a millisecond to build and
    /// minimize each time.
    fn counted(length: usize, at_least: bool, alphabet: Alphabet) -> Option<RegularSet> {
        let per_count = match alphabet {
            Alphabet::Text => 7,
            Alphabet::Bytes => 1,
        };
        if !length.checked_mul(per_count).is_some_and(chain_fits) {
            return None;
        }
        let unit = code_point(alphabet);
        let text = if at_least {
            format!("{unit}{{{length},}}")
        } else {
            format!("{unit}{{0,{length}}}")
        };
        RegularSet::memoized(&text, false, || {
            Some(RegularSet {
                dfa: Handles::of(Dfa::counted(length, at_least, alphabet)),
            })
        })
    }

    /// Whether this set holds no word.
    #[must_use]
    pub(crate) fn is_empty(&self) -> bool {
        // Every table here is minimal or the complement of one, so a word reaches
        // every state, and a language holds a word exactly where a state accepts.
        let empty = !self.dfa.accepting.contains(&true);
        debug_assert_eq!(empty, self.dfa.is_empty(), "a state no word reaches");
        empty
    }

    /// Whether this set holds `word`.
    #[must_use]
    pub(crate) fn holds(&self, word: &[u8]) -> bool {
        self.dfa.holds(word)
    }

    /// Every word this set holds, where it holds `limit` or fewer: `None`
    /// where it holds more or infinitely many.
    #[must_use]
    pub(crate) fn words(&self, limit: usize) -> Option<Vec<Vec<u8>>> {
        self.dfa.words(limit)
    }

    /// A word of the fewest bytes this set holds, or `None` where it holds none.
    #[must_use]
    pub(crate) fn a_shortest_word(&self) -> Option<Vec<u8>> {
        self.dfa.a_shortest_word()
    }

    /// Whether this set of text is proved to hold `count` words: any number where their
    /// lengths grow without end, and up to [`WORDS_COUNTED`] of a finite set's, which are
    /// listed to be counted.
    #[must_use]
    pub(crate) fn holds_words(&self, count: usize) -> bool {
        let Some(fewer) = count.checked_sub(1) else {
            return true;
        };
        (fewer < WORDS_COUNTED && self.words(fewer).is_none())
            || self
                .lengths(Alphabet::Text)
                .is_some_and(|lengths| lengths.most.is_none())
    }

    /// The lengths of this set's words, in characters over `Alphabet::Text`
    /// and in bytes over `Alphabet::Bytes`, or `None` where it holds none
    /// ([`Lengths`]).
    #[must_use]
    pub(crate) fn lengths(&self, alphabet: Alphabet) -> Option<Lengths> {
        self.dfa.lengths(alphabet == Alphabet::Text)
    }

    /// Whether a word of this set has a length from `least` to `most`, `None` for no most:
    /// `Empty` where it holds no word or its lengths ([`lengths`](Self::lengths)) lie
    /// outside them, and `Inhabited` on its shortest word or its longest, or, where its
    /// lengths grow without end, where the two admit as many lengths as its table has
    /// states. Anywhere else the states each length leads to say which, and `Unknown` is
    /// what they leave past their bound ([`Dfa::a_word_in`]).
    ///
    /// For the last, take the word of the fewest bytes among those of `least` symbols or
    /// more. One of `least` and the states together would pass a state twice in its first
    /// bytes, as many as there are states, and less the cycle between the two, which is a
    /// path from the start to acceptance still [To09, §2], would be a word of fewer bytes
    /// and of `least` symbols or more. So it is shorter than that, and within the two.
    #[must_use]
    pub(crate) fn a_word_of_length(
        &self,
        least: usize,
        most: Option<usize>,
        alphabet: Alphabet,
    ) -> Verdict {
        if self.is_empty() {
            return Verdict::Empty;
        }
        let Some(lengths) = self.lengths(alphabet) else {
            return Verdict::Unknown;
        };
        let admits = |length| least <= length && most.is_none_or(|most| length <= most);
        if most.is_some_and(|most| most < lengths.least.max(least))
            || lengths.most.is_some_and(|longest| longest < least)
        {
            return Verdict::Empty;
        }
        let reached = match lengths.most {
            Some(longest) => admits(longest),
            None => {
                most.is_none_or(|most| self.dfa.state_count() <= (most - least).saturating_add(1))
            }
        };
        if reached || admits(lengths.least) {
            Verdict::Inhabited
        } else {
            self.dfa.a_word_in(
                least,
                most.or(lengths.most).unwrap_or(least),
                alphabet == Alphabet::Text,
            )
        }
    }

    /// The words in either set, or `None` past [`MAX_STATES`].
    #[must_use]
    pub(crate) fn union(&self, other: &RegularSet) -> Option<RegularSet> {
        Products::of(&self.dfa, &other.dfa, true).map(|dfa| RegularSet { dfa })
    }

    /// The words in both sets, the product [HVP05, §4.1], or `None` past
    /// [`MAX_STATES`].
    #[must_use]
    pub(crate) fn intersect(&self, other: &RegularSet) -> Option<RegularSet> {
        Products::of(&self.dfa, &other.dfa, false).map(|dfa| RegularSet { dfa })
    }

    /// Every word this set does not hold, **over every byte string**.
    ///
    /// Total, unlike the other two: a complement neither adds states nor
    /// refines the alphabet, so it cannot pass the bound.
    ///
    /// A `RegularSet` carries no alphabet, so this cannot cut its answer back to
    /// one. That matters for [`Alphabet::Text`] alone -- every byte string is a
    /// `bytes` and only the valid UTF-8 ones are a `str` -- and the cut belongs
    /// to the caller that knows the kind: `Line::complement` meets this with
    /// [`RegularSet::all`] for the kind it complements within.
    #[must_use]
    pub(crate) fn complement(&self) -> RegularSet {
        RegularSet {
            dfa: Handles::of(self.dfa.complement()),
        }
    }
}

/// The pattern for one symbol of an alphabet, written over **bytes**: what a
/// test compiles to hold [`Dfa::counted`] to, and the text a counted table is
/// kept under ([`RegularSet::counted`]).
///
/// For text a symbol is a code point -- a lone surrogate among them, since a
/// `str` may carry one and `"\u{d800}"` is one character long. UTF-8 mode
/// cannot spell that character, so the expansion is written out and read as
/// bytes: it is the kind's universe ([`Dfa::wtf8`]) taken one character at a
/// time. Neither arm skips a newline.
const fn code_point(alphabet: Alphabet) -> &'static str {
    match alphabet {
        Alphabet::Text => concat!(
            r"(?s-u:[\x00-\x7F]",
            r"|[\xC2-\xDF][\x80-\xBF]",
            r"|\xE0[\xA0-\xBF][\x80-\xBF]",
            r"|[\xE1-\xEF][\x80-\xBF][\x80-\xBF]",
            r"|\xF0[\x90-\xBF][\x80-\xBF][\x80-\xBF]",
            r"|[\xF1-\xF3][\x80-\xBF][\x80-\xBF][\x80-\xBF]",
            r"|\xF4[\x80-\x8F][\x80-\xBF][\x80-\xBF])"
        ),
        Alphabet::Bytes => "(?s-u:.)",
    }
}

impl Dfa {
    /// Read a built regex automaton into a table, by walking it.
    ///
    /// The crate's automaton is for searching, so it is asked the two questions
    /// a walk needs -- where a byte leads, and whether the end of input from
    /// here is a match -- rather than for its own state table. Accepting is
    /// "the end of input from this state matches", which is what makes the
    /// language the whole-word one.
    fn from_automaton(built: &dense::DFA<Vec<u32>>) -> Option<Dfa> {
        // The crate's alphabet carries a class for the end of input, which no
        // byte realizes. The alphabet here is the classes some byte does, so a
        // table is never built over a column no word can take.
        let crate_classes = built.byte_classes();
        let mut used: Vec<u8> = Vec::new();
        let mut byte_class: Vec<Class> = Vec::with_capacity(256);
        for byte in u8::MIN..=u8::MAX {
            let theirs = crate_classes.get(byte);
            let index = if let Some(index) = used.iter().position(|c| *c == theirs) {
                index
            } else {
                used.push(theirs);
                used.len() - 1
            };
            byte_class.push(Class::try_from(index).ok()?);
        }
        let alphabet = used.len();
        let start = built
            .start_state_forward(&Input::new("").anchored(Anchored::Yes))
            .ok()?;
        let mut reached = Reached::from(start);
        let mut transitions: Vec<u32> = Vec::new();
        let mut accepting: Vec<bool> = Vec::new();
        while let Some(state) = reached.next() {
            accepting.push(built.is_match_state(built.next_eoi_state(state)));
            for class in 0..alphabet {
                // Every byte of a class takes the same transition, so one
                // representative stands for the column.
                let byte = representative(&byte_class, class)?;
                transitions.push(reached.id(built.next_state(state, byte), || true)?);
            }
        }
        Some(Dfa {
            classes: byte_class,
            class_count: alphabet,
            transitions,
            accepting,
            text_lengths: ReadOnce::unread(),
        })
    }
}

/// A byte belonging to `class`, or `None` where no byte does.
///
/// The crate's alphabet includes a class for the end of input, which no byte
/// realizes; a table built over it would carry a column no word can take.
fn representative(byte_class: &[Class], class: usize) -> Option<u8> {
    let wanted = Class::try_from(class).ok()?;
    byte_class
        .iter()
        .position(|c| *c == wanted)
        .and_then(|byte| u8::try_from(byte).ok())
}

#[cfg(test)]
mod tests;
