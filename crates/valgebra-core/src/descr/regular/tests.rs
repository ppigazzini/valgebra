use std::rc::Rc;

use super::{
    Alphabet, COMPILED, COMPILED_BYTES, Compiled, Dfa, Handles, LENGTH_STEPS, MAX_STATES, Product,
    Products, RegularSet, WITNESS_BYTES, WORDS_COUNTED, weight_of,
};
use crate::descr::lattice_tests::Algebra;
use crate::verdict::Verdict;
use proptest::prelude::*;
use std::sync::Arc;

/// The words a law is checked over.
///
/// Every word of up to two letters over `{a, b, c}`, plus a three-letter one
/// and a non-ASCII one. Small, but every generated pattern below is written
/// over that alphabet, so a language that differs from another differs on a
/// word this short -- two regular languages agreeing on all words up to the
/// product of their state counts are equal, and these automata have a
/// handful of states each.
fn universe() -> Vec<&'static [u8]> {
    vec![
        b"",
        b"a",
        b"b",
        b"c",
        b"aa",
        b"ab",
        b"ac",
        b"ba",
        b"bb",
        b"bc",
        b"ca",
        b"cb",
        b"cc",
        b"aba",
        b"abc",
        "é".as_bytes(),
    ]
}

/// Whether two sets agree about every word in the universe.
///
/// A *weaker* question than equality, and deliberately: two regular
/// languages agree exactly when they agree on every word shorter than the
/// product of their state counts, which for the automata here is longer
/// than any universe can enumerate. So this is used in the direction it can
/// support -- two equal sets must agree about every word -- and equality
/// itself is checked against the emptiness decision instead.
fn agree_on_words(a: &RegularSet, b: &RegularSet) -> bool {
    universe().into_iter().all(|w| a.holds(w) == b.holds(w))
}

/// Whether two sets hold the same words, decided by the algebra.
///
/// The semantic-subtyping reduction in both directions: `A = B` when
/// `A ∧ ¬B` and `B ∧ ¬A` are both empty. This reaches the whole language
/// where enumeration cannot, and it reads the answer off the reachability
/// walk rather than off the canonical form -- so comparing it with `==`
/// below is two independent pieces of this module agreeing, not one of them
/// agreeing with itself.
fn same_language(a: &RegularSet, b: &RegularSet) -> bool {
    let inside = |x: &RegularSet, y: &RegularSet| {
        x.intersect(&y.complement())
            .is_some_and(|met| met.is_empty())
    };
    inside(a, b) && inside(b, a)
}

/// The languages' operations, as the shared laws ask them, compared by
/// equality: the minimal, canonically numbered table makes equality language
/// equality, which [`same_language`] holds it to.
const LANGUAGES: Algebra<RegularSet> = Algebra {
    join: RegularSet::union,
    meet: RegularSet::intersect,
    complement: RegularSet::complement,
    same: |a, b| a == b,
    holds_nothing: RegularSet::is_empty,
    holds_everything: |a| *a == RegularSet::all(Alphabet::Bytes),
};

/// A pattern's language, or the empty set where the bound refuses it.
fn language(pattern: &str) -> RegularSet {
    RegularSet::pattern(pattern, Alphabet::Text).expect("a small pattern builds")
}

/// A word's language, for a word inside the state bound.
fn one_word(word: &[u8]) -> RegularSet {
    RegularSet::word(word).expect("a short word builds")
}

/// The walk's reading of a pattern: the `regex` matcher, over the whole text.
fn matcher(pattern: &str) -> regex::Regex {
    regex::Regex::new(&format!(r"\A(?:{pattern})\z")).expect("a drawn pattern compiles")
}

/// Every word over `{a, b}` of up to four letters, and one outside the alphabet.
fn short_words() -> Vec<String> {
    let mut words = vec![String::new(), "c".to_owned()];
    let mut layer = vec![String::new()];
    for _ in 0..4 {
        layer = layer
            .iter()
            .flat_map(|word| [format!("{word}a"), format!("{word}b")])
            .collect();
        words.extend(layer.iter().cloned());
    }
    words
}

/// Patterns over `{a, b}` in the shapes a search ranks: an alternation, whose
/// earlier branch may be a prefix of a later one or empty, and a repetition,
/// greedy or lazy.
fn ranked_pattern() -> impl Strategy<Value = String> {
    let leaf = prop_oneof![
        Just(String::new()),
        Just("a".to_owned()),
        Just("b".to_owned()),
        Just("[ab]".to_owned()),
    ];
    leaf.prop_recursive(3, 12, 2, |inner| {
        prop_oneof![
            (inner.clone(), inner.clone()).prop_map(|(x, y)| format!("{x}{y}")),
            (inner.clone(), inner.clone()).prop_map(|(x, y)| format!("(?:{x}|{y})")),
            (
                inner,
                prop::sample::select(vec!["*", "+", "?", "*?", "+?", "??", "{1,2}", "{1,2}?"]),
            )
                .prop_map(|(x, quantifier)| format!("(?:{x}){quantifier}")),
        ]
    })
}

/// Every word over `{a, -, é}` of up to three letters: a word character, a
/// character that is none, and a word character past ASCII.
fn bounded_words() -> Vec<String> {
    let mut words = vec![String::new()];
    let mut layer = vec![String::new()];
    for _ in 0..3 {
        layer = layer
            .iter()
            .flat_map(|word| ["a", "-", "é"].map(|letter| format!("{word}{letter}")))
            .collect();
        words.extend(layer.iter().cloned());
    }
    words
}

/// Patterns over `{a, -, é}` whose two ends may each assert a word boundary or
/// its negation, Unicode or ASCII: the first read as the character it asks
/// about, the second by the builder.
///
/// Every repetition the syntax has, greedy and lazy, nested in one another:
/// the part between the ends is built from its tree, and a repetition of a
/// repetition is the tree a printer writes back as another pattern.
fn bounded_pattern() -> impl Strategy<Value = String> {
    let leaf = prop_oneof![
        Just(String::new()),
        Just("a".to_owned()),
        Just("-".to_owned()),
        Just("é".to_owned()),
        Just("[a-]".to_owned()),
    ];
    let between = leaf.prop_recursive(2, 8, 2, |inner| {
        prop_oneof![
            (inner.clone(), inner.clone()).prop_map(|(x, y)| format!("{x}{y}")),
            (inner.clone(), inner.clone()).prop_map(|(x, y)| format!("(?:{x}|{y})")),
            (
                inner,
                prop::sample::select(vec!["*", "+", "?", "{1,2}", "*?", "+?", "??"])
            )
                .prop_map(|(x, repeat)| format!("(?:{x}){repeat}")),
        ]
    });
    let end = || prop::sample::select(vec!["", r"\b", r"\B", r"(?-u:\b)", r"(?-u:\B)"]);
    (end(), between, end()).prop_map(|(first, between, last)| format!("{first}{between}{last}"))
}

/// A word boundary at an end of a pattern is read as the character it asks
/// about, under the whole-text match the walk runs: `\bab\b` is `ab`, `\Bab`
/// and a bare `\b` hold nothing, and a bare `\B` holds the empty word.
///
/// One inside a pattern is refused, as the builder refuses it, and so is one in
/// a pattern over bytes, which this reading does not take.
#[test]
fn a_word_boundary_at_an_end_is_the_character_it_asks_about() {
    assert_eq!(language(r"\bab\b"), language("ab"));
    assert_eq!(language(r"(?-u:\b)ab"), language("ab"));
    assert!(language(r"\Bab").is_empty());
    assert!(language(r"\b").is_empty());
    assert_eq!(language(r"\B"), one_word(b""));
    assert_eq!(language(r"\b(?:a|-)"), language("a"));
    assert_eq!(language(r"(?:a|-)\B"), language("-"));
    // A repetition of a repetition between the ends keeps the words it holds:
    // the optional `(?:a+)?` holds the empty word, which `\B` admits at an end
    // and the word character `a` does not.
    assert_eq!(language(r"(?:a+)?\B"), one_word(b""));
    assert_eq!(language(r"\B(?:a+)?"), one_word(b""));
    assert_eq!(language(r"(?:a{1,2})?\B"), one_word(b""));
    assert_eq!(language(r"(?:-+)?\B"), language("-*"));
    assert!(language(r"(?:a+)+\B").is_empty());
    assert!(RegularSet::pattern(r"a\bb", Alphabet::Text).is_none());
    assert!(RegularSet::pattern(r"\bab\b", Alphabet::Bytes).is_none());
}

/// Languages over the three-letter alphabet the universe covers.
fn regular_set() -> impl Strategy<Value = RegularSet> {
    let leaf = prop_oneof![
        Just(RegularSet::empty()),
        Just(RegularSet::all(Alphabet::Bytes)),
        Just(language("a")),
        Just(language("b")),
        Just(language("ab?")),
        Just(language("[ab]+")),
        Just(language("a*")),
        Just(one_word(b"ab")),
        Just(RegularSet::at_least(1, Alphabet::Text).expect("a small bound")),
        Just(RegularSet::at_most(1, Alphabet::Text).expect("a small bound")),
    ];
    leaf.prop_recursive(3, 12, 2, |inner| {
        prop_oneof![
            (inner.clone(), inner.clone()).prop_map(|(a, b)| a
                .union(&b)
                .unwrap_or_else(|| RegularSet::all(Alphabet::Bytes))),
            (inner.clone(), inner.clone())
                .prop_map(|(a, b)| a.intersect(&b).unwrap_or_else(RegularSet::empty)),
            inner.prop_map(|a| a.complement()),
        ]
    })
}

/// A well-formed table whose states come in pairs no word tells apart, and
/// whose other transitions and accepting states are drawn.
///
/// State `s` and state `s + n` accept alike and step alike, each step landing
/// on one of a pair drawn at random, so every pair shares a block and a drawn
/// table has merges to find rather than states that are all distinct.
fn paired_table() -> impl Strategy<Value = super::Dfa> {
    (1..=8usize, 1..=4usize).prop_flat_map(|(half, classes)| {
        (
            prop::collection::vec(0..half, half * classes),
            prop::collection::vec(any::<bool>(), 2 * half * classes),
            prop::collection::vec(any::<bool>(), half),
            prop::collection::vec(0..classes, 256),
        )
            .prop_map(move |(pairs, upper, accepting, bytes)| {
                // A row steps where its pair's lower row does, onto either
                // member of the pair that row names.
                let transitions = upper
                    .iter()
                    .enumerate()
                    .map(|(at, upper)| {
                        let (state, class) = (at / classes, at % classes);
                        let pair = pairs[state % half * classes + class];
                        let target = pair + if *upper { half } else { 0 };
                        u32::try_from(target).expect("a drawn table is small")
                    })
                    .collect();
                super::Dfa {
                    classes: bytes
                        .into_iter()
                        .map(|class| u16::try_from(class).expect("four classes at most"))
                        .collect(),
                    class_count: classes,
                    transitions,
                    accepting: accepting.iter().chain(&accepting).copied().collect(),
                    text_lengths: super::ReadOnce::unread(),
                }
            })
    })
}

/// The partition the rounds reach: each round signs the states that share a
/// block by the blocks their classes lead to, until a round splits nothing.
/// The refinement the sequence automaton runs, asked of a word table.
fn blocks_by_rounds(dfa: &super::Dfa) -> Vec<u32> {
    let seed = dfa.accepting.iter().map(|a| u32::from(*a)).collect();
    crate::descr::automaton::refine(dfa.state_count(), seed, |state, block| {
        let state = u32::try_from(state).expect("a drawn table is small");
        let mut signature = Vec::new();
        for class in 0..dfa.class_count {
            let class = u16::try_from(class).expect("four classes at most");
            signature.push(block[dfa.step(state, class) as usize]);
        }
        signature
    })
}

/// Whether two numberings of the states are one partition: each block of one
/// is a block of the other, whatever the numbers.
fn same_partition(a: &[u32], b: &[u32]) -> bool {
    let mut forward = std::collections::HashMap::new();
    let mut backward = std::collections::HashMap::new();
    a.len() == b.len()
        && a.iter().zip(b).all(|(x, y)| {
            *forward.entry(x).or_insert(y) == y && *backward.entry(y).or_insert(x) == x
        })
}

/// A word spelled as a bytes pattern, every byte escaped.
fn escaped(word: &[u8]) -> String {
    use std::fmt::Write;
    let mut pattern = String::from("(?-u:");
    for byte in word {
        write!(pattern, r"\x{byte:02X}").expect("a string takes a write");
    }
    pattern.push(')');
    pattern
}

proptest! {
    // A quarter of the default, for the reason the descriptor module
    // gives: every operation here is an automaton product, and shrinking a
    // failure over thousands of draws outruns a mutation sweep's patience.
    // A fraction rather than a count, so a deeper run reaches here too.
    #![proptest_config(ProptestConfig {
        cases: ProptestConfig::default().cases / 4,
        // A bounded shrink, so a broken invariant cannot turn a caught
        // mutation into a run that outlasts a sweep.
        max_shrink_time: 2_000,
        ..ProptestConfig::default()
    })]

    // THEORY: each-kind-is-closed
    /// The Boolean algebra, checked by equality of the canonical forms.
    ///
    /// Equality *is* language equality here -- that is what the minimal,
    /// canonically-numbered table earns, and the property below holds it to
    /// the emptiness decision. So a law is checked at full strength rather
    /// than over whatever words a universe can list, which for a regular
    /// language is never enough.
    #[test]
    fn the_lattice_laws_hold_of_the_languages(
        a in regular_set(),
        b in regular_set(),
        c in regular_set(),
    ) {
        LANGUAGES.lattice_laws(&a, &b, &c)?;
        // A canonical table refuses alike whichever side comes first, which
        // the shared laws leave to the representations that are canonical.
        prop_assert_eq!(a.union(&b).is_some(), b.union(&a).is_some());
        prop_assert_eq!(a.intersect(&b).is_some(), b.intersect(&a).is_some());
    }

    /// The complement laws, and De Morgan both ways.
    #[test]
    fn the_complement_laws_hold_of_the_languages(a in regular_set(), b in regular_set()) {
        LANGUAGES.complement_laws(&a, &b)?;
        // And a language met or joined with its own complement builds: the
        // product of a table with its own complement is no wider than it.
        prop_assert!(a.intersect(&a.complement()).is_some());
        prop_assert!(a.union(&a.complement()).is_some());
    }

    // THEORY: one-language-one-table
    /// Equality of the canonical forms is equality of the languages.
    ///
    /// The claim the whole representation rests on, held against the
    /// *emptiness* decision -- a reachability walk, which shares no code
    /// with the minimization and renumbering that make the form canonical.
    /// Two spellings of one language have one table, and two languages that
    /// differ have two.
    #[test]
    fn being_equal_is_holding_the_same_language(a in regular_set(), b in regular_set()) {
        prop_assert_eq!(same_language(&a, &b), a == b);
    }

    /// Two equal sets agree about every word, which is the direction
    /// enumeration can support.
    #[test]
    fn equal_sets_agree_about_every_word(a in regular_set(), b in regular_set()) {
        if a == b {
            prop_assert!(agree_on_words(&a, &b));
        }
    }

    /// An empty verdict is contradicted by no word.
    #[test]
    fn an_empty_language_holds_no_word(a in regular_set()) {
        if a.is_empty() {
            prop_assert!(universe().into_iter().all(|w| !a.holds(w)));
        }
    }

    /// A pattern opening or closing on a word boundary holds the words the
    /// walk's matcher admits whole, the boundary read as the character it asks
    /// about.
    #[test]
    fn a_word_boundary_at_an_end_holds_the_words_its_matcher_admits(
        pattern in bounded_pattern()
    ) {
        let set = language(&pattern);
        let whole = matcher(&pattern);
        for word in bounded_words() {
            prop_assert_eq!(
                set.holds(word.as_bytes()),
                whole.is_match(&word),
                "{} against {:?}",
                pattern,
                word
            );
        }
    }

    /// A pattern read a word at a time by its automaton holds the words the walk's matcher
    /// admits whole, a boundary inside it among them, which no table holds.
    #[test]
    fn a_matcher_holds_the_words_the_walk_admits(
        left in bounded_pattern(),
        right in bounded_pattern(),
        boundary in prop::sample::select(vec!["", r"\b", r"\B", r"(?-u:\b)", r"(?-u:\B)"]),
    ) {
        let pattern = format!("(?:{left}){boundary}(?:{right})");
        let read = RegularSet::matcher(&pattern).expect("a small pattern compiles");
        let whole = matcher(&pattern);
        for word in bounded_words() {
            prop_assert_eq!(
                read.holds(word.as_bytes()),
                Some(whole.is_match(&word)),
                "{} against {:?}",
                pattern,
                word
            );
        }
    }

    /// A pattern's language is the words the walk's matcher admits whole.
    ///
    /// The laws above check the automata against each other, which holds as
    /// well of a table that drops words as of one that keeps them. This holds
    /// the table one pattern lowers to against the matcher, on the patterns
    /// where a search's preference among matches could leave words out.
    #[test]
    fn a_pattern_holds_the_words_its_matcher_admits(pattern in ranked_pattern()) {
        let set = language(&pattern);
        let whole = matcher(&pattern);
        for word in short_words() {
            prop_assert_eq!(
                set.holds(word.as_bytes()),
                whole.is_match(&word),
                "{} against {:?}",
                pattern,
                word
            );
        }
    }

    // THEORY: one-language-one-table
    /// Cutting blocks by the smaller half finds the partition the rounds find,
    /// and it puts each pair of the drawn table in one block.
    ///
    /// The two reach it by different work -- the halves read the transitions
    /// backwards, the rounds sign every state forwards -- so agreeing on every
    /// drawn table is two constructions of one partition agreeing, and the
    /// pairs are a merge each must make whatever else the table holds.
    #[test]
    fn the_halves_cut_where_the_rounds_do(table in paired_table()) {
        let halves = table.equivalent_states();
        prop_assert!(same_partition(&halves, &blocks_by_rounds(&table)));
        let half = table.state_count() / 2;
        prop_assert!((0..half).all(|state| halves[state] == halves[state + half]));
        prop_assert_eq!(halves[0], 0, "the merged table starts at block zero");
    }

    /// A word's table is the table its escaped pattern lowers to: the chain
    /// built here and the automaton `regex-automata` determinizes are one
    /// language, so the two minimal, canonically numbered tables are equal.
    #[test]
    fn a_word_is_the_language_its_escaped_pattern_spells(
        word in prop::collection::vec(prop::sample::select(vec![b'a', b'b', 0x00, 0xFF]), 0..24),
    ) {
        let spelled = RegularSet::pattern(&escaped(&word), Alphabet::Bytes)
            .expect("an escaped word builds");
        prop_assert_eq!(RegularSet::word(&word), Some(spelled));
    }
}

/// The words a search would not report first are in the language all the same:
/// a later branch an earlier one is a prefix of, an empty first branch, and
/// what a lazy repetition matches past its shortest.
#[test]
fn a_pattern_holds_every_word_it_matches_whole() {
    for (pattern, word) in [
        ("a|ab", "ab"),
        ("http|https", "https"),
        (r"\d+|\d+\.\d+", "1.5"),
        ("|a", "a"),
        ("a*?", "aaa"),
        ("a+?", "aa"),
        (".*?", "text"),
    ] {
        assert!(
            language(pattern).holds(word.as_bytes()),
            "{pattern} holds {word:?}"
        );
    }
    // And the inclusion the dropped words would refute is refuted.
    assert!(
        !language("a|ab")
            .intersect(&one_word(b"a").complement())
            .is_some_and(|set| set.is_empty())
    );
}

/// The two relations this component exists to decide, both declined by the
/// structural procedure because it relates patterns only when they are
/// written identically.
#[test]
fn one_pattern_is_decided_inside_another() {
    let narrow = language("a");
    let wide = language("ab?");
    // `a` is below `ab?`: the meet with the complement is empty, which is
    // the semantic-subtyping reduction applied to a language.
    assert!(
        narrow
            .intersect(&wide.complement())
            .is_some_and(|set| set.is_empty())
    );
    // And not the other way: `ab` is in the wider one alone.
    assert!(
        !wide
            .intersect(&narrow.complement())
            .is_some_and(|set| set.is_empty())
    );
    assert!(wide.holds(b"ab") && !narrow.holds(b"ab"));

    // A pattern whose language is one word is that word's literal.
    assert_eq!(language("a"), one_word(b"a"));
    assert_eq!(language("abc"), one_word(b"abc"));
    // Which is what decides `Regex("a") <= Literal["a"]`, in both
    // directions: the two are one set.
    assert!(
        language("a")
            .intersect(&one_word(b"a").complement())
            .is_some_and(|set| set.is_empty())
    );
}

// THEORY: one-language-one-table
/// Two spellings of one language are one set, which is the canonicity claim
/// stated on the cases a reader would doubt.
#[test]
fn two_spellings_of_one_language_are_one_set() {
    assert_eq!(language("a|a"), language("a"));
    assert_eq!(language("(a)"), language("a"));
    assert_eq!(language("a{1}"), language("a"));
    assert_eq!(language("[aa]"), language("a"));
    assert_eq!(language("a|b"), language("[ab]"));
    assert_eq!(language("a*a*"), language("a*"));
    assert_eq!(language("(a|b)*"), language("[ab]*"));
    // The order of the branches and the laziness of a repetition rank a
    // search's matches and change no word the pattern matches whole.
    assert_eq!(language("a|ab"), language("ab|a"));
    assert_eq!(language("a*?"), language("a*"));
    // And two that are *not* one language stay apart.
    assert_ne!(language("a"), language("b"));
    assert_ne!(language("a*"), language("a+"));
}

/// A pattern matches the whole word, which is what a `Regex` constraint
/// means: the walk matches against the text, not a substring of it.
#[test]
fn a_pattern_is_anchored_at_both_ends() {
    let a = language("a");
    assert!(a.holds(b"a"));
    assert!(!a.holds(b"ab"));
    assert!(!a.holds(b"ba"));
    assert!(!a.holds(b""));
    // An alternation is anchored as a whole rather than per branch, which is
    // why the pattern is wrapped before it is built.
    let either = language("a|bb");
    assert!(either.holds(b"a") && either.holds(b"bb"));
    assert!(!either.holds(b"abb") && !either.holds(b"ab"));
}

/// A pattern that parses only once wrapped is refused: `a)|(b` closes the
/// wrapper's group and opens one the wrapper closes, and the language built
/// would be one nobody wrote. Asked again, the memo hands back the refusal.
#[test]
fn a_pattern_that_parses_only_wrapped_is_refused() {
    for pattern in ["a)|(b", ")|(", "a)(b"].repeat(2) {
        assert!(
            RegularSet::pattern(pattern, Alphabet::Text).is_none(),
            "{pattern} built"
        );
    }
}

/// A length bound counts symbols, and which symbol depends on the alphabet:
/// a code point for text, a byte for bytes.
#[test]
fn a_length_bound_counts_the_alphabet_symbols() {
    let two_text = RegularSet::at_most(2, Alphabet::Text).expect("a small bound");
    assert!(two_text.holds(b"ab"));
    assert!(!two_text.holds(b"abc"));
    // Two code points, four bytes: the text alphabet counts the first.
    assert!(two_text.holds("éé".as_bytes()));
    assert!(!two_text.holds("ééé".as_bytes()));

    let two_bytes = RegularSet::at_most(2, Alphabet::Bytes).expect("a small bound");
    assert!(two_bytes.holds(b"ab"));
    // One code point is two bytes, so the byte alphabet counts two.
    assert!(two_bytes.holds("é".as_bytes()));
    assert!(!two_bytes.holds("éé".as_bytes()));

    // A minimum, and the two bounds meeting at an exact length.
    let least = RegularSet::at_least(2, Alphabet::Text).expect("a small bound");
    assert!(!least.holds(b"a") && least.holds(b"ab") && least.holds(b"abc"));
    let exactly = least.intersect(&two_text).expect("a small meet");
    assert!(exactly.holds(b"ab") && !exactly.holds(b"a") && !exactly.holds(b"abc"));
    // A minimum above a maximum admits nothing, which is a bound
    // conjunction decided by the language rather than by comparing bounds.
    let impossible = RegularSet::at_least(3, Alphabet::Text)
        .expect("a small bound")
        .intersect(&two_text)
        .expect("a small meet");
    assert!(impossible.is_empty());
}

/// A pattern whose determinization is exponential refuses at the builder,
/// not after it.
///
/// `(a|b)*a(a|b){k}` doubles its DFA states for every `k`: the automaton
/// must remember the last `k` letters to know whether an `a` sat `k` back.
/// `MAX_STATES` is checked in `from_automaton`, which runs after
/// `regex-automata` has built the whole dense table, so before the size
/// limits this family allocated until it either answered slowly or aborted
/// the process -- 668 MB at `k = 20`, and a failed four-gigabyte allocation
/// at 25. The limits move the refusal to where the memory would be spent.
///
/// The small `k` still answers, so the bound is not a blanket refusal of
/// the shape.
#[test]
fn a_pattern_whose_determinization_explodes_refuses_at_the_builder() {
    let family = |k: u32| format!("(a|b)*a(a|b){{{k}}}");
    assert!(RegularSet::pattern(&family(4), Alphabet::Text).is_some());
    for k in [24, 40, 64] {
        assert!(
            RegularSet::pattern(&family(k), Alphabet::Text).is_none(),
            "k = {k} must refuse rather than allocate"
        );
    }
    // A long pattern that stays small determinized is unaffected: the limit
    // is on the table, not on the source.
    assert!(RegularSet::pattern(&"a".repeat(2000), Alphabet::Text).is_some());
}

/// A pattern that does not build, and one whose automaton is too large, are
/// refused rather than answered.
#[test]
fn an_unbuildable_or_oversized_pattern_is_refused() {
    assert!(RegularSet::pattern("(", Alphabet::Text).is_none());
    assert!(RegularSet::pattern("a{2,1}", Alphabet::Text).is_none());
    // A byte pattern is not a text pattern: a non-UTF-8 byte class is
    // refused in text mode and built in byte mode.
    assert!(RegularSet::pattern(r"(?-u:\xFF)", Alphabet::Text).is_none());
    assert!(RegularSet::pattern(r"(?-u:\xFF)", Alphabet::Bytes).is_some());
    // A length bound past the state bound is refused rather than truncated.
    assert!(RegularSet::at_least(MAX_STATES + 1, Alphabet::Text).is_none());
}

/// The empty and universal languages, and the empty *word*, which is a
/// different thing from either.
#[test]
fn the_empty_language_and_the_empty_word_are_different_sets() {
    assert!(RegularSet::empty().is_empty());
    assert!(!RegularSet::empty().holds(b""));
    assert!(!RegularSet::all(Alphabet::Bytes).is_empty());
    assert!(
        RegularSet::all(Alphabet::Bytes).holds(b"")
            && RegularSet::all(Alphabet::Bytes).holds(b"anything")
    );

    let just_empty_word = one_word(b"");
    assert!(!just_empty_word.is_empty());
    assert!(just_empty_word.holds(b""));
    assert!(!just_empty_word.holds(b"a"));
    assert_eq!(just_empty_word, language(""));

    assert_eq!(
        RegularSet::empty().complement(),
        RegularSet::all(Alphabet::Bytes)
    );
    assert_eq!(
        RegularSet::all(Alphabet::Bytes).complement(),
        RegularSet::empty()
    );
}

/// The `str` kind's universe is the words a `str` can hold, and no others.
///
/// Every byte string is a `bytes`; a `str` is one that encodes a sequence of
/// code points, **surrogates included** -- `"\u{d800}"` is one character long
/// and is a member of `str`, and no codec writes it. So the language is WTF-8,
/// and the difference from every byte string is the whole of what a `str`
/// complement must not contain. The acceptor is held to the encoding's own
/// edges: the four sequence lengths, the surrogate block, and each way a byte
/// string fails to be one.
#[test]
fn the_text_universe_is_the_words_a_str_holds() {
    let text = RegularSet::all(Alphabet::Text);
    for word in [
        "".as_bytes(),
        "a".as_bytes(),
        "\u{e9}".as_bytes(),
        "\u{20ac}".as_bytes(),
        "\u{1f600}".as_bytes(),
        "a\u{e9}\u{1f600}".as_bytes(),
        "\u{10ffff}".as_bytes(),
        // The surrogate block, which a `str` carries and UTF-8 does not spell:
        // `U+D800`, `U+DFFF`, and one among ordinary characters.
        b"\xed\xa0\x80".as_slice(),
        b"\xed\xbf\xbf",
        b"a\xed\xa0\x80b",
    ] {
        assert!(text.holds(word), "a str's bytes: {word:?}");
    }
    for word in [
        b"\xff".as_slice(),
        b"\x80",
        b"\xc0\x80",
        b"\xc1\xbf",
        b"\xe0\x80\x80",
        b"\xf0\x80\x80\x80",
        b"\xf4\x90\x80\x80",
        b"\xf5\x80\x80\x80",
        b"\xc2",
        b"a\xc2",
        // A surrogate lead byte with no continuation is still a broken word.
        b"\xed\xa0",
    ] {
        assert!(!text.holds(word), "not a str's bytes: {word:?}");
    }
    assert!(RegularSet::all(Alphabet::Bytes).holds(b"\xff"));
}

/// A pattern's language holds no surrogate, and the kind's universe does.
///
/// The two are what the relation between `str` and a catch-all pattern rests
/// on: a `Regex` matches the *text* of a string, a lone surrogate has none, and
/// the difference between the kind and the pattern is exactly those words. A
/// universe that stopped where UTF-8 does made that difference empty.
#[test]
fn a_pattern_does_not_reach_the_words_only_the_kind_holds() {
    let universe = RegularSet::all(Alphabet::Text);
    let every_text = RegularSet::pattern("(?s:.)*", Alphabet::Text).expect("a catch-all builds");
    assert!(every_text.holds("a\u{1f600}".as_bytes()));
    assert!(!every_text.holds(b"\xed\xa0\x80"));
    let difference = universe
        .intersect(&every_text.complement())
        .expect("the difference builds");
    assert!(!difference.is_empty(), "the words no pattern reaches");
    assert!(difference.holds(b"\xed\xa0\x80"));
    assert!(!difference.holds(b"a"));
}

/// A length bound counts a surrogate as the one character it is.
#[test]
fn a_length_bound_counts_the_characters_a_str_holds() {
    let one_or_more = RegularSet::at_least(1, Alphabet::Text).expect("a bound builds");
    let at_most_one = RegularSet::at_most(1, Alphabet::Text).expect("a bound builds");
    assert!(one_or_more.holds(b"\xed\xa0\x80"), "one character");
    assert!(at_most_one.holds(b"\xed\xa0\x80"));
    assert!(!at_most_one.holds(b"\xed\xa0\x80\xed\xa0\x80"), "two");
    assert!(!one_or_more.holds(b""));
    // And an ordinary character counts as one.
    assert!(at_most_one.holds("\u{1f600}".as_bytes()));
    assert!(!at_most_one.holds("ab".as_bytes()));
    assert!(
        one_or_more.holds("\n".as_bytes()),
        "a newline is a character"
    );
}

/// A complement cut to the text universe holds no word outside the encoding.
///
/// [`RegularSet::complement`] is the flip over every byte string, because a
/// `RegularSet` carries no alphabet. The cut belongs to the caller that knows
/// the kind, which for `str` is `descr/lines.rs`; this is the composition it
/// performs.
#[test]
fn a_text_complement_cut_to_its_kind_holds_only_str_words() {
    let letter = RegularSet::pattern("a", Alphabet::Text).expect("a pattern");
    let universe = RegularSet::all(Alphabet::Text);
    let outside = universe
        .intersect(&letter.complement())
        .expect("a product of two small tables");

    assert!(outside.holds("b".as_bytes()));
    assert!(!outside.holds("a".as_bytes()));
    assert!(!outside.holds(b"\xff"), "an invalid word is in no str set");
    assert!(
        letter.complement().holds(b"\xff"),
        "the uncut flip is the one over every byte string"
    );
    assert_eq!(
        letter.union(&outside),
        Some(universe),
        "the two halves are the kind"
    );
}

// THEORY: one-language-one-table
/// Complementing a minimal table leaves a minimal table.
///
/// The property `RegularSet::complement` relies on to skip a minimization pass:
/// a word distinguishes two states in `L` exactly when it distinguishes them in
/// `¬L`, and the transitions are untouched, so both the partition and the
/// canonical numbering survive the flip.
#[test]
fn a_complement_is_already_minimal() {
    for pattern in ["a", "a*", "(a|b)*c", "[0-9]{2,4}", "", "a(bc)*d?"] {
        for alphabet in [Alphabet::Text, Alphabet::Bytes] {
            let Some(set) = RegularSet::pattern(pattern, alphabet) else {
                continue;
            };
            let once = set.complement();
            assert_eq!(
                once.dfa.minimal(),
                *once.dfa,
                "{pattern:?} under {alphabet:?}: a second pass moves nothing"
            );
            assert_eq!(set, once.complement(), "the flip is an involution");
        }
    }
    let universe = RegularSet::all(Alphabet::Text);
    // The flip of the text universe is the words that are *not* UTF-8, which is
    // a language over bytes and not an empty one; cut back to the kind it is.
    assert!(!universe.complement().is_empty());
    assert_eq!(
        universe.intersect(&universe.complement()),
        Some(RegularSet::empty())
    );
    assert_eq!(universe.complement().complement(), universe);

    let bytes = RegularSet::all(Alphabet::Bytes);
    assert!(bytes.complement().is_empty());
    assert_eq!(bytes.complement().complement(), bytes);
}

/// A table whose lookups land outside it stops a debug build where it is
/// minimized, rather than reading the missing state as state zero.
///
/// The passes answer a miss with zero because a well-formed table has none,
/// and that is a different language wherever it does happen; the assertion is
/// what makes the answer about the table rather than about a lookup.
#[test]
#[cfg(debug_assertions)]
#[should_panic(expected = "a table is minimized as it was built")]
fn a_table_with_a_transition_off_it_stops_a_debug_build() {
    let malformed = super::Dfa {
        classes: vec![0; 256],
        class_count: 1,
        transitions: vec![5],
        accepting: vec![true],
        text_lengths: super::ReadOnce::unread(),
    };
    let _ = malformed.minimal();
}

/// Each clause of a well-formed table refuses a table that breaks it alone, at
/// the edge of the clause: a transition to the state one past the last, a class
/// equal to the class count, a row short by one, a byte with no class, and no
/// state at all. The table they are made from is well formed, with its last
/// state and its last class in use.
#[test]
fn each_defect_of_a_table_is_one_well_formed_refuses() {
    let good = || super::Dfa {
        classes: (0..256).map(|byte| u16::from(byte % 2 == 1)).collect(),
        class_count: 2,
        transitions: vec![1, 0, 1, 1],
        accepting: vec![false, true],
        text_lengths: super::ReadOnce::unread(),
    };
    assert!(good().well_formed());
    let mut off_the_table = good();
    off_the_table.transitions[1] = 2;
    let mut class_past_the_count = good();
    class_past_the_count.classes[3] = 2;
    let mut short_row = good();
    short_row.transitions.pop();
    let mut byte_without_a_class = good();
    byte_without_a_class.classes.pop();
    let no_state = super::Dfa {
        classes: vec![0; 256],
        class_count: 1,
        transitions: Vec::new(),
        accepting: Vec::new(),
        text_lengths: super::ReadOnce::unread(),
    };
    let no_class = super::Dfa {
        class_count: 0,
        ..good()
    };
    for (defect, table) in [
        ("a transition off the table", off_the_table),
        ("a class past the count", class_past_the_count),
        ("a short row", short_row),
        ("a byte without a class", byte_without_a_class),
        ("no state", no_state),
        ("no class", no_class),
    ] {
        assert!(!table.well_formed(), "{defect}");
    }
}

// THEORY: one-language-one-table
/// A cut gives the smaller part a new block and queues it, and the larger part
/// keeps the block.
///
/// The rule the `k n log n` bound stands on: a state that takes a new number is
/// one whose block at least halved, which happens to it at most `log n` times,
/// and the part queued is the part relabeled. A tie moves the marked part, a
/// state marked twice counts once, a block whose members are all marked stays
/// whole, and a cut clears the marks it read. The rejecting states are block
/// zero before any cut, and the accepting ones block one.
#[test]
fn a_cut_moves_the_smaller_part() {
    let sides = super::Partition::by_acceptance(&[true, false, true, false]);
    assert_eq!(
        (sides.block, sides.members),
        (vec![1, 0, 1, 0], vec![1, 3, 0, 2])
    );

    let cut = |states: usize, marks: &[u32]| {
        let mut partition = super::Partition::by_acceptance(&vec![false; states]);
        for state in marks {
            partition.mark(*state);
        }
        let mut queued = Vec::new();
        partition.cut_marked(&mut queued);
        (partition, queued)
    };
    let (two_of_five, queued) = cut(5, &[1, 3, 3]);
    assert_eq!((two_of_five.block, queued), (vec![0, 1, 0, 1, 0], vec![1]));
    let (three_of_five, queued) = cut(5, &[0, 2, 4]);
    assert_eq!(
        (three_of_five.block, queued),
        (vec![0, 1, 0, 1, 0], vec![1])
    );
    let (tie, queued) = cut(6, &[3, 4, 5]);
    assert_eq!((tie.block, queued), (vec![0, 0, 0, 1, 1, 1], vec![1]));
    let (all, queued) = cut(3, &[0, 1, 2]);
    assert_eq!((all.block, queued), (vec![0, 0, 0], vec![]));

    let (mut cleared, _) = cut(5, &[1]);
    let mut queued = Vec::new();
    cleared.cut_marked(&mut queued);
    assert_eq!((cleared.block, queued), (vec![0, 1, 0, 0, 0], vec![]));
}

// THEORY: one-language-one-table
/// A block cut while it waits in the queue leaves both parts waiting.
///
/// A split block that is queued is replaced by both parts
/// [DV14, Fig. 3, l. 14], where an unqueued one adds only its smaller part
/// (line 15, which `a_cut_moves_the_smaller_part` holds). The larger part keeps
/// the block's number, and with it the entry already queued, and the smaller
/// part is pushed, so one push serves both lines.
#[test]
fn a_cut_of_a_queued_block_queues_both_parts() {
    let mut partition = super::Partition::by_acceptance(&[false; 5]);
    for state in [1, 3] {
        partition.mark(state);
    }
    let mut queued = vec![0];
    partition.cut_marked(&mut queued);
    assert_eq!((partition.block, queued), (vec![0, 1, 0, 1, 0], vec![0, 1]));
}

/// A word is a chain of states, which is the table a refinement by rounds
/// spends a round per state on, so that refinement's cost grows with the
/// square of the word's length. Cut by halves, the chain minimizes, and holds
/// its word and neither neighbor.
///
/// `RegularSet::word` refuses a word this long, since the state bound holds
/// its table before it is built, so the chain is built here past the
/// constructor: the minimization's cost is its own, and the bound's own chain
/// is too short for a quadratic cost to stand out.
// SWEEP-SKIP: this case exists to prove a bound, so a mutation that relabels
// the larger part of a cut makes it quadratic, past ten minutes on a debug
// build. It stays in the test lane and leaves the mutation sweep, where a run
// that returns no verdict is a rig fault; `a_cut_moves_the_smaller_part`
// catches that mutation there.
#[test]
fn a_chain_of_a_hundred_thousand_states_minimizes() {
    let word: Vec<u8> = b"abc".iter().copied().cycle().take(100_000).collect();
    let table = Dfa::word(&word);
    assert_eq!(table.state_count(), word.len() + 2);
    assert!(table.holds(&word));
    assert!(!table.holds(&word[..word.len() - 1]));
    assert!(!table.holds(&[word.as_slice(), b"a"].concat()));
}

/// A word is held to the state bound before its table is built. Two bytes
/// short of the bound the table holds the bound exactly, since no two states
/// of a word's chain merge, and one more byte refuses.
#[test]
fn a_word_past_the_state_bound_refuses() {
    let edge = vec![b'a'; MAX_STATES - 2];
    let set = RegularSet::word(&edge).expect("a word at the bound");
    assert_eq!(set.dfa.state_count(), MAX_STATES);
    assert!(set.holds(&edge));
    assert!(RegularSet::word(&[edge.as_slice(), b"a"].concat()).is_none());
}

/// A length bound is held to the state bound before its pattern is written, as
/// a word is: a table counting to the bound holds a state for each count. Past
/// it a bound of a million is refused rather than compiled into a million
/// copies of a code point, and a counted repetition a caller's pattern writes
/// is refused by the compiler's own size limit rather than by the allocation
/// that aborts the interpreter.
#[test]
fn a_length_past_the_state_bound_refuses_before_it_is_built() {
    for alphabet in [Alphabet::Text, Alphabet::Bytes] {
        assert!(RegularSet::at_most(2, alphabet).is_some(), "{alphabet:?}");
        assert!(RegularSet::at_least(2, alphabet).is_some(), "{alphabet:?}");
        for past in [MAX_STATES - 1, 1_000_000, usize::MAX] {
            assert!(RegularSet::at_least(past, alphabet).is_none(), "{past}");
            assert!(RegularSet::at_most(past, alphabet).is_none(), "{past}");
        }
    }
    assert!(RegularSet::pattern("(?s:.){1000000}", Alphabet::Text).is_none());
}

/// A product that keeps a word's chain is a chain again, minimized again: a
/// word of four thousand bytes met with a language that holds it is the word.
#[test]
fn a_product_keeping_a_long_word_is_the_word() {
    let set = one_word(&[b'a'; 4_000]);
    assert_eq!(set.intersect(&language("a*")), Some(set.clone()));
}

/// The widest table the state bound admits builds inside `BUILD_SIZE_LIMIT`.
///
/// A row is widest where every byte is its own class: 256 classes and the end
/// of input, rounded up to 512 four-byte identifiers. A word cycling every byte
/// for `MAX_STATES - 3` of them is a chain of `MAX_STATES - 1` states, the
/// longest the state bound admits, so the state bound is what decides it and
/// the build limit has to leave it be. About a second and a half on a debug
/// build.
#[test]
fn the_widest_table_the_state_bound_admits_builds() {
    let word: Vec<u8> = (0u8..=255).cycle().take(MAX_STATES - 3).collect();
    let set = RegularSet::pattern(&escaped(&word), Alphabet::Bytes)
        .expect("a table inside the state bound builds");
    assert_eq!(set.dfa.state_count(), MAX_STATES - 1);
    assert!(set.holds(&word));
}

/// A language built once on a thread is the table handed back for the same text
/// again, a refusal included, and the memo holds the language under the text it
/// was asked by.
#[test]
fn a_built_language_is_handed_back_for_its_text() {
    let first = language("ab*c");
    assert!(Arc::ptr_eq(&first.dfa, &language("ab*c").dfa));
    let held = COMPILED.with_borrow(|memo| memo.utf8.contains_key("(?:ab*c)"));
    assert!(
        held,
        "the language is kept under the text it was built from"
    );
    let wide = "(a|b)*a(a|b){24}";
    assert!(
        RegularSet::pattern(wide, Alphabet::Text).is_none(),
        "the build refuses"
    );
    let refused = format!("(?:{wide})");
    let kept = COMPILED.with_borrow(|memo| memo.utf8.get(refused.as_str()).cloned());
    assert_eq!(kept, Some(None), "the refusal is kept as well as a table");
}

/// A table weighs the bytes its rows, classes and accepting flags hold: one
/// letter is three states over two classes.
#[test]
fn a_table_weighs_its_rows() {
    let set = language("a");
    assert_eq!(set.dfa.state_count(), 3);
    assert_eq!(set.dfa.bytes(), 256 * 2 + 3 * 2 * 4 + 3);
}

/// The memo's bound is four tables at the widest a table is: [`MAX_STATES`]
/// rows of 256 classes, a transition a `u32`.
#[test]
fn the_memo_holds_four_of_the_widest_tables() {
    let widest = MAX_STATES * 256 * size_of::<u32>();
    assert_eq!(COMPILED_BYTES, 4 * widest);
    assert_eq!(
        COMPILED_BYTES,
        16 << 20,
        "sixteen mebibytes, as the docs say"
    );
}

/// The memo holds no more than [`COMPILED_BYTES`]: a language that fills it
/// exactly is kept beside what it holds, the next one starts it over, and one
/// heavier than the bound alone is not kept at all. A refusal weighs its text.
#[test]
fn the_memo_starts_over_at_its_bound() {
    let mut memo = Compiled::default();
    memo.keep(false, &"a".repeat(COMPILED_BYTES - 1), None);
    memo.keep(true, "b", None);
    assert_eq!(memo.held, COMPILED_BYTES);
    assert_eq!(memo.utf8.len() + memo.raw.len(), 2);
    memo.keep(true, "c", None);
    assert_eq!(memo.held, 1);
    assert_eq!(memo.utf8.len() + memo.raw.len(), 1);
    memo.keep_written("d{3}", Some("ddd".into()));
    memo.keep_written("(", None);
    assert_eq!((memo.held, memo.written.len()), (9, 2));
    let words: Rc<[Vec<u8>]> = [b"x".to_vec(), b"yz".to_vec()].into();
    memo.keep_listed("x|yz", Some(words));
    memo.keep_listed("[a-z]", None);
    let listed = 4 + (1 + 2) + 2 * size_of::<Vec<u8>>() + 5;
    assert_eq!((memo.held, memo.listed.len()), (9 + listed, 2));
    let matcher = RegularSet::matcher("x+");
    let weight = matcher.as_ref().map_or(0, |matcher| {
        matcher.automaton.get_nfa().memory_usage() + matcher.states.borrow().memory_usage()
    });
    memo.keep_matcher("x+", matcher);
    memo.keep_matcher("(", None);
    assert!(weight > size_of::<u32>(), "an automaton weighs its states");
    assert_eq!(
        (memo.held, memo.matchers.len()),
        (9 + listed + 2 + weight + 1, 2)
    );
    let names = [b"x".to_vec(), b"yz".to_vec()];
    let table = RegularSet::of_words(&names);
    let enumerated = weight_of(&names) + table.as_ref().map_or(0, |set| set.dfa.bytes());
    memo.keep_enumerated(&names, table);
    assert_eq!(
        (memo.held, memo.enumerated.len()),
        (9 + listed + 2 + weight + 1 + enumerated, 1)
    );
    memo.keep(false, &"d".repeat(COMPILED_BYTES), None);
    assert_eq!(
        memo.held, COMPILED_BYTES,
        "a language as heavy as the bound is kept alone"
    );
    assert!(memo.written.is_empty() && memo.listed.is_empty() && memo.utf8.is_empty());
    assert!(memo.matchers.is_empty() && memo.enumerated.is_empty());
    memo.keep_written(&"e".repeat(COMPILED_BYTES + 1), None);
    memo.keep_listed(&"e".repeat(COMPILED_BYTES + 1), None);
    memo.keep_matcher(&"e".repeat(COMPILED_BYTES + 1), None);
    assert!(
        memo.written.is_empty() && memo.listed.is_empty() && memo.matchers.is_empty(),
        "a heavier one is not kept"
    );
    memo.keep(false, &"e".repeat(COMPILED_BYTES + 1), None);
    assert_eq!(memo.held, COMPILED_BYTES, "a heavier one is not kept");
    assert!(
        !memo
            .raw
            .contains_key("e".repeat(COMPILED_BYTES + 1).as_str())
    );
}

proptest! {
    #![proptest_config(ProptestConfig {
        max_shrink_time: 2_000,
        ..ProptestConfig::default()
    })]

    /// The words a finite language lists are its words, and the limit is
    /// exact: every word listed is held, every word of the universe held is
    /// listed, and the count listed is the least limit that lists them.
    #[test]
    fn a_finite_language_lists_exactly_its_words(set in regular_set()) {
        let Some(words) = set.words(64) else {
            return Ok(());
        };
        for word in &words {
            prop_assert!(set.holds(word), "{word:?} is listed and not held");
        }
        for word in universe() {
            prop_assert_eq!(set.holds(word), words.iter().any(|listed| listed == word));
        }
        prop_assert_eq!(set.words(words.len()), Some(words.clone()));
        if let Some(fewer) = words.len().checked_sub(1) {
            prop_assert_eq!(set.words(fewer), None);
        }
    }
}

/// A language is listed where it holds at most the limit, shortest first, and
/// is not where it holds more or infinitely many.
#[test]
fn a_language_is_listed_up_to_its_limit() {
    let listed = |pattern: &str, limit| language(pattern).words(limit);
    let words = |words: &[&str]| Some(words.iter().map(|word| word.as_bytes().to_vec()).collect());
    assert_eq!(listed("a|abc", 64), words(&["a", "abc"]));
    assert_eq!(listed("x{0,2}", 64), words(&["", "x", "xx"]));
    assert_eq!(listed("[ab]c", 2), words(&["ac", "bc"]));
    assert_eq!(listed("[ab]c", 1), None);
    assert_eq!(listed("a+", 64), None);
    assert_eq!(listed("é", 64), words(&["é"]));
    assert_eq!(
        language("a")
            .intersect(&language("b"))
            .and_then(|set| set.words(64)),
        words(&[])
    );
}

/// A guess at a text of a pattern reads each part at its least: a class at its
/// first character, a repetition its fewest times, an alternation its
/// shortest branch, an assertion nothing -- which the walk may then refuse.
#[test]
fn a_guess_reads_each_part_at_its_least() {
    assert_eq!(
        RegularSet::a_text_of(r"(?:\w{3,4})+").as_deref(),
        Some("000")
    );
    assert!(matcher(r"(?:\w{3,4})+").is_match("000"));
    assert_eq!(RegularSet::a_text_of("x|yz").as_deref(), Some("x"));
    assert_eq!(RegularSet::a_text_of("(a)(?:b)?c*").as_deref(), Some("a"));
    assert_eq!(RegularSet::a_text_of(r"a\bb").as_deref(), Some("ab"));
    assert!(!matcher(r"a\bb").is_match("ab"));
    assert_eq!(RegularSet::a_text_of("[é-ü]").as_deref(), Some("é"));
    let counted = |count: usize| RegularSet::a_text_of(&format!("a{{{count}}}"));
    assert_eq!(
        counted(WITNESS_BYTES).map(|text| text.len()),
        Some(WITNESS_BYTES)
    );
    assert_eq!(counted(WITNESS_BYTES + 1), None);
    assert_eq!(RegularSet::a_text_of("a)|(b"), None);
}

/// One word is read of a pattern whose table is refused, and none by a pattern that does not
/// parse alone. A word declines where the states over its length pass [`LENGTH_STEPS`], and
/// no table of the pattern is built by reading it.
#[test]
fn a_matcher_reads_one_word_of_a_pattern_past_its_table() {
    let past = "x.*e.{16}";
    let read = RegularSet::matcher(past).expect("its automaton is small");
    assert_eq!(read.holds(b"code"), Some(false));
    assert_eq!(read.holds(b"xxe0123456789abcdef"), Some(true));
    assert_eq!(read.holds(b"xxe0123456789abcde"), Some(false));
    assert!(RegularSet::held(past).is_none());
    assert!(RegularSet::pattern(past, Alphabet::Text).is_none());
    assert!(RegularSet::held(past).is_none(), "a refusal is no table");
    assert!(RegularSet::matcher("a)|(b").is_none());

    // Eight states, so a word of 32,767 letters passes the bound exactly.
    let few = "yyy*";
    let small = RegularSet::matcher(few).expect("three letters compile");
    let states = small.automaton.get_nfa().states().len();
    let most = LENGTH_STEPS / states - 1;
    assert_eq!(states * (most + 1), LENGTH_STEPS);
    assert_eq!(small.holds(&vec![b'y'; most]), Some(true));
    assert_eq!(small.holds(&vec![b'y'; most + 1]), None);
    assert!(RegularSet::held(few).is_none());
    let table = RegularSet::pattern(few, Alphabet::Text);
    assert!(table.is_some() && RegularSet::held(few) == table);
}

/// The words `pattern` lists, in the order it writes them.
fn listed(pattern: &str) -> Option<Vec<Box<str>>> {
    let parsed = regex_syntax::parse(pattern).expect("a pattern");
    crate::words_listed(&parsed, pattern.len())
}

/// A pattern lists its words where they are few beside its text: every branch of an
/// alternation, every character of a class, every count of a repetition, and a part of no
/// word none, however often it repeats. `^` before everything and `$` after it hold of the
/// whole text, and what may be empty outside them is; any other assertion lists nothing,
/// and so does a repetition without end.
#[test]
fn a_pattern_lists_its_words() {
    for (pattern, words) in [
        ("", Some(&[""][..])),
        ("^$", Some(&[""])),
        ("^(?:circle|abcdef)$", Some(&["circle", "abcdef"])),
        (
            "(?s:.*)(?:^(circle|abcdef)$)(?s:.*)",
            Some(&["circle", "abcdef"]),
        ),
        ("a?b*^c$d*", Some(&["c"])),
        ("(?s:.*)^", Some(&[""])),
        ("(?s:.*)(?:circle)(?s:.*)", None),
        ("(?s:.*)(?:^circle)(?s:.*)", None),
        ("(?s:.*)(?:circle$)", None),
        ("a^b", None),
        ("(?s:.+)^b", None),
        (r"\B^b", None),
        ("red|green|red", Some(&["red", "green", "red"])),
        ("a|b|c", Some(&["a", "b", "c"])),
        ("(?:|a)", Some(&["", "a"])),
        ("(?i:ab)", Some(&["AB", "Ab", "aB", "ab"])),
        ("(a|b)c(d|e)", Some(&["acd", "ace", "bcd", "bce"])),
        ("(?:ab|a)(?:c|bc)", Some(&["abc", "abbc", "ac", "abc"])),
        ("https?", Some(&["http", "https"])),
        ("a{2,3}", Some(&["aa", "aaa"])),
        (r"\x{1F600}|é|\.", Some(&[".", "é", "\u{1F600}"])),
        ("(?-u:a)c|b", Some(&["ac", "b"])),
        ("[a&&b]", Some(&[])),
        ("a[a&&b]|c", Some(&["c"])),
        ("[a&&b]{0,4000000000}", Some(&[""])),
        ("[a&&b]{2,4000000000}", Some(&[])),
        ("(?:|[a&&b]){4000000000}", None),
        ("a+", None),
        (r"a\bb", None),
        ("^a|b$", None),
        ("(?m)^a", None),
        ("a$$", None),
        ("[^a]", None),
        ("[a-z]{2}", None),
    ] {
        let read = listed(pattern);
        let read = read
            .as_ref()
            .map(|words| words.iter().map(AsRef::as_ref).collect());
        assert_eq!(read, words.map(<[&str]>::to_vec), "{pattern}");
    }
}

/// A list is written in [`LISTED_PER_BYTE`] bytes for each byte of the text and one byte
/// more of it, forty here. A character costs its byte and one as a word of its class, and
/// both again behind what stands before the class, so ten are listed and eleven are not. A
/// repetition writes each count up to its most and none past it: `a{6}` takes 36 bytes, and a
/// seventh count would pass the forty. A literal costs as a character does: one of sixteen
/// behind another takes 39, and one of seventeen 41.
#[test]
fn a_list_is_written_in_the_bytes_its_text_allows() {
    let listed = |pattern: &str| {
        let parsed = regex_syntax::parse(pattern).expect("a pattern");
        crate::words_listed(&parsed, 4).map(|words| words.len())
    };
    assert_eq!((4 + 1) * super::LISTED_PER_BYTE, 40);
    assert_eq!(listed("[0-9]"), Some(10));
    assert_eq!(listed("[0-:]"), None);
    assert_eq!(listed("a{6}"), Some(1));
    assert_eq!(listed("a{7}"), None);
    assert_eq!(listed(&format!("(a){}", "b".repeat(16))), Some(1));
    assert_eq!(listed(&format!("(a){}", "b".repeat(17))), None);
}

proptest! {
    /// The words a pattern lists are its language's: a table built of the pattern holds
    /// them and no other.
    #[test]
    fn a_pattern_lists_the_words_of_its_language(
        parts in proptest::collection::vec(proptest::sample::select(vec![
            "", "a", "ab", "é", "[ab]", "(?:a|bc)", "(?:|b)", "b?", "(?:ab){1,2}", "[a&&b]", "(a|(b|c))", "a*", "^", "$",
            "(?s:.*)", "(?s:.*)^", "$(?s:.*)", "^(?:a|bc)$",
        ]), 0..5),
        or in proptest::sample::select(vec!["", "|"]),
    ) {
        let pattern = parts.join(or);
        if let Some(words) = listed(&pattern) {
            let mut words: Vec<_> = words.iter().map(|word| word.as_bytes().to_vec()).collect();
            let mut held = language(&pattern).words(4096).expect("a list is finite");
            words.sort_unstable();
            words.dedup();
            held.sort_unstable();
            prop_assert_eq!(words, held);
        }
    }

    /// The table built of a pattern's words is the one its text determinizes to, and a
    /// pattern of words is inside another where its words are among the other's.
    #[test]
    fn a_table_of_the_words_is_the_table_of_the_pattern(
        ours in proptest::collection::vec("[ab]{0,3}|é", 0..12),
        theirs in proptest::collection::vec("[ab]{0,3}|é", 0..12),
    ) {
        let spelled = |words: &[String]| match words {
            [] => "[a&&b]".to_owned(),
            words => format!("^(?:{})$", words.join("|")),
        };
        let (narrow, wide) = (spelled(&ours), spelled(&theirs));
        prop_assert!(listed(&narrow).is_some());
        let determinized = RegularSet::compile(&format!("({narrow})"), true);
        prop_assert_eq!(Some(language(&narrow)), determinized);
        let is_inside = ours.iter().all(|word| theirs.contains(word));
        let outside = language(&narrow).intersect(&language(&wide).complement());
        prop_assert_eq!(outside.map(|set| set.is_empty()), Some(is_inside));
    }

    /// An alternation of words lists every one, however many it holds and
    /// whatever they share.
    #[test]
    fn an_alternation_of_words_lists_each(
        words in proptest::collection::vec("[ab.|é\u{1F600}\n]{0,12}", 1..200),
    ) {
        let escaped: Vec<String> = words.iter().map(|word| regex_syntax::escape(word)).collect();
        let pattern = format!("^(?:{})$", escaped.join("|"));
        let mut read = listed(&pattern).expect("an alternation of words lists them");
        let mut words: Vec<Box<str>> = words.into_iter().map(Into::into).collect();
        for list in [&mut read, &mut words] {
            list.sort_unstable();
            list.dedup();
        }
        prop_assert_eq!(read, words);
    }
}

/// A pattern's table is kept for every later question, so the table of its words draws on
/// no allowance of the question that first asks for it: one with nothing left builds it,
/// where a union of as many constants is refused.
#[test]
fn a_table_of_the_words_is_built_past_the_allowance() {
    let mut words: Vec<String> = (1..500_u64)
        .map(|word| format!("{:x}", word * 0x9e37_79b9))
        .collect();
    words.sort_unstable();
    let pattern = words.join("|");
    let each: Vec<Vec<u8>> = words.iter().map(|word| word.as_bytes().to_vec()).collect();
    let (built, beside) = crate::descr::budget::under(0, || {
        let built = RegularSet::pattern(&pattern, Alphabet::Text);
        (built, RegularSet::of_words(&each))
    });
    assert!(beside.is_none(), "a table of these words is charged for");
    let built = built.expect("a pattern's table is not");
    assert!(each.iter().all(|word| built.holds(word)) && !built.holds(b"9"));
}

/// A word is written where the pattern is sure to match it: `^` before everything and
/// `$` after it hold of the whole text, and any other assertion, a class of no
/// character, a pattern that does not parse and a word past the bound write none. No
/// table is built for one.
#[test]
fn a_word_is_written_where_the_pattern_is_sure_to_match_it() {
    let (full, over) = ("a".repeat(4096), "a{4097}");
    for (pattern, word) in [
        ("", Some("")),
        ("^", Some("")),
        ("$", Some("")),
        ("^$", Some("")),
        ("^[a-z]{2,}$", Some("aa")),
        ("^é+", Some("é")),
        ("a|bcd$", None),
        ("x|yz", Some("x")),
        ("$^", None),
        ("^^a", None),
        ("a$$", None),
        ("(?:^a)", Some("a")),
        ("(^a)b", None),
        (r"a\b", None),
        (r"\ba", None),
        ("(?m)^a", None),
        ("[a&&b]", None),
        ("a)|(b", None),
        ("a{4096}", Some(full.as_str())),
        (over, None),
    ] {
        for _ in 0..2 {
            assert_eq!(
                RegularSet::word_written(pattern).as_deref(),
                word,
                "{pattern}"
            );
        }
    }
    COMPILED.with_borrow(|memo| {
        assert!(memo.utf8.is_empty() && memo.raw.is_empty());
        assert_eq!(memo.written.len(), 20);
    });
}

/// The WTF-8 spelling of `points`, a lone surrogate spelled the way the
/// three-byte form spells every other code point.
fn wtf8(points: &[u32]) -> Vec<u8> {
    // Every value handed over is masked to a byte first.
    let byte = |value: u32| u8::try_from(value & 0xFF).unwrap_or(0);
    let mut bytes = Vec::new();
    for &point in points {
        match point {
            0..=0x7F => bytes.push(byte(point)),
            0x80..=0x7FF => bytes.extend([0xC0 | byte(point >> 6), 0x80 | byte(point & 0x3F)]),
            0x800..=0xFFFF => bytes.extend([
                0xE0 | byte(point >> 12),
                0x80 | byte((point >> 6) & 0x3F),
                0x80 | byte(point & 0x3F),
            ]),
            _ => bytes.extend([
                0xF0 | byte(point >> 18),
                0x80 | byte((point >> 12) & 0x3F),
                0x80 | byte((point >> 6) & 0x3F),
                0x80 | byte(point & 0x3F),
            ]),
        }
    }
    bytes
}

proptest! {
    // THEORY: a-refinement-narrows-its-base
    /// A word ordered against a bound is in the language exactly where Python
    /// orders the two that way: `bytes` byte by byte, and `str` code point by
    /// code point, a lone surrogate among them, a prefix before what extends
    /// it.
    #[test]
    fn an_ordered_language_holds_the_words_python_orders_so(
        bound in proptest::collection::vec(proptest::sample::select(vec![0u32, 0x61, 0x62, 0xE9, 0xD7FF, 0xD800, 0xE000, 0x1F600]), 0..4),
        word in proptest::collection::vec(proptest::sample::select(vec![0u32, 0x61, 0x62, 0xE9, 0xD7FF, 0xD800, 0xE000, 0x1F600]), 0..5),
        above in any::<bool>(),
        inclusive in any::<bool>(),
    ) {
        let ordered = |held: core::cmp::Ordering| match (above, inclusive) {
            (true, true) => held.is_ge(),
            (true, false) => held.is_gt(),
            (false, true) => held.is_le(),
            (false, false) => held.is_lt(),
        };
        let text = RegularSet::ordered(&wtf8(&bound), above, inclusive, Alphabet::Text).unwrap();
        prop_assert_eq!(text.holds(&wtf8(&word)), ordered(word.cmp(&bound)));
        let narrow = |points: &[u32]| {
            points
                .iter()
                .map(|point| u8::try_from(point & 0xFF).unwrap_or(0))
                .collect::<Vec<u8>>()
        };
        let bytes = RegularSet::ordered(&narrow(&bound), above, inclusive, Alphabet::Bytes).unwrap();
        prop_assert_eq!(bytes.holds(&narrow(&word)), ordered(narrow(&word).cmp(&narrow(&bound))));
    }
}

/// The words short of a bound are the kind's words short of it: no byte
/// string that is no `str` is in the text language.
#[test]
fn an_ordered_text_language_holds_no_word_a_str_cannot_spell() {
    let below = RegularSet::ordered(b"b", false, false, Alphabet::Text).unwrap();
    assert!(below.holds(b"a"));
    assert!(!below.holds(&[0xFF]), "a byte no str spells");
    assert!(
        !below.holds(&[0x61, 0x80]),
        "a continuation with nothing before it"
    );
}

/// A product of two tables is built once while the memo holds it, whichever
/// order the two are asked in.
///
/// The memo's whole claim: asked again, a meet or a join hands back the table
/// it built, and since meet and join commute the pair in the other order is
/// the same entry. The language is the one a fresh product builds.
#[test]
fn a_product_of_two_tables_is_built_once() {
    let a = language("a+b*");
    let b = language("[ab]{2,5}");
    let met = a.intersect(&b).expect("a small product");
    let again = b.intersect(&a).expect("a small product");
    assert!(
        Arc::ptr_eq(&met.dfa, &again.dfa),
        "the second meet built a table"
    );
    assert!(met.holds(b"ab") && met.holds(b"aab") && !met.holds(b"a") && !met.holds(b"ba"));
    let joined = a.union(&b).expect("a small product");
    assert!(
        !Arc::ptr_eq(&joined.dfa, &met.dfa),
        "a join is not the meet"
    );
    assert!(Arc::ptr_eq(
        &joined.dfa,
        &b.union(&a).expect("a small product").dfa
    ));
    assert!(joined.holds(b"ba") && joined.holds(b"a"));
}

/// A table's lengths over text are read once and are no part of what it is: read or not, it
/// is equal to another of its language, in order and in hash, and its lengths in bytes are
/// read apart from those in characters.
#[test]
fn a_tables_lengths_are_no_part_of_its_language() {
    use std::hash::BuildHasher;
    let hash = |set: &RegularSet| rustc_hash::FxBuildHasher.hash_one(&*set.dfa);
    let set = language("é{2,3}");
    let unread = RegularSet {
        dfa: Arc::new((*set.dfa).clone()),
    };
    let within = |least, most| Some(super::Lengths { least, most });
    for _ in 0..2 {
        assert_eq!(set.lengths(Alphabet::Text), within(2, Some(3)));
        assert_eq!(set.lengths(Alphabet::Bytes), within(4, Some(6)));
    }
    assert!(set.dfa.text_lengths.0.get().is_some() && unread.dfa.text_lengths.0.get().is_none());
    assert_eq!(set, unread);
    assert_eq!(set.dfa.cmp(&unread.dfa), std::cmp::Ordering::Equal);
    let (read, anew) = (&set.dfa.text_lengths, &unread.dfa.text_lengths);
    assert_eq!(read.partial_cmp(anew), Some(std::cmp::Ordering::Equal));
    assert_eq!(hash(&set), hash(&unread));
}

/// A language two products reach is one table, so a product built on it is found again
/// whichever way it was reached.
#[test]
fn a_language_two_products_reach_is_one_table() {
    let [a, b, c] = ["a+b*", "[ab]{2,5}", "ba|c"].map(language);
    let join = |x: &RegularSet, y: &RegularSet| x.union(y).expect("a small product");
    let (first, last) = (join(&join(&a, &b), &c), join(&a, &join(&b, &c)));
    assert!(Arc::ptr_eq(&first.dfa, &last.dfa));
}

/// The product memo holds no more than [`COMPILED_BYTES`], as the language
/// memo does: a product that fills it exactly is kept beside what it holds,
/// the next one starts it over, and one heavier than the bound alone is not
/// kept at all. A table two products hold is weighed once.
#[test]
fn the_product_memo_starts_over_at_its_bound() {
    let mut memo = Products::default();
    let keep = |memo: &mut Products, at: usize, weights: &[(usize, usize)]| {
        let product = Product {
            _tables: [Arc::new(Dfa::empty()), Arc::new(Dfa::empty())],
            built: None,
        };
        memo.keep_weighing((at, at, false), product, weights);
        (memo.held, memo.built.len())
    };
    assert_eq!(
        keep(&mut memo, 1, &[(10, COMPILED_BYTES - 2), (11, 1)]),
        (COMPILED_BYTES - 1, 1)
    );
    assert_eq!(
        keep(&mut memo, 2, &[(11, 1), (12, 1)]),
        (COMPILED_BYTES, 2),
        "the table both hold is weighed once"
    );
    assert_eq!(keep(&mut memo, 3, &[(10, COMPILED_BYTES - 2)]).1, 3);
    assert_eq!(
        keep(&mut memo, 4, &[(11, 1), (13, 1)]),
        (2, 1),
        "started over, the memo weighs every table of the product"
    );
    assert_eq!(
        keep(&mut memo, 5, &[(14, COMPILED_BYTES)]),
        (COMPILED_BYTES, 1),
        "a product as heavy as the bound is kept alone"
    );
    assert_eq!(
        keep(&mut memo, 6, &[(15, COMPILED_BYTES + 1)]).1,
        0,
        "a heavier one is not kept"
    );
}

/// What a product weighs is its tables' bytes, a table it holds twice once.
#[test]
fn a_product_weighs_its_tables() {
    let [a, b] = ["a+b*", "[ab]{2,5}"].map(|pattern| language(pattern).dfa);
    let mut memo = Products::default();
    memo.keep(
        (0, 0, true),
        [Arc::clone(&a), Arc::clone(&a)],
        Some(Arc::clone(&a)),
    );
    assert_eq!(memo.held, a.bytes());
    memo.keep((0, 1, true), [Arc::clone(&a), Arc::clone(&b)], None);
    assert_eq!(memo.held, a.bytes() + b.bytes());
}

proptest! {
    // THEORY: one-language-one-table
    /// The table of a list of words is the join of a table a word, state for state.
    #[test]
    fn a_table_of_words_is_the_join_of_each(
        mut words in proptest::collection::vec(
            proptest::collection::vec(proptest::sample::select(b"abc\xC3\xA9".to_vec()), 0..6),
            0..9,
        ),
    ) {
        words.sort();
        let joined = words.iter().fold(RegularSet::empty(), |set, word| {
            set.union(&one_word(word)).expect("a few short words")
        });
        prop_assert_eq!(RegularSet::of_words(&words), Some(joined));
    }
}

/// A list of words fits the states its own table has, the sink among them, whatever the
/// words' lengths sum to: the longest word one table holds is the longest [`RegularSet::word`]
/// builds, and words that end alike share the states they end in.
#[test]
fn a_table_of_words_is_bounded_by_its_states() {
    let word = |length: usize, first: u8| {
        let mut word = vec![b'z'; length];
        word[0] = first;
        word
    };
    let fits = |words: &[Vec<u8>]| RegularSet::of_words(words).is_some();
    let longest = MAX_STATES - 2;
    assert!(fits(&[word(longest, b'a')]) && !fits(&[word(longest + 1, b'a')]));
    assert_eq!(
        RegularSet::of_words(&[word(longest, b'a')]),
        RegularSet::word(&word(longest, b'a'))
    );
    let alike: Vec<Vec<u8>> = (b'a'..=b'y').map(|first| word(longest, first)).collect();
    assert!(fits(&alike), "every word's end is one chain");
    let apart = [
        word(longest, b'a'),
        [word(longest, b'b'), vec![b'y']].concat(),
    ];
    assert!(!fits(&apart));
    // A build is charged its table, as one of a product is.
    let many = [vec![b'a'; 300], vec![b'b'; 300]];
    let within = |units| {
        let _allowance = crate::descr::budget::armed(units);
        fits(&many)
    };
    assert!(within(1 << 20) && !within(0));
}

/// A complement, a word and an order bound built again are handed the table
/// the first build got, so a product with one of them is found again.
///
/// The handle memo's whole claim, read through the memo it serves: the three
/// are built anew on every ask, and the product memo finds a product by the
/// addresses of its two tables. A different language is a different table.
#[test]
fn a_table_built_again_is_handed_the_first_ones_handle() {
    let a = language("a+b*");
    let first = a.complement();
    let again = a.complement();
    assert!(
        Arc::ptr_eq(&first.dfa, &again.dfa),
        "a complement built again is a second table"
    );
    let b = language("[ab]{2,5}");
    let met = first.intersect(&b).expect("a small product");
    assert!(
        Arc::ptr_eq(&met.dfa, &again.intersect(&b).expect("a small product").dfa),
        "the product with the complement was built again"
    );
    let word = |text: &[u8]| RegularSet::word(text).expect("a short word");
    assert!(Arc::ptr_eq(&word(b"abc").dfa, &word(b"abc").dfa));
    assert!(!Arc::ptr_eq(&word(b"abc").dfa, &word(b"abd").dfa));
    let below = |bound: &[u8]| {
        RegularSet::ordered(bound, false, true, Alphabet::Text).expect("a short bound")
    };
    assert!(Arc::ptr_eq(&below(b"b").dfa, &below(b"b").dfa));
    assert!(below(b"b").holds(b"a") && !below(b"b").holds(b"c"));
}

/// The handle memo holds no more than [`COMPILED_BYTES`], as the other two
/// do: a table that fills it exactly is kept beside what it holds, the next
/// one starts it over, and one heavier than the bound alone is not kept at
/// all.
#[test]
fn the_handle_memo_starts_over_at_its_bound() {
    let table = |word: &[u8]| Arc::new(Dfa::word(word));
    let mut memo = Handles::default();
    memo.keep(table(b"a"), COMPILED_BYTES - 1);
    memo.keep(table(b"b"), 1);
    assert_eq!(memo.held, COMPILED_BYTES);
    assert_eq!(memo.tables.len(), 2);
    memo.keep(table(b"c"), 1);
    assert_eq!(memo.held, 1);
    assert_eq!(memo.tables.len(), 1);
    memo.keep(table(b"d"), COMPILED_BYTES);
    assert_eq!(
        memo.held, COMPILED_BYTES,
        "a table as heavy as the bound is kept alone"
    );
    memo.keep(table(b"e"), COMPILED_BYTES + 1);
    assert_eq!(memo.held, COMPILED_BYTES, "a heavier one is not kept");
    assert!(!memo.tables.contains(&Dfa::word(b"e")));
}

/// A counted code point or byte, built directly, is the table the pattern
/// compiler builds and minimizes, at every count the compiler can build: the
/// minimal form is unique [DV14, Thm. 1], so the two are one table. Past what
/// the compiler builds, the direct table is held to the state bound alone:
/// seven states a code point and two beside them.
#[test]
fn a_counted_symbol_is_the_table_the_compiler_builds() {
    for alphabet in [Alphabet::Text, Alphabet::Bytes] {
        for count in [0, 1, 2, 3, 7, 40, 255] {
            for at_least in [false, true] {
                let unit = super::code_point(alphabet);
                let pattern = if at_least {
                    format!("{unit}{{{count},}}")
                } else {
                    format!("{unit}{{0,{count}}}")
                };
                // Determinized from the parse rather than compiled through the
                // memo, which keeps a counted table under this very text: read
                // through it, the comparison could be the table with itself.
                let parsed = regex_automata::util::syntax::parse_with(
                    &pattern,
                    &regex_automata::util::syntax::Config::new().utf8(false),
                )
                .expect("the pattern parses");
                let compiled = RegularSet::determinize(&parsed).expect("within the build");
                assert_eq!(
                    *compiled.dfa,
                    Dfa::counted(count, at_least, alphabet),
                    "{pattern}"
                );
            }
        }
    }
    let largest = (MAX_STATES - 2) / 7;
    assert!(RegularSet::at_most(largest, Alphabet::Text).is_some());
    assert!(RegularSet::at_most(largest + 1, Alphabet::Text).is_none());
    assert!(RegularSet::at_least(largest, Alphabet::Text).is_some());
    assert!(RegularSet::at_least(MAX_STATES - 2, Alphabet::Bytes).is_some());
    assert!(RegularSet::at_least(MAX_STATES - 1, Alphabet::Bytes).is_none());
}

/// A counted table is built once a thread and kept under the text the
/// compiler would build it from: asked again, the table is read back.
#[test]
fn a_counted_table_is_kept_under_the_compilers_text() {
    let text = format!("{}{{0,{}}}", super::code_point(Alphabet::Text), 500);
    COMPILED.with_borrow_mut(|memo| memo.raw.remove(text.as_str()));
    let first = RegularSet::at_most(500, Alphabet::Text).expect("within the bound");
    let kept = COMPILED.with_borrow(|memo| memo.raw.get(text.as_str()).cloned());
    let kept = kept.flatten().expect("kept under the compiler's text");
    assert!(Arc::ptr_eq(&kept.dfa, &first.dfa));
    let again = RegularSet::at_most(500, Alphabet::Text).expect("within the bound");
    assert!(Arc::ptr_eq(&again.dfa, &first.dfa));
}

/// A product is charged by its table, and alike where the memo holds it: what a
/// build answers is no function of what the thread asked before it. A small
/// product charges nothing.
#[test]
fn a_product_is_charged_alike_built_or_found() {
    use crate::descr::budget::{TABLE_ENTRIES, under};
    let (word, digit) = (language(r"\w*a\w"), language(r"\w\d\w*"));
    let units = u64::try_from(
        word.intersect(&digit)
            .expect("inside the state bound")
            .dfa
            .transitions
            .len()
            / TABLE_ENTRIES,
    )
    .expect("a table's size");
    assert!(units > 1, "a Unicode class holds a wide table");
    for _ in 0..2 {
        let met = under(units - 1, || word.intersect(&digit));
        assert_eq!(met, None, "one unit short, built or found");
    }
    assert!(under(units, || word.intersect(&digit)).is_some());
    let small = under(0, || language("a*").intersect(&language("a*b?")));
    assert_eq!(small, Some(language("a*")));
}

/// An enumeration's table is built once a thread and charged alike built or found, as a
/// product is, and one past [`MAX_STATES`] is held as the refusal it is.
#[test]
fn an_enumeration_is_charged_alike_built_or_found() {
    use crate::descr::budget::{TABLE_ENTRIES, under};
    let mut words: Vec<Vec<u8>> = (1..300_u64)
        .map(|word| format!("{:x}", word * 0x9e37_79b9).into_bytes())
        .collect();
    words.sort_unstable();
    let built = RegularSet::of_words(&words).expect("inside the state bound");
    let entries = built.dfa.transitions.len() / TABLE_ENTRIES;
    let units = u64::try_from(entries).expect("a table's size");
    assert!(units > 1, "three hundred names hold a wide table");
    let found = under(units, || RegularSet::of_words(&words)).expect("paid for");
    assert!(Arc::ptr_eq(&built.dfa, &found.dfa));
    COMPILED.with_borrow_mut(|memo| memo.enumerated.clear());
    for asked in ["built", "found"] {
        let short = under(units - 1, || RegularSet::of_words(&words));
        assert_eq!(short, None, "one unit short, {asked}");
    }
    let long = [vec![b'a'; MAX_STATES + 1]];
    for _ in 0..2 {
        assert_eq!(RegularSet::of_words(&long), None);
        let held = COMPILED.with_borrow(|memo| memo.enumerated.get(&long[..]).cloned());
        assert_eq!(held, Some(None), "the refusal is held");
    }
}

/// The lengths of a pattern's words, in characters over text: a fixed count, an unbounded tail,
/// a search spelled as a whole match, whose anchors leave both `.*` empty, a letter past ASCII,
/// and a pattern holding no word.
#[test]
fn a_patterns_lengths_are_read_off_its_table() {
    let lengths = |pattern: &str, alphabet| {
        RegularSet::pattern(pattern, alphabet)
            .expect("the pattern builds")
            .lengths(alphabet)
            .map(|lengths| (lengths.least, lengths.most))
    };
    assert_eq!(
        lengths("[a-f0-9]{24}", Alphabet::Text),
        Some((24, Some(24)))
    );
    assert_eq!(lengths(".*-x", Alphabet::Text), Some((2, None)));
    assert_eq!(
        lengths("(?s:.*)(?:^[a-f0-9]{24}$)(?s:.*)", Alphabet::Text),
        Some((24, Some(24)))
    );
    assert_eq!(lengths("é{3}", Alphabet::Text), Some((3, Some(3))));
    assert_eq!(lengths("é{3}", Alphabet::Bytes), Some((6, Some(6))));
    assert_eq!(lengths("a|bc{2,4}", Alphabet::Text), Some((1, Some(5))));
    // Two characters in four bytes against three in three: counted by character.
    assert_eq!(lengths("(?:éé|abc)", Alphabet::Text), Some((2, Some(3))));
    assert_eq!(lengths("(?:éé|abc)", Alphabet::Bytes), Some((3, Some(4))));
    assert_eq!(lengths("[a&&b]", Alphabet::Text), None);
    // A complement holds every byte string but its pattern's words, a lone
    // continuation byte beside a character opening one: counted apart, read as none.
    let complement = language("a").complement();
    assert_eq!(complement.lengths(Alphabet::Text), None);
    assert_eq!(
        complement
            .lengths(Alphabet::Bytes)
            .map(|lengths| lengths.least),
        Some(0)
    );
}

proptest! {
    /// The lengths read off a table are the walk's: the least is the shortest
    /// word the matcher takes of every word over `{a, b}` up to eight letters,
    /// a most is the longest, and no most is a language of infinitely many
    /// words.
    #[test]
    fn a_patterns_lengths_are_the_lengths_of_the_words_it_matches(pattern in ranked_pattern()) {
        let set = language(&pattern);
        let matched: Vec<usize> = (0..=8u32)
            .flat_map(|length| {
                (0..1u32 << length).map(move |bits| {
                    (0..length)
                        .map(|at| if bits >> at & 1 == 1 { 'b' } else { 'a' })
                        .collect::<String>()
                })
            })
            .filter(|word| matcher(&pattern).is_match(word))
            .map(|word| word.len())
            .collect();
        match set.lengths(Alphabet::Text) {
            None => prop_assert!(matched.is_empty() && set.is_empty()),
            Some(lengths) => {
                if lengths.least <= 8 {
                    prop_assert_eq!(matched.iter().copied().min(), Some(lengths.least));
                } else {
                    prop_assert!(matched.is_empty());
                }
                match lengths.most {
                    Some(most) if most <= 8 => {
                        prop_assert_eq!(matched.iter().copied().max(), Some(most));
                    }
                    Some(_) => {}
                    None => prop_assert!(set.words(10_000).is_none()),
                }
            }
        }
    }
}

/// A count of a language's words is proved up to the words it holds: every number where
/// they run without end, and of a finite one no more than the list is read to.
#[test]
fn a_language_holds_as_many_words_as_it_is_counted_to() {
    let holds = |pattern: &str, count| {
        RegularSet::pattern(pattern, Alphabet::Text)
            .unwrap()
            .holds_words(count)
    };
    let most = |pattern: &str| {
        (0..=2 * WORDS_COUNTED)
            .take_while(|&count| holds(pattern, count))
            .count()
            - 1
    };
    assert!(RegularSet::empty().holds_words(0));
    assert!(!RegularSet::empty().holds_words(1));
    assert_eq!(most(""), 1);
    assert_eq!(most("a|bc|bcd"), 3);
    assert_eq!(most("[0-7][0-7]"), WORDS_COUNTED);
    assert_eq!(most("[0-9][0-9]"), WORDS_COUNTED);
    assert!(holds("a*", usize::MAX) && holds("b(ab)+", usize::MAX));
    assert!(!holds(".", usize::MAX));
}

/// The states the empty word leads to are the start and those a run of bytes
/// counting no character leads on to. The complement of the one-character
/// texts holds the words that open on a continuation byte, which counts none,
/// so its start reaches a live state past one.
#[test]
fn the_empty_word_leads_past_the_bytes_that_count_nothing() {
    let outside = language("(?s:.)").complement();
    let live = outside.dfa.live_states().expect("a live start");
    let mut layers = outside
        .dfa
        .layers(&live, true)
        .expect("each class counts its bytes alike");
    let start = layers.start().expect("within the bound");
    assert_eq!(start.first(), Some(&0));
    assert!(start.len() > 1, "{start:?}");
}

/// A word of a length is searched for in characters over text: `é|abc` holds
/// texts of one character and of three, and none of two, though `é` is two
/// bytes long.
#[test]
fn a_word_of_a_length_counts_characters_over_text() {
    let words = language("é|abc");
    assert_eq!(
        words.a_word_of_length(2, Some(2), Alphabet::Text),
        Verdict::Empty
    );
    assert_eq!(
        words.a_word_of_length(3, Some(3), Alphabet::Text),
        Verdict::Inhabited
    );
}

/// The lengths a search reads repeat once the states they lead to do, and the
/// search moves on by the period between them, which the states met first need
/// not stand in: after `a`, `ab(cd)*` is never again where it was, and its
/// lengths repeat every two from the third. A word of a million characters is
/// read so in a few lengths, which a search reading each one would decline past
/// its bound.
#[test]
fn a_search_for_a_length_moves_on_by_a_period_met_after_its_start() {
    let words = language("ab(?:cd)*");
    assert_eq!(
        words.a_word_of_length(1_000_000, Some(1_000_000), Alphabet::Text),
        Verdict::Inhabited
    );
    assert_eq!(
        words.a_word_of_length(999_999, Some(999_999), Alphabet::Text),
        Verdict::Empty
    );
}
/// Where a set's lengths grow without end and the bounds admit as many lengths
/// as its table has states, a word lies between them, and no search is asked:
/// the states the lengths lead to may repeat only after the least common
/// multiple of the cycles they stand in, here of the primes to nineteen,
/// 9,699,690, which is past the bound a search reads.
#[test]
fn a_word_lies_between_bounds_as_wide_as_the_table() {
    let cycles = language(
        "a(?:x{2})*|b(?:x{3})*|c(?:x{5})*|d(?:x{7})*|e(?:x{11})*|f(?:x{13})*|g(?:x{17})*|h(?:x{19})*",
    );
    assert_eq!(
        cycles.a_word_of_length(10_000_000, Some(10_000_100), Alphabet::Text),
        Verdict::Inhabited
    );
    assert_eq!(
        cycles.dfa.a_word_in(10_000_000, 10_000_100, true),
        Verdict::Unknown
    );
}

/// The crate's guess at a text of a pattern is the regular set's: a class at
/// its first character and each repetition at its least.
#[test]
fn the_crates_guess_at_a_text_is_the_regular_sets() {
    assert_eq!(crate::a_text_of(r"(?:\w{3,4})+").as_deref(), Some("000"));
    assert_eq!(crate::a_text_of("(a)(?:b)?c*").as_deref(), Some("a"));
    assert_eq!(crate::a_text_of("(unclosed"), None);
}

/// The crate's texts of a pattern are the words it lists, in order and once each, and
/// none where it lists no words.
#[test]
fn the_crates_texts_of_a_pattern_are_the_words_it_lists() {
    let texts = crate::every_text_of("^(?:red|é|green|red)$");
    assert_eq!(texts, Some(["green", "red", "é"].map(str::to_owned).into()));
    assert_eq!(crate::every_text_of("[a-z]+"), None);
}

/// The words of a pattern are read off its text once, those of one that lists none too.
#[test]
fn the_words_a_pattern_lists_are_kept_by_the_pattern() {
    let words = |pattern: &str| RegularSet::listed(pattern).map(|words| words.to_vec());
    let of_two = || Some(vec![b"a".to_vec(), b"b".to_vec()]);
    assert_eq!((words("b|a"), words("[a-z]+")), (of_two(), None));
    COMPILED.with_borrow_mut(|memo| {
        assert_eq!(memo.listed.get("[a-z]+"), Some(&None));
        memo.listed.insert("b|a".into(), None);
    });
    assert_eq!(words("b|a"), None, "what is held is read back");
}
