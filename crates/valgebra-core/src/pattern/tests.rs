use std::fmt::Write as _;

use proptest::prelude::*;
use regex_syntax::hir::{Class, Hir, HirKind};

use super::parsed_pattern;

/// Characters about the surrogates and far from them.
const NEAR: [char; 9] = [
    '\0',
    'a',
    '\u{D7FE}',
    '\u{D7FF}',
    '\u{E000}',
    '\u{E001}',
    '\u{FFFD}',
    '\u{1F600}',
    '\u{10FFFF}',
];

/// Whether a pattern of one class holds `c`.
fn holds(pattern: &str, c: char) -> bool {
    match parsed_pattern(pattern, true).map(Hir::into_kind) {
        Ok(HirKind::Class(Class::Unicode(class))) => class
            .iter()
            .any(|range| range.start() <= c && c <= range.end()),
        Ok(HirKind::Literal(text)) => *text.0 == *c.to_string().as_bytes(),
        read => panic!("{pattern} reads as {read:?}"),
    }
}

#[test]
fn a_negated_class_leaves_out_both_sides_of_the_surrogates() {
    for class in [
        r"\x{D7FF}\x{E000}",
        r"\x{0}-\x{D7FF}\x{E000}-\x{10FFFE}",
        r"\x{E000}-\x{FFFD}\t\n\r\x20-\x{D7FF}\x{10000}-\x{10FFFF}",
        r"\p{Cn}\p{Co}",
        "\u{D7FF}\u{E000}",
        r"\D\x{D7FF}\x{E000}",
    ] {
        for c in NEAR {
            let (held, left) = (format!("[{class}]"), format!("[^{class}]"));
            assert_ne!(holds(&held, c), holds(&left, c), "{class} at {c:?}");
        }
    }
}

/// The day the crate reads the class right, this fails, and `parsed_pattern` goes.
#[test]
fn the_parser_alone_keeps_the_characters_the_class_leaves_out() {
    let class = r"[^\x{D7FF}\x{E000}]";
    let read = regex_syntax::Parser::new().parse(class).unwrap();
    let HirKind::Class(Class::Unicode(read)) = read.into_kind() else {
        panic!("{class} is a class")
    };
    let kept = read
        .iter()
        .any(|range| range.start() == '\u{D7FF}' && range.end() == '\u{E000}');
    assert!(kept, "{read:?}");
}

#[test]
fn a_class_of_every_character_negated_holds_none() {
    let every = r"[^\x{0}-\x{D7FF}\x{E000}-\x{10FFFF}]";
    assert_eq!(parsed_pattern(every, true).unwrap(), Hir::fail());
}

#[test]
fn a_negated_class_is_read_so_wherever_it_stands() {
    let class = r"[^\x{D7FF}\x{E000}]";
    let written = r"[^\x{D7FF}-\x{E000}]";
    for around in [
        "x@y",
        "@|yz",
        "(@)",
        "(?:@)+",
        "(?:x|(?:y@{2,3})?)*",
        "(?i)@",
        "@[a]@",
    ] {
        let [read, expected] = [class, written].map(|one| {
            let pattern = around.replace('@', one);
            parsed_pattern(&pattern, true).unwrap()
        });
        assert_eq!(read, expected, "{around}");
    }
}

#[test]
fn every_other_pattern_is_read_as_the_parser_reads_it() {
    for pattern in [
        r"[^a]",
        r"[^\x{D7FF}]",
        r"[^\x{E000}]",
        r"[^\W\d]+x",
        r"[^\x{D7FF}-\x{E000}]",
        r"[^\x{D7FF}a][\x{E000}b]",
        r"[\x{D7FF}\x{E000}]",
        r"[^/]*(?:a|b)$",
        "",
    ] {
        let parsed = regex_syntax::Parser::new().parse(pattern).unwrap();
        assert_eq!(parsed_pattern(pattern, true).unwrap(), parsed, "{pattern}");
    }
    for pattern in ["[^", r"[^\p{Nothing}]", r"(?-u)[^a]", "(", r"[^b-a]"] {
        let refused = regex_syntax::Parser::new().parse(pattern).unwrap_err();
        assert_eq!(*parsed_pattern(pattern, true).unwrap_err(), refused);
    }
    let bytes = r"(?-u)[^a]\xFF";
    let mut parser = regex_syntax::ParserBuilder::new().utf8(false).build();
    let parsed = parser.parse(bytes).unwrap();
    assert_eq!(parsed_pattern(bytes, false).unwrap(), parsed);
}

proptest! {
    /// A class and its negation part the characters between them.
    #[test]
    fn a_class_and_its_negation_part_every_character(
        ranges in prop::collection::vec((0..NEAR.len(), 0..NEAR.len()), 1..5),
    ) {
        let mut class = String::new();
        for &(one, other) in &ranges {
            let [low, high] = [one.min(other), one.max(other)].map(|at| u32::from(NEAR[at]));
            write!(class, "\\x{{{low:X}}}-\\x{{{high:X}}}").unwrap();
        }
        for c in NEAR {
            let listed = ranges.iter().any(|&(one, other)| {
                (NEAR[one.min(other)]..=NEAR[one.max(other)]).contains(&c)
            });
            let left = format!("[^{class}]");
            let holds_it = parsed_pattern(&left, true).unwrap() != Hir::fail() && holds(&left, c);
            prop_assert_eq!(holds(&format!("[{class}]"), c), listed);
            prop_assert_eq!(holds_it, !listed);
        }
    }
}
