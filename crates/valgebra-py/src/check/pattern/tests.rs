use super::*;

/// The parts every pattern below is three of: ends and what may stand beside them,
/// a class each way it is spelled, and parts that look at the text around them.
const PARTS: [&str; 21] = [
    "",
    "(?s:.*)",
    "(?s:.)?",
    "(?s:.*?)",
    "(?s:.+)",
    ".*",
    "^",
    "$",
    "(?m:^)",
    r"\b",
    "a",
    "a*",
    "[ab]+",
    "([^a]){2}",
    "(?:a|[b-é])*",
    "(?:a|b?)",
    "(?:^a|b$)",
    "(?-u:[a-c]){1,2}",
    "é?",
    r"(?-u:\B)",
    r"(?:(?-u:\B)|é)",
];

/// Texts that tell those patterns apart: each side of every class and count, a
/// newline, a word's edge, and a character past ASCII at either end and between two
/// letters, where a byte boundary holds inside it and nowhere beside it.
const TEXTS: [&str; 24] = [
    "", "a", "b", "c", "é", "ŵ", "\n", "\0", " ", "aa", "ab", "ba", "bb", "aé", "éa", "éé", "a\n",
    "\na", "a b", "abc", "ab\nba", "baéab", "aéa", "aéb1",
];

/// A program matches a text where `regex` matches the whole of it: dropping the any
/// text at an end, and the parts that read nothing beside it, keeps the language.
#[test]
fn a_program_matches_the_language_its_pattern_is_written_as() {
    for first in PARTS {
        for second in PARTS {
            for third in PARTS {
                let pattern = format!("{first}{second}{third}");
                let anchored = regex::Regex::new(&format!(r"\A(?:{pattern})\z"));
                let reference = anchored.expect("the parts are patterns");
                let program = compile_pattern(&pattern).expect("the parts are patterns");
                for text in TEXTS {
                    assert_eq!(
                        program.is_match(text),
                        reference.is_match(text),
                        "{pattern:?} of {text:?}, read as {program:?}"
                    );
                }
            }
        }
    }
}

/// How a program reads: `every` text, a `table` alone, a `table+engine` where the
/// class holds a character past ASCII, or the `engine`.
fn read(pattern: &str) -> &'static str {
    match compile_pattern(pattern).expect("a pattern") {
        Regex::Plain(Plain::Every) => "every",
        Regex::Plain(Plain::Class(class)) if class.beyond.is_some() => "table+engine",
        Regex::Plain(Plain::Class(_)) => "table",
        Regex::Plain(Plain::Words(_)) => "words",
        Regex::Plain(Plain::Leftmost(_)) => "leftmost",
        Regex::Engine(_) => "engine",
    }
}

/// One class repeated is a table in each spelling of it, and a pattern that says
/// nothing of a text reads none.
#[test]
fn a_pattern_is_read_by_the_cheapest_program_of_its_language() {
    for (pattern, expected) in [
        ("[a-z0-9-]+", "table"),
        ("^[a-z0-9-]+$", "table"),
        ("(?s:.*)(?:^[a-f0-9]{24}$)(?s:.*)", "table"),
        ("([a-z]|_|[0-9])*", "table"),
        ("((x))+", "table"),
        ("([a-z0-9-]+)", "table"),
        ("[a-z]", "table"),
        (r"(?-u)\w{3}", "table"),
        (".+", "table+engine"),
        (r"\d{4}", "table+engine"),
        ("(?s:.*)", "every"),
        ("(?s:.*)(?:[a-z]*)(?s:.*)", "every"),
        ("(?s:.*)(?:^[a-z]*)(?s:.*)", "every"),
        ("(?s:.*)(?:[a-z]*$)(?s:.*)", "every"),
        ("", "words"),
        ("ab", "words"),
        ("^(?:red|green)$", "words"),
        ("(?s:.*)(?:^(red|green)$)(?s:.*)", "words"),
        ("(?s:.*)(?:red|green)(?s:.*)", "engine"),
        (r"(?s:.*)(?:(?-u:\B)|é)(?s:.*)", "leftmost"),
        (r"(?s:.*)(?-u:\B)é(?s:.*)", "engine"),
        (r"(?s:.*)(?:(?-u:\B)|é)", "engine"),
        (r"(?:(?-u:\B)|é)(?s:.*)", "engine"),
        ("https?", "words"),
        ("[éü]", "words"),
        ("[a-c]", "table"),
        (r"ab\b", "engine"),
        ("[a-z][0-9]", "engine"),
        ("(?:[a-z]{2})*", "engine"),
        (r"\b[a-z]+", "engine"),
        ("(?s:.*)(?:[a-z]+)(?s:.*)", "engine"),
        ("(?s:.*)[a-z]+", "engine"),
        ("(?s:.+)", "engine"),
        ("(?s:.*)()(?s:.*)", "every"),
        ("[a-z]+(?s:.*)", "engine"),
    ] {
        assert_eq!(read(pattern), expected, "{pattern}");
    }
}

/// A repeated class reads no further than its most, and leaves a character past
/// ASCII to the engine only where the class holds one.
#[test]
fn a_repeated_class_holds_its_counts_and_its_characters() {
    for (pattern, held, refused) in [
        (
            "[a-c]{2,4}",
            &["ab", "abca"][..],
            &["a", "abcab", "abd", "é", "abé", "abcaé"][..],
        ),
        ("[a-c]{2,}", &["ab", "abcabcabc"], &["", "a", "abx"]),
        (
            "[a-cé]{2,3}",
            &["aé", "éé", "ééé"],
            &["é", "éééé", "aéx", "aéŵ"],
        ),
        (
            "[^a]{1,2}",
            &["é", "\n", "\0\x7f", "ŵé"],
            &["", "a", "éa", "ŵéŵ"],
        ),
    ] {
        let program = compile_pattern(pattern).expect("a pattern");
        for text in held {
            assert!(program.is_match(text), "{pattern} of {text}");
        }
        for text in refused {
            assert!(!program.is_match(text), "{pattern} of {text}");
        }
    }
}

/// What a program keeps is its table, its engine or both, which is what a schema's
/// allowance is charged.
#[test]
fn a_program_is_charged_for_what_it_keeps() {
    let kept = |pattern: &str| compile_pattern(pattern).expect("a pattern").memory_usage();
    assert_eq!(kept("(?s:.*)"), 0);
    assert_eq!(kept("[a-z]+"), size_of::<Repeated>());
    assert!(kept(r"\w{1,255}") > 1 << 20);
    assert!(kept("ab+") > 0);
    let Regex::Plain(Plain::Words(words)) = compile_pattern("ab|c").expect("a pattern") else {
        panic!("two words are a table of them");
    };
    assert_eq!(kept("ab|c"), words.capacity() * size_of::<Box<str>>() + 3);
}

/// A program names its words where it holds each: a list of them, and the characters of an
/// ASCII class a text is one of. A class repeated, one past ASCII, every text and an engine
/// name none.
#[test]
fn a_program_names_the_words_it_holds() {
    let named = |pattern: &str| {
        let program = compile_pattern(pattern).expect("a pattern");
        assert_eq!(program.words().is_some(), program.holds_its_words());
        let words = program.words()?;
        let mut words: Vec<String> = words.into_iter().map(Into::into).collect();
        words.sort_unstable();
        Some(words)
    };
    let words = |words: &[&str]| Some(words.iter().map(ToString::to_string).collect::<Vec<_>>());
    assert_eq!(named("^(?:red|green)$"), words(&["green", "red"]));
    assert_eq!(named("x"), words(&["x"]));
    assert_eq!(named("a|c|\\x7f"), words(&["a", "c", "\x7f"]));
    for pattern in [
        "[a-c]{2}",
        "[a-c]{0,1}",
        "[a-c]{1,2}",
        r"\w",
        "(?s:.*)",
        "ab+",
    ] {
        assert_eq!(named(pattern), None, "{pattern}");
    }
}

#[test]
fn compile_pattern_anchors_the_whole_string() {
    // Anchoring gives `re.fullmatch` semantics: the whole string must match,
    // and the non-capturing wrap keeps an alternation from escaping it.
    let alternation = compile_pattern("a|b").expect("valid pattern");
    assert!(alternation.is_match("a"));
    assert!(alternation.is_match("b"));
    assert!(!alternation.is_match("xa"));
    assert!(!alternation.is_match("ab"));
    let digits = compile_pattern("[0-9]+").expect("valid pattern");
    assert!(digits.is_match("123"));
    assert!(!digits.is_match("12a"));
    assert!(!digits.is_match(""));
}

/// A counted Unicode class written as an ordinary bound compiles: the program
/// is past the crate's default and inside [`PATTERN_SIZE_LIMIT`], and one four
/// times larger is refused. An ASCII class is a table whatever its count.
#[test]
fn a_counted_unicode_class_compiles_within_the_pattern_size_limit() {
    let word = compile_pattern(r"\w{1,255}").expect("a counted class compiles");
    assert!(word.is_match(&"é".repeat(255)));
    assert!(!word.is_match(&"a".repeat(256)));
    assert!(!word.is_match(""));
    assert!(compile_pattern(r"\w{1,255}@\w{1,255}").is_ok());
    assert!(compile_pattern(r"\w{1,1000}").is_err());
    let ascii = compile_pattern(r"(?-u)\w{1,1000000}").expect("a table");
    assert!(ascii.memory_usage() < 512);
    assert!(ascii.is_match(&"a".repeat(1_000_000)));
    assert!(!ascii.is_match(&"a".repeat(1_000_001)));
}

#[test]
fn compile_pattern_rejects_an_invalid_pattern() {
    assert!(compile_pattern("(unclosed").is_err());
}

#[test]
fn compile_pattern_refuses_a_pattern_that_parses_only_wrapped() {
    // Wrapped in a group, `a)|(b` closes it and opens another, so the text parses
    // and its alternation escapes both anchors. Alone it does not parse.
    for pattern in ["a)|(b", ")|(", "a)(b"] {
        assert!(compile_pattern(pattern).is_err(), "{pattern} compiled");
    }
    // A verbose pattern ending in a comment is the other way round: it parses
    // alone, and wrapped its comment swallows what closes the group.
    let commented = compile_pattern("(?x) a # a note").expect("a verbose pattern");
    assert!(commented.is_match("a"));
    assert!(!commented.is_match("xa"));
}
