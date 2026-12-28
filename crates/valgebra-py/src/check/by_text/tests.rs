use super::*;
use rustc_hash::FxHashMap;

/// Every text of up to three of `letters`, then each lengthened past where the reading of its
/// bytes changes: at four, at eight, and at [`SHORT_MAX`] and one more.
fn texts() -> Vec<String> {
    let letters = ["\0", "a", "b", "é", "\u{ff}"];
    let mut texts = vec![String::new()];
    let mut last = texts.clone();
    for _ in 0..3 {
        last = last
            .iter()
            .flat_map(|text| letters.map(|letter| format!("{text}{letter}")))
            .collect();
        texts.extend(last.iter().cloned());
    }
    let mut all = Vec::new();
    for text in texts {
        for more in [1, 2, 5, 6, 12, 13, 14, 15] {
            all.push(format!("{text}{}", "a".repeat(more)));
            all.push(format!("{}{text}", "a".repeat(more)));
            all.push(format!("{}{text}{0}", "a".repeat(more / 2)));
        }
        all.push(text);
    }
    all.sort();
    all.dedup();
    all
}

/// The words of a text are the text: no two texts share them, and only a longer one has none.
#[test]
fn a_short_text_is_told_by_its_words() {
    let mut read: FxHashMap<Short, String> = FxHashMap::default();
    let mut lengths = [false; SHORT_MAX + 2];
    for text in texts() {
        if let Some(seen) = lengths.get_mut(text.len()) {
            *seen = true;
        }
        let short = Short::of(&text);
        assert_eq!(short.is_some(), text.len() <= SHORT_MAX, "{text:?}");
        if let Some(short) = short {
            assert_eq!(read.insert(short, text.clone()), None, "{text:?}");
        }
    }
    assert_eq!(lengths, [true; SHORT_MAX + 2], "every length is drawn");
}

/// A change of any one byte is a change of the words, at every length they read.
#[test]
fn every_byte_of_a_short_text_is_read() {
    for len in 0..=SHORT_MAX {
        let text = "a".repeat(len);
        for at in 0..len {
            let mut other = text.clone().into_bytes();
            other[at] = b'b';
            let other = String::from_utf8(other).expect("ASCII");
            assert_ne!(Short::of(&text), Short::of(&other), "byte {at} of {len}");
        }
    }
}

/// The table answers as a map of the texts does: what is held, by which text, and what an
/// insertion takes the place of.
#[test]
fn a_table_by_text_is_the_map_of_its_texts() {
    let texts = texts();
    let mut table = ByText::default();
    let mut map: FxHashMap<&str, usize> = FxHashMap::default();
    assert!(table.is_empty());
    for (at, text) in texts.iter().enumerate().filter(|(at, _)| at % 3 != 0) {
        assert_eq!(table.insert(text, at), map.insert(text, at));
        assert!(!table.is_empty());
    }
    for (at, text) in texts.iter().enumerate().filter(|(at, _)| at % 5 == 0) {
        assert_eq!(table.insert(text, at), map.insert(text, at), "{text:?}");
    }
    for text in &texts {
        assert_eq!(table.get(text), map.get(text.as_str()), "{text:?}");
        assert_eq!(table.contains(text), map.contains_key(text.as_str()));
    }
}

/// A table of long texts alone holds something.
#[test]
fn a_long_text_is_held() {
    let mut table = ByText::default();
    let long = "a".repeat(SHORT_MAX + 1);
    assert_eq!(table.insert(&long, 1), None);
    assert!(!table.is_empty());
    assert_eq!(table.insert(&long, 2), Some(1));
    assert_eq!(table.get(&long), Some(&2));
    assert!(!table.contains(&long[1..]));
}

/// Room is made once for a table's short texts, so a wide one is one allocation.
#[test]
fn room_is_made_before_the_texts_come() {
    let mut table = ByText::default();
    table.reserve(100);
    let room = table.short.capacity();
    assert!(room >= 100);
    for at in 0..100 {
        table.insert(&at.to_string(), at);
    }
    assert_eq!(table.short.capacity(), room);
}
