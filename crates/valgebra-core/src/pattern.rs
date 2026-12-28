//! A pattern's text read as its tree: one reading for the program the walk runs and for the
//! automata the deciders build, so the two are of one language.

use regex_syntax::ast::{
    self, Ast, ClassBracketed, ClassSet, ClassSetItem, ClassSetRange, ClassSetUnion, Literal,
    LiteralKind,
};
use regex_syntax::hir::translate::TranslatorBuilder;
use regex_syntax::hir::{Class, Hir, HirKind};
use regex_syntax::{Error, ParserBuilder};

/// The characters on the two sides of the surrogates, which no text holds: one follows the
/// other, and no range of the parser's joins them.
const SIDES: [char; 2] = ['\u{D7FF}', '\u{E000}'];

/// The tree of `pattern`, over text where `utf8` is set and over bytes where it is not.
///
/// `regex-syntax` negates a class by the characters between its ranges, each end stepped
/// over the surrogates. Between a range ending at U+D7FF and one beginning at U+E000 lies
/// none, and the parser writes the range of those two, so `[^\uD7FF\uE000]` holds both
/// characters it leaves out. A class holding both is the same class with the range from one
/// to the other, which the parser keeps whole: a negated class of the two is read with it.
///
/// A class stands inside no other here: the dialect a pattern is written in refuses one, and
/// a space before the `^` of one in verbose mode.
///
/// # Errors
///
/// The parser's own, for a text that is no pattern.
pub fn parsed_pattern(pattern: &str, utf8: bool) -> Result<Hir, Box<Error>> {
    if !pattern.contains("[^") {
        let mut parser = ParserBuilder::new().utf8(utf8).build();
        return parser.parse(pattern).map_err(Box::new);
    }
    let refused = |error| Box::new(Error::Parse(error));
    let mut tree = ast::parse::Parser::new().parse(pattern).map_err(refused)?;
    let mut pending = vec![&mut tree];
    while let Some(node) = pending.pop() {
        match node {
            Ast::ClassBracketed(class) if class.negated && holds_both_sides(pattern, class) => {
                hold_the_range_of_the_sides(class);
            }
            Ast::Repetition(repeated) => pending.push(&mut repeated.ast),
            Ast::Group(group) => pending.push(&mut group.ast),
            Ast::Alternation(ways) => pending.extend(&mut ways.asts),
            Ast::Concat(parts) => pending.extend(&mut parts.asts),
            _ => {}
        }
    }
    let mut translator = TranslatorBuilder::new().utf8(utf8).build();
    let read = translator.translate(pattern, &tree);
    read.map_err(|error| Box::new(Error::Translate(error)))
}

/// Whether what `class` negates holds the characters on both sides of the surrogates. No
/// letter's case is either, so the flags around the class say nothing of it.
fn holds_both_sides(pattern: &str, class: &ClassBracketed) -> bool {
    let negates = Ast::class_bracketed(ClassBracketed {
        negated: false,
        ..class.clone()
    });
    let read = TranslatorBuilder::new()
        .build()
        .translate(pattern, &negates);
    let Ok(HirKind::Class(Class::Unicode(held))) = read.map(Hir::into_kind) else {
        return false;
    };
    let holds = |side| {
        let mut ranges = held.iter();
        ranges.any(|range| range.start() <= side && side <= range.end())
    };
    SIDES.into_iter().all(holds)
}

/// Write the range from one side of the surrogates to the other into `class`, beside what it
/// lists.
fn hold_the_range_of_the_sides(class: &mut ClassBracketed) {
    let span = class.span;
    let [start, end] = SIDES.map(|c| Literal {
        span,
        kind: LiteralKind::Verbatim,
        c,
    });
    let range = ClassSetItem::Range(ClassSetRange { span, start, end });
    let mut items = ClassSetUnion {
        span,
        items: Vec::new(),
    };
    let listed = std::mem::replace(&mut class.kind, ClassSet::Item(ClassSetItem::Empty(span)));
    items.push(ClassSetItem::Bracketed(Box::new(ClassBracketed {
        span,
        negated: false,
        kind: listed,
    })));
    items.push(range);
    class.kind = ClassSet::union(items);
}

#[cfg(test)]
mod tests;
