//! Records related to their own splits and to complements, whose dear reading is the set
//! representation asked of a question the rules answer.
//!
//! A subject is below a split of it by a set `U` where every value is in a branch, and the
//! branch outside `U` asks the subject below a complement. Three rules keep that question
//! from the sets, and no other workload asks one: a record under a length bound is read by
//! the keys of the record (`bounded`), a record holding a value is not lowered to be asked
//! empty, and a union with a complement among its branches is refuted as everything by the
//! rules (`cover`). A rule that stops at a wrapper costs these pairs a hundred times what
//! they read, with the same answers.
//!
//! The null oracle leaves the two unions that are not everything open to the rules, so each
//! is asked of the sets once as a whole, at a thousand times the other pairs. They run two
//! rounds and the others a thousand, so that a rise in either half moves the count. Keep the
//! corpus fixed; changing it moves the record.

use std::sync::Arc;

use valgebra_core::{Constraint, Field, LeafRelations, MapClause, Relation, Schema};

/// An oracle with nothing to say: the corpus holds no class and no constant.
struct Unasked;

impl valgebra_core::descr::lower::Constants for Unasked {
    fn operand(
        &self,
        _index: valgebra_core::OperandIx,
    ) -> Option<valgebra_core::descr::lower::Operand> {
        None
    }

    fn constant(
        &self,
        _index: valgebra_core::ConstIx,
    ) -> Option<valgebra_core::descr::lower::Operand> {
        None
    }

    fn class(
        &self,
        _index: valgebra_core::ClassIx,
    ) -> Option<valgebra_core::descr::classes::Class> {
        None
    }
}

impl LeafRelations for Unasked {
    fn leaf_subtype(&self, _sub: &Schema, _sup: &Schema) -> Option<bool> {
        None
    }
}

/// A required field, or an optional one where its name ends in `?`.
fn field(name: &str, schema: Schema) -> Field {
    Field {
        name: Arc::from(name.trim_end_matches('?')),
        schema,
        required: !name.ends_with('?'),
    }
}

/// A record of `fields` and no other key.
fn closed(fields: &[(&str, Schema)]) -> Schema {
    let fields = fields
        .iter()
        .map(|(name, schema)| field(name, schema.clone()));
    Schema::keyed_map(fields.collect(), Vec::new())
}

/// A record of `fields` and any other key.
fn open(fields: &[(&str, Schema)]) -> Schema {
    let fields = fields
        .iter()
        .map(|(name, schema)| field(name, schema.clone()));
    let rest = MapClause {
        key: Schema::ANYTHING,
        value: Schema::ANYTHING,
    };
    Schema::keyed_map(fields.collect(), vec![rest])
}

/// The subject met with `inside`, and the subject less `outside`: a split of it where the
/// two are one set, and a union that may hold it where they are not.
fn split(subject: &Schema, inside: Schema, outside: Schema) -> Schema {
    Schema::union([
        Schema::meet([subject.clone(), inside]),
        Schema::meet([subject.clone(), outside.complement()]),
    ])
}

/// Each pair, with the answer it has and the rounds it is asked.
fn corpus() -> Vec<([Schema; 2], Relation, usize)> {
    let short = || Schema::refine(Schema::Str, vec![Constraint::MaxLen(9)]);
    let bounded = |record| Schema::refine(record, vec![Constraint::MinLen(1)]);
    let named = closed(&[("name", short()), ("count", Schema::Int)]);
    let keyed = || {
        closed(&[
            (
                "id",
                Schema::list(valgebra_core::SeqShape::homogeneous(Schema::Int)),
            ),
            ("kind", Schema::Str),
            ("size?", Schema::union([Schema::Float, Schema::NoneType])),
        ])
    };
    let part = open(&[("n?", Schema::Int)]);
    let holding = |name| open(&[(name, Schema::Int)]);
    vec![
        // Below the complement of a record it shares no dict with, bare and bounded.
        ([named.clone(), keyed().complement()], Relation::Holds, 1000),
        (
            [named.clone(), bounded(keyed()).complement()],
            Relation::Holds,
            1000,
        ),
        // Below what is left of it past that record, beside a branch that holds some of it.
        (
            [
                named.clone(),
                split(&named, closed(&[("other", Schema::Int)]), bounded(keyed())),
            ],
            Relation::Holds,
            1000,
        ),
        // Below its split by one of its own fields.
        (
            [
                named.clone(),
                split(
                    &named,
                    open(&[("name", Schema::Str)]),
                    open(&[("name", Schema::Str)]),
                ),
            ],
            Relation::Holds,
            1000,
        ),
        // Outside a union that is not everything, alone and as two parts of the subject.
        (
            [
                part.clone(),
                Schema::union([holding("a"), holding("b").complement()]),
            ],
            Relation::Fails,
            2,
        ),
        (
            [part.clone(), split(&part, holding("a"), holding("b"))],
            Relation::Fails,
            2,
        ),
    ]
}

fn main() {
    let corpus = corpus();
    // Fold each answer into the total, so a pair that stops being decided moves it.
    let mut checksum: usize = 0;
    for ([sub, sup], answer, rounds) in &corpus {
        for _ in 0..*rounds {
            let read = std::hint::black_box(sub).subtype_relation_under(
                std::hint::black_box(sup),
                &Unasked,
                &[],
            );
            checksum += usize::from(read == *answer);
        }
    }
    println!("{checksum}");
}
