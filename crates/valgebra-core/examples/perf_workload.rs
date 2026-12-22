//! A fixed, deterministic workload over the core schema operations.
//!
//! This is the body of the instruction-count regression gate. It runs the
//! composition index remap -- the pool interned through a table, as composing
//! two validators renumbers it -- over a wide record and over a deep one a fixed
//! number of times, then prints a checksum so the optimizer cannot discard the
//! work. Run under cachegrind, its instruction count is deterministic for a
//! given build, so a committed budget catches a regression without depending on
//! a noisy wall clock.
//!
//! The count must be dominated by the work, not process startup, so the
//! iteration count is large. Keep the corpus and `ITERATIONS` fixed; changing
//! either moves the budget and requires re-recording it.

use valgebra_core::{ConstIx, DefShift, Field, Openness, Schema, SeqShape};

/// Iterations per operation. Large enough that startup is a rounding error.
const ITERATIONS: usize = 2_000;

/// A wide record whose fields carry pool-indexed leaves.
fn wide_record(width: usize) -> Schema {
    let fields = (0..width)
        .map(|i| Field {
            name: format!("f{i}").into(),
            schema: Schema::Literal(ConstIx::new(i)),
            required: i % 2 == 0,
        })
        .collect();
    Schema::record(fields, Openness::Closed)
}

/// A record nested `depth` levels deep over a pool-indexed leaf, so moving the
/// index rebuilds every level.
fn nested_records(depth: usize) -> Schema {
    let mut inner = Schema::record(
        vec![Field {
            name: "leaf".into(),
            schema: Schema::Literal(ConstIx::new(0)),
            required: true,
        }],
        Openness::Closed,
    );
    for _ in 0..depth {
        inner = Schema::record(
            vec![Field {
                name: "child".into(),
                schema: Schema::list(SeqShape::homogeneous(inner)),
                required: true,
            }],
            Openness::Closed,
        );
    }
    inner
}

fn main() {
    let record = wide_record(64);
    let nested = nested_records(32);
    // The table composing behind a pool of a hundred constants builds.
    let table: Vec<usize> = (0..64).map(|slot| slot + 100).collect();

    // Fold a checksum through each result so nothing is optimized away.
    let mut checksum: usize = 0;
    for _ in 0..ITERATIONS {
        checksum = checksum.wrapping_add(
            std::hint::black_box(&record)
                .reindexed(&table, DefShift::new(0))
                .depth_marker(),
        );
        checksum = checksum.wrapping_add(
            std::hint::black_box(&nested)
                .reindexed(&table, DefShift::new(0))
                .depth_marker(),
        );
    }
    // Printing forces the checksum to be observed.
    println!("checksum={checksum}");
}

/// Sum the depth markers of a sequence shape's element schemas, without
/// allocating, so the workload's cost is stable across runs.
fn shape_depth(shape: &SeqShape) -> usize {
    shape
        .prefix
        .iter()
        .chain(shape.tail.as_deref())
        .map(DepthMarker::depth_marker)
        .sum()
}

/// A cheap structural fingerprint, just enough to keep results observable.
trait DepthMarker {
    fn depth_marker(&self) -> usize;
}

impl DepthMarker for Schema {
    fn depth_marker(&self) -> usize {
        match self {
            Schema::Union(members) | Schema::Intersection(members) => members.len(),
            Schema::KeyedMap { fields, .. } => fields.len(),
            Schema::AttrRecord { fields } => fields.len(),
            Schema::Seq { shape, .. } => 1 + shape_depth(shape),
            Schema::Complement(inner) | Schema::Coll { element: inner, .. } => {
                1 + inner.depth_marker()
            }
            _ => 0,
        }
    }
}
