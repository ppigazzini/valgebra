//! How the reports of a meet's members join ([`Told`]).

use std::hash::BuildHasher;

use rustc_hash::FxBuildHasher;
use valgebra_core::Violation;

use super::{Alike, Told};

fn failure(value: &str) -> Violation {
    Violation {
        code: "int_type",
        path: Vec::new(),
        expected: "int".to_owned(),
        value_summary: value.to_owned(),
    }
}

fn joined(told: &mut Told, out: &mut Vec<Violation>, report: &[&str]) -> Vec<String> {
    told.join(out, report.iter().map(|value| failure(value)).collect());
    out.iter().map(|held| held.value_summary.clone()).collect()
}

/// Each failure is there as often as the member that reports it most, whichever
/// member that is, and what stands before the meet's own is not the meet's.
#[test]
fn a_failure_is_told_as_often_as_one_member_tells_it() {
    let mut out: Vec<Violation> = ["z", "a", "a", "b"].map(failure).into();
    let mut told = Told::since(1);
    assert_eq!(joined(&mut told, &mut out, &[]), ["z", "a", "a", "b"]);
    assert_eq!(
        joined(&mut told, &mut out, &["a", "z", "c"]),
        ["z", "a", "a", "b", "z", "c"]
    );
    assert_eq!(
        joined(&mut told, &mut out, &["b", "a", "b", "a", "a"]),
        ["z", "a", "a", "b", "z", "c", "b", "a"]
    );
    assert_eq!(
        joined(
            &mut told,
            &mut out,
            &["a", "a", "a", "a", "b", "b", "c", "z"]
        ),
        ["z", "a", "a", "b", "z", "c", "b", "a", "a"]
    );
}

/// Two failures of one hash are two: each is found past the other.
#[test]
fn a_failure_is_told_apart_from_another_of_its_hash() {
    let mut out = vec![failure("a"), failure("b")];
    let mut told = Told::since(2);
    let hash = FxBuildHasher.hash_one(failure("b"));
    let first = Alike {
        first: 0,
        times: 1,
        member: 0,
        shared: 1,
    };
    told.alike.insert(hash, first);
    assert_eq!(joined(&mut told, &mut out, &["b"]), ["a", "b", "b"]);
    assert_eq!(joined(&mut told, &mut out, &["b"]), ["a", "b", "b"]);
    assert_eq!(told.alike.len(), 2);
}
