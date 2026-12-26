//! Run the Python suite from `cargo test`, so a mutation sweep can observe it.
//!
//! Seven files of this crate are reached only through the shipped extension:
//! the entry points, the exception, the report the walk hands back, the render.
//! `cargo mutants` runs `cargo test`, which never loads the extension, so every
//! mutant of those files survives and says nothing about the tests. Excluded
//! from the sweep by name instead, each would carry "pytest covers this" as its
//! reason -- an assertion nothing measures.
//!
//! This makes it a measurement. Behind a feature, because the cost is a rebuild
//! and a suite run per mutant and no ordinary `cargo test` should pay it; the
//! sweep that enables the feature is scheduled rather than on the merge path.
//!
//! ## What it needs
//!
//! `VALGEBRA_SWEEP_VENV` names where the environments live: an absolute path
//! outside the tree, since a sweep runs from a copy and a path inside one names
//! a different directory per mutant.
//!
//! **One environment per worker, not one per sweep.** `cargo mutants -j N` runs
//! N workers in N copies of the tree, and two workers building the extension
//! into one environment write the same files at the same moment -- which fails
//! with `File exists` and takes the whole run down with it, a third of the way
//! through and with no verdict. Each worker's checkout has a directory name of
//! its own, so that name picks the environment, and the first mutant a worker
//! runs builds it from the lock file while every mutant after reuses it.
//!
//! Without the variable the test does nothing and says so. A sweep that lost
//! the variable would otherwise report every mutant caught, which is the
//! failure mode this whole file exists to end: a green number about a suite
//! that never ran.
//!
//! ## What bounds it
//!
//! A mutant can leave a loop that never ends, and one that writes as it turns
//! takes the machine's memory with it. The sweep's own timeout is a multiple of
//! the whole suite's time, longer than the job around it, so either one ends
//! the shard with no verdict on any mutant. The suite runs under limits of its
//! own instead ([`limited`], [`TEST_SECONDS`]), and a mutant that passes one
//! fails the suite, which is a verdict on that mutant alone.

#![cfg(feature = "pytest-sweep")]

use std::path::{Path, PathBuf};
use std::process::Command;

/// The longest one test of the suite may run, in seconds.
///
/// Per test, since what tells a loop that never ends from a slow machine is the
/// margin over one test's time: the slowest takes 8 seconds of a suite of 100.
/// The watchdog is a thread that takes no lock of the interpreter's, so it ends
/// a loop that never returns from the extension.
const TEST_SECONDS: u32 = 120;

/// The processor time one process of the suite may take, in seconds.
///
/// It ends what [`TEST_SECONDS`] does not reach: a loop entered while the tests
/// are collected, and a child that a stopped test leaves running. The suite's
/// own process takes two to four minutes on the runner.
const SUITE_SECONDS: u32 = 600;

/// The address space one process of the suite may take, in bytes.
///
/// Above the 3 GiB a test sets as a child's own limit, which a process under a
/// lower one may not set. Two workers at the whole of it leave a runner of
/// 16 GiB half its memory.
const SUITE_MEMORY: u64 = 4 << 30;

/// The checkout this test is running from: the mutated copy, under a sweep.
fn tree() -> PathBuf {
    // `CARGO_MANIFEST_DIR` is `<tree>/crates/valgebra-py`.
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("the manifest sits two levels below the tree root")
        .to_path_buf()
}

/// The environment this worker uses, beside the path the variable names.
///
/// Keyed by the checkout's own directory name, which `cargo mutants` makes
/// unique per worker: two workers then never share one environment, and the
/// mutants one worker runs all share its own.
fn worker_venv(base: &Path, at: &Path) -> PathBuf {
    let checkout = at
        .file_name()
        .map_or_else(|| "tree".to_owned(), |name| name.to_string_lossy().into());
    let base_name = base.file_name().map_or_else(
        || "sweep-venv".to_owned(),
        |name| name.to_string_lossy().into(),
    );
    base.with_file_name(format!("{base_name}-{checkout}"))
}

/// Build the worker's environment from the lock file, unless it is there.
///
/// Once per worker rather than once per mutant: the check is the whole of what
/// makes the cost amortize. The project itself is left out -- the extension is
/// built into this environment by `maturin develop` below, from the mutated
/// checkout, which is the thing being varied.
fn ensure(venv: &Path, at: &Path) -> Result<(), String> {
    if venv.join("bin").join("python").is_file() {
        return Ok(());
    }
    let output = Command::new("uv")
        .args(["sync", "--locked", "--no-install-project"])
        .current_dir(at)
        .env("UV_PROJECT_ENVIRONMENT", venv)
        .output()
        .map_err(|error| format!("uv did not start: {error}"))?;
    if output.status.success() {
        return Ok(());
    }
    Err(format!(
        "uv sync into {} failed ({}): {}",
        venv.display(),
        output.status,
        String::from_utf8_lossy(&output.stderr),
    ))
}

fn run(program: &Path, args: &[&str], venv: &Path, at: &Path) -> Result<(), String> {
    let output = Command::new(program)
        .args(args)
        .current_dir(at)
        .env("VIRTUAL_ENV", venv)
        // A sweep runs many of these in sequence and the cache is a shared
        // directory: one writer per mutant is what it is not built for.
        .env("PYTHONDONTWRITEBYTECODE", "1")
        .output()
        .map_err(|error| format!("{} did not start: {error}", program.display()))?;
    if output.status.success() {
        return Ok(());
    }
    Err(format!(
        "{} failed ({}):\nstdout: {}\nstderr: {}",
        program.display(),
        output.status,
        ends(&output.stdout),
        ends(&output.stderr),
    ))
}

/// Run `program` as [`run`] does, under the suite's limits on memory and time.
///
/// Linux's `prlimit` sets them, and a child process inherits both.
fn limited(program: &Path, args: &[&str], venv: &Path, at: &Path) -> Result<(), String> {
    let memory = format!("--as={SUITE_MEMORY}");
    let seconds = format!("--cpu={SUITE_SECONDS}");
    let program = program.to_str().ok_or("the program's path is no text")?;
    let limits = [memory.as_str(), seconds.as_str(), program];
    run(Path::new("prlimit"), &[&limits, args].concat(), venv, at)
}

/// The two ends of a stream, each in the order it was written.
///
/// A tool that fails says why last. The watchdog says it first: the test it
/// stopped, then the frames of pytest's that lead to it. Between the two ends a
/// build's output runs to megabytes. Counted in characters, since a byte cut
/// can land inside one.
fn ends(bytes: &[u8]) -> String {
    const FIRST: usize = 1000;
    const LAST: usize = 4000;
    let text = String::from_utf8_lossy(bytes);
    let length = text.chars().count();
    if length <= FIRST + LAST {
        return text.into_owned();
    }
    let first: String = text.chars().take(FIRST).collect();
    let last: String = text.chars().skip(length - LAST).collect();
    format!("{first}\n[...]\n{last}")
}

/// A failure's text reads forwards, and keeps both its ends.
///
/// Taking the last characters by walking the text backwards and collecting
/// the walk kept the right ones in the reverse order: the sweep's baseline
/// failed on a registry outage, and the reason printed as
/// `"2 :sutats tixe" htiw dehsinif`.
#[test]
fn a_failure_reads_in_the_order_it_was_written() {
    assert_eq!(ends(b"exit status: 2"), "exit status: 2");
    let long = format!("the test é{}é the reason", "x".repeat(6000));
    let kept = ends(long.as_bytes());
    assert_eq!(kept.chars().count(), 1000 + "\n[...]\n".len() + 4000);
    assert!(
        kept.starts_with("the test é"),
        "the start is kept: {kept:?}"
    );
    assert!(kept.ends_with("é the reason"), "the end is kept: {kept:?}");
}

/// A process of the suite is refused memory past its limit, and given less.
///
/// What is asked for is a mapping nothing writes to, so it takes address space
/// and none of the machine's memory, refused or given.
#[test]
fn a_process_of_the_suite_is_refused_memory_past_its_limit() {
    let at = tree();
    let map = |bytes: u64| {
        let program = format!("import mmap; mmap.mmap(-1, {bytes})");
        limited(Path::new("python3"), &["-c", &program], &at, &at)
    };
    map(SUITE_MEMORY / 2).expect("half the limit is given");
    let refused = map(SUITE_MEMORY).expect_err("the whole of it is refused");
    assert!(refused.contains("Cannot allocate memory"), "{refused}");
}

/// The Python suite, against the extension built from this checkout.
///
/// A mutant of a file only the extension reaches is caught here or nowhere: the
/// suite is the only caller those files have.
#[test]
fn the_python_suite_answers_for_the_extension_this_checkout_builds() {
    let Ok(venv) = std::env::var("VALGEBRA_SWEEP_VENV") else {
        panic!(
            "VALGEBRA_SWEEP_VENV is unset, so the Python suite did not run. A \
             sweep without it reports every mutant caught while measuring \
             nothing, so this refuses rather than passing."
        );
    };
    let base = PathBuf::from(venv);
    assert!(
        base.is_absolute(),
        "VALGEBRA_SWEEP_VENV must be absolute: a sweep runs from a copy of the \
         tree, and a relative path would name a directory inside it"
    );

    let at = tree();
    let venv = worker_venv(&base, &at);
    ensure(&venv, &at).expect("the worker's environment is built");
    let python = venv.join("bin").join("python");
    let maturin = venv.join("bin").join("maturin");
    assert!(python.is_file(), "{} holds no python", venv.display());
    assert!(maturin.is_file(), "{} holds no maturin", venv.display());
    run(&maturin, &["develop", "--uv"], &venv, &at).expect("the extension builds");
    let longest = format!("faulthandler_timeout={TEST_SECONDS}");
    limited(
        &python,
        &[
            "-m",
            "pytest",
            "-x",
            "-q",
            "-o",
            &longest,
            "-o",
            "faulthandler_exit_on_timeout=true",
            "-m",
            "not repository",
            "-p",
            "no:cacheprovider",
            "--deselect",
            "tests/test_concurrency.py",
        ],
        &venv,
        &at,
    )
    .expect("the Python suite passes");
}
